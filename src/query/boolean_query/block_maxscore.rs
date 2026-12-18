use common::TinySet;

use crate::docset::{fill_all_candidates_mask, ProbeCost, SeekDangerResult};
use crate::query::term_query::TermScorer;
use crate::query::{Bm25Pruning, Scorer};
use crate::{DocId, DocSet, Score, TERMINATED};

// Benchmarks favored 8192-doc windows to reduce bound setup work.
// Scoring uses separate 4096-entry buffers.
pub(super) const MIN_BOUND_WINDOW: u32 = 8192;
const WINDOW: usize = 4096;

pub(super) fn should_use_block_maxscore(scorers: &[TermScorer], max_doc: DocId) -> bool {
    // Benchmark cutoffs keep WAND for 1-2 terms or fewer than 256 postings.
    // Require one posting per 256 doc IDs to avoid sparse-query regressions:
    // 32 expected term matches per 8192-doc window, counting overlapping terms.
    let postings: u64 = scorers
        .iter()
        .map(|scorer| u64::from(scorer.size_hint()))
        .sum();
    let max_docs_per_posting = 256;
    scorers.len() >= 3
        && postings >= 256
        && postings.saturating_mul(max_docs_per_posting) >= u64::from(max_doc)
}

struct Term {
    scorer: Box<TermScorer>,
    bound: f64,
    inv_cost: f64,
    priority: f64,
    remaining: f64,
}

pub(super) fn block_maxscore(
    scorers: Vec<TermScorer>,
    threshold: Score,
    min_window: u32,
    callback: &mut dyn FnMut(DocId, Score) -> Score,
) {
    block_maxscore_filtered(
        scorers,
        threshold,
        None::<&mut dyn DocSet>,
        0.0,
        min_window,
        callback,
    );
}

/// When the optional filter is evaluated relative to strong/weak term scoring in a window.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WindowFilterStage {
    /// No filter is attached.
    None,
    /// Probe the filter before computing single-strong scores and before weak terms
    /// (`O(1)` filters such as bitsets).
    BeforeScore,
    /// Check strong-term score bounds first, then probe the filter before weak terms.
    AfterStrongBound,
    /// Score all strong and weak terms and confirm `final_score > threshold` before probing
    /// the filter.
    AfterWeakAndThreshold,
}

#[inline]
fn compute_inner_threshold(threshold: Score, filter_boost: Score) -> f64 {
    if threshold == Score::MIN {
        Score::MIN as f64
    } else {
        (threshold - filter_boost) as f64 - (Score::EPSILON * threshold.abs()) as f64
    }
}

pub(super) fn block_maxscore_filtered<F: DocSet + ?Sized>(
    scorers: Vec<TermScorer>,
    mut threshold: Score,
    mut filter: Option<&mut F>,
    filter_boost: Score,
    min_window: u32,
    callback: &mut dyn FnMut(DocId, Score) -> Score,
) {
    #[cfg(test)]
    if filter.is_some() {
        tests::FILTERED_TERM_COUNT.set(scorers.len());
    }

    // Keep bounds conservative relative to rounding in the collector's f32 scores.
    let rounding = 1.0 + (scorers.len() + 1) as f64 * Score::EPSILON as f64;
    let mut inner_threshold = compute_inner_threshold(threshold, filter_boost);
    Bm25Pruning::record(|p| p.block_maxscore = true);
    let mut terms: Vec<_> = scorers
        .into_iter()
        .map(|scorer| Term {
            inv_cost: 1.0 / scorer.size_hint().max(1) as f64,
            priority: 0.0,
            scorer: Box::new(scorer),
            bound: 0.0,
            remaining: 0.0,
        })
        .collect();
    let mut scores = vec![0.0 as Score; WINDOW];
    let mut candidates = [0u64; WINDOW / 64];
    let mut matches = vec![(0, 0.0 as Score); WINDOW];
    let mut filter_docs: Vec<DocId> = Vec::new();
    let mut filter_indices: Vec<usize> = Vec::new();
    let mut filter_mask: Vec<TinySet> = Vec::new();
    let mut start = terms
        .iter()
        .map(|t| t.scorer.doc())
        .min()
        .unwrap_or(TERMINATED);
    // See `seek_to_filter_start`.
    let filter_probe = filter.as_ref().map(|f| f.cost().probe);
    if let Some(ref f) = filter {
        start = start.max(f.doc());
    }
    while start < TERMINATED {
        terms.retain(|term| term.scorer.doc() < TERMINATED);
        if terms.is_empty() {
            break;
        }
        // Reuse each term's maximum over whole posting blocks covering the outer window.
        let target = start.saturating_add(min_window.saturating_sub(1));
        let mut end = TERMINATED;
        for term in &mut terms {
            term.scorer.seek_block(start);
            let (bound, last) = term.scorer.block_max_score_up_to(target);
            term.bound = bound as f64 * rounding;
            term.priority = term.bound * term.inv_cost;
            end = end.min(last.saturating_add(1));
        }
        // Low bound per posting cost goes first: these terms are candidates for deferred scoring.
        terms.sort_unstable_by(|a, b| a.priority.total_cmp(&b.priority));
        let mut bound = 0.0;
        let mut weak_count = 0;
        for term in &mut terms {
            term.remaining = bound;
            bound += term.bound;
            if bound <= inner_threshold {
                weak_count += 1;
            }
        }
        if weak_count == terms.len() {
            start = end;
            continue;
        }
        if let Some(ref mut f) = filter {
            if f.is_empty_in_range(start, end.saturating_sub(1)) {
                start = end;
                continue;
            }
        }
        // The weak prefix cannot beat the threshold alone, so every hit must match a strong term.
        let (weak, strong) = terms.split_at_mut(weak_count);
        let weak_bound = weak.iter().map(|t| t.bound).sum::<f64>();
        let weak_probe_cost = (weak.len() as u64).saturating_mul(ProbeCost::TERM.scalar());
        let filter_stage = match filter_probe {
            None => WindowFilterStage::None,
            Some(p) if p.scalar() > weak_probe_cost.max(ProbeCost::BITSET.scalar()) => {
                WindowFilterStage::AfterWeakAndThreshold
            }
            Some(p) if p.scalar() > ProbeCost::BITSET.scalar() => {
                WindowFilterStage::AfterStrongBound
            }
            Some(_) => WindowFilterStage::BeforeScore,
        };
        for term in strong.iter_mut() {
            if term.scorer.doc() < start {
                term.scorer.seek(start);
            }
        }
        loop {
            let base = strong.iter().map(|t| t.scorer.doc()).min().unwrap();
            if base >= end {
                break;
            }
            let window_end = end.min(base.saturating_add(WINDOW as u32));
            let mut matches_len = 0;
            if strong.len() == 1 {
                let scorer = &mut strong[0].scorer;
                while scorer.doc() < window_end {
                    let doc = scorer.doc();
                    if filter_stage == WindowFilterStage::BeforeScore {
                        if filter
                            .as_deref_mut()
                            .is_none_or(|f| f.seek_danger(doc) == SeekDangerResult::Found)
                        {
                            let score = scorer.score();
                            let keep = score as f64 * rounding + weak_bound > inner_threshold;
                            matches[matches_len] = (doc, score);
                            matches_len += keep as usize;
                        }
                    } else {
                        let score = scorer.score();
                        let keep = score as f64 * rounding + weak_bound > inner_threshold;
                        matches[matches_len] = (doc, score);
                        matches_len += keep as usize;
                    }
                    scorer.advance();
                }
            } else {
                // Accumulate strong terms into a dense batch; the bitmap tracks touched entries.
                for term in strong.iter_mut() {
                    while term.scorer.doc() < window_end {
                        let offset = (term.scorer.doc() - base) as usize;
                        candidates[offset / 64] |= 1u64 << (offset % 64);
                        scores[offset] += term.scorer.score();
                        term.scorer.advance();
                    }
                }
                let num_words = ((window_end - base) as usize + 63) / 64;
                for (word, bits) in candidates[..num_words].iter_mut().enumerate() {
                    while *bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        *bits &= *bits - 1;
                        let offset = word * 64 + bit;
                        let doc = base + offset as u32;
                        let score = scores[offset];
                        scores[offset] = 0.0;
                        if score as f64 * rounding + weak_bound <= inner_threshold {
                            continue;
                        }
                        let in_filter = if filter_stage == WindowFilterStage::BeforeScore {
                            filter
                                .as_deref_mut()
                                .is_none_or(|f| f.seek_danger(doc) == SeekDangerResult::Found)
                        } else {
                            true
                        };
                        if in_filter {
                            matches[matches_len] = (doc, score);
                            matches_len += 1;
                        }
                    }
                }
            }
            if filter_stage == WindowFilterStage::AfterStrongBound && matches_len > 0 {
                if let Some(ref mut f) = filter {
                    filter_docs.clear();
                    filter_docs.extend(matches[..matches_len].iter().map(|&(doc, _)| doc));
                    let words = matches_len.div_ceil(64);
                    if filter_mask.len() < words {
                        filter_mask.resize(words, TinySet::EMPTY);
                    }
                    fill_all_candidates_mask(matches_len, &mut filter_mask[..words]);
                    f.seek_danger_batch(&filter_docs, &mut filter_mask[..words]);
                    let mut write = 0usize;
                    for (word_idx, &word) in filter_mask[..words].iter().enumerate() {
                        let base_idx = word_idx * 64;
                        for bit in word {
                            matches[write] = matches[base_idx + bit as usize];
                            write += 1;
                        }
                    }
                    matches_len = write;
                }
            }
            // Add weak terms in reverse order, pruning with the bounds of the unvisited prefix.
            for term in weak.iter_mut().rev() {
                let mut len = 0;
                for i in 0..matches_len {
                    let (doc, mut score) = matches[i];
                    if score as f64 * rounding + term.bound + term.remaining <= inner_threshold {
                        continue;
                    }
                    if term.scorer.doc() < doc {
                        term.scorer.seek(doc);
                    }
                    if term.scorer.doc() == doc {
                        score += term.scorer.score();
                    }
                    let keep = score as f64 * rounding + term.remaining > inner_threshold;
                    matches[len] = (doc, score);
                    len += keep as usize;
                }
                matches_len = len;
            }
            if filter_stage == WindowFilterStage::AfterWeakAndThreshold {
                if let Some(ref mut f) = filter {
                    let mut cursor = 0usize;
                    while cursor < matches_len {
                        // While `threshold == Score::MIN` (initial top-k warmup), probe in 64-doc
                        // chunks so the heap threshold rises before filtering the whole window.
                        let chunk_cap = if threshold == Score::MIN {
                            64
                        } else {
                            matches_len - cursor
                        };
                        filter_docs.clear();
                        filter_indices.clear();
                        while cursor < matches_len && filter_docs.len() < chunk_cap {
                            let (doc, score) = matches[cursor];
                            if score + filter_boost > threshold {
                                filter_docs.push(doc);
                                filter_indices.push(cursor);
                            }
                            cursor += 1;
                        }
                        if filter_docs.is_empty() {
                            break;
                        }
                        let n = filter_docs.len();
                        let words = n.div_ceil(64);
                        if filter_mask.len() < words {
                            filter_mask.resize(words, TinySet::EMPTY);
                        }
                        fill_all_candidates_mask(n, &mut filter_mask[..words]);
                        f.seek_danger_batch(&filter_docs, &mut filter_mask[..words]);
                        for (word_idx, &word) in filter_mask[..words].iter().enumerate() {
                            let base_idx = word_idx * 64;
                            for bit in word {
                                let (doc, score) = matches[filter_indices[base_idx + bit as usize]];
                                let final_score = score + filter_boost;
                                if final_score > threshold {
                                    threshold = callback(doc, final_score);
                                    inner_threshold =
                                        compute_inner_threshold(threshold, filter_boost);
                                }
                            }
                        }
                    }
                }
            } else {
                for &(doc, score) in &matches[..matches_len] {
                    let final_score = score + filter_boost;
                    if final_score > threshold {
                        threshold = callback(doc, final_score);
                        inner_threshold = compute_inner_threshold(threshold, filter_boost);
                    }
                }
            }
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use proptest::prelude::*;

    use super::MIN_BOUND_WINDOW;
    use crate::collector::TopDocs;
    use crate::query::{BooleanQuery, EnableScoring, Occur, Query, QueryClone, TermSetQuery};
    use crate::schema::{Schema, STRING, TEXT};
    use crate::{DocAddress, Index, Term};

    thread_local! {
        pub(super) static FILTERED_TERM_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn filtered_union_of_field_disjunctions_uses_block_maxscore() -> crate::Result<()> {
        const PROPERTY_CASES: u32 = 32;
        const TOP_K: usize = 100;
        const MULTI_FIELD_HITS: usize = TOP_K / 2;
        let mut schema = Schema::builder();
        let fields = ["title", "summary", "keywords", "full_text"]
            .map(|name| schema.add_text_field(name, TEXT));
        let jurisdiction = schema.add_text_field("jurisdiction", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut writer = index.writer_for_tests()?;
        for field in fields.into_iter().cycle().take(MIN_BOUND_WINDOW as usize) {
            writer.add_document(doc!(field => "parent", jurisdiction => "CC"))?;
            writer.add_document(doc!(field => "enfant", jurisdiction => "CA"))?;
            writer.add_document(doc!(field => "parent enfant", jurisdiction => "other"))?;
        }
        // Late multi-field hits must displace earlier hits after the threshold has risen.
        let [title, summary, keywords, full_text] = fields;
        for _ in 0..MULTI_FIELD_HITS {
            writer.add_document(doc!(
                title => "parent", summary => "enfant", keywords => "parent",
                full_text => "parent enfant", jurisdiction => "CA"
            ))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        assert_eq!(searcher.segment_readers().len(), 1);
        let terms = fields.map(|field| {
            ["parent", "enfant", "parent"].map(|token| Term::from_field_text(field, token))
        });
        let filter =
            TermSetQuery::new(["CC", "CA"].map(|court| Term::from_field_text(jurisdiction, court)));

        let flat_terms: Vec<_> = terms.iter().flatten().cloned().collect();
        let term_count = flat_terms.len();
        let flat = BooleanQuery::intersection(vec![
            Box::new(BooleanQuery::new_multiterms_query(flat_terms)),
            filter.box_clone(),
        ]);
        let weight = flat.weight(EnableScoring::enabled_from_searcher(&searcher))?;
        let mut expected = Vec::new();
        let reader = searcher.segment_reader(0);
        weight.for_each(reader, &mut |doc, score| {
            expected.push((score, DocAddress::new(0, doc)));
        })?;
        expected.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        expected.truncate(TOP_K);
        assert_eq!(
            expected[0].1.doc_id,
            reader.max_doc() - MULTI_FIELD_HITS as u32
        );

        proptest!(ProptestConfig::with_cases(PROPERTY_CASES), |(
            wrap_fields in prop::collection::vec(any::<bool>(), fields.len()),
            inline_filter in any::<bool>(),
            wrap_query in any::<bool>(),
        )| {
            let groups = terms.iter().zip(wrap_fields).map(|(terms, wrap)| {
                let group = BooleanQuery::new_multiterms_query(terms.to_vec());
                let group = if wrap {
                    BooleanQuery::intersection(vec![Box::new(group)])
                } else {
                    group
                };
                Box::new(group) as Box<dyn Query>
            });
            let mut query = if inline_filter {
                let mut clauses = vec![(Occur::Must, filter.box_clone())];
                clauses.extend(groups.map(|group| (Occur::Should, group)));
                BooleanQuery::with_minimum_required_clauses(clauses, 1)
            } else {
                BooleanQuery::intersection(vec![
                    Box::new(BooleanQuery::union(groups.collect())),
                    filter.box_clone(),
                ])
            };
            if wrap_query {
                query = BooleanQuery::intersection(vec![Box::new(query)]);
            }
            FILTERED_TERM_COUNT.set(0);
            let hits = searcher.search(&query, &TopDocs::with_limit(TOP_K).order_by_score()).unwrap();
            prop_assert_eq!(FILTERED_TERM_COUNT.get(), term_count);
            prop_assert_eq!(hits.len(), TOP_K);
            prop_assert_eq!(&hits, &expected);
        });
        Ok(())
    }
}
