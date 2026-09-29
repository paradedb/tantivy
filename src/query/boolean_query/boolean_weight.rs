use std::cmp::Ordering;

use super::occur_weights::OccurWeights;
use crate::docset::{DocSet, DriveCost, SeekDangerResult, COLLECT_BLOCK_BUFFER_LEN};
use crate::index::SegmentReader;
use crate::postings::FreqReadingOption;
use crate::query::boolean_query::{
    BlockWandIntersectionScorer, BlockWandSingleScorer, BlockWandUnionScorer,
};
use crate::query::disjunction::Disjunction;
use crate::query::exclude::BatchExcludeScorer;
use crate::query::explanation::does_not_match;
use crate::query::intersection::intersect_candidate_scorers;
use crate::query::score_combiner::{DoNothingCombiner, ScoreCombiner};
use crate::query::scorer::BasicPruningScorer;
use crate::query::term_query::TermScorer;
use crate::query::weight::{for_each_docset_buffered, for_each_pruning_scorer, for_each_scorer};
use crate::query::{
    intersect_scorers, AllScorer, BufferedUnionScorer, CandidateHint, DisjunctionPruning,
    EmptyScorer, Exclude, ExcludedDocSet, ExclusionSet, Explanation, Occur, RequiredOptionalScorer,
    Scorer, UnpositionedScorer, Weight,
};
use crate::{DocId, Score, TERMINATED};

enum SpecializedScorer {
    TermUnion(Vec<TermScorer>),
    TermIntersection(Vec<TermScorer>),
    Other(Box<dyn Scorer>),
}

impl SpecializedScorer {
    fn empty() -> Self {
        Self::Other(Box::new(EmptyScorer))
    }
}

fn scorer_disjunction<TScoreCombiner>(
    scorers: Vec<Box<dyn Scorer>>,
    score_combiner: TScoreCombiner,
    minimum_match_required: usize,
) -> Box<dyn Scorer>
where
    TScoreCombiner: ScoreCombiner,
{
    debug_assert!(!scorers.is_empty());
    debug_assert!(minimum_match_required > 1);
    if scorers.len() == 1 {
        return scorers.into_iter().next().unwrap(); // Safe unwrap.
    }
    Box::new(Disjunction::new(
        scorers,
        score_combiner,
        minimum_match_required,
    ))
}

/// num_docs is the number of documents in the segment.
fn scorer_union<TScoreCombiner>(
    scorers: Vec<Box<dyn Scorer>>,
    score_combiner_fn: impl Fn() -> TScoreCombiner,
    num_docs: u32,
) -> SpecializedScorer
where
    TScoreCombiner: ScoreCombiner,
{
    assert!(!scorers.is_empty());
    if scorers.len() == 1 && !scorers[0].is::<TermScorer>() {
        return SpecializedScorer::Other(scorers.into_iter().next().unwrap()); //< we checked the size beforehand
    }
    {
        let is_all_term_queries = scorers.iter().all(|scorer| scorer.is::<TermScorer>());
        if is_all_term_queries {
            let scorers: Vec<TermScorer> = scorers
                .into_iter()
                .map(|scorer| *(scorer.downcast::<TermScorer>().map_err(|_| ()).unwrap()))
                .collect();
            if scorers
                .iter()
                .all(|scorer| scorer.freq_reading_option() == FreqReadingOption::ReadFreq)
            {
                // Block wand is only available if we read frequencies.
                return SpecializedScorer::TermUnion(scorers);
            } else if scorers.len() == 1 {
                // Single TermScorer without freq reading — unwrap directly.
                return SpecializedScorer::Other(Box::new(scorers.into_iter().next().unwrap()));
            } else {
                return SpecializedScorer::Other(Box::new(BufferedUnionScorer::build(
                    scorers,
                    score_combiner_fn,
                    num_docs,
                )));
            }
        }
    }
    SpecializedScorer::Other(Box::new(BufferedUnionScorer::build(
        scorers,
        score_combiner_fn,
        num_docs,
    )))
}

fn into_box_scorer<TScoreCombiner: ScoreCombiner>(
    scorer: SpecializedScorer,
    score_combiner_fn: impl Fn() -> TScoreCombiner,
    num_docs: u32,
) -> Box<dyn Scorer> {
    match scorer {
        SpecializedScorer::TermUnion(mut term_scorers) => {
            if term_scorers.len() == 1 {
                Box::new(term_scorers.pop().unwrap())
            } else {
                let union_scorer =
                    BufferedUnionScorer::build(term_scorers, score_combiner_fn, num_docs);
                Box::new(union_scorer)
            }
        }
        SpecializedScorer::TermIntersection(term_scorers) => {
            let boxed_scorers: Vec<Box<dyn Scorer>> = term_scorers
                .into_iter()
                .map(|s| Box::new(s) as Box<dyn Scorer>)
                .collect();
            intersect_scorers(boxed_scorers, num_docs)
        }
        SpecializedScorer::Other(scorer) => scorer,
    }
}

/// Returns the effective MUST scorer, accounting for removed AllScorers.
///
/// All scorers in `must_scorers` must be valid and aligned on the same document.
///
/// When AllScorer instances are removed from must_scorers as an optimization,
/// we must restore the "match all" semantics if the list becomes empty.
fn effective_must_scorer(
    must_scorers: Vec<UnpositionedScorer>,
    removed_all_scorer_count: usize,
    max_doc: DocId,
    num_docs: u32,
) -> Option<Box<dyn Scorer>> {
    if must_scorers.is_empty() {
        if removed_all_scorer_count > 0 {
            // Had AllScorer(s) only - all docs match
            Some(Box::new(AllScorer::new(max_doc)))
        } else {
            // No MUST constraint at all
            None
        }
    } else {
        Some(intersect_candidate_scorers(must_scorers, num_docs))
    }
}

/// Returns a SHOULD scorer with AllScorer union if any were removed.
///
/// For union semantics (OR): if any SHOULD clause was an AllScorer, the result
/// should include all documents. We restore this by unioning with AllScorer.
///
/// When `scoring_enabled` is false, we can just return AllScorer alone since
/// we don't need score contributions from the should_scorer.
fn effective_should_scorer_for_union<TScoreCombiner: ScoreCombiner>(
    should_scorer: SpecializedScorer,
    removed_all_scorer_count: usize,
    max_doc: DocId,
    num_docs: u32,
    score_combiner_fn: impl Fn() -> TScoreCombiner,
    scoring_enabled: bool,
) -> SpecializedScorer {
    if removed_all_scorer_count > 0 {
        if scoring_enabled {
            // Need to union to get score contributions from both
            let all_scorers: Vec<Box<dyn Scorer>> = vec![
                into_box_scorer(should_scorer, &score_combiner_fn, num_docs),
                Box::new(AllScorer::new(max_doc)),
            ];
            SpecializedScorer::Other(Box::new(BufferedUnionScorer::build(
                all_scorers,
                score_combiner_fn,
                num_docs,
            )))
        } else {
            // Scoring disabled - AllScorer alone is sufficient
            SpecializedScorer::Other(Box::new(AllScorer::new(max_doc)))
        }
    } else {
        should_scorer
    }
}

/// Creates the scorers that will form an intersection in any order.
///
/// If successful, all returned scorers are valid and aligned on the same document.
///
/// The first scorer supplies the initial candidate. Every subsequent scorer is created with
/// `scorer_danger`, so implementations can avoid eagerly locating their first match and instead
/// start at the intersection's current candidate. If that candidate does not match, all scorers
/// created so far are advanced with `seek_danger` until they agree.
///
/// The returned Scorers are guaranteed to be in a "no-danger" state.
///
/// If the method identifies no doc in the intersection, we return a single empty scorer.
/// Semantically, it is different from returning a empty Vec, which is returned when weights was
/// empty.
fn create_aligned_scorers_for_intersection<W: std::ops::Deref<Target = dyn Weight>>(
    weights: &[W],
    reader: &SegmentReader,
    boost: Score,
) -> crate::Result<Vec<Box<dyn Scorer>>> {
    let mut candidate = 0u32;
    let mut scorers = Vec::with_capacity(weights.len());

    let mut num_scorer_aligned = 0;
    for weight in weights {
        let (seek_result, scorer) = weight.scorer_danger(reader, candidate, boost)?;
        scorers.push(scorer);

        if let SeekDangerResult::SeekLowerBound(new_candidate) = seek_result {
            debug_assert!(new_candidate > candidate);
            candidate = new_candidate;
            num_scorer_aligned = 0
        } else {
            num_scorer_aligned += 1;
        }

        if candidate >= TERMINATED {
            return Ok(vec![Box::new(EmptyScorer)]);
        }
    }

    // This eventually terminates because, at each iteration, the pair
    // (candidate, num_scorer_aligned) increases according to lexicographic order.
    //
    // Eventually, either candidate will reach TERMINATED or
    // num_scorer_aligned will reach scorers.len().
    let mut scorer_ord = 0;
    while num_scorer_aligned < scorers.len() {
        if let SeekDangerResult::SeekLowerBound(seek_lower_bound) =
            scorers[scorer_ord].seek_danger(candidate)
        {
            debug_assert!(candidate < seek_lower_bound);
            candidate = seek_lower_bound;
            if candidate == TERMINATED {
                return Ok(vec![Box::new(EmptyScorer)]);
            }
            num_scorer_aligned = 0;
        } else {
            num_scorer_aligned += 1;
        }
        scorer_ord = (scorer_ord + 1) % scorers.len();
    }
    Ok(scorers)
}

enum ShouldScorersCombinationMethod {
    // Should scorers are irrelevant.
    Ignored,
    // Only contributes to final score.
    Optional(SpecializedScorer),
    // Regardless of score, the should scorers may impact whether a document is matching or not.
    Required(SpecializedScorer),
}

#[derive(Default)]
struct PerOccurScorers {
    must: Vec<UnpositionedScorer>,
    should: Vec<Box<dyn Scorer>>,
    must_not: Vec<UnpositionedScorer>,
}

/// Weight associated to the `BoolQuery`.
pub struct BooleanWeight<TScoreCombiner: ScoreCombiner> {
    per_occur_weights: OccurWeights,
    minimum_number_should_match: usize,
    scoring_enabled: bool,
    disjunction_pruning: DisjunctionPruning,
    score_combiner_fn: Box<dyn Fn() -> TScoreCombiner + Sync + Send>,
}

impl<TScoreCombiner: ScoreCombiner> BooleanWeight<TScoreCombiner> {
    /// Create a new boolean weight with minimum number of required should clauses specified.
    pub fn with_minimum_number_should_match(
        weights: Vec<(Occur, Box<dyn Weight>)>,
        minimum_number_should_match: usize,
        scoring_enabled: bool,
        score_combiner_fn: Box<dyn Fn() -> TScoreCombiner + Sync + Send + 'static>,
    ) -> BooleanWeight<TScoreCombiner> {
        let mut per_occur_weights = OccurWeights::default();
        for (occur, weight) in weights {
            per_occur_weights.push(occur, weight);
        }

        // Optimisation: we rewrite the bool weight depending on the number of minimum should match
        // and the number of should clauses.
        let num_should_weights = per_occur_weights.get(Occur::Should).len();

        match num_should_weights.cmp(&minimum_number_should_match) {
            Ordering::Greater => {
                // nothing to do. We will need the minimum should match logic.
                BooleanWeight {
                    per_occur_weights,
                    minimum_number_should_match,
                    scoring_enabled,
                    disjunction_pruning: DisjunctionPruning::Auto,
                    score_combiner_fn,
                }
            }
            Ordering::Equal => {
                // Equal! All should clause will be required. We promote them to Must!
                per_occur_weights.promote_should_to_must();
                BooleanWeight {
                    per_occur_weights,
                    minimum_number_should_match: 0,
                    scoring_enabled,
                    disjunction_pruning: DisjunctionPruning::Auto,
                    score_combiner_fn,
                }
            }
            Ordering::Less => {
                // We will never be able to match the minimum should match threshold.
                // Let's return the empty weight
                BooleanWeight {
                    per_occur_weights: Default::default(),
                    minimum_number_should_match: 0,
                    scoring_enabled,
                    disjunction_pruning: DisjunctionPruning::Auto,
                    score_combiner_fn,
                }
            }
        }
    }

    pub(crate) fn with_disjunction_pruning(mut self, pruning: DisjunctionPruning) -> Self {
        self.disjunction_pruning = pruning;
        self
    }

    fn should_use_block_maxscore(&self, scorers: &[TermScorer], max_doc: DocId) -> bool {
        match self.disjunction_pruning {
            DisjunctionPruning::Auto => {
                super::block_maxscore::should_use_block_maxscore(scorers, max_doc)
            }
            DisjunctionPruning::BlockWand => false,
            DisjunctionPruning::BlockMaxScore => true,
        }
    }

    fn per_occur_scorers(
        &self,
        reader: &SegmentReader,
        boost: Score,
    ) -> crate::Result<PerOccurScorers> {
        let mut per_occur_scorers = PerOccurScorers::default();
        let mut non_fast_must_weights: Vec<&dyn Weight> = Vec::new();
        let mut deferred_fast_clauses: Vec<(Occur, &dyn Weight)> = Vec::new();

        for subweight in self.per_occur_weights.get(Occur::Must) {
            if subweight.uses_fast_fields() {
                deferred_fast_clauses.push((Occur::Must, subweight.as_ref()));
            } else {
                non_fast_must_weights.push(subweight.as_ref());
            }
        }

        if !non_fast_must_weights.is_empty() {
            let aligned_must =
                create_aligned_scorers_for_intersection(&non_fast_must_weights, reader, boost)?;
            if aligned_must[0].doc() >= TERMINATED {
                per_occur_scorers
                    .must
                    .push(UnpositionedScorer::from_positioned(Box::new(EmptyScorer)));
                return Ok(per_occur_scorers);
            }
            per_occur_scorers.must.extend(
                aligned_must
                    .into_iter()
                    .map(UnpositionedScorer::from_positioned),
            );
        }

        per_occur_scorers.should.reserve(self.per_occur_weights.get(Occur::Should).len());
        for subweight in self.per_occur_weights.get(Occur::Should) {
            per_occur_scorers
                .should
                .push(subweight.scorer(reader, boost)?);
        }

        for subweight in self.per_occur_weights.get(Occur::MustNot) {
            if subweight.uses_fast_fields() {
                deferred_fast_clauses.push((Occur::MustNot, subweight.as_ref()));
            } else {
                per_occur_scorers
                    .must_not
                    .push(UnpositionedScorer::from_positioned(
                        subweight.scorer(reader, boost)?,
                    ));
            }
        }

        if !deferred_fast_clauses.is_empty() {
            let num_docs = reader.num_docs();
            let max_doc = reader.max_doc();
            let max_driver_cost = DriveCost((f64::from(max_doc) * 0.8) as u64);

            let mut candidate_bound: Option<u32> = None;
            let mut min_driver_cost: Option<DriveCost> = None;

            if !per_occur_scorers.must.is_empty() {
                let mut hints = Vec::with_capacity(per_occur_scorers.must.len());
                for s in &per_occur_scorers.must {
                    if !self.scoring_enabled && s.is::<AllScorer>() {
                        continue;
                    }
                    hints.push(s.size_hint());
                    let c = s.cost().drive;
                    min_driver_cost = Some(min_driver_cost.map_or(c, |prev| prev.min(c)));
                }
                if !hints.is_empty() {
                    candidate_bound = Some(crate::query::size_hint::estimate_intersection(
                        hints.into_iter(),
                        num_docs,
                    ));
                }
            }

            if self.minimum_number_should_match >= 1 {
                if !per_occur_scorers.should.is_empty() {
                    let shoulds = &per_occur_scorers.should;
                    let has_removed_all =
                        !self.scoring_enabled && shoulds.iter().any(|s| s.is::<AllScorer>());
                    if !has_removed_all {
                        let non_empty: Vec<&Box<dyn Scorer>> =
                            shoulds.iter().filter(|s| !s.is::<EmptyScorer>()).collect();
                        if non_empty.len() < self.minimum_number_should_match {
                            return Ok(per_occur_scorers);
                        }
                        let union_hint = non_empty
                            .iter()
                            .map(|s| u64::from(s.size_hint()))
                            .sum::<u64>()
                            .min(u64::from(max_doc))
                            as u32;
                        let union_cost = non_empty
                            .iter()
                            .map(|s| s.cost().drive)
                            .fold(DriveCost::ZERO, DriveCost::saturating_add);
                        candidate_bound =
                            Some(candidate_bound.map_or(union_hint, |prev| prev.min(union_hint)));
                        min_driver_cost =
                            Some(min_driver_cost.map_or(union_cost, |prev| prev.min(union_cost)));
                    }
                } else {
                    return Ok(per_occur_scorers);
                }
            }

            let candidate_hint = match (candidate_bound, min_driver_cost) {
                (Some(c), Some(cost))
                    if c.saturating_mul(32) < num_docs && cost < max_driver_cost =>
                {
                    Some(CandidateHint::Estimated(c.max(1)))
                }
                _ => None,
            };

            for (occur, subweight) in deferred_fast_clauses {
                let sub_scorer = match candidate_hint {
                    Some(hint) => {
                        subweight.scorer_for_candidates_unpositioned(reader, boost, hint)?
                    }
                    None => UnpositionedScorer::from_positioned(subweight.scorer(reader, boost)?),
                };
                let is_empty = sub_scorer.is::<EmptyScorer>();
                match occur {
                    Occur::Must => {
                        per_occur_scorers.must.push(sub_scorer);
                        if is_empty {
                            return Ok(per_occur_scorers);
                        }
                    }
                    Occur::MustNot => per_occur_scorers.must_not.push(sub_scorer),
                    Occur::Should => unreachable!("SHOULD clauses are never deferred"),
                }
            }
        }

        Ok(per_occur_scorers)
    }

    fn complex_scorer<TComplexScoreCombiner: ScoreCombiner>(
        &self,
        reader: &SegmentReader,
        boost: Score,
        score_combiner_fn: impl Fn() -> TComplexScoreCombiner,
    ) -> crate::Result<SpecializedScorer> {
        let num_docs = reader.num_docs();
        let per_occur_scorers = self.per_occur_scorers(reader, boost)?;

        // Indicate how should clauses are combined with must clauses.
        let mut must_scorers = per_occur_scorers.must;
        let must_special_scorer_counts = remove_and_count_all_and_empty_scorers(
            &mut must_scorers,
            |s| s.is::<AllScorer>(),
            |s| s.is::<EmptyScorer>(),
        );

        if must_special_scorer_counts.num_empty_scorers > 0 {
            return Ok(SpecializedScorer::empty());
        }

        let mut should_scorers = per_occur_scorers.should;
        let should_special_scorer_counts = remove_and_count_all_and_empty_scorers(
            &mut should_scorers,
            |s| s.is::<AllScorer>(),
            |s| s.is::<EmptyScorer>(),
        );

        let mut exclude_scorers = per_occur_scorers.must_not;
        let exclude_special_scorer_counts = remove_and_count_all_and_empty_scorers(
            &mut exclude_scorers,
            |s| s.is::<AllScorer>(),
            |s| s.is::<EmptyScorer>(),
        );

        if exclude_special_scorer_counts.num_all_scorers > 0 {
            // We exclude all documents at one point.
            return Ok(SpecializedScorer::empty());
        }

        let effective_minimum_number_should_match = self
            .minimum_number_should_match
            .saturating_sub(should_special_scorer_counts.num_all_scorers);

        let should_scorers: ShouldScorersCombinationMethod = {
            let num_of_should_scorers = should_scorers.len();
            if effective_minimum_number_should_match > num_of_should_scorers {
                // We don't have enough scorers to satisfy the minimum number of should matches.
                // The request will match no documents.
                return Ok(SpecializedScorer::empty());
            }
            match effective_minimum_number_should_match {
                0 if num_of_should_scorers == 0 => ShouldScorersCombinationMethod::Ignored,
                0 => ShouldScorersCombinationMethod::Optional(scorer_union(
                    should_scorers,
                    &score_combiner_fn,
                    num_docs,
                )),
                1 => ShouldScorersCombinationMethod::Required(scorer_union(
                    should_scorers,
                    &score_combiner_fn,
                    num_docs,
                )),
                n if num_of_should_scorers == n => {
                    // When num_of_should_scorers equals the number of should clauses,
                    // they are no different from must clauses.
                    must_scorers.extend(
                        should_scorers
                            .into_iter()
                            .map(UnpositionedScorer::from_positioned),
                    );
                    ShouldScorersCombinationMethod::Ignored
                }
                _ => ShouldScorersCombinationMethod::Required(SpecializedScorer::Other(
                    scorer_disjunction(
                        should_scorers,
                        score_combiner_fn(),
                        effective_minimum_number_should_match,
                    ),
                )),
            }
        };

        let include_scorer = match (should_scorers, must_scorers) {
            (ShouldScorersCombinationMethod::Ignored, must_scorers) => {
                // No SHOULD clauses (or they were absorbed into MUST).
                // Result depends entirely on MUST + any removed AllScorers.
                let combined_all_scorer_count = must_special_scorer_counts.num_all_scorers
                    + should_special_scorer_counts.num_all_scorers;

                // Try to detect a pure TermScorer intersection for block-max optimization.
                // Preconditions: no removed AllScorers, at least 2 scorers, all TermScorer
                // with frequency reading enabled.
                if combined_all_scorer_count == 0
                    && must_scorers.len() >= 2
                    && must_scorers.iter().all(|s| s.is::<TermScorer>())
                {
                    let term_scorers: Vec<TermScorer> = must_scorers
                        .into_iter()
                        .map(|s| {
                            *(s.into_positioned()
                                .downcast::<TermScorer>()
                                .map_err(|_| ())
                                .unwrap())
                        })
                        .collect();
                    if term_scorers
                        .iter()
                        .all(|s| s.freq_reading_option() == FreqReadingOption::ReadFreq)
                    {
                        SpecializedScorer::TermIntersection(term_scorers)
                    } else {
                        let must_scorers: Vec<UnpositionedScorer> = term_scorers
                            .into_iter()
                            .map(|s| UnpositionedScorer::from_positioned(Box::new(s)))
                            .collect();
                        let boxed_scorer: Box<dyn Scorer> =
                            effective_must_scorer(must_scorers, 0, reader.max_doc(), num_docs)
                                .unwrap_or_else(|| Box::new(EmptyScorer));
                        SpecializedScorer::Other(boxed_scorer)
                    }
                } else {
                    let boxed_scorer: Box<dyn Scorer> = effective_must_scorer(
                        must_scorers,
                        combined_all_scorer_count,
                        reader.max_doc(),
                        num_docs,
                    )
                    .unwrap_or_else(|| Box::new(EmptyScorer));
                    SpecializedScorer::Other(boxed_scorer)
                }
            }
            (ShouldScorersCombinationMethod::Optional(should_scorer), must_scorers) => {
                // Optional SHOULD: contributes to scoring but not required for matching.
                match effective_must_scorer(
                    must_scorers,
                    must_special_scorer_counts.num_all_scorers,
                    reader.max_doc(),
                    num_docs,
                ) {
                    None => {
                        // No MUST constraint: promote SHOULD to required.
                        // Must preserve any removed AllScorers from SHOULD via union.
                        effective_should_scorer_for_union(
                            should_scorer,
                            should_special_scorer_counts.num_all_scorers,
                            reader.max_doc(),
                            num_docs,
                            &score_combiner_fn,
                            self.scoring_enabled,
                        )
                    }
                    Some(must_scorer) => {
                        // Has MUST constraint: SHOULD only affects scoring.
                        if self.scoring_enabled {
                            SpecializedScorer::Other(Box::new(RequiredOptionalScorer::<
                                _,
                                _,
                                TScoreCombiner,
                            >::new(
                                must_scorer,
                                into_box_scorer(should_scorer, &score_combiner_fn, num_docs),
                            )))
                        } else {
                            SpecializedScorer::Other(must_scorer)
                        }
                    }
                }
            }
            (ShouldScorersCombinationMethod::Required(should_scorer), must_scorers) => {
                // Required SHOULD: at least `minimum_number_should_match` must match.
                // Semantics: (MUST constraint) AND (SHOULD constraint)
                match effective_must_scorer(
                    must_scorers,
                    must_special_scorer_counts.num_all_scorers,
                    reader.max_doc(),
                    num_docs,
                ) {
                    None => {
                        // No MUST constraint: SHOULD alone determines matching.
                        should_scorer
                    }
                    Some(must_scorer) => {
                        // Has MUST constraint: intersect MUST with SHOULD.
                        let should_boxed =
                            into_box_scorer(should_scorer, &score_combiner_fn, num_docs);
                        SpecializedScorer::Other(intersect_scorers(
                            vec![must_scorer, should_boxed],
                            num_docs,
                        ))
                    }
                }
            }
        };
        if exclude_scorers.is_empty() {
            return Ok(include_scorer);
        }

        let include_scorer_boxed = into_box_scorer(include_scorer, &score_combiner_fn, num_docs);
        let scorer: Box<dyn Scorer> = if exclude_scorers.len() == 1 {
            let exclude_scorer = exclude_scorers.pop().unwrap();
            if exclude_scorer.is::<TermScorer>() {
                let term_scorer = *(exclude_scorer
                    .into_positioned()
                    .downcast::<TermScorer>()
                    .map_err(|_| ())
                    .unwrap());
                Box::new(Exclude::new(
                    include_scorer_boxed,
                    ExcludedDocSet::new(term_scorer),
                ))
            } else {
                let excl = ExcludedDocSet::from_unpositioned(exclude_scorer);
                if excl.probe_cost().prefers_batching() {
                    Box::new(BatchExcludeScorer::new(include_scorer_boxed, excl))
                } else {
                    Box::new(Exclude::new(include_scorer_boxed, excl))
                }
            }
        } else {
            let exclude_scorers: Vec<_> = exclude_scorers
                .into_iter()
                .map(ExcludedDocSet::from_unpositioned)
                .collect();
            if exclude_scorers.probe_cost().prefers_batching() {
                Box::new(BatchExcludeScorer::new(
                    include_scorer_boxed,
                    exclude_scorers,
                ))
            } else {
                Box::new(Exclude::new(include_scorer_boxed, exclude_scorers))
            }
        };
        Ok(SpecializedScorer::Other(scorer))
    }
}

#[derive(Default, Copy, Clone, Debug)]
struct AllAndEmptyScorerCounts {
    num_all_scorers: usize,
    num_empty_scorers: usize,
}

fn remove_and_count_all_and_empty_scorers<T>(
    scorers: &mut Vec<T>,
    is_all: impl Fn(&T) -> bool,
    is_empty: impl Fn(&T) -> bool,
) -> AllAndEmptyScorerCounts {
    let mut counts = AllAndEmptyScorerCounts::default();
    scorers.retain(|scorer| {
        if is_all(scorer) {
            counts.num_all_scorers += 1;
            false
        } else if is_empty(scorer) {
            counts.num_empty_scorers += 1;
            false
        } else {
            true
        }
    });
    counts
}

impl<TScoreCombiner: ScoreCombiner + Sync> Weight for BooleanWeight<TScoreCombiner> {
    fn uses_fast_fields(&self) -> bool {
        self.per_occur_weights
            .iter()
            .any(|(_, weight)| weight.uses_fast_fields())
    }

    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        let num_docs = reader.num_docs();
        let num_sub_weights: usize = self.per_occur_weights.len();
        if num_sub_weights == 0 {
            Ok(Box::new(EmptyScorer))
        } else if num_sub_weights == 1 {
            // We have single subscorer. Let's just just short circuit our logic and return it.
            let (occur, weight) = self.per_occur_weights.iter().next().unwrap();
            if occur == Occur::MustNot {
                Ok(Box::new(EmptyScorer))
            } else {
                weight.scorer(reader, boost)
            }
        } else if self.scoring_enabled {
            self.complex_scorer(reader, boost, &self.score_combiner_fn)
                .map(|specialized_scorer| {
                    into_box_scorer(specialized_scorer, &self.score_combiner_fn, num_docs)
                })
        } else {
            self.complex_scorer(reader, boost, DoNothingCombiner::default)
                .map(|specialized_scorer| {
                    into_box_scorer(specialized_scorer, DoNothingCombiner::default, num_docs)
                })
        }
    }

    fn scorer_for_candidates_unpositioned(
        &self,
        reader: &SegmentReader,
        boost: Score,
        candidate_hint: CandidateHint,
    ) -> crate::Result<UnpositionedScorer> {
        if self.per_occur_weights.len() == 1 {
            let (occur, weight) = self.per_occur_weights.iter().next().unwrap();
            if occur != Occur::MustNot {
                return weight.scorer_for_candidates_unpositioned(reader, boost, candidate_hint);
            }
        }
        if !self.scoring_enabled
            && self.minimum_number_should_match == 0
            && self.per_occur_weights.get(Occur::Should).is_empty()
            && self.per_occur_weights.get(Occur::MustNot).is_empty()
        {
            let must_weights = self.per_occur_weights.get(Occur::Must);
            let mut fast_fields = must_weights
                .iter()
                .filter(|weight| weight.uses_fast_fields());
            if let (Some(candidate_weight), None) = (fast_fields.next(), fast_fields.next()) {
                for weight in must_weights {
                    if !weight.uses_fast_fields()
                        && !weight.scorer(reader, boost)?.is::<AllScorer>()
                    {
                        return self
                            .scorer(reader, boost)
                            .map(UnpositionedScorer::from_positioned);
                    }
                }
                return candidate_weight.scorer_for_candidates_unpositioned(
                    reader,
                    boost,
                    candidate_hint,
                );
            }
        }
        self.scorer(reader, boost)
            .map(UnpositionedScorer::from_positioned)
    }

    fn pruning_scorer(
        &self,
        reader: &SegmentReader,
        boost: Score,
        init_threshold: Score,
    ) -> crate::Result<Box<dyn crate::query::scorer::PruningScorer>> {
        let scorer = self.complex_scorer(reader, boost, &self.score_combiner_fn)?;
        match scorer {
            // Block-WAND scores by summing the matching terms, so it may only
            // drive a combiner that sums. Anything else (dis_max) still needs
            // every matching term and falls back to the plain union.
            SpecializedScorer::TermUnion(scorers) if !TScoreCombiner::SUPPORTS_BLOCK_WAND => {
                let union_scorer =
                    BufferedUnionScorer::build(scorers, &self.score_combiner_fn, reader.num_docs());
                Ok(Box::new(BasicPruningScorer::new(
                    Box::new(union_scorer),
                    init_threshold,
                )))
            }
            SpecializedScorer::TermUnion(mut scorers) => {
                // Drop already-exhausted scorers so a lone survivor uses the
                // (~3x faster) single-scorer specialization
                scorers.retain(|scorer| scorer.doc() < TERMINATED);
                match scorers.len() {
                    0 => Ok(Box::new(EmptyScorer)),
                    1 => Ok(Box::new(BlockWandSingleScorer::new(
                        scorers.pop().unwrap(),
                        init_threshold,
                    ))),
                    _ => Ok(Box::new(BlockWandUnionScorer::new(scorers, init_threshold))),
                }
            }
            SpecializedScorer::TermIntersection(scorers) => Ok(Box::new(
                BlockWandIntersectionScorer::new(scorers, init_threshold),
            )),
            SpecializedScorer::Other(scorer) => {
                Ok(Box::new(BasicPruningScorer::new(scorer, init_threshold)))
            }
        }
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        if !self.scoring_enabled {
            return Ok(Explanation::new("BooleanQuery with no scoring", 1.0));
        }

        let mut explanation = Explanation::new("BooleanClause. sum of ...", scorer.score());
        for (occur, subweight) in self.per_occur_weights.iter() {
            if is_include_occur(occur) {
                if let Ok(child_explanation) = subweight.explain(reader, doc) {
                    explanation.add_detail(child_explanation);
                }
            }
        }
        Ok(explanation)
    }

    fn for_each(
        &self,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(DocId, Score),
    ) -> crate::Result<()> {
        let scorer = self.complex_scorer(reader, 1.0, &self.score_combiner_fn)?;
        let num_docs = reader.num_docs();
        match scorer {
            SpecializedScorer::TermUnion(mut term_scorers) => {
                if term_scorers.len() == 1 {
                    let mut term_scorer = term_scorers.pop().unwrap();
                    for_each_scorer(&mut term_scorer, callback);
                } else {
                    let mut union_scorer =
                        BufferedUnionScorer::build(term_scorers, &self.score_combiner_fn, num_docs);
                    for_each_scorer(&mut union_scorer, callback);
                }
            }
            SpecializedScorer::TermIntersection(term_scorers) => {
                let boxed_scorers: Vec<Box<dyn Scorer>> = term_scorers
                    .into_iter()
                    .map(|term_scorer| Box::new(term_scorer) as Box<dyn Scorer>)
                    .collect();
                let mut intersection = intersect_scorers(boxed_scorers, num_docs);
                for_each_scorer(intersection.as_mut(), callback);
            }
            SpecializedScorer::Other(mut scorer) => {
                for_each_scorer(scorer.as_mut(), callback);
            }
        }
        Ok(())
    }

    /// Calls `callback` with all of the `(doc, score)` for which score
    /// is exceeding a given threshold.
    ///
    /// This method is useful for the TopDocs collector.
    /// For all docsets, the blanket implementation has the benefit
    /// of prefiltering (doc, score) pairs, avoiding the
    /// virtual dispatch cost.
    ///
    /// More importantly, it makes it possible for scorers to implement
    /// important optimization (e.g. BlockWAND).
    ///
    /// Overrides the blanket implementation to drive the concrete pruning scorer
    /// directly, rather than through a `Box<dyn PruningScorer>`. Monomorphizing
    /// `for_each_pruning_scorer` over the concrete scorer type keeps
    /// `advance`/`score`/`set_threshold` statically dispatched (and inlinable) in
    /// the hot loop, so the callback is the only dynamic call
    fn for_each_pruning(
        &self,
        threshold: Score,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(DocId, Score) -> Score,
    ) -> crate::Result<()> {
        let scorer = self.complex_scorer(reader, 1.0, &self.score_combiner_fn)?;
        match scorer {
            // Block-WAND scores by summing the matching terms, so it may only
            // drive a combiner that sums. Anything else (dis_max) still needs
            // every matching term and falls back to the plain union.
            SpecializedScorer::TermUnion(scorers) if !TScoreCombiner::SUPPORTS_BLOCK_WAND => {
                let union_scorer =
                    BufferedUnionScorer::build(scorers, &self.score_combiner_fn, reader.num_docs());
                let mut scorer = BasicPruningScorer::new(Box::new(union_scorer), threshold);
                for_each_pruning_scorer(&mut scorer, callback);
            }
            SpecializedScorer::TermUnion(mut scorers) => {
                scorers.retain(|scorer| scorer.doc() < TERMINATED);
                match scorers.len() {
                    0 => {}
                    1 => {
                        let mut scorer =
                            BlockWandSingleScorer::new(scorers.pop().unwrap(), threshold);
                        for_each_pruning_scorer(&mut scorer, callback);
                    }
                    _ if self.should_use_block_maxscore(&scorers, reader.max_doc()) => {
                        super::block_maxscore::block_maxscore(
                            scorers,
                            threshold,
                            super::block_maxscore::MIN_BOUND_WINDOW,
                            callback,
                        );
                    }
                    _ => {
                        let mut scorer = BlockWandUnionScorer::new(scorers, threshold);
                        for_each_pruning_scorer(&mut scorer, callback);
                    }
                }
            }
            SpecializedScorer::TermIntersection(scorers) => {
                let mut scorer = BlockWandIntersectionScorer::new(scorers, threshold);
                for_each_pruning_scorer(&mut scorer, callback);
            }
            SpecializedScorer::Other(scorer) => {
                let mut scorer = BasicPruningScorer::new(scorer, threshold);
                for_each_pruning_scorer(&mut scorer, callback);
            }
        }
        Ok(())
    }

    fn for_each_no_score(
        &self,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(&[DocId]),
    ) -> crate::Result<()> {
        let scorer = self.complex_scorer(reader, 1.0, DoNothingCombiner::default)?;
        let num_docs = reader.num_docs();
        let mut buffer = [0u32; COLLECT_BLOCK_BUFFER_LEN];

        match scorer {
            SpecializedScorer::TermUnion(mut term_scorers) => {
                if term_scorers.len() == 1 {
                    let mut term_scorer = term_scorers.pop().unwrap();
                    for_each_docset_buffered(&mut term_scorer, &mut buffer, callback);
                } else {
                    let mut union_scorer =
                        BufferedUnionScorer::build(term_scorers, &self.score_combiner_fn, num_docs);
                    for_each_docset_buffered(&mut union_scorer, &mut buffer, callback);
                }
            }
            SpecializedScorer::TermIntersection(term_scorers) => {
                let boxed_scorers: Vec<Box<dyn Scorer>> = term_scorers
                    .into_iter()
                    .map(|term_scorer| Box::new(term_scorer) as Box<dyn Scorer>)
                    .collect();
                let mut intersection = intersect_scorers(boxed_scorers, num_docs);
                for_each_docset_buffered(intersection.as_mut(), &mut buffer, callback);
            }
            SpecializedScorer::Other(mut scorer) => {
                for_each_docset_buffered(scorer.as_mut(), &mut buffer, callback);
            }
        }
        Ok(())
    }
}

fn is_include_occur(occur: Occur) -> bool {
    match occur {
        Occur::Must | Occur::Should => true,
        Occur::MustNot => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{create_aligned_scorers_for_intersection, BooleanWeight};
    use crate::query::{
        Bm25Weight, DisjunctionPruning, EmptyScorer, EnableScoring, Query, SumCombiner, TermQuery,
        TermScorer, Weight,
    };
    use crate::schema::{Field, IndexRecordOption, Schema, TEXT};
    use crate::{Bm25Params, Index, Searcher, Term, TERMINATED};

    fn test_index() -> crate::Result<(Index, Field)> {
        let mut schema_builder = Schema::builder();
        let text = schema_builder.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer = index.writer_for_tests()?;

        for terms in [
            "a", "b", "a b", "c", "a c", "b c", "a b c", "a b", "a b c", "x", "y",
        ] {
            writer.add_document(doc!(text => terms))?;
        }
        writer.commit()?;

        Ok((index, text))
    }

    fn term_weight(
        searcher: &Searcher,
        field: Field,
        term: &str,
    ) -> crate::Result<Box<dyn Weight>> {
        TermQuery::new(Term::from_field_text(field, term), IndexRecordOption::Basic)
            .weight(EnableScoring::disabled_from_searcher(searcher))
    }

    #[test]
    fn test_create_aligned_scorers_for_empty_intersection() -> crate::Result<()> {
        let (index, _) = test_index()?;
        let searcher = index.reader()?.searcher();
        let weights: Vec<Box<dyn Weight>> = Vec::new();

        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert!(scorers.is_empty());
        Ok(())
    }

    #[test]
    fn test_create_aligned_scorers_for_single_weight() -> crate::Result<()> {
        let (index, text) = test_index()?;
        let searcher = index.reader()?.searcher();
        let weights = vec![term_weight(&searcher, text, "a")?];

        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert_eq!(scorers.len(), 1);
        assert_eq!(scorers[0].doc(), 0);
        Ok(())
    }

    #[test]
    fn test_create_aligned_scorers_aligns_all_scorers() -> crate::Result<()> {
        let (index, text) = test_index()?;
        let searcher = index.reader()?.searcher();
        let weights = vec![
            term_weight(&searcher, text, "a")?,
            term_weight(&searcher, text, "b")?,
            term_weight(&searcher, text, "c")?,
        ];

        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert_eq!(scorers.len(), 3);
        assert!(scorers.iter().all(|scorer| scorer.doc() == 6));
        Ok(())
    }

    #[test]
    fn test_create_aligned_scorers_returns_empty_scorer_for_disjoint_weights() -> crate::Result<()>
    {
        let (index, text) = test_index()?;
        let searcher = index.reader()?.searcher();
        let weights = vec![
            term_weight(&searcher, text, "x")?,
            term_weight(&searcher, text, "y")?,
        ];

        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert_eq!(scorers.len(), 1);
        assert!(scorers[0].is::<EmptyScorer>());
        assert_eq!(scorers[0].doc(), TERMINATED);

        // We also test for the opposite order
        let weights = vec![
            term_weight(&searcher, text, "a")?,
            term_weight(&searcher, text, "missing")?,
        ];
        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert_eq!(scorers.len(), 1);
        assert!(scorers[0].is::<EmptyScorer>());
        assert_eq!(scorers[0].doc(), TERMINATED);
        Ok(())
    }

    #[test]
    fn test_create_aligned_scorers_returns_empty_scorer_when_first_weight_is_empty(
    ) -> crate::Result<()> {
        let (index, text) = test_index()?;
        let searcher = index.reader()?.searcher();
        let weights = vec![
            term_weight(&searcher, text, "missing")?,
            term_weight(&searcher, text, "a")?,
        ];

        let scorers =
            create_aligned_scorers_for_intersection(&weights, searcher.segment_reader(0), 1.0)?;

        assert_eq!(scorers.len(), 1);
        assert!(scorers[0].is::<EmptyScorer>());
        assert_eq!(scorers[0].doc(), TERMINATED);
        Ok(())
    }

    #[test]
    fn test_shared_conjunction_norms_match_exhaustive() -> crate::Result<()> {
        use crate::query::{BoostQuery, EnableScoring, Query, QueryParser};
        use crate::schema::{Schema, TEXT};
        use crate::{Index, Score, TERMINATED};

        for pnorms in [false, true] {
            let mut schema = Schema::builder();
            let options = TEXT.set_indexing_options(
                TEXT.get_indexing_options()
                    .unwrap()
                    .clone()
                    .set_pnorms(pnorms),
            );
            let field = schema.add_text_field("text", options.clone());
            let other = schema.add_text_field("other", options);
            let index = Index::create_in_ram(schema.build());
            let mut writer = index.writer_for_tests()?;
            writer.set_merge_policy(Box::new(crate::merge_policy::NoMergePolicy));
            let mut seed = 71u32;
            for ordinal in 0..10000 {
                let len = if ordinal < 32 { 4 } else { 1 + ordinal % 160 };
                let mut text = String::new();
                for _ in 0..len {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    text.push_str(["a ", "b ", "c ", "x ", "1 ", "2 "][(seed >> 24) as usize % 6]);
                }
                writer.add_document(
                    doc!(field => text, other => if ordinal % 3 == 0 { "a" } else { "x a b" }),
                )?;
            }
            writer.commit()?;
            drop(writer);
            let searcher = index.reader()?.searcher();
            let parser = QueryParser::for_index(&index, vec![field]);
            let reader = searcher.segment_reader(0);
            let term_query = parser.parse_query("a")?;
            let scored = term_query
                .weight(EnableScoring::enabled_from_searcher(&searcher))?
                .scorer(reader, 1.0)?;
            let unscored = term_query
                .weight(EnableScoring::disabled_from_searcher(&searcher))?
                .scorer(reader, 1.0)?;
            let other_field = parser
                .parse_query("other:a")?
                .weight(EnableScoring::enabled_from_searcher(&searcher))?
                .scorer(reader, 1.0)?;
            let scored = scored.downcast_ref::<TermScorer>().unwrap();
            assert!(scored.shares_fieldnorms_with(scored));
            assert!(!scored.shares_fieldnorms_with(unscored.downcast_ref::<TermScorer>().unwrap()));
            assert!(
                !scored.shares_fieldnorms_with(other_field.downcast_ref::<TermScorer>().unwrap())
            );
            let queries = [
                "a AND b",
                "a AND b AND c",
                "a AND other:b",
                "a AND other:b AND c",
                "a^2.5 AND b^0.5",
            ]
            .into_iter()
            .map(|expression| Ok((expression, parser.parse_query(expression)?)))
            .collect::<crate::Result<Vec<_>>>()?;
            for (expression, parsed) in queries {
                for boost in [0.0, 1.0, 2.5] {
                    let query = BoostQuery::new(parsed.box_clone(), boost);
                    for mode in [
                        DisjunctionPruning::Auto,
                        DisjunctionPruning::BlockMaxScore,
                        DisjunctionPruning::BlockWand,
                    ] {
                        let weight = query.weight(
                            EnableScoring::enabled_from_searcher(&searcher)
                                .with_disjunction_pruning(mode),
                        )?;
                        for reader in searcher.segment_readers() {
                            let mut baseline = weight.scorer(reader, 1.0)?;
                            let mut expected = Vec::new();
                            while baseline.doc() != TERMINATED {
                                expected.push((baseline.doc(), baseline.score()));
                                baseline.advance();
                            }
                            if boost == 1.0 && mode == DisjunctionPruning::Auto {
                                let disabled = query
                                    .weight(EnableScoring::disabled_from_searcher(&searcher))?;
                                let mut docs = Vec::new();
                                disabled.for_each_no_score(reader, &mut |block| {
                                    docs.extend_from_slice(block);
                                })?;
                                assert_eq!(docs, expected.iter().map(|v| v.0).collect::<Vec<_>>());
                            }
                            let all = expected
                                .iter()
                                .copied()
                                .collect::<std::collections::HashMap<_, _>>();
                            expected
                                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                            for top_k in [1, 3, 10, 50] {
                                let mut actual: Vec<(u32, Score)> = Vec::new();
                                weight.for_each_pruning(
                                    Score::MIN,
                                    reader,
                                    &mut |doc, score| {
                                        assert!((score - all[&doc]).abs() <= 1e-5);
                                        actual.push((doc, score));
                                        actual.sort_unstable_by(|a, b| {
                                            b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
                                        });
                                        actual.truncate(top_k);
                                        if actual.len() == top_k {
                                            actual.last().unwrap().1
                                        } else {
                                            Score::MIN
                                        }
                                    },
                                )?;
                                assert_eq!(actual.len(), expected.len().min(top_k));
                                for (actual, expected) in actual.iter().zip(&expected) {
                                    assert!(
                                        (actual.1 - expected.1).abs() <= 1e-5,
                                        "{expression}, boost={boost}, {mode:?}, pnorms={pnorms}, \
                                         k={top_k}: {actual:?} != {expected:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_disjunction_pruning_overrides_cutoffs() {
        for (term_count, doc_freq, max_doc, auto_maxscore) in [
            (2, 1, 1_024, false),
            (3, 128, 1_024, true),
            (3, 128, 1_048_576, false),
        ] {
            let docs: Vec<_> = (0..doc_freq).map(|doc| (doc, 1)).collect();
            let norms = vec![1; doc_freq as usize];
            let scorers: Vec<_> = (0..term_count)
                .map(|_| {
                    TermScorer::create_for_test(
                        &docs,
                        &norms,
                        Bm25Weight::for_one_term(
                            doc_freq as u64,
                            max_doc as u64,
                            1.0,
                            Bm25Params::default(),
                        ),
                    )
                })
                .collect();
            let weight = BooleanWeight::with_minimum_number_should_match(
                Vec::new(),
                1,
                true,
                Box::new(SumCombiner::default),
            );
            assert_eq!(
                weight.should_use_block_maxscore(&scorers, max_doc),
                auto_maxscore
            );
            let weight = weight.with_disjunction_pruning(DisjunctionPruning::BlockWand);
            assert!(!weight.should_use_block_maxscore(&scorers, max_doc));
            let weight = weight.with_disjunction_pruning(DisjunctionPruning::BlockMaxScore);
            assert!(weight.should_use_block_maxscore(&scorers, max_doc));
        }
    }
}
