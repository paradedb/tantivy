use std::str::from_utf8;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::fieldnorm::FieldNormReader;
use crate::index::Bm25Params;
use crate::query::Explanation;
use crate::schema::{Field, FieldType};
use crate::{Score, Searcher, Term};

/// Provides the corpus-level statistics needed by BM25 scoring.
///
/// The standard implementation is [`Searcher`], but you can implement this
/// trait on your own type to supply custom statistics (e.g. cluster-wide
/// counts in a distributed setting).
pub trait Bm25StatisticsProvider {
    /// Returns the total number of tokens indexed for `field` across all
    /// segments.
    fn total_num_tokens(&self, field: Field) -> crate::Result<u64>;

    /// Returns the total number of documents in the index.
    fn total_num_docs(&self) -> crate::Result<u64>;

    /// Returns the number of documents containing `term`.
    fn doc_freq(&self, term: &Term) -> crate::Result<u64>;

    /// Returns document frequencies in input order, including repeated terms.
    /// Defaults to looking up each term separately.
    fn doc_freqs(&self, terms: &[&Term]) -> crate::Result<Vec<u64>> {
        terms.iter().map(|term| self.doc_freq(term)).collect()
    }

    /// Returns the BM25 parameters (`k1`, `b`) for `field`.
    ///
    /// Defaults to [`Bm25Params::DEFAULT`] (`k1 = 1.2`, `b = 0.75`).
    fn bm25_params(&self, _field: Field) -> Bm25Params {
        Bm25Params::default()
    }

    /// Returns BM25 parameters for a term, including JSON path overrides.
    ///
    /// The default uses field-level parameters. Implementations that supply custom statistics
    /// must override this method to preserve JSON path overrides.
    fn bm25_params_for_term(&self, term: &Term) -> Bm25Params {
        self.bm25_params(term.field())
    }
}

impl Bm25StatisticsProvider for Searcher {
    fn total_num_tokens(&self, field: Field) -> crate::Result<u64> {
        let mut total_num_tokens = 0u64;

        for segment_reader in self.segment_readers() {
            let inverted_index = segment_reader.inverted_index(field)?;
            total_num_tokens += inverted_index.total_num_tokens();
        }
        Ok(total_num_tokens)
    }

    fn total_num_docs(&self) -> crate::Result<u64> {
        let mut total_num_docs = 0u64;

        for segment_reader in self.segment_readers() {
            total_num_docs += u64::from(segment_reader.max_doc());
        }
        Ok(total_num_docs)
    }

    fn doc_freq(&self, term: &Term) -> crate::Result<u64> {
        self.doc_freq(term)
    }

    #[cfg(feature = "quickwit")]
    fn doc_freqs(&self, terms: &[&Term]) -> crate::Result<Vec<u64>> {
        let mut sorted_terms = terms.to_vec();
        sorted_terms.sort_unstable();
        sorted_terms.dedup();
        let mut doc_freqs = vec![0u64; sorted_terms.len()];
        let mut start = 0;
        while start < sorted_terms.len() {
            let field = sorted_terms[start].field();
            let end = start + sorted_terms[start..].partition_point(|term| term.field() == field);
            let keys: Vec<_> = sorted_terms[start..end]
                .iter()
                .map(|term| term.serialized_value_bytes())
                .collect();
            // Term ordering includes a type tag that dictionary keys omit.
            let batch_lookup =
                keys.len() > 1 && crate::termdict::SortedTermSlice::new(&keys).is_some();
            for segment in self.segment_readers() {
                let reader = segment.inverted_index(field)?;
                if batch_lookup {
                    let keys = crate::termdict::SortedTermSlice::new_assume_sorted(&keys);
                    for (index, info) in reader.get_term_infos(keys)?.into_iter().enumerate() {
                        if let Some(info) = info {
                            doc_freqs[start + index] += u64::from(info.doc_freq);
                        }
                    }
                } else {
                    for (term, doc_freq) in sorted_terms[start..end]
                        .iter()
                        .zip(&mut doc_freqs[start..end])
                    {
                        *doc_freq += u64::from(reader.doc_freq(term)?);
                    }
                }
            }
            start = end;
        }
        Ok(terms
            .iter()
            .map(|term| doc_freqs[sorted_terms.binary_search(term).unwrap()])
            .collect())
    }

    fn bm25_params(&self, field: Field) -> Bm25Params {
        self.schema()
            .get_field_entry(field)
            .field_type()
            .bm25_params()
            .unwrap_or_default()
    }

    fn bm25_params_for_term(&self, term: &Term) -> Bm25Params {
        if let FieldType::JsonObject(options) =
            self.schema().get_field_entry(term.field()).field_type()
        {
            if let Some((path, _)) = term.value().as_json() {
                if let Ok(path) = from_utf8(&path[..path.len() - 1]) {
                    if let Some(indexing) = options.text_indexing_for_path(path) {
                        return indexing.bm25_params();
                    }
                }
            }
        }
        self.bm25_params(term.field())
    }
}

pub(crate) struct BatchedStatistics<'a> {
    provider: &'a dyn Bm25StatisticsProvider,
    doc_freqs: FxHashMap<&'a Term, u64>,
}

impl<'a> BatchedStatistics<'a> {
    pub fn new(
        provider: &'a dyn Bm25StatisticsProvider,
        terms: &[&'a Term],
    ) -> crate::Result<Self> {
        let doc_freqs = terms
            .iter()
            .copied()
            .zip(provider.doc_freqs(terms)?)
            .collect();
        Ok(Self {
            provider,
            doc_freqs,
        })
    }
}

impl Bm25StatisticsProvider for BatchedStatistics<'_> {
    fn total_num_tokens(&self, field: Field) -> crate::Result<u64> {
        self.provider.total_num_tokens(field)
    }

    fn total_num_docs(&self) -> crate::Result<u64> {
        self.provider.total_num_docs()
    }

    fn doc_freq(&self, term: &Term) -> crate::Result<u64> {
        match self.doc_freqs.get(term) {
            Some(&doc_freq) => Ok(doc_freq),
            None => self.provider.doc_freq(term),
        }
    }

    fn bm25_params(&self, field: Field) -> Bm25Params {
        self.provider.bm25_params(field)
    }

    fn bm25_params_for_term(&self, term: &Term) -> Bm25Params {
        self.provider.bm25_params_for_term(term)
    }
}

pub(crate) fn idf(doc_freq: u64, doc_count: u64) -> Score {
    assert!(doc_count >= doc_freq, "{doc_count} >= {doc_freq}");
    let x = ((doc_count - doc_freq) as Score + 0.5) / (doc_freq as Score + 0.5);
    (1.0 + x).ln()
}

fn cached_tf_component(fieldnorm: u32, average_fieldnorm: Score, k1: Score, b: Score) -> Score {
    k1 * (1.0 - b + b * fieldnorm as Score / average_fieldnorm)
}

fn compute_tf_cache(average_fieldnorm: Score, k1: Score, b: Score) -> Arc<[Score; 256]> {
    let mut cache: [Score; 256] = [0.0; 256];
    for (fieldnorm_id, cache_mut) in cache.iter_mut().enumerate() {
        let fieldnorm = FieldNormReader::id_to_fieldnorm(fieldnorm_id as u8);
        *cache_mut = cached_tf_component(fieldnorm, average_fieldnorm, k1, b);
    }
    Arc::new(cache)
}

#[derive(Clone)]
pub struct Bm25Weight {
    idf_explain: Option<Explanation>,
    weight: Score,
    cache: Arc<[Score; 256]>,
    average_fieldnorm: Score,
    params: Bm25Params,
}

impl Bm25Weight {
    pub fn boost_by(&self, boost: Score) -> Bm25Weight {
        if boost == 1.0f32 {
            return self.clone();
        }
        Bm25Weight {
            idf_explain: self.idf_explain.clone(),
            weight: self.weight * boost,
            cache: self.cache.clone(),
            average_fieldnorm: self.average_fieldnorm,
            params: self.params,
        }
    }

    pub(crate) fn for_phrase_pruning(&self, indexing_average: Score) -> Option<Self> {
        if !self.weight.is_finite()
            || self.weight < 0.0
            || !indexing_average.is_finite()
            || indexing_average <= 0.0
            || !self.average_fieldnorm.is_finite()
            || self.average_fieldnorm <= 0.0
        {
            return None;
        }
        let mut bound = self.boost_by(1.0 + 4.0 * Score::EPSILON);
        if !bound.weight.is_finite() {
            return None;
        }
        bound.cache = compute_tf_cache(indexing_average, self.params.k1(), self.params.b());
        let scale = (indexing_average / self.average_fieldnorm).min(1.0);
        // Uniform scaling preserves the index-time winner and bounds the query-time TF factor.
        for value in Arc::make_mut(&mut bound.cache) {
            *value *= scale;
            if !value.is_finite() || *value < 0.0 {
                return None;
            }
        }
        Some(bound)
    }

    /// Builds one BM25 weight for terms on the same field and JSON path.
    pub fn for_terms(
        statistics: &dyn Bm25StatisticsProvider,
        terms: &[Term],
    ) -> crate::Result<Bm25Weight> {
        assert!(!terms.is_empty(), "Bm25 requires at least one term");
        let field = terms[0].field();
        for term in &terms[1..] {
            assert!(
                terms[0].same_field_and_json_path(term),
                "All BM25 terms must belong to the same field and JSON path."
            );
        }

        let total_num_tokens = statistics.total_num_tokens(field)?;
        let total_num_docs = statistics.total_num_docs()?;
        let average_fieldnorm = total_num_tokens as Score / total_num_docs as Score;
        let params = statistics.bm25_params_for_term(&terms[0]);

        if terms.len() == 1 {
            let term_doc_freq = statistics.doc_freq(&terms[0])?;
            Ok(Bm25Weight::for_one_term(
                term_doc_freq,
                total_num_docs,
                average_fieldnorm,
                params,
            ))
        } else {
            let mut idf_sum: Score = 0.0;
            for term_doc_freq in statistics.doc_freqs(&terms.iter().collect::<Vec<_>>())? {
                idf_sum += idf(term_doc_freq, total_num_docs);
            }
            let idf_explain = Explanation::new("idf", idf_sum);
            Ok(Bm25Weight::new(idf_explain, average_fieldnorm, params))
        }
    }

    pub fn for_one_term(
        term_doc_freq: u64,
        total_num_docs: u64,
        avg_fieldnorm: Score,
        params: Bm25Params,
    ) -> Bm25Weight {
        let idf = idf(term_doc_freq, total_num_docs);
        let mut idf_explain =
            Explanation::new("idf, computed as log(1 + (N - n + 0.5) / (n + 0.5))", idf);
        idf_explain.add_const(
            "n, number of docs containing this term",
            term_doc_freq as Score,
        );
        idf_explain.add_const("N, total number of docs", total_num_docs as Score);
        Bm25Weight::new(idf_explain, avg_fieldnorm, params)
    }

    pub fn for_one_term_without_explain(
        term_doc_freq: u64,
        total_num_docs: u64,
        avg_fieldnorm: Score,
        params: Bm25Params,
    ) -> Bm25Weight {
        let idf = idf(term_doc_freq, total_num_docs);
        Bm25Weight::new_without_explain(idf, avg_fieldnorm, params)
    }

    pub(crate) fn new(
        idf_explain: Explanation,
        average_fieldnorm: Score,
        params: Bm25Params,
    ) -> Bm25Weight {
        let weight = idf_explain.value() * (1.0 + params.k1());
        Bm25Weight {
            idf_explain: Some(idf_explain),
            weight,
            cache: compute_tf_cache(average_fieldnorm, params.k1(), params.b()),
            average_fieldnorm,
            params,
        }
    }

    pub(crate) fn new_without_explain(
        idf: f32,
        average_fieldnorm: Score,
        params: Bm25Params,
    ) -> Bm25Weight {
        let weight = idf * (1.0 + params.k1());
        Bm25Weight {
            idf_explain: None,
            weight,
            cache: compute_tf_cache(average_fieldnorm, params.k1(), params.b()),
            average_fieldnorm,
            params,
        }
    }

    #[inline]
    pub fn score(&self, fieldnorm_id: u8, term_freq: u32) -> Score {
        self.weight * self.tf_factor(fieldnorm_id, term_freq)
    }

    pub fn max_score(&self) -> Score {
        self.score(255u8, 2_013_265_944)
    }

    #[inline]
    pub(crate) fn tf_factor(&self, fieldnorm_id: u8, term_freq: u32) -> Score {
        let term_freq = term_freq as Score;
        let norm = self.cache[fieldnorm_id as usize];
        term_freq / (term_freq + norm)
    }

    pub fn explain(&self, fieldnorm_id: u8, term_freq: u32) -> Explanation {
        let freq = Explanation::new(
            "freq, occurrences of term within document",
            term_freq as Score,
        );
        self.explain_with_freq("TermQuery, product of...", fieldnorm_id, term_freq, freq)
    }

    /// [`Self::explain`] for a query that scores several terms as one term. `freq` explains
    /// `term_freq`.
    pub(crate) fn explain_with_freq(
        &self,
        description: &'static str,
        fieldnorm_id: u8,
        term_freq: u32,
        freq: Explanation,
    ) -> Explanation {
        let score = self.score(fieldnorm_id, term_freq);

        let norm = self.cache[fieldnorm_id as usize];
        let term_freq = term_freq as Score;
        let right_factor = term_freq / (term_freq + norm);

        let mut tf_explanation = Explanation::new(
            "freq / (freq + k1 * (1 - b + b * dl / avgdl))",
            right_factor,
        );

        tf_explanation.add_detail(freq);
        tf_explanation.add_const("k1, term saturation parameter", self.params.k1());
        tf_explanation.add_const("b, length normalization parameter", self.params.b());
        tf_explanation.add_const(
            "dl, length of field",
            FieldNormReader::id_to_fieldnorm(fieldnorm_id) as Score,
        );
        tf_explanation.add_const("avgdl, average length of field", self.average_fieldnorm);

        let mut explanation = Explanation::new(description, score);
        explanation.add_detail(Explanation::new("(K1+1)", self.params.k1() + 1.0));
        if let Some(idf_explain) = &self.idf_explain {
            explanation.add_detail(idf_explain.clone());
        }
        explanation.add_detail(tf_explanation);
        explanation
    }
}

#[cfg(test)]
mod tests {

    use super::idf;
    use crate::{assert_nearly_equals, Score};

    #[test]
    fn phrase_pruning_rejects_unsupported_weights() {
        let weight = super::Bm25Weight::for_one_term(10, 100, 20.0, crate::Bm25Params::default());
        for average in [0.0, -1.0, Score::NAN, Score::INFINITY] {
            assert!(weight.for_phrase_pruning(average).is_none());
        }
        for boost in [-1.0, Score::NAN, Score::INFINITY] {
            assert!(weight.boost_by(boost).for_phrase_pruning(10.0).is_none());
        }
        assert!(weight.boost_by(0.0).for_phrase_pruning(10.0).is_some());
    }

    proptest::proptest! {
        #[test]
        fn phrase_block_bound_covers_different_segment_averages(
            pairs in proptest::collection::vec((0u8..=255, 1u32..1000), 1..129),
            index_average in 1.0f32..2000.0,
            query_average in 1.0f32..2000.0,
            k1 in 0.0f32..4.0,
            b in 0.0f32..1.0,
        ) {
            use super::Bm25Weight;
            use crate::postings::skip::{decode_block_wand_max_tf, encode_block_wand_max_tf};

            let params = crate::Bm25Params::new(k1, b);
            let index = Bm25Weight::for_one_term(10, 100, index_average, params);
            let query = Bm25Weight::for_one_term(10, 100, query_average, params);
            let &(norm, freq) = pairs.iter().max_by(|&&(a, af), &&(b, bf)| {
                index.tf_factor(a, af).total_cmp(&index.tf_factor(b, bf))
            }).unwrap();
            let stored_freq = decode_block_wand_max_tf(encode_block_wand_max_tf(freq));
            let bound = query.for_phrase_pruning(index_average).unwrap().score(norm, stored_freq);
            for (norm, freq) in pairs {
                proptest::prop_assert!(bound >= query.score(norm, freq));
            }
        }
    }

    #[test]
    fn test_idf() {
        let score: Score = 2.0;
        assert_nearly_equals!(idf(1, 2), score.ln());
    }

    #[test]
    fn test_custom_bm25_params_produce_different_scores() {
        use super::Bm25Weight;
        use crate::index::Bm25Params;

        let default_params = Bm25Params::default();
        let custom_params = Bm25Params::new(2.0, 0.3);

        let w_default = Bm25Weight::for_one_term(10, 100, 50.0, default_params);
        let w_custom = Bm25Weight::for_one_term(10, 100, 50.0, custom_params);

        let fieldnorm_id = 10u8;
        let term_freq = 5u32;

        let score_default = w_default.score(fieldnorm_id, term_freq);
        let score_custom = w_custom.score(fieldnorm_id, term_freq);

        assert!(
            (score_default - score_custom).abs() > 1e-6,
            "Custom k1/b should produce different scores: default={score_default}, \
             custom={score_custom}"
        );
    }

    #[test]
    #[should_panic(expected = "k1 must be non-negative")]
    fn test_bm25_params_rejects_negative_k1() {
        use crate::index::Bm25Params;
        Bm25Params::new(-1.0, 0.75);
    }

    #[test]
    #[should_panic(expected = "b must be in [0, 1]")]
    fn test_bm25_params_rejects_b_out_of_range() {
        use crate::index::Bm25Params;
        Bm25Params::new(1.2, 1.5);
    }
}
