//! Precision operations over vector banks. Sources expose data; these functions
//! prepare queries and score batches without owning retention or stopping.

use std::ops::Range;
use std::sync::Arc;

use quant::cascade::{LayerKind, LayerSpec, Rotation};

use super::arena::VectorArena;
use super::candidate::Candidate;
use super::search::ScoreBuffer;
use super::source::{EncodingContext, VectorSource};
use super::stacked::levels::ClusterId;
use crate::schema::Metric;
use crate::vector::distance::Similarity;
use crate::vector::search::prepared::{QuantizedVectorQuery, VectorQuery};
use crate::vector::VectorElement;

/// Router queries prepared for one ranking, by encoding seed. A ranking scores many lists against
/// a few encodings, so each encoding's query is taken from the [`VectorQuery`]'s shared cache once.
#[derive(Default)]
pub(crate) struct RouterQueries(Vec<(u64, Arc<QuantizedVectorQuery>)>);

impl RouterQueries {
    /// The router query prepared for `context`'s encoding.
    fn prepared<T: VectorElement>(
        &mut self,
        query: &VectorQuery<T>,
        context: &EncodingContext,
    ) -> &QuantizedVectorQuery {
        let index = match self.0.iter().position(|(seed, _)| *seed == context.seed) {
            Some(index) => index,
            None => {
                let prepared = query.quantized_router_query(context.seed, &context.rotation);
                self.0.push((context.seed, prepared));
                self.0.len() - 1
            }
        };
        &self.0[index].1
    }
}

/// The bytes [`score_initial`] reads for each row.
pub(crate) fn initial_row_bytes<S: VectorSource>(source: &S, dim: usize) -> usize {
    match source.compressed() {
        Some((codes, _)) => codes.row_bytes(),
        None => dim * std::mem::size_of::<f32>(),
    }
}

/// Hints the rows [`score_initial`] reads. Returns whether storage started any I/O.
pub(crate) fn prefetch_initial<S: VectorSource>(
    source: &S,
    dim: usize,
    rows: Range<usize>,
) -> bool {
    match (source.compressed(), source.raw()) {
        (Some((codes, _)), _) => codes.prefetch(rows),
        (None, Some(raw)) => raw.prefetch_rows(dim, rows),
        (None, None) => false,
    }
}

/// Produce scores for addressed rows in the source's initial representation.
/// Returns whether those scores are approximate. Identities remain unchanged.
pub(crate) fn score_initial<S: VectorSource, T: VectorElement>(
    source: &S,
    query: &VectorQuery<T>,
    queries: &mut RouterQueries,
    rows: Range<usize>,
    out: &mut ScoreBuffer<ClusterId>,
) -> bool {
    out.candidates.clear();
    out.similarities.clear();
    out.estimates.clear();
    let approximate = source.compressed().is_some();
    if rows.is_empty() {
        return approximate;
    }
    if let Some((codes, context)) = source.compressed() {
        let prepared = queries.prepared(query, context);
        let batch = codes
            .read(rows.clone())
            .expect("failed to read quantized vector rows");
        out.estimates.resize(rows.len(), 0.0);
        prepared.codes.score_layer_batch_unscaled(
            0,
            batch.codes(),
            query.widened().len().div_ceil(64) * 8,
            LayerSpec {
                kind: LayerKind::Sign,
                bits: 1,
                rotation: Rotation::None,
            },
            &mut out.estimates,
        );
        for (i, &estimate) in out.estimates.iter().enumerate() {
            let (coefficient, norm_squared) =
                batch.sidecar(i).expect("invalid quantized vector sidecars");
            let dot = estimate * coefficient;
            let score = match prepared.metric {
                Metric::L2 => -(prepared.norm_squared + norm_squared - 2.0 * dot),
                Metric::Dot => dot,
                Metric::Cosine => {
                    let denominator = prepared.norm * norm_squared.sqrt();
                    if denominator == 0.0 {
                        0.0
                    } else {
                        dot / denominator
                    }
                }
            };
            out.candidates.push(Candidate {
                node: ClusterId::from(rows.start + i),
                sim: Similarity::new(score),
            });
        }
    } else {
        source
            .raw()
            .expect("a vector source must have a representation")
            .batch_similarity(
                query.widened(),
                query.metric(),
                query.routing_norm(),
                rows.clone(),
                &mut out.similarities,
            );
        out.candidates
            .extend(rows.zip(&out.similarities).map(|(row, &sim)| Candidate {
                node: ClusterId::from(row),
                sim,
            }));
    }
    approximate
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::vector::router::source::{EncodingContext, VectorSet, ROUTER_SEED};
    use crate::vector::router::stacked::levels::InMemoryStore;
    use crate::vector::storage::quantized::sign::SignVectors;

    #[test]
    fn quantized_batches_emit_addressed_candidates_without_similarity_scratch() -> crate::Result<()>
    {
        let dim = 8;
        let values: Vec<f32> = [0.0, 1.0, -2.0, 3.0]
            .into_iter()
            .flat_map(|v| vec![v; dim])
            .collect();
        let raw = Arc::new(InMemoryStore::new(values.clone(), dim));
        let context = Arc::new(EncodingContext::new(dim, ROUTER_SEED));
        let encoded = VectorSet::Encoded {
            codes: Arc::new(SignVectors::encode(&values, dim, &context.rotation)?),
            context,
            raw: Some(raw.clone()),
        };
        for metric in [Metric::L2, Metric::Dot, Metric::Cosine] {
            let query = VectorQuery::new(metric, Arc::new(vec![0.0; dim])).unwrap();
            let mut buffer = ScoreBuffer::default();
            let mut queries = RouterQueries::default();
            assert!(!score_initial(
                raw.as_ref(),
                &query,
                &mut queries,
                0..4,
                &mut buffer
            ));
            assert_eq!(buffer.similarities.len(), 4);
            assert!(score_initial(
                &encoded,
                &query,
                &mut queries,
                1..3,
                &mut buffer
            ));
            assert!(buffer.similarities.is_empty());
            let expected: Vec<_> = (1..3)
                .map(|row| Candidate {
                    node: ClusterId::from(row),
                    sim: metric.similarity(query.widened(), &values[row * dim..][..dim]),
                })
                .collect();
            assert_eq!(buffer.candidates, expected);
            assert!(score_initial(
                &encoded,
                &query,
                &mut queries,
                2..2,
                &mut buffer
            ));
            assert!(buffer.candidates.is_empty());
            assert!(buffer.estimates.is_empty());
            assert!(buffer.similarities.is_empty());
        }
        Ok(())
    }
}
