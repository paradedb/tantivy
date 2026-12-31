//! Cluster routing: the router kinds an IVF segment persists, built at merge and opened per
//! segment to rank its clusters for a query.

use std::fmt;
use std::io::{self, Write};
use std::sync::Arc;

use common::{BinarySerializable, HasLen};

use crate::directory::error::Incompatibility;
use crate::directory::FileSlice;
use crate::schema::{Metric, VectorOptions};
use crate::vector::clustering::soar::SOAR_CANDIDATES;
use crate::vector::clustering::{IvfAssignmentCandidate, IvfCentroids, IvfMatrix};
use crate::vector::router::arena::VectorArena;
use crate::vector::router::candidate::Candidate;
use crate::vector::router::search::{OutputPrecision, SearchPolicy};
use crate::vector::router::source::VectorSource;
use crate::vector::router::stacked::levels::{ClusterId, InMemoryStore, LazyStore};
use crate::vector::search::prepared::{invalid_query, VectorQuery};
use crate::vector::VectorElement;
use crate::{Result, TantivyError};

pub(crate) mod arena;
pub(crate) mod candidate;
pub(crate) mod collector;
mod exact;
pub(crate) mod global;
mod quantized;
mod scoring;
mod search;
mod source;
pub(crate) mod stacked;

/// Build/format compatibility identifiers. Both stacked formats open into the
/// same runtime algorithm; quantization is a vector representation. Code 0 belonged
/// to the removed graph router and is never reused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RouterKind {
    /// A stacked IVF over the centroids.
    #[default]
    Stacked = 1,
    /// Scores every centroid against the query.
    Exact = 2,
    /// Opt-in one-bit stacked routing with a padded exact centroid rerank.
    /// Existing full-precision stacked routing remains the default.
    QuantizedStacked = 3,
}

impl RouterKind {
    pub(crate) fn empty_metrics(self) -> RouterMetrics {
        match self {
            Self::Exact => RouterMetrics::Exact { visited_count: 0 },
            Self::Stacked | Self::QuantizedStacked => {
                stacked::routing_metrics(self == Self::QuantizedStacked, 0, Default::default())
            }
        }
    }

    /// The kind persisted as `code`. A code this library doesn't build is an incompatible index
    /// (rebuild required), not corruption.
    pub(crate) fn from_code(code: u8) -> crate::Result<Self> {
        match code {
            1 => Ok(Self::Stacked),
            2 => Ok(Self::Exact),
            3 => Ok(Self::QuantizedStacked),
            kind => Err(TantivyError::IncompatibleIndex(
                Incompatibility::VectorRouterMismatch { kind },
            )),
        }
    }

    pub(crate) fn build(
        self,
        options: &VectorOptions,
        centroids: &mut IvfCentroids,
    ) -> crate::Result<BuiltRouter> {
        match self {
            Self::Stacked => Ok(Router::Stacked(stacked::StackedRouter::build(
                options, centroids, false,
            )?)),
            Self::Exact => Ok(Router::Exact(exact::build(options, centroids))),
            Self::QuantizedStacked => Ok(Router::Stacked(stacked::StackedRouter::build(
                options, centroids, true,
            )?)),
        }
    }

    /// Opens the router persisted in `slot`, whichever kind it was built
    /// with. The configured router only decides what new segments build, so
    /// an index may hold segments routed by different kinds.
    pub(crate) fn open(
        slot: FileSlice,
        centroids: FileSlice,
        options: &VectorOptions,
    ) -> crate::Result<OpenedRouter> {
        if slot.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "router slot is missing its kind byte",
            )
            .into());
        }
        let persisted = Self::from_code(slot.read_byte(0)?)?;
        let payload = slot.slice_from(1);
        match persisted {
            Self::Stacked => Ok(Router::Stacked(stacked::StackedRouter::open_raw(
                payload, centroids, options,
            )?)),
            Self::Exact => Ok(Router::Exact(exact::open(payload, centroids, options)?)),
            Self::QuantizedStacked => Ok(Router::Stacked(quantized::open(
                payload, centroids, options,
            )?)),
        }
    }
}

impl fmt::Display for RouterKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Stacked => "stacked",
            Self::Exact => "exact",
            Self::QuantizedStacked => "quantized_stacked",
        })
    }
}

pub(crate) enum Router<S> {
    Stacked(stacked::StackedRouter<S>),
    Exact(exact::ExactRouter<S>),
}

pub(crate) type BuiltRouter = Router<InMemoryStore>;
pub(crate) type OpenedRouter = Router<LazyStore>;

impl BuiltRouter {
    /// The [`ASSIGNMENT_CANDIDATES`] of `centroids`, the rows the router routes to in their order,
    /// that it finds nearest to `vector`, with their exact distances.
    pub(crate) fn assignment_candidates(
        &self,
        vector: &[f32],
        centroids: &IvfMatrix<f32>,
    ) -> Result<Vec<IvfAssignmentCandidate>> {
        self.assignment_candidates_with(
            vector,
            centroids,
            ASSIGNMENT_CANDIDATES,
            ASSIGNMENT_BEAM_FRACTION,
            ASSIGNMENT_RERANK_FACTOR,
        )
    }

    pub(crate) fn assignment_candidates_with(
        &self,
        vector: &[f32],
        centroids: &IvfMatrix<f32>,
        count: usize,
        beam_fraction: f32,
        rerank_factor: f32,
    ) -> Result<Vec<IvfAssignmentCandidate>> {
        let Self::Stacked(router) = self else {
            return Err(TantivyError::InternalError(
                "exact routers use exhaustive assignment".into(),
            ));
        };
        // Assignment minimizes L2, including when training produced angular centroids.
        let query =
            VectorQuery::new(Metric::L2, Arc::new(vector.to_vec())).map_err(invalid_query)?;
        let (candidates, _) = search::search_held(
            &router.level,
            Some(&centroids.values),
            &query,
            count,
            SearchPolicy {
                aps: false,
                min_fraction: beam_fraction,
                rerank_factor,
            },
            OutputPrecision::Exact,
        );
        Ok(candidates
            .into_iter()
            .map(|candidate| IvfAssignmentCandidate {
                centroid: candidate.node.0,
                distance: -candidate.sim.score(),
            })
            .collect())
    }

    pub(crate) fn kind(&self) -> RouterKind {
        match self {
            Self::Stacked(router) => router.kind(),
            Self::Exact(_) => RouterKind::Exact,
        }
    }

    pub(crate) fn serialize<W: Write + ?Sized>(&self, out: &mut W) -> io::Result<()> {
        (self.kind() as u8).serialize(out)?;
        match self {
            Self::Stacked(router) => router.serialize(out),
            Self::Exact(router) => router.serialize_payload(out),
        }
    }
}

pub(crate) const ASSIGNMENT_CANDIDATES: usize = SOAR_CANDIDATES + 1;
/// Keep smaller centroid sets on the batched exhaustive path.
pub(crate) const MIN_ROUTED_ASSIGNMENT_CENTROIDS: usize = 8192;
pub(crate) const ASSIGNMENT_RERANK_FACTOR: f32 = 2.0;
pub(crate) const ASSIGNMENT_BEAM_FRACTION: f32 = 0.125;

/// Per-query routing knobs. The stacked router reads the walk knobs; the exact router ranks the
/// same way regardless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RoutingParams {
    /// Clusters the caller expects to probe. The stacked router opens
    /// enough lists to feed a size-`k` member heap via
    /// [`StackedIvf::lists_to_open`](crate::vector::router::stacked::levels::StackedIvf::lists_to_open).
    pub(crate) k: usize,
    /// Fractional quantized member padding, at least 1.0; never changes the list request.
    pub(crate) rerank_factor: f32,
    /// List-selection policy, independent of retention; quantized routing only.
    pub(crate) min_beam_fraction: f32,
    pub(crate) aps: bool,
    /// Ranks every segment's centroids exactly, as the exact router does, instead of walking a
    /// stacked router. The whole ranking is returned, as for an exact router.
    pub(crate) flat: bool,
}

impl Default for RoutingParams {
    fn default() -> Self {
        Self {
            k: usize::MAX,
            rerank_factor: 1.0,
            min_beam_fraction: 0.5,
            aps: true,
            flat: false,
        }
    }
}

/// Owned routing output; its producer's algorithm and representation do not
/// change the iteration contract or require a distinct result type.
pub(crate) struct RouterIter {
    ranked: std::vec::IntoIter<(Candidate<ClusterId>, u32)>,
    metrics: RouterMetrics,
}

impl RouterIter {
    pub(crate) fn new(ranked: Vec<Candidate<ClusterId>>, metrics: RouterMetrics) -> Self {
        let ranked = ranked
            .into_iter()
            .enumerate()
            .map(|(rank, candidate)| (candidate, u32::try_from(rank).unwrap_or(u32::MAX)))
            .collect::<Vec<_>>();
        Self {
            ranked: ranked.into_iter(),
            metrics,
        }
    }

    pub(crate) fn with_ranks(
        ranked: Vec<(Candidate<ClusterId>, u32)>,
        metrics: RouterMetrics,
    ) -> Self {
        Self {
            ranked: ranked.into_iter(),
            metrics,
        }
    }

    pub(crate) fn next_ranked(&mut self) -> Option<(Candidate, u32)> {
        self.ranked.next().map(|(candidate, rank)| {
            (
                Candidate {
                    node: candidate.node.0,
                    sim: candidate.sim,
                },
                rank,
            )
        })
    }

    pub(crate) fn metrics(&self) -> RouterMetrics {
        self.metrics
    }
}

impl Iterator for RouterIter {
    type Item = Candidate;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_ranked().map(|(candidate, _)| candidate)
    }
}

impl OpenedRouter {
    pub(crate) fn kind(&self) -> RouterKind {
        match self {
            Self::Stacked(router) => router.kind(),
            Self::Exact(_) => RouterKind::Exact,
        }
    }

    /// Centroids at each router level, bottom (the level whose members are the segment's
    /// centroids) to top. The exact router has no levels.
    pub(crate) fn level_sizes(&self) -> Vec<usize> {
        match self {
            Self::Stacked(router) => router.level_sizes(),
            Self::Exact(_) => Vec::new(),
        }
    }

    /// Ranks every centroid of the segment exactly. A stacked router scores its bottom bank,
    /// which keeps the segment's centroids as raw rows in cluster order, the way the exact router
    /// scores its centroid rows; its upper levels are not read.
    pub(crate) fn rank_exhaustive<T: VectorElement>(&self, query: &VectorQuery<T>) -> RouterIter {
        match self {
            Self::Exact(router) => router.rank(query),
            Self::Stacked(router) => {
                assert_eq!(query.widened().len(), router.dim);
                debug_assert_eq!(query.metric(), router.metric);
                let rows = router
                    .level
                    .vectors
                    .raw()
                    .expect("stacked routers keep raw bottom-bank rows");
                exact::rank_rows(rows, VectorArena::num_vectors(rows, router.dim), query)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn rank<T: VectorElement>(
        &self,
        query: &VectorQuery<T>,
        params: RoutingParams,
    ) -> RouterIter {
        match self {
            Self::Stacked(router) => router.rank(query, params),
            Self::Exact(router) => router.rank(query),
        }
    }
}

/// Router-specific statistics captured after a ranking iterator stops.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RouterMetrics {
    /// The stacked router's work.
    Stacked {
        /// Ranked centroids handed to the probe loop.
        candidate_count: usize,
        /// Router lists opened, summed over every router level.
        lists_scanned: usize,
        /// Similarity computations spent routing, summed over every level.
        members_scored: usize,
    },
    /// Scalar-estimate routing and its separate exact output stage.
    QuantizedStacked {
        /// Exact-ranked centroids handed to the document probe loop.
        candidate_count: usize,
        /// Lists opened across all router levels.
        lists_scanned: usize,
        /// One-bit scores across all levels, including root centroid ranking.
        approximate_scored: usize,
        /// One-bit member scores at the bottom router level only. Members
        /// retained from these scores are passed to the exact rerank.
        approximate_members_scored: usize,
        /// Full-precision scores during final reranking (or exact fallback).
        exact_scored: usize,
    },
    /// The exact router's work.
    Exact {
        /// Centroids scored.
        visited_count: usize,
    },
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::schema::Metric;

    fn centroids() -> IvfCentroids {
        IvfCentroids::F32(IvfMatrix {
            values: vec![0.0, 1.0, 2.0],
            rows: 3,
            dims: 1,
        })
    }

    #[test]
    fn exact_router_rejects_assignment_candidates() -> Result<()> {
        let options = VectorOptions::new(1, Metric::L2);
        let mut centroids = centroids();
        let built = RouterKind::Exact.build(&options, &mut centroids)?;
        let IvfCentroids::F32(matrix) = &centroids;
        assert!(matches!(
            built.assignment_candidates(&[0.0], matrix),
            Err(TantivyError::InternalError(_))
        ));
        Ok(())
    }

    #[test]
    fn exact_router_opens_its_payload() -> crate::Result<()> {
        let options = VectorOptions::new(1, Metric::L2);
        let mut centroids = centroids();
        let built = RouterKind::Exact.build(&options, &mut centroids)?;
        let mut bytes = Vec::new();
        built.serialize(&mut bytes)?;
        let rows = match centroids {
            IvfCentroids::F32(matrix) => matrix
                .values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        };
        let opened = RouterKind::open(FileSlice::from(bytes), FileSlice::from(rows), &options)?;
        let query = VectorQuery::new(Metric::L2, Arc::new(vec![1.1])).unwrap();
        let mut ranking = opened.rank(&query, RoutingParams::default());
        assert_eq!(ranking.next().unwrap().node, 1);
        assert!(matches!(
            ranking.metrics(),
            RouterMetrics::Exact { visited_count: 3 }
        ));
        Ok(())
    }

    /// Two well-separated blobs of `dim`-d centroids, `n_per` each.
    fn blob_centroids(dim: usize, n_per: usize) -> IvfCentroids {
        let mut values = Vec::with_capacity(2 * n_per * dim);
        for blob in 0..2 {
            for i in 0..n_per {
                for d in 0..dim {
                    let base = if blob == 0 { 0.0 } else { 100.0 };
                    values.push(base + if d == 0 { i as f32 * 0.05 } else { 0.0 });
                }
            }
        }
        IvfCentroids::F32(IvfMatrix {
            values,
            rows: 2 * n_per,
            dims: dim,
        })
    }

    fn open_stacked(dim: usize, n_per: usize) -> crate::Result<OpenedRouter> {
        let options = VectorOptions::new(dim, Metric::L2);
        let mut centroids = blob_centroids(dim, n_per);
        let built = RouterKind::Stacked.build(&options, &mut centroids)?;
        let mut bytes = Vec::new();
        built.serialize(&mut bytes)?;
        let rows = match centroids {
            IvfCentroids::F32(matrix) => matrix
                .values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        };
        RouterKind::open(FileSlice::from(bytes), FileSlice::from(rows), &options)
    }

    fn stacked_metrics(metrics: RouterMetrics) -> (usize, usize, usize) {
        match metrics {
            RouterMetrics::Stacked {
                candidate_count,
                lists_scanned,
                members_scored,
            } => (candidate_count, lists_scanned, members_scored),
            other => panic!("expected stacked metrics, got {other:?}"),
        }
    }

    /// Ranking is capped at `k`; metrics report the router's list work.
    #[test]
    fn stacked_ranking_honors_k() -> crate::Result<()> {
        let opened = open_stacked(2, 64)?;
        let query = vec![0.0f32; 2];
        let params = RoutingParams {
            k: 8,
            ..Default::default()
        };
        let query = VectorQuery::new(Metric::L2, Arc::new(query)).unwrap();
        let ranking = opened.rank(&query, params);
        let (candidates, lists, scored) = stacked_metrics(ranking.metrics());
        assert!(candidates >= 1 && candidates <= 8, "{candidates}");
        assert!(lists >= 1);
        assert!(scored >= candidates);
        let json = serde_json::to_value(ranking.metrics()).unwrap();
        assert_eq!(json["kind"], "stacked");
        assert!(json["lists_scanned"].as_u64().unwrap() >= 1);
        Ok(())
    }

    /// Codes 1, 2, and 3 open full-precision stacked, exact, and quantized stacked
    /// routers. Unknown codes, including the removed graph router's 0, are incompatible.
    #[test]
    fn router_kind_codes() -> crate::Result<()> {
        let options = VectorOptions::new(1, Metric::L2);
        let open = |slot: Vec<u8>, centroids: IvfCentroids| {
            let IvfCentroids::F32(matrix) = centroids;
            let rows: Vec<u8> = matrix
                .values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            RouterKind::open(FileSlice::from(slot), FileSlice::from(rows), &options)
        };
        for kind in [
            RouterKind::Stacked,
            RouterKind::Exact,
            RouterKind::QuantizedStacked,
        ] {
            let mut centroids = centroids();
            let mut slot = Vec::new();
            kind.build(&options, &mut centroids)?.serialize(&mut slot)?;
            assert_eq!(slot[0], kind as u8);
            assert_eq!(open(slot, centroids)?.kind(), kind);
        }
        for code in [0, 255] {
            let Err(error) = open(vec![code], centroids()) else {
                panic!("router kind {code} must not open");
            };
            assert!(
                matches!(
                    error,
                    TantivyError::IncompatibleIndex(Incompatibility::VectorRouterMismatch { kind })
                        if kind == code
                ),
                "{code}: {error:?}"
            );
        }
        Ok(())
    }

    /// A routing walk that holds a copy of the final members' rows, as assignment does, ranks
    /// the candidates the walk over the router's own rows ranks, bit for bit.
    #[test]
    fn held_rows_rank_as_the_routers_own() -> Result<()> {
        let (rows, dim) = (400, 16);
        let values: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 37 + i / dim * 11) % 101) as f32 * 0.1 - 5.0)
            .collect();
        let options = VectorOptions::new(dim, Metric::L2);
        let mut centroids = IvfCentroids::F32(IvfMatrix {
            values,
            rows,
            dims: dim,
        });
        let Router::Stacked(router) =
            RouterKind::QuantizedStacked.build(&options, &mut centroids)?
        else {
            unreachable!("a quantized stacked router is stacked");
        };
        let IvfCentroids::F32(matrix) = &centroids;
        let policy = SearchPolicy {
            aps: false,
            min_fraction: 0.25,
            rerank_factor: 2.0,
        };
        let bits = |candidates: &[Candidate<ClusterId>]| -> Vec<(u32, u32)> {
            candidates
                .iter()
                .map(|candidate| (candidate.node.0, candidate.sim.score().to_bits()))
                .collect()
        };
        let mut scored_exactly = 0;
        for row in 0..rows {
            let vector = matrix.values[row * dim..][..dim]
                .iter()
                .map(|x| x + 0.01)
                .collect();
            let query = VectorQuery::new(Metric::L2, Arc::new(vector)).map_err(invalid_query)?;
            for k in [1, 5, 20] {
                let walk = |held: Option<&[f32]>| {
                    search::search_held(
                        &router.level,
                        held,
                        &query,
                        k,
                        policy,
                        OutputPrecision::Exact,
                    )
                };
                let ((held, held_stats), (own, own_stats)) =
                    (walk(Some(&matrix.values)), walk(None));
                assert_eq!(bits(&held), bits(&own), "row {row}, k {k}");
                assert_eq!(held_stats.leaf_exact_scored, own_stats.leaf_exact_scored);
                scored_exactly += held_stats.leaf_exact_scored;
            }
        }
        assert!(scored_exactly > 0, "no walk scored the held rows");
        Ok(())
    }
}
