//! Level traversal and precision-stage composition over data-only vector sources.

use std::marker::PhantomData;

use super::arena::{HeldRows, VectorArena};
use super::candidate::Candidate;
#[cfg(test)]
use super::scoring::{score_initial, RouterQueries};
use super::source::VectorSource;
use super::stacked::levels::{ClusterId, StackedIvf, StackedSearchStats};
use crate::schema::Metric;
use crate::vector::distance::{l2_squared_bytes_each, l2_squared_each, Similarity};
use crate::vector::search::prepared::VectorQuery;
use crate::vector::VectorElement;

/// The scores of one batch of consecutive rows, and scratch to make them in, both reused.
#[derive(Default)]
pub(crate) struct ScoreBuffer {
    /// The row of the first score.
    pub(crate) first: usize,
    pub(crate) similarities: Vec<Similarity>,
    pub(crate) estimates: Vec<f32>,
}

impl ScoreBuffer {
    /// The scored rows, in order.
    pub(crate) fn candidates(&self) -> impl Iterator<Item = Candidate<ClusterId>> + '_ {
        let rows = self.first..;
        rows.zip(&self.similarities).map(|(row, &sim)| Candidate {
            node: ClusterId::from(row),
            sim,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SearchPolicy {
    pub(crate) aps: bool,
    pub(crate) min_fraction: f32,
    pub(crate) rerank_factor: f32,
}

/// A caller explicitly chooses whether selection must produce exact scores.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum OutputPrecision {
    #[cfg(test)]
    Estimated,
    Exact,
}

#[cfg(test)]
fn capacity<S: VectorSource>(
    source: &S,
    dim: usize,
    k: usize,
    output: OutputPrecision,
    policy: SearchPolicy,
) -> usize {
    let factor = if source.compressed().is_some() && output == OutputPrecision::Exact {
        policy.rerank_factor.max(1.0)
    } else {
        1.0
    };
    let members = source.num_vectors(dim);
    let requested = k.min(members);
    // Widen the product before rounding, then cap even infinite/overflowing
    // factors. Never retain fewer than the requested output population.
    ((requested as f64 * f64::from(factor)).ceil() as usize)
        .max(requested)
        .min(members)
}

/// Refine a retained population, without opening additional clusters. Sources
/// provide representations; this operation owns final selection and its policy.
#[cfg(test)]
fn finish<S: VectorSource, T: VectorElement>(
    source: &S,
    query: &VectorQuery<T>,
    candidates: TopCandidates<ClusterId>,
    k: usize,
    output: OutputPrecision,
    stats: &mut StackedSearchStats,
) -> Vec<Candidate<ClusterId>> {
    if source.compressed().is_some() && output == OutputPrecision::Exact {
        let raw = source.raw().expect("exact refinement requires raw rows");
        let retained = candidates.into_unordered();
        stats.leaf_exact_scored = retained.len();
        stats.members_scored += retained.len();
        rerank_exact(raw, query, &retained, k)
    } else {
        candidates.into_sorted()
    }
}

/// Score/select any vector bank. Root centroids and flat member scans use the
/// same operations as the cluster walk, including optional exact refinement.
#[cfg(test)]
pub(crate) fn rank_vectors<S: VectorSource, T: VectorElement>(
    source: &S,
    query: &VectorQuery<T>,
    k: usize,
    policy: SearchPolicy,
    output: OutputPrecision,
) -> (Vec<Candidate<ClusterId>>, StackedSearchStats) {
    assert!(
        output != OutputPrecision::Exact || source.raw().is_some(),
        "exact vector output requires raw rows"
    );
    let mut stats = StackedSearchStats::default();
    if k == 0 {
        return (Vec::new(), stats);
    }
    let mut buffer = ScoreBuffer::default();
    let approximate = score_initial(
        source,
        query,
        &mut RouterQueries::default(),
        0..source.num_vectors(query.widened().len()),
        &mut buffer,
    );
    let scored = buffer.similarities.len();
    stats.members_scored = scored;
    stats.leaf_members_scored = scored;
    if approximate {
        stats.approximate_scored = scored;
        stats.leaf_approximate_scored = scored;
    } else {
        stats.leaf_exact_scored = scored;
    }
    let mut retained =
        TopCandidates::new(capacity(source, query.widened().len(), k, output, policy));
    for candidate in buffer.candidates() {
        retained.offer(candidate);
    }
    let ranked = finish(source, query, retained, k, output, &mut stats);
    (ranked, stats)
}

/// Score whole clusters into one retained population; stopping is observed only
/// at completed-cluster boundaries and does not force precision refinement.
#[cfg(test)]
pub(crate) fn probe_clusters<S: VectorSource, T: VectorElement>(
    level: &StackedIvf<S>,
    query: &VectorQuery<T>,
    lists: Vec<Candidate<ClusterId>>,
    capacity: usize,
    aps: bool,
) -> (TopCandidates<ClusterId>, StackedSearchStats) {
    let mut stats = StackedSearchStats::default();
    let mut result = TopCandidates::new(capacity);
    if capacity == 0 {
        return (result, stats);
    }
    let mut buffer = ScoreBuffer::default();
    let mut queries = RouterQueries::default();
    let mut stop = super::stacked::aps::open();
    for list in lists {
        let (start, end) = level.offsets[usize::from(list.node)];
        let approximate = score_initial(
            &level.vectors,
            query,
            &mut queries,
            start as usize..end as usize,
            &mut buffer,
        );
        let scored = buffer.similarities.len();
        stats.members_scored += scored;
        stats.leaf_members_scored += scored;
        stats.lists_scanned += 1;
        if approximate {
            stats.approximate_scored += scored;
            stats.leaf_approximate_scored += scored;
        } else {
            stats.leaf_exact_scored += scored;
        }
        for candidate in buffer.candidates() {
            result.offer(candidate);
        }
        if aps && stop.observe(result.worst_when_full()) {
            break;
        }
    }
    (result, stats)
}

/// Single-segment entry point into the same layer walk used by global routing.
#[cfg(any(test, feature = "unstable"))]
pub(crate) fn search<S: VectorSource, T: VectorElement>(
    level: &StackedIvf<S>,
    query: &VectorQuery<T>,
    k: usize,
    policy: SearchPolicy,
    output: OutputPrecision,
) -> (Vec<Candidate<ClusterId>>, StackedSearchStats) {
    search_held(level, None, query, k, policy, output)
}

/// The single-segment layer walk global routing also runs. A caller that holds the final members'
/// raw rows, `rows`, and goes on to read them has the exact scores taken from there.
pub(crate) fn search_held<S: VectorSource, T: VectorElement>(
    level: &StackedIvf<S>,
    rows: Option<&[f32]>,
    query: &VectorQuery<T>,
    k: usize,
    policy: SearchPolicy,
    output: OutputPrecision,
) -> (Vec<Candidate<ClusterId>>, StackedSearchStats) {
    let routing = super::stacked::search::StackedRouting::Segment { index: level, rows };
    let ranked = routing.search(query, k, policy, output, super::stacked::search::TopK);
    let candidates = ranked
        .candidates
        .into_iter()
        .map(|candidate| Candidate {
            sim: candidate.sim,
            node: ClusterId(candidate.node.1),
        })
        .collect();
    (candidates, ranked.stats[0])
}

/// A node [`TopCandidates`] packs beneath its similarity: the packed integers order as the nodes.
pub(crate) trait PackedNode: Copy {
    /// The node as an integer of at most [`NODE_BITS`] bits.
    fn pack(self) -> u128;
    fn unpack(packed: u128) -> Self;
}

/// The bits of a packed candidate beneath its similarity.
const NODE_BITS: u32 = 96;

impl PackedNode for u32 {
    #[inline]
    fn pack(self) -> u128 {
        u128::from(self)
    }

    #[inline]
    fn unpack(packed: u128) -> Self {
        packed as u32
    }
}

impl PackedNode for ClusterId {
    #[inline]
    fn pack(self) -> u128 {
        self.0.pack()
    }

    #[inline]
    fn unpack(packed: u128) -> Self {
        ClusterId(u32::unpack(packed))
    }
}

/// A row of a segment.
impl PackedNode for (usize, u32) {
    #[inline]
    fn pack(self) -> u128 {
        u128::from(self.0 as u64) << 32 | self.1.pack()
    }

    #[inline]
    fn unpack(packed: u128) -> Self {
        ((packed >> 32) as u64 as usize, u32::unpack(packed))
    }
}

/// An integer that orders as [`f32::total_cmp`] orders `sim`.
#[inline]
fn sim_bits(sim: Similarity) -> u32 {
    flip_negative(sim.score().to_bits()) ^ 1 << 31
}

/// Flips all but the sign of a float's bits if it is negative, which orders them as signed
/// integers. Flipping twice gives them back.
#[inline]
fn flip_negative(bits: u32) -> u32 {
    bits ^ ((bits as i32 >> 31) as u32 >> 1)
}

#[inline]
fn pack<I: PackedNode>(candidate: Candidate<I>) -> u128 {
    u128::from(sim_bits(candidate.sim)) << NODE_BITS | candidate.node.pack()
}

#[inline]
fn unpack<I: PackedNode>(packed: u128) -> Candidate<I> {
    let bits = flip_negative((packed >> NODE_BITS) as u32 ^ 1 << 31);
    Candidate {
        sim: Similarity::new(f32::from_bits(bits)),
        node: I::unpack(packed & ((1 << NODE_BITS) - 1)),
    }
}

/// Deterministic bounded retention, independent of precision and storage: the `capacity` greatest
/// candidates offered.
///
/// Offers gather until there are two capacities of them, and a selection then drops the lesser
/// half, so an offer costs the same however large the capacity. A candidate is one integer that
/// orders as the candidate does, so that comparing two takes no branch.
pub(crate) struct TopCandidates<I> {
    capacity: usize,
    kept: Vec<u128>,
    /// The least of a full retention: what an offer has to exceed.
    floor: Option<u128>,
    node: PhantomData<I>,
}

impl<I: PackedNode> TopCandidates<I> {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            kept: Vec::with_capacity(capacity.min(1024)),
            floor: None,
            node: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn offer(&mut self, candidate: Candidate<I>) {
        let candidate = pack(candidate);
        if self.capacity == 0 || self.floor.is_some_and(|floor| candidate <= floor) {
            return;
        }
        self.kept.push(candidate);
        self.settle_when_doubled();
    }

    /// Offers the rows of `scores`, each as `node` names it.
    pub(crate) fn offer_batch(&mut self, scores: &ScoreBuffer, node: impl Fn(u32) -> I) {
        if self.capacity == 0 {
            return;
        }
        let mut rows = scores.first as u32..;
        let mut rest = scores.similarities.as_slice();
        while !rest.is_empty() {
            let from = self.kept.len();
            let room = self.capacity.saturating_mul(2) - from;
            let (offered, later) = rest.split_at(room.min(rest.len()));
            // Every row is written, and the next over it unless it ranks with the floor or above,
            // so no branch depends on a score.
            let floor = self.floor.map_or(0, |floor| (floor >> NODE_BITS) as u32);
            self.kept.resize(from + offered.len(), 0);
            let free = &mut self.kept[from..];
            let mut taken = 0;
            for (&sim, row) in offered.iter().zip(&mut rows) {
                free[taken] = pack(Candidate {
                    sim,
                    node: node(row),
                });
                taken += usize::from(sim_bits(sim) >= floor);
            }
            self.kept.truncate(from + taken);
            self.settle_when_doubled();
            rest = later;
        }
    }

    #[inline]
    fn settle_when_doubled(&mut self) {
        if self.kept.len() >= self.capacity.saturating_mul(2) {
            self.settle();
        }
    }

    /// Drops what the capacity leaves out, and sets the floor of a full retention.
    fn settle(&mut self) {
        let settled = self.floor.is_some() && self.kept.len() == self.capacity;
        if settled || self.capacity == 0 || self.kept.len() < self.capacity {
            return;
        }
        let last = self.capacity - 1;
        let (_, &mut floor, _) = self.kept.select_nth_unstable_by(last, |a, b| b.cmp(a));
        self.kept.truncate(self.capacity);
        self.floor = Some(floor);
    }

    pub(crate) fn worst_when_full(&mut self) -> Option<Similarity> {
        self.settle();
        self.floor.map(|floor| unpack::<I>(floor).sim)
    }

    pub(crate) fn into_sorted(mut self) -> Vec<Candidate<I>> {
        self.settle();
        self.kept.sort_unstable_by(|a, b| b.cmp(a));
        self.kept.into_iter().map(unpack).collect()
    }

    /// Retention does not require ordering when another precision stage will
    /// rescore these identities and choose the final order.
    pub(crate) fn into_unordered(mut self) -> Vec<Candidate<I>> {
        self.settle();
        self.kept.into_iter().map(unpack).collect()
    }
}

pub(crate) fn lists_to_open(lists: usize, members: usize, k: usize, min_fraction: f32) -> usize {
    use super::stacked::levels::{LIST_OVERSCAN, PARENT_NPROBE_FRACTION};

    if lists == 0 {
        return 0;
    }
    let min_fraction = if min_fraction.is_finite() {
        min_fraction.clamp(0.0, 1.0)
    } else {
        PARENT_NPROBE_FRACTION
    };
    let floor = ((lists as f32 * min_fraction).ceil() as usize).max(1);
    let beam = k.saturating_mul(LIST_OVERSCAN).max(1);
    let requested = ((beam as f64 * lists as f64) / members.max(1) as f64).ceil() as usize;
    requested.max(floor).min(lists).max(1)
}

/// Compose a hierarchical routing request, with exact fallback for exceptional queries.
#[cfg(test)]
pub(crate) fn rank<S: VectorSource, T: VectorElement>(
    level: &StackedIvf<S>,
    query: &VectorQuery<T>,
    params: super::RoutingParams,
) -> (Vec<Candidate<ClusterId>>, StackedSearchStats) {
    let compressed = level.vectors.compressed().is_some();
    let count = level.vectors.num_vectors(query.widened().len());
    let k = if compressed {
        params.k.min(count)
    } else {
        params.k.clamp(1, count.max(1))
    };
    if k == 0 {
        return (Vec::new(), StackedSearchStats::default());
    }
    let policy = SearchPolicy {
        aps: params.aps,
        rerank_factor: params.rerank_factor,
        min_fraction: if compressed {
            params.min_beam_fraction
        } else {
            super::stacked::levels::PARENT_NPROBE_FRACTION
        },
    };
    search(level, query, k, policy, OutputPrecision::Exact)
}

/// Hands `each` every one of `rows`, ascending, with its exact similarity to `query`. Rows held in
/// memory are scored several at a time under L2; others are read a run of consecutive rows at a
/// time.
pub(crate) fn score_exact<S: VectorArena<Elem = f32>, T: VectorElement>(
    source: &S,
    query: &VectorQuery<T>,
    rows: &[ClusterId],
    mut each: impl FnMut(ClusterId, Similarity),
) {
    let vector = query.widened();
    let dim = vector.len();
    if let (Metric::L2, Some(held)) = (query.metric(), source.held()) {
        let scored = |row, distance: f32| each(row, Similarity::new(-distance));
        let from = |row: ClusterId| usize::from(row) * dim;
        match held {
            HeldRows::Values(held) => {
                let rows = rows.iter().map(|&row| (row, &held[from(row)..][..dim]));
                l2_squared_each(vector, rows, scored);
            }
            HeldRows::Bytes(held) => {
                let stride = f32::SIZE_BYTES;
                let row = |row| &held[from(row) * stride..][..dim * stride];
                l2_squared_bytes_each(vector, rows.iter().map(|&at| (at, row(at))), scored);
            }
        }
        return;
    }
    let mut scores = Vec::new();
    for run in rows.chunk_by(|a, b| b.0 == a.0 + 1) {
        let first = usize::from(run[0]);
        source.batch_similarity(
            vector,
            query.metric(),
            query.routing_norm(),
            first..first + run.len(),
            &mut scores,
        );
        for (&row, &score) in run.iter().zip(&scores) {
            each(row, score);
        }
    }
}

/// The `k` of `candidates` that score best exactly, best first.
#[cfg(test)]
pub(crate) fn rerank_exact<S: VectorArena<Elem = f32>, T: VectorElement>(
    source: &S,
    query: &VectorQuery<T>,
    candidates: &[Candidate<ClusterId>],
    k: usize,
) -> Vec<Candidate<ClusterId>> {
    let mut rows: Vec<_> = candidates.iter().map(|c| c.node).collect();
    rows.sort_unstable();
    let mut result = TopCandidates::new(k);
    let offer = |node, sim| result.offer(Candidate { node, sim });
    score_exact(source, query, &rows, offer);
    result.into_sorted()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::schema::Metric;
    use crate::vector::router::source::{EncodingContext, VectorSet, ROUTER_SEED};
    use crate::vector::router::stacked::levels::InMemoryStore;
    use crate::vector::storage::quantized::sign::SignVectors;

    fn lists(best: Option<usize>) -> StackedIvf<InMemoryStore> {
        let mut members = vec![1.0; 40];
        if let Some(best) = best {
            members[best] = 0.0;
        }
        StackedIvf {
            config: Default::default(),
            parent: None,
            offsets: (0..40).map(|i| (i, i + 1)).collect(),
            centroids: InMemoryStore::new((0..40).map(|i| i as f32).collect(), 1),
            vectors: InMemoryStore::new(members, 1),
        }
    }

    proptest::proptest! {
        /// Retention is the head of the descending sort, and the floor its last, after any offer.
        /// Few distinct scores and nodes force ties and repeats.
        #[test]
        fn top_candidates_are_the_head_of_the_descending_sort(
            raw in proptest::collection::vec((0usize..10, 0u32..8), 0..200),
            capacity in 0usize..40,
            ask_every in 1usize..20,
            batched in proptest::bool::ANY,
        ) {
            const SCORES: [f32; 10] = [
                -f32::NAN, f32::NEG_INFINITY, -2.0, -f32::MIN_POSITIVE, -0.0,
                0.0, 1.5, 2.0, f32::INFINITY, f32::NAN,
            ];
            let mut best = TopCandidates::new(capacity);
            let mut offered = Vec::new();
            for offers in raw.chunks(ask_every) {
                let sims = offers.iter().map(|&(score, _)| Similarity::new(SCORES[score]));
                let nodes = offers.iter().map(|&(_, row)| (row as usize % 3, row));
                let candidates = sims.clone().zip(nodes);
                let candidates: Vec<_> =
                    candidates.map(|(sim, node)| Candidate { sim, node }).collect();
                if batched {
                    let scores = ScoreBuffer {
                        first: 5,
                        similarities: sims.collect(),
                        estimates: Vec::new(),
                    };
                    best.offer_batch(&scores, |row| candidates[row as usize - 5].node);
                } else {
                    candidates.iter().for_each(|&candidate| best.offer(candidate));
                }
                offered.extend(candidates);
                offered.sort_by(|a, b| b.cmp(a));
                offered.truncate(capacity);
                let full = capacity > 0 && offered.len() == capacity;
                let worst = offered.last().filter(|_| full).map(|worst| worst.sim);
                let bits = |sim: Option<Similarity>| sim.map(|sim| sim.score().to_bits());
                proptest::prop_assert_eq!(bits(best.worst_when_full()), bits(worst));
            }
            let bits = |candidates: Vec<Candidate<(usize, u32)>>| -> Vec<_> {
                candidates.iter().map(|c| (c.sim.score().to_bits(), c.node)).collect()
            };
            proptest::prop_assert_eq!(bits(best.into_sorted()), bits(offered));
        }
    }

    #[test]
    fn retention_does_not_change_list_request_and_aps_waits_for_full_heap() {
        let level = lists(None);
        let query = VectorQuery::new(Metric::L2, Arc::new(vec![0.0])).unwrap();
        let policy = SearchPolicy {
            aps: false,
            min_fraction: 0.25,
            rerank_factor: 1.0,
        };
        let open = lists_to_open(40, 40, 1, policy.min_fraction);
        let (lists, _) = rank_vectors(
            &level.centroids,
            &query,
            open,
            policy,
            OutputPrecision::Exact,
        );
        assert_eq!(lists.len(), 10);
        for capacity in [1, 4, 40] {
            let (_, stats) = probe_clusters(&level, &query, lists.clone(), capacity, false);
            assert_eq!(stats.lists_scanned, 10);
        }
        for (capacity, expected) in [(1, 6), (4, 9), (40, 10)] {
            let (_, stats) = probe_clusters(&level, &query, lists.clone(), capacity, true);
            assert_eq!(stats.lists_scanned, expected);
        }
        let (empty, stats) = search(&level, &query, 0, policy, OutputPrecision::Exact);
        assert!(empty.is_empty());
        assert_eq!(stats.members_scored, 0);
    }

    #[test]
    fn widening_selection_recovers_a_misranked_list_without_growing_retention() {
        let level = lists(Some(11));
        let query = VectorQuery::new(Metric::L2, Arc::new(vec![0.0])).unwrap();
        let policy = SearchPolicy {
            aps: false,
            min_fraction: 0.25,
            rerank_factor: 1.0,
        };
        let (narrow, _) = search(&level, &query, 1, policy, OutputPrecision::Exact);
        let (wide, _) = search(
            &level,
            &query,
            1,
            SearchPolicy {
                min_fraction: 0.5,
                ..policy
            },
            OutputPrecision::Exact,
        );
        assert_eq!(narrow.len(), 1);
        assert_eq!(wide.len(), 1);
        assert!(wide[0].sim > narrow[0].sim);
        assert_eq!(wide[0].node.0, 11);
    }

    #[test]
    fn mixed_levels_share_query_preparation_and_refine_available_banks() -> crate::Result<()> {
        let dim = 8;
        let context = Arc::new(EncodingContext::new(dim, ROUTER_SEED));
        let encoded = |values: Vec<f32>| -> crate::Result<VectorSet<InMemoryStore>> {
            let raw = InMemoryStore::new(values, dim);
            Ok(VectorSet::Encoded {
                codes: Arc::new(SignVectors::encode(&raw, dim, &context.rotation)?),
                context: context.clone(),
                raw: Some(Arc::new(raw)),
            })
        };
        let raw_members: Vec<f32> = (0..8).flat_map(|i| vec![i as f32 * 0.25; dim]).collect();
        let middle = VectorSet::Raw(Arc::new(InMemoryStore::new(
            [0.125, 0.625, 1.125, 1.625]
                .into_iter()
                .flat_map(|x| vec![x; dim])
                .collect(),
            dim,
        )));
        let level = StackedIvf {
            config: Default::default(),
            parent: Some(Box::new(StackedIvf {
                config: Default::default(),
                parent: None,
                offsets: vec![(0, 2), (2, 4)],
                vectors: middle.clone(),
                centroids: encoded(
                    [0.375, 1.375]
                        .into_iter()
                        .flat_map(|x| vec![x; dim])
                        .collect(),
                )?,
            })),
            offsets: vec![(0, 2), (2, 4), (4, 6), (6, 8)],
            centroids: middle,
            vectors: encoded(raw_members.clone())?,
        };
        let query = VectorQuery::new(Metric::L2, Arc::new(vec![0.8; dim])).unwrap();
        #[cfg(debug_assertions)]
        quant::rotation::debug_reset_apply_count();
        let policy = SearchPolicy {
            aps: false,
            min_fraction: 1.0,
            rerank_factor: 4.0,
        };
        let (actual, stats) = search(&level, &query, 2, policy, OutputPrecision::Exact);
        #[cfg(debug_assertions)]
        assert_eq!(quant::rotation::debug_apply_count(), 1);
        let mut expected: Vec<_> = raw_members
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, raw)| Candidate {
                node: ClusterId::from(i),
                sim: Metric::L2.similarity(query.widened(), raw),
            })
            .collect();
        expected.sort_unstable_by(|a, b| b.cmp(a));
        expected.truncate(2);
        assert_eq!(actual, expected);
        assert_eq!(stats.members_scored, 24); // all initial and refining scores
        assert_eq!(stats.approximate_scored, 10); // two root vectors + eight final members
        assert_eq!(stats.leaf_approximate_scored, 8);
        assert_eq!(stats.leaf_exact_scored, 8);
        assert_eq!(stats.lists_scanned, 6); // two parent lists + four child lists
        let (_, estimated) = search(&level, &query, 2, policy, OutputPrecision::Estimated);
        assert_eq!(estimated.leaf_approximate_scored, 8);
        assert_eq!(
            estimated.leaf_exact_scored, 0,
            "estimated output does not fetch final raw rows"
        );
        let router = super::super::stacked::StackedRouter::new(
            level,
            &crate::schema::VectorOptions::new(dim, Metric::L2),
        )?;
        assert!(router.serialize(&mut Vec::new()).is_err());
        Ok(())
    }
}
