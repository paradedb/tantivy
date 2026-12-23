use std::collections::BinaryHeap;
use std::ops::Range;

use super::levels::{ClusterId, StackedIvf, StackedSearchStats};
use crate::vector::router::arena::VectorArena;
use crate::vector::router::candidate::Candidate;
use crate::vector::router::scoring::{
    initial_row_bytes, prefetch_initial, score_initial, RouterQueries,
};
use crate::vector::router::search::{
    contiguous_runs, lists_to_open, rerank_exact, OutputPrecision, ScoreBuffer, SearchPolicy,
    TopCandidates,
};
use crate::vector::router::source::VectorSource;
use crate::vector::search::prepared::VectorQuery;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::telemetry::{enter_vector_stage, measure, StageTotals};
use crate::vector::{VectorElement, VectorStage};

/// Views one segment's stack or several segments' stacks as one logical router.
/// Construction controls the layer sources and where their work is recorded.
pub(crate) enum StackedRouting<'a, S> {
    Segment(&'a StackedIvf<S>),
    Global {
        indexes: Vec<Option<&'a StackedIvf<S>>>,
        partitions: &'a [Option<&'a [f32]>],
        totals: &'a mut [StageTotals],
        on_segment: &'a mut dyn FnMut(usize),
    },
}

/// A level's lists in descending `Candidate` order, produced as the walk takes them.
///
/// The sequence equals a stable descending sort of the same candidates; lists after an early stop,
/// beyond those already looked at, are never ordered.
struct ListOrder {
    ordered: Vec<Candidate<(usize, u32)>>,
    rest: BinaryHeap<Candidate<(usize, u32)>>,
}

impl ListOrder {
    fn new(lists: Vec<Candidate<(usize, u32)>>) -> Self {
        Self {
            ordered: Vec::new(),
            rest: BinaryHeap::from(lists),
        }
    }

    fn len(&self) -> usize {
        self.ordered.len() + self.rest.len()
    }

    /// The list at `position`, ordering the lists up to it.
    fn at(&mut self, position: usize) -> Candidate<(usize, u32)> {
        while self.ordered.len() <= position {
            let list = self.rest.pop().expect("a position within the order");
            self.ordered.push(list);
        }
        self.ordered[position]
    }
}

/// Selects exact leaf output; approximate leaves always pass through bounded refinement.
pub(crate) trait RoutingOutput {
    fn record(&mut self, candidate: Candidate<(usize, u32)>);
    fn finish(self, best: TopCandidates<(usize, u32)>) -> Vec<Candidate<(usize, u32)>>;
}

pub(crate) struct TopK;

impl RoutingOutput for TopK {
    fn record(&mut self, _candidate: Candidate<(usize, u32)>) {}

    fn finish(self, best: TopCandidates<(usize, u32)>) -> Vec<Candidate<(usize, u32)>> {
        best.into_sorted()
    }
}

#[derive(Default)]
pub(crate) struct AllScored(Vec<Candidate<(usize, u32)>>);

impl RoutingOutput for AllScored {
    fn record(&mut self, candidate: Candidate<(usize, u32)>) {
        self.0.push(candidate);
    }

    fn finish(self, _best: TopCandidates<(usize, u32)>) -> Vec<Candidate<(usize, u32)>> {
        self.0
    }
}

pub(crate) struct StackedRanking {
    pub(crate) candidates: Vec<Candidate<(usize, u32)>>,
    pub(crate) stats: Vec<StackedSearchStats>,
}

/// A partition adds one coarse centroid above a segment's stored search tree.
enum RoutingLayer<'a, S> {
    Stored(&'a StackedIvf<S>),
    Partition {
        centroid: &'a [f32],
        child: &'a StackedIvf<S>,
        child_level: usize,
    },
}

impl<S: VectorSource> RoutingLayer<'_, S> {
    fn sizes(&self) -> (usize, usize) {
        match self {
            Self::Stored(index) => (
                index.nlist(),
                index.offsets.iter().map(|&(a, b)| (b - a) as usize).sum(),
            ),
            Self::Partition { child, .. } => (1, child.nlist()),
        }
    }

    fn centroids(&self) -> Option<&S> {
        match self {
            Self::Stored(index) => Some(&index.centroids),
            Self::Partition { .. } => None,
        }
    }

    fn members(&self) -> &S {
        match self {
            Self::Stored(index) => &index.vectors,
            Self::Partition { child, .. } => &child.centroids,
        }
    }

    fn score_centroids<T: VectorElement>(
        &self,
        query: &VectorQuery<T>,
        queries: &mut RouterQueries,
        out: &mut ScoreBuffer<ClusterId>,
    ) -> bool {
        match self {
            Self::Stored(index) => {
                score_initial(&index.centroids, query, queries, 0..index.nlist(), out)
            }
            Self::Partition { centroid, .. } => {
                out.candidates.clear();
                out.candidates.push(Candidate {
                    sim: query.metric().similarity_with_query_norm(
                        query.widened(),
                        centroid,
                        query.routing_norm(),
                    ),
                    node: ClusterId(0),
                });
                false
            }
        }
    }

    /// Hints the rows [`Self::score_centroids`] reads.
    fn prefetch_centroids(&self, dim: usize) -> bool {
        self.centroids()
            .is_some_and(|centroids| prefetch_initial(centroids, dim, 0..self.sizes().0))
    }

    fn member_rows(&self, list: u32) -> Range<usize> {
        match self {
            Self::Stored(index) => {
                let (start, end) = index.offsets[list as usize];
                start as usize..end as usize
            }
            Self::Partition { child, .. } => 0..child.nlist(),
        }
    }

    /// The members of its largest list.
    fn largest_list(&self) -> usize {
        match self {
            Self::Stored(index) => index
                .offsets
                .iter()
                .map(|&(start, end)| (end - start) as usize)
                .max()
                .unwrap_or(0),
            Self::Partition { child, .. } => child.nlist(),
        }
    }

    fn score_members<T: VectorElement>(
        &self,
        list: u32,
        query: &VectorQuery<T>,
        queries: &mut RouterQueries,
        out: &mut ScoreBuffer<ClusterId>,
    ) -> bool {
        score_initial(self.members(), query, queries, self.member_rows(list), out)
    }

    /// The bytes [`Self::score_members`] reads for the members of cluster `list`.
    fn member_bytes(&self, list: u32, dim: usize) -> usize {
        self.member_rows(list).len() * initial_row_bytes(self.members(), dim)
    }

    /// Hints the rows [`Self::score_members`] reads.
    fn prefetch_members(&self, list: u32, dim: usize) -> bool {
        prefetch_initial(self.members(), dim, self.member_rows(list))
    }

    fn child_level(&self, level: usize) -> Option<usize> {
        match self {
            Self::Stored(_) => level.checked_sub(1),
            Self::Partition { child_level, .. } => Some(*child_level),
        }
    }
}

impl<'a, S: VectorSource> StackedRouting<'a, S> {
    fn levels(&self) -> Vec<Vec<Option<RoutingLayer<'a, S>>>> {
        let (indexes, partitions) = match self {
            Self::Segment(index) => (vec![Some(*index)], &[][..]),
            Self::Global {
                indexes,
                partitions,
                ..
            } => (indexes.clone(), *partitions),
        };
        let mut stacks: Vec<Vec<_>> = indexes
            .into_iter()
            .map(|mut index| {
                let mut levels = Vec::new();
                while let Some(current) = index {
                    levels.push(Some(RoutingLayer::Stored(current)));
                    index = current.parent.as_deref();
                }
                levels
            })
            .collect();
        let depth = stacks.iter().map(Vec::len).max().unwrap_or(0);
        for (stack, centroid) in stacks.iter_mut().zip(partitions) {
            if let (Some(Some(RoutingLayer::Stored(child))), Some(centroid)) =
                (stack.last(), centroid)
            {
                let child = *child;
                let child_level = stack.len() - 1;
                stack.resize_with(depth, || None);
                stack.push(Some(RoutingLayer::Partition {
                    centroid,
                    child,
                    child_level,
                }));
            }
        }
        stacks
    }

    fn measure<R>(&mut self, segment: usize, op: impl FnOnce() -> R) -> R {
        match self {
            Self::Segment(_) => op(),
            Self::Global {
                totals, on_segment, ..
            } => {
                let (result, measured) = measure(|| {
                    let _stage = enter_vector_stage(VectorStage::Routing);
                    op()
                });
                totals[segment].append(&measured);
                on_segment(segment);
                result
            }
        }
    }

    /// Refines only retained identities, grouped by segment and contiguous row runs.
    /// Banks without raw rows keep their estimates until the final routing level.
    #[allow(clippy::too_many_arguments)]
    fn refine<T: VectorElement>(
        &mut self,
        query: &VectorQuery<T>,
        retained: TopCandidates<(usize, u32)>,
        k: usize,
        sources: &[Option<&S>],
        stats: &mut [StackedSearchStats],
        leaf: bool,
        ahead: &mut LookAhead,
    ) -> TopCandidates<(usize, u32)> {
        let mut selected = retained.into_unordered();
        selected.sort_unstable_by_key(|c| c.node);
        let mut best = TopCandidates::new(k);
        // Every run is read, so the hints cross from one segment's runs into the next one's.
        let mut runs = Vec::new();
        let mut segments = Vec::new();
        for group in selected.chunk_by(|a, b| a.node.0 == b.node.0) {
            let segment = group[0].node.0;
            let raw = sources[segment]
                .filter(|source| source.compressed().is_some())
                .and_then(VectorSource::raw);
            if let Some(raw) = raw {
                let first = runs.len();
                runs.extend(contiguous_runs(group.iter().map(|c| c.node.1)));
                segments.push((segment, raw, first..runs.len()));
            } else {
                for &candidate in group {
                    best.offer(candidate);
                }
            }
        }
        let dim = query.widened().len();
        let mut hinted = 0;
        for (segment, raw, own) in &segments {
            let exact = self.measure(*segment, || {
                rerank_exact(*raw, query, &runs[own.clone()], |at| {
                    ahead.advance(
                        &mut hinted,
                        own.start + at,
                        runs.len(),
                        usize::MAX,
                        |next| {
                            let owner = segments.partition_point(|(_, _, own)| own.end <= next);
                            segments[owner].1.prefetch_rows(dim, runs[next].clone())
                        },
                    )
                })
            });
            stats[*segment].members_scored += exact.len();
            if leaf {
                stats[*segment].leaf_exact_scored += exact.len();
            }
            for candidate in exact {
                best.offer(Candidate {
                    sim: candidate.sim,
                    node: (*segment, candidate.node.0),
                });
            }
        }
        best
    }

    /// Descends shared layers, retaining one population across segments before refinement.
    ///
    /// `ahead` hints what each step reads next: the roots, a level's ranked lists as far as the
    /// early stop is certain to let them be scanned, and the rows of a refinement. When it hints
    /// whole steps, it also hints ranked clusters past that point, up to a bound on their bytes.
    pub(crate) fn search<T: VectorElement>(
        mut self,
        query: &VectorQuery<T>,
        k: usize,
        policy: SearchPolicy,
        precision: OutputPrecision,
        mut output: impl RoutingOutput,
        mut ahead: LookAhead,
    ) -> StackedRanking {
        let dim = query.widened().len();
        let levels = self.levels();
        let mut stats = vec![StackedSearchStats::default(); levels.len()];
        if k == 0 {
            return StackedRanking {
                candidates: Vec::new(),
                stats,
            };
        }
        let has_compressed = levels.iter().flatten().flatten().any(|layer| {
            layer.members().compressed().is_some()
                || layer
                    .centroids()
                    .is_some_and(|source| source.compressed().is_some())
        });
        if has_compressed
            && (!query.routing_norm().is_finite() || query.widened().iter().any(|x| !x.is_finite()))
        {
            let mut best = TopCandidates::new(k);
            for (segment, stack) in levels.iter().enumerate() {
                let Some(Some(layer)) = stack.first() else {
                    continue;
                };
                let raw = layer
                    .members()
                    .raw()
                    .expect("final routing requires raw rows");
                let count = VectorArena::num_vectors(raw, query.widened().len());
                let mut scores = Vec::new();
                self.measure(segment, || {
                    raw.batch_similarity(
                        query.widened(),
                        query.metric(),
                        query.routing_norm(),
                        0..count,
                        &mut scores,
                    )
                });
                stats[segment].members_scored = count;
                stats[segment].leaf_exact_scored = count;
                for (node, sim) in scores.into_iter().enumerate() {
                    best.offer(Candidate {
                        sim,
                        node: (segment, node as u32),
                    });
                }
            }
            return StackedRanking {
                candidates: best.into_sorted(),
                stats,
            };
        }
        let depth = levels.iter().map(Vec::len).max().unwrap_or(0);
        let partition_level = levels
            .iter()
            .any(|stack| matches!(stack.last(), Some(Some(RoutingLayer::Partition { .. }))))
            .then(|| depth - 1);
        let mut open = Vec::with_capacity(depth);
        let mut requested = k;
        let mut partition_beam = 0;
        for level in 0..depth {
            let layers: Vec<_> = levels
                .iter()
                .filter_map(|stack| stack.get(level).and_then(Option::as_ref))
                .collect();
            if partition_level == Some(level) {
                requested = layers
                    .iter()
                    .filter_map(|layer| layer.child_level(level))
                    .map(|child| open[child])
                    .fold(0usize, usize::saturating_add);
                partition_beam = requested;
            }
            let (lists, members) = layers
                .iter()
                .map(|layer| layer.sizes())
                .fold((0, 0), |(a, b), (c, d)| (a + c, b + d));
            requested = lists_to_open(lists, members, requested, policy.min_fraction);
            open.push(requested);
        }
        let mut pending = vec![Vec::new(); partition_level.unwrap_or(0)];
        let mut candidates = Vec::new();
        let mut buffer = ScoreBuffer::default();
        let mut queries = RouterQueries::default();
        for level in (0..depth).rev() {
            if let Some(direct) = pending.get_mut(level) {
                candidates.append(direct);
            }
            let roots: Vec<_> = levels
                .iter()
                .map(|stack| {
                    (stack.len() == level + 1)
                        .then(|| stack[level].as_ref())
                        .flatten()
                })
                .collect();
            let rooted: Vec<_> = roots
                .iter()
                .enumerate()
                .filter_map(|(i, layer)| layer.map(|l| (i, l)))
                .collect();
            let mut hinted = 0;
            for (at, &(segment, layer)) in rooted.iter().enumerate() {
                let approximate = self.measure(segment, || {
                    ahead.advance(&mut hinted, at, rooted.len(), usize::MAX, |next| {
                        rooted[next].1.prefetch_centroids(dim)
                    });
                    layer.score_centroids(query, &mut queries, &mut buffer)
                });
                let count = buffer.candidates.len();
                stats[segment].members_scored += count;
                if approximate {
                    stats[segment].approximate_scored += count;
                }
                candidates.extend(buffer.candidates.drain(..).map(|c| Candidate {
                    sim: c.sim,
                    node: (segment, c.node.0),
                }));
            }
            let centroid_sources: Vec<_> = roots
                .iter()
                .map(|layer| layer.and_then(RoutingLayer::centroids))
                .collect();
            let root_refinement = centroid_sources
                .iter()
                .flatten()
                .any(|source| source.compressed().is_some() && source.raw().is_some());
            let capacity = padded_capacity(
                open[level],
                candidates.len(),
                root_refinement,
                policy.rerank_factor,
            );
            let mut retained = TopCandidates::new(capacity);
            for candidate in candidates.drain(..) {
                retained.offer(candidate);
            }
            let ranked = if root_refinement {
                self.refine(
                    query,
                    retained,
                    open[level],
                    &centroid_sources,
                    &mut stats,
                    false,
                    &mut ahead,
                )
            } else {
                retained
            };
            let mut lists = ListOrder::new(ranked.into_unordered());
            let requested = if partition_level == Some(level) {
                partition_beam
            } else if level == 0 {
                k
            } else {
                open[level - 1]
            }
            .max(1);
            let sources: Vec<_> = levels
                .iter()
                .map(|stack| {
                    stack
                        .get(level)
                        .and_then(Option::as_ref)
                        .map(RoutingLayer::members)
                })
                .collect();
            let refine = (level > 0 || precision == OutputPrecision::Exact)
                && sources
                    .iter()
                    .flatten()
                    .any(|source| source.compressed().is_some() && source.raw().is_some());
            let members = levels
                .iter()
                .filter_map(|stack| stack.get(level).and_then(Option::as_ref))
                .map(|layer| layer.sizes().1)
                .sum();
            let capacity = padded_capacity(requested, members, refine, policy.rerank_factor);
            let mut probe = super::aps::open();
            let mut best = TopCandidates::new(capacity);
            let layer_of = |segment: usize| levels[segment][level].as_ref().unwrap();
            let largest_list = levels
                .iter()
                .filter_map(|stack| stack.get(level).and_then(Option::as_ref))
                .map(RoutingLayer::largest_list)
                .max()
                .unwrap_or(0)
                .max(1);
            let mut hinted = 0;
            // The bytes a whole step may ask for past what the walk is certain to read. Policy
            // constant: as many as the centroids this level refines, which are read wherever the
            // walk ends, or as many as the steps before asked for, so a longer walk waits a
            // logarithmic number of times.
            let refined_bytes = match refine {
                true => capacity * dim * std::mem::size_of::<f32>(),
                false => 0,
            };
            let mut hinted_bytes = 0;
            for at in 0..lists.len() {
                let (segment, list) = lists.at(at).node;
                let certain = if policy.aps {
                    probe.certain((capacity - best.len()).div_ceil(largest_list))
                } else {
                    usize::MAX
                };
                let limit = if ahead.whole_steps() && at >= hinted {
                    let certain = at.saturating_add(certain);
                    let allowed = refined_bytes.max(hinted_bytes);
                    let (mut end, mut bytes) = (at, 0);
                    while end < lists.len() && (end < certain || bytes < allowed) {
                        let (segment, list) = lists.at(end).node;
                        bytes += layer_of(segment).member_bytes(list, dim);
                        end += 1;
                    }
                    hinted_bytes += bytes;
                    end - at - 1
                } else {
                    certain - 1
                };
                let approximate = self.measure(segment, || {
                    ahead.advance(&mut hinted, at, lists.len(), limit, |next| {
                        let (segment, list) = lists.at(next).node;
                        layer_of(segment).prefetch_members(list, dim)
                    });
                    layer_of(segment).score_members(list, query, &mut queries, &mut buffer)
                });
                let scanned = buffer.candidates.len();
                stats[segment].lists_scanned += 1;
                stats[segment].members_scored += scanned;
                if approximate {
                    stats[segment].approximate_scored += scanned;
                }
                if level == 0 {
                    stats[segment].leaf_members_scored += scanned;
                    if approximate {
                        stats[segment].leaf_approximate_scored += scanned;
                    } else {
                        stats[segment].leaf_exact_scored += scanned;
                    }
                }
                for candidate in buffer.candidates.drain(..) {
                    let candidate = Candidate {
                        sim: candidate.sim,
                        node: (segment, candidate.node.0),
                    };
                    best.offer(candidate);
                    if level == 0 && !refine {
                        output.record(candidate);
                    }
                }
                if policy.aps && probe.observe(best.worst_when_full()) {
                    break;
                }
            }
            if refine {
                best = self.refine(
                    query,
                    best,
                    requested,
                    &sources,
                    &mut stats,
                    level == 0,
                    &mut ahead,
                );
            }
            if level == 0 {
                return StackedRanking {
                    candidates: if refine {
                        best.into_sorted()
                    } else {
                        output.finish(best)
                    },
                    stats,
                };
            }
            candidates = best.into_sorted();
            if partition_level == Some(level) {
                for candidate in candidates.drain(..) {
                    let child_level = levels[candidate.node.0][level]
                        .as_ref()
                        .unwrap()
                        .child_level(level)
                        .unwrap();
                    pending[child_level].push(candidate);
                }
            }
        }
        StackedRanking {
            candidates: output.finish(TopCandidates::new(0)),
            stats,
        }
    }
}

fn padded_capacity(k: usize, available: usize, refine: bool, factor: f32) -> usize {
    let requested = k.min(available);
    let factor = if refine { factor.max(1.0) } else { 1.0 };
    ((requested as f64 * f64::from(factor)).ceil() as usize)
        .max(requested)
        .min(available)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::vector::distance::Similarity;

    fn candidates(raw: Vec<(u8, usize, u32)>) -> Vec<Candidate<(usize, u32)>> {
        raw.into_iter()
            .map(|(sim, segment, list)| Candidate {
                sim: Similarity::new(f32::from(sim) - 3.0),
                node: (segment, list),
            })
            .collect()
    }

    fn walked(mut order: ListOrder) -> Vec<Candidate<(usize, u32)>> {
        (0..order.len())
            .map(|position| order.at(position))
            .collect()
    }

    proptest! {
        /// Few distinct scores and nodes force ties and repeats.
        #[test]
        fn list_order_pops_the_stable_descending_sort(
            raw in proptest::collection::vec((0u8..6, 0usize..3, 0u32..8), 0..200),
            capacity in 0usize..220,
        ) {
            let lists = candidates(raw);
            let mut sorted = lists.clone();
            sorted.sort_by(|a, b| b.cmp(a));
            prop_assert_eq!(walked(ListOrder::new(lists.clone())), sorted);

            let mut sorted_retained = TopCandidates::new(capacity);
            let mut popped_retained = TopCandidates::new(capacity);
            for &candidate in &lists {
                sorted_retained.offer(candidate);
                popped_retained.offer(candidate);
            }
            prop_assert_eq!(
                walked(ListOrder::new(popped_retained.into_unordered())),
                sorted_retained.into_sorted()
            );
        }
    }
}
