//! Scanning ranked clusters in waves. A wave takes its clusters through one stage at a time, and
//! hints what the stage reads for all of them before it reads any, so it waits for storage about
//! once per stage however many clusters it holds. While the pruning threshold is not made of exact
//! scores, the exact stage takes two steps: the best rows first, then what they leave of the
//! others.

use super::{GlobalSearch, GlobalSource, RankedCluster, Scan};
use crate::collector::SortKeyComputer;
use crate::vector::filter::RoutedDocs;
use crate::vector::search::scan::best_estimates;
use crate::vector::search::scan::keys::RowKeys;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::{VectorElement, VectorStage};
use crate::Result;

/// How many of the `plan` clusters the wave at `index` of `waves` holds. Each wave is twice the
/// size of the one before, the first `ceil(plan / (2^waves - 1))`, and the last takes what is left.
fn wave_len(plan: usize, waves: usize, index: usize) -> usize {
    if index + 1 >= waves {
        return plan;
    }
    let shares = 1usize
        .checked_shl(waves as u32)
        .unwrap_or(0)
        .wrapping_sub(1);
    plan.div_ceil(shares) << index
}

impl<'a, T, S, G> GlobalSearch<'_, 'a, T, S, G>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
    G: RowKeys,
{
    /// Scans `clusters` in `waves` waves, until the budget is spent or the admission rate says the
    /// rest hold too few of the top k. Leaves no candidate behind.
    pub(super) fn scan_in_waves(&mut self, clusters: &[RankedCluster], waves: usize) -> Result<()> {
        // A wave hints each stage as a whole; its scans have nothing left to look ahead for.
        self.shared.ahead = LookAhead::new(0);
        let mut rest = clusters;
        for index in 0..waves {
            let (wave, later) =
                rest.split_at(wave_len(clusters.len(), waves, index).min(rest.len()));
            rest = later;
            for &(i, _) in wave {
                self.measured(i, |search| search.start_scan(i))?;
            }
            self.scan_wave(wave)?;
            self.check_recall();
            if self.shared.recall_reached || self.shared.meter.exhausted() || rest.is_empty() {
                break;
            }
        }
        Ok(())
    }

    /// Takes `clusters` from their row ids to exact scores. Every candidate ends the wave scored
    /// exactly or dropped, so the pruning threshold of the next wave is made of exact scores.
    fn scan_wave(&mut self, clusters: &[RankedCluster]) -> Result<()> {
        self.check_routed(clusters)?;
        self.hint_wave_opening(clusters);
        self.shortlist_wave(clusters)?;
        self.check_shortlists()?;
        self.each_scan(|scan| scan.close_shortlist())?;
        let layers = self.scans().map(|scan| scan.refining_layers().end).max();
        for layer in 1..layers.unwrap_or(1) {
            self.narrow_wave(layer)?;
        }
        self.score_wave()?;
        self.each_scan(|scan| {
            scan.end_wave();
            Ok(())
        })?;
        self.shared.exact_threshold = self.has_threshold();
        Ok(())
    }

    /// Asks the admission rate whether the clusters not opened yet hold too few of the top k to go
    /// on.
    fn check_recall(&mut self) {
        let mut segments = self.segments.iter_mut().flatten();
        let stops_early =
            segments.find(|segment| segment.scan.as_ref().is_some_and(|scan| scan.stops_early()));
        if let Some(segment) = stops_early {
            segment.check_recall(&mut self.shared);
        }
    }

    // --- Stages ---

    /// Checks a filter that runs before scoring over the row ids of all of `clusters`.
    fn check_routed(&mut self, clusters: &[RankedCluster]) -> Result<()> {
        let strategy = self.collector.inputs.prepared.filter_strategy;
        if !strategy.filters_routed_clusters() {
            return Ok(());
        }
        self.hint_whole(|search| {
            for &(i, cluster) in clusters {
                search.vectors[i].prefetch_cluster(cluster.node as usize, true, false);
            }
        });
        let mut routed = Vec::new();
        for i in 0..self.segments.len() {
            if !self.has_source(i, |source| matches!(source, GlobalSource::Router(_))) {
                continue;
            }
            let own: Vec<_> = clusters
                .iter()
                .filter_map(|&(j, cluster)| (i == j).then_some(cluster))
                .collect();
            let docs = self.measured(i, |search| {
                let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
                let segment = &search.inputs[i].reader;
                let vectors = &search.vectors[i];
                let mut docs =
                    RoutedDocs::read(vectors, segment.max_doc(), &own, LookAhead::new(0))?;
                docs.open_filter(search.weight, segment)?;
                Ok(docs)
            })?;
            routed.push((i, docs));
        }
        self.hint_whole(|search| {
            let mut ahead = search.collector.probe_params.prefetch.look_ahead();
            for (_, docs) in &routed {
                docs.prefetch_filter(&mut ahead);
            }
        });
        for (i, docs) in routed {
            self.measured(i, |search| {
                let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
                let (segment, _) = search.segment(i);
                if let GlobalSource::Router(source) = &mut segment.source {
                    source.set_filter(docs.matches(), &segment.segment.reader);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Hints the row ids and layer-0 codes of the clusters the work budget leaves room for. Rows
    /// that are checked by document are read and checked first, and only the codes of those kept
    /// are hinted. A filter checked after quantized scoring needs the row ids of the clusters that
    /// keep candidates; they lie before the codes and take no request of their own.
    fn hint_wave_opening(&mut self, clusters: &[RankedCluster]) {
        self.hint_whole(|search| {
            let (mut opened, mut rows) = (0, 0);
            // Past a cluster whose size is not at hand yet, where the budget ends is not known
            // either: only the sizes of the others are asked for, and the step runs again.
            let mut sized = true;
            for &(i, cluster) in clusters {
                let (segment, shared) = search.segment(i);
                let GlobalSource::Router(source) = &segment.source else {
                    continue;
                };
                if !sized {
                    source.cluster_rows(cluster);
                    continue;
                }
                if shared.meter.exhausted_after(opened, rows) {
                    break;
                }
                let mut reads = source.open_reads();
                reads.doc_ids |= segment
                    .scan
                    .as_ref()
                    .is_some_and(|scan| scan.filters_shortlist());
                reads.prefetch(cluster.node as usize);
                opened += 1;
                if !source.checks_rows() {
                    let size = source.cluster_rows(cluster);
                    sized = size.is_some();
                    rows += size.unwrap_or(0);
                }
            }
        });
        // Gating a cluster keeps its rows, so this step runs once.
        self.hint_once(|search| search.hint_checked_rows(clusters));
    }

    /// Reads and checks the rows of the clusters that check them by document, and hints the codes
    /// of those kept.
    fn hint_checked_rows(&mut self, clusters: &[RankedCluster]) {
        for segment in self.segments.iter_mut().flatten() {
            match (&segment.source, &mut segment.scan) {
                (GlobalSource::Router(source), Some(scan)) if source.checks_rows() => {
                    scan.start_wave_hints()
                }
                _ => {}
            }
        }
        let (mut opened, mut rows) = (0, 0);
        for &(i, cluster) in clusters {
            let (segment, shared) = self.segment(i);
            let (GlobalSource::Router(source), Some(scan)) =
                (&mut segment.source, &mut segment.scan)
            else {
                continue;
            };
            if shared.meter.exhausted_after(opened, rows) {
                break;
            }
            opened += 1;
            if !source.checks_rows() {
                rows += source.cluster_rows(cluster).unwrap_or(0);
            } else if let Some(gated) = source.gate_ahead(cluster) {
                rows += gated.len();
                scan.prefetch(&gated);
            }
        }
        for segment in self.segments.iter_mut().flatten() {
            if let Some(scan) = &mut segment.scan {
                scan.end_wave_hints();
            }
        }
    }

    /// Scores layer 0 of `clusters`, in rank order, until the work budget is spent.
    fn shortlist_wave(&mut self, clusters: &[RankedCluster]) -> Result<()> {
        for &(i, cluster) in clusters {
            if self.shared.meter.exhausted() {
                break;
            }
            self.measured(i, |search| {
                let (segment, shared) = search.segment(i);
                segment.probe(cluster, shared).map(drop)
            })?;
        }
        Ok(())
    }

    /// Checks a filter that runs after quantized scoring over all of the wave's candidates.
    fn check_shortlists(&mut self) -> Result<()> {
        let mut filters = Vec::new();
        self.each_scan(|scan| {
            filters.push(scan.open_late_filter()?);
            Ok(())
        })?;
        self.hint_whole(|search| {
            let mut ahead = search.collector.probe_params.prefetch.look_ahead();
            for opened in filters.iter().flatten() {
                opened.filter.prefetch(&mut ahead);
            }
        });
        let mut filters = filters.into_iter();
        self.each_scan(|scan| {
            if let Some(filter) = filters.next().flatten() {
                scan.apply_late_filter(filter);
            }
            Ok(())
        })
    }

    /// Narrows every candidate's bounds with `layer`.
    fn narrow_wave(&mut self, layer: usize) -> Result<()> {
        self.hint_each_scan(|scan| {
            if scan.refining_layers().contains(&layer) {
                scan.prefetch_narrow(layer)
            }
        });
        self.hint_each_scan_reading(|scan| match scan.refining_layers().contains(&layer) {
            true => scan.prefetch_exact_rows(layer),
            false => Ok(()),
        })?;
        self.each_scan(|scan| match scan.refining_layers().contains(&layer) {
            true => scan.narrow(layer),
            false => Ok(()),
        })
    }

    /// Scores every candidate that still beats the threshold exactly, the likeliest hits first:
    /// they raise the threshold the others are dropped at.
    ///
    /// A threshold of quantized bounds rises far, so what it would drop is not hinted: the best
    /// estimates go first, then every row whose estimate beats the threshold they set, then what
    /// those leave. Each step is one more wait, or two where the documents are not in hand. A
    /// threshold of exact scores rises little. Without any, too few rows are left to reach one.
    fn score_wave(&mut self) -> Result<()> {
        let best_first = !self.shared.exact_threshold && self.has_threshold();
        if best_first {
            for limit in [self.collector.segment_top_n(), usize::MAX] {
                let best = best_estimates(self.scans(), limit);
                self.hint_each_scan(|scan| scan.prefetch_best(&best));
                self.hint_each_scan_reading(|scan| scan.prefetch_best_exact(&best))?;
                self.each_scan(|scan| scan.refine_topk(&best))?;
            }
        }
        self.hint_each_scan(|scan| scan.prefetch_survivors());
        self.hint_each_scan_reading(|scan| scan.prefetch_exact_rows(usize::MAX))?;
        if !best_first {
            self.refine_best()?;
        }
        self.each_scan(|scan| scan.score_shortlist())
    }

    // --- Steps ---

    /// Whether rows are pruned against a threshold.
    fn has_threshold(&self) -> bool {
        self.scans().any(|scan| scan.has_threshold())
    }

    /// Runs `step`, which only hints and may run again with the same outcome, with its hints taken
    /// together. The reads that find what to hint wait together too.
    fn hint_whole(&mut self, mut step: impl FnMut(&mut Self)) {
        let prefetch = self.collector.probe_params.prefetch;
        if prefetch.enabled() {
            prefetch.passes.run(|| step(self));
        }
    }

    /// Runs `step` once, with its hints taken as one batch. It may keep what it reads.
    fn hint_once(&mut self, mut step: impl FnMut(&mut Self)) {
        let prefetch = self.collector.probe_params.prefetch;
        if prefetch.enabled() {
            prefetch.batch.run(|| step(self));
        }
    }

    /// Runs `step`, which only hints, on every scan in turn, with the hints of all of them taken
    /// together.
    fn hint_each_scan(&mut self, mut step: impl FnMut(&mut Scan<'a, T, S, G>)) {
        self.hint_whole(|search| {
            let hinted = search.each_scan(|scan| {
                step(scan);
                Ok(())
            });
            debug_assert!(hinted.is_ok(), "a hint does not fail");
        });
    }

    /// Runs `step`, which reads what earlier hints asked for and hints what follows from it, on
    /// every scan in turn, with the hints of all of them taken as one batch.
    fn hint_each_scan_reading(
        &mut self,
        mut step: impl FnMut(&mut Scan<'a, T, S, G>) -> Result<()>,
    ) -> Result<()> {
        let mut result = Ok(());
        self.hint_once(|search| result = search.each_scan(&mut step));
        result
    }
}

#[cfg(test)]
mod tests {
    use super::wave_len;

    #[test]
    fn waves_double_and_cover_the_plan() {
        for plan in [0, 1, 6, 7, 400, 1500] {
            for waves in 1..6 {
                let mut left = plan;
                let mut sizes = Vec::new();
                for index in 0..waves {
                    let len = wave_len(plan, waves, index).min(left);
                    left -= len;
                    sizes.push(len);
                }
                assert_eq!(left, 0, "{plan} in {waves}: {sizes:?}");
                assert_eq!(sizes[0], plan.div_ceil((1 << waves) - 1));
                if plan >= 400 {
                    let full = &sizes[..waves - 1];
                    assert!(
                        full.windows(2).all(|pair| pair[1] == 2 * pair[0]),
                        "{sizes:?}"
                    );
                }
            }
        }
        assert_eq!(
            [0, 1, 2].map(|index| wave_len(400, 3, index)),
            [58, 116, 400]
        );
    }
}
