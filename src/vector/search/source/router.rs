//! The router cluster source: clusters in the router's order, admitted under the work budget,
//! and the filter.

use std::collections::VecDeque;
use std::sync::Arc;

use common::BitSet;

use crate::vector::distance::Similarity;
use crate::vector::filter::{DocFilter, GatedRows, RowGate};
use crate::vector::router::candidate::Candidate;
use crate::vector::router::{RouterIter, RouterMetrics};
use crate::vector::search::cluster_source::{ClusterRows, ClusterSource};
use crate::vector::search::source::controller::{
    ProbeController, ProbeOutcome, SharedVectorWork, WorkBudget, WorkMeter,
};
use crate::vector::storage::centroids::ClusterIndex;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::VectorStage;
use crate::{DocId, SegmentReader};

// --- Filter and gate ---

// --- Source ---

/// What a router source counted, kept in place while it runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RouterCounters {
    /// Clusters admitted with at least one row.
    pub(crate) postings_row: usize,
    /// Clusters opened that contributed no row: empty, or every row gated out.
    pub(crate) postings_skipped: usize,
    /// Of `postings_skipped`, clusters with no eligible row.
    pub(crate) clusters_skipped_empty: usize,
    /// Rows the gate looked at.
    pub(crate) vectors_visited: usize,
    pub(crate) pruned_filter: usize,
    pub(crate) pruned_dead: usize,
    /// Rows admitted and charged.
    pub(crate) eligible: usize,
}

/// A finished router source's report.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouterReport {
    pub(crate) counters: RouterCounters,
    pub(crate) routing: RouterMetrics,
    pub(crate) probe: ProbeOutcome,
}

/// A cluster's rows after the gate.
#[derive(Default)]
struct GatedCluster {
    cluster: usize,
    /// The router's score of the cluster's centroid.
    centroid: Option<Similarity>,
    /// Rows of the cluster, kept or not.
    rows: usize,
    gated: GatedRows,
    /// Offsets of the kept rows; empty with every row kept.
    offsets: Vec<u32>,
    /// Doc ids of the kept rows, read when the gate or the scan needs them.
    docs: Vec<DocId>,
}

impl GatedCluster {
    /// Number of rows kept.
    fn kept(&self) -> usize {
        if self.gated.all {
            self.rows
        } else {
            self.offsets.len()
        }
    }

    /// The kept rows as the scan takes them. With every row kept they carry doc ids only when
    /// the scan takes every cluster's, `hands_docs`.
    fn rows(&self, hands_docs: bool) -> ClusterRows<'_> {
        ClusterRows {
            cluster: self.cluster,
            rows: 0..self.rows,
            offsets: (!self.gated.all).then_some(&self.offsets[..]),
            docs: (!self.gated.all || hands_docs).then_some(&self.docs[..]),
            centroid: self.centroid,
        }
    }
}

/// Clusters in the router's order, admitted under the work budget and the filter.
pub(crate) struct RouterClusters<'a> {
    index: &'a ClusterIndex,
    reader: &'a VectorIndexReader,
    ranked: RouterIter,
    meter: WorkMeter,
    controller: ProbeController,
    gate: RowGate<'a>,
    rejected_docs: &'a [DocId],
    /// Whether the scan takes every opened cluster's doc ids: on a replicated segment, where a
    /// document may sit in two clusters, to score each document once, and under a keyed search,
    /// to read its rows' keys.
    hands_docs: bool,
    current: GatedCluster,
    /// Clusters gated before their turn, in the order the walk opens them.
    held: VecDeque<GatedCluster>,
    /// Buffers of clusters the walk is past.
    spare: Vec<GatedCluster>,
    counters: RouterCounters,
    visited: BitSet,
    /// Clusters pulled from `ranked`.
    pulled: usize,
    ahead: LookAhead,
    /// One past the last cluster of `ranked` hinted.
    hinted: usize,
    /// One past the last cluster of `ranked` gated before its turn.
    gated: usize,
    /// Whether the scan shortlists clusters from layer 0's band.
    reads_layer0: bool,
}

/// What the scan reads of every cluster it opens, whatever the cluster holds.
#[derive(Clone, Copy)]
pub(crate) struct OpenReads<'a> {
    reader: &'a VectorIndexReader,
    pub(crate) doc_ids: bool,
    layer0: bool,
}

impl OpenReads<'_> {
    /// Hints these reads of `cluster`; returns whether storage started any I/O.
    pub(crate) fn prefetch(&self, cluster: usize) -> bool {
        self.reader
            .prefetch_cluster(cluster, self.doc_ids, self.layer0)
    }
}

impl<'a> RouterClusters<'a> {
    pub(crate) fn from_ranked(
        reader: &'a VectorIndexReader,
        ranked: RouterIter,
        budget: WorkBudget,
        filter: DocFilter,
        segment: &'a SegmentReader,
        shared_work: Option<Arc<dyn SharedVectorWork>>,
    ) -> Self {
        let index = reader.index().expect("IVF segment");
        Self {
            index,
            reader,
            ranked,
            meter: WorkMeter::new(budget, shared_work),
            controller: ProbeController::new(index.num_clusters()),
            gate: RowGate::new(filter, segment.alive_bitset()),
            rejected_docs: &[],
            hands_docs: reader.replicated(),
            current: GatedCluster::default(),
            held: VecDeque::new(),
            spare: Vec::new(),
            counters: RouterCounters::default(),
            visited: BitSet::with_max_value(index.num_clusters() as u32),
            pulled: 0,
            ahead: LookAhead::new(0),
            hinted: 0,
            gated: 0,
            reads_layer0: false,
        }
    }

    /// Hints the clusters `ahead` of the one the walk opens.
    pub(crate) fn with_look_ahead(mut self, ahead: LookAhead) -> Self {
        self.ahead = ahead;
        self
    }

    /// Tells the hints whether the scan shortlists clusters from layer 0's band.
    pub(crate) fn with_layer0_reads(mut self, layer0: bool) -> Self {
        self.reads_layer0 = layer0;
        self
    }

    pub(crate) fn with_rejected_docs(mut self, docs: &'a [DocId]) -> Self {
        self.rejected_docs = docs;
        self
    }

    /// Hands every opened cluster's doc ids to the scan when `keyed`.
    pub(crate) fn with_doc_ids_for(mut self, keyed: bool) -> Self {
        self.hands_docs |= keyed;
        self
    }

    pub(crate) fn replace_ranking(&mut self, ranked: RouterIter) {
        self.ranked = ranked;
        self.pulled = 0;
        self.hinted = 0;
        self.gated = 0;
        self.spare.extend(self.held.drain(..));
    }

    pub(crate) fn exhausted(&self) -> bool {
        self.meter.exhausted()
    }

    /// Prepares this segment for a global search across multiple segments.
    /// The global search supplies clusters in ranked order and enforces the shared budget.
    pub(crate) fn for_global(
        reader: &'a VectorIndexReader,
        budget: WorkBudget,
        filter: DocFilter,
        segment: &'a SegmentReader,
        metrics: RouterMetrics,
    ) -> Self {
        Self::from_ranked(
            reader,
            RouterIter::new(Vec::new(), metrics),
            budget,
            filter,
            segment,
            None,
        )
    }

    pub(crate) fn set_filter(&mut self, filter: DocFilter, segment: &'a SegmentReader) {
        self.gate = RowGate::new(filter, segment.alive_bitset());
    }

    /// The rows `candidate`'s cluster holds, kept or not; `None` when its entry does not read,
    /// which opening the cluster reports.
    pub(crate) fn cluster_rows(&self, candidate: Candidate) -> Option<usize> {
        self.index.cluster_num_rows(candidate.node as usize).ok()
    }

    /// Prepares a cluster chosen by the global router.
    pub(crate) fn probe_global(
        &mut self,
        candidate: Candidate,
    ) -> crate::Result<Option<ClusterRows<'_>>> {
        self.meter.open();
        self.open_cluster(candidate)?;
        if self.current.kept() == 0 {
            self.skip_empty();
            return Ok(None);
        }
        Ok(Some(self.current.rows(self.hands_docs)))
    }

    /// Reads and gates `candidate`, which a later [`Self::probe_global`] opens, and returns its
    /// rows when any is kept. Candidates are gated in the order they are opened.
    pub(crate) fn gate_ahead(&mut self, candidate: Candidate) -> Option<ClusterRows<'_>> {
        let mut next = self.spare.pop().unwrap_or_default();
        // An error here is met again, and reported, when the cluster is opened.
        self.gate_cluster(candidate, &mut next).ok()?;
        self.held.push_back(next);
        let next = self.held.back()?;
        (next.kept() > 0).then(|| next.rows(self.hands_docs))
    }

    /// Makes the cluster of `candidate` the current one and counts what the gate pruned. Its rows
    /// are taken from `held` when they were gated before its turn.
    fn open_cluster(&mut self, candidate: Candidate) -> crate::Result<()> {
        let cluster = candidate.node as usize;
        if let Some(place) = self.held.iter().position(|held| held.cluster == cluster) {
            // Clusters before it were gated for a turn that never came.
            self.spare.extend(self.held.drain(..place));
            if let Some(next) = self.held.pop_front() {
                self.spare.push(std::mem::replace(&mut self.current, next));
            }
        } else {
            let mut current = std::mem::take(&mut self.current);
            self.gate_cluster(candidate, &mut current)?;
            self.current = current;
        }
        self.counters.vectors_visited += self.current.rows;
        self.counters.pruned_filter += self.current.gated.pruned_filter;
        self.counters.pruned_dead += self.current.gated.pruned_dead;
        Ok(())
    }

    /// Reads a cluster's DocIds column when the gate or the scan needs it, before any payload read,
    /// and gates the rows into `into`. A replicated segment reads it for every cluster so the scan
    /// can drop a document's second copy.
    fn gate_cluster(&self, candidate: Candidate, into: &mut GatedCluster) -> crate::Result<()> {
        let cluster = candidate.node as usize;
        into.cluster = cluster;
        into.centroid = Some(candidate.sim);
        into.docs.clear();
        into.rows = if self.needs_doc_ids() {
            // The block lookup that reads the column gives the row count.
            self.reader.read_doc_ids(cluster, &mut into.docs)?;
            into.docs.len()
        } else {
            self.index.cluster_num_rows(cluster)?
        };
        let _routing = enter_vector_stage(VectorStage::Routing);
        into.gated = self
            .gate
            .select(&into.docs, &mut into.offsets, self.rejected_docs);
        if !into.gated.all {
            for (kept, &offset) in into.offsets.iter().enumerate() {
                into.docs[kept] = into.docs[offset as usize];
            }
            into.docs.truncate(into.offsets.len());
        }
        Ok(())
    }

    fn needs_doc_ids(&self) -> bool {
        self.checks_rows() || self.hands_docs
    }

    /// Whether a row may be dropped by its doc id, before its payload is read.
    pub(crate) fn checks_rows(&self) -> bool {
        !self.gate.is_open() || !self.rejected_docs.is_empty()
    }

    /// The reads every opened cluster gets. Rows checked by doc id leave only the DocIds: which
    /// payload is read depends on the check.
    pub(crate) fn open_reads(&self) -> OpenReads<'a> {
        OpenReads {
            reader: self.reader,
            doc_ids: self.needs_doc_ids(),
            layer0: self.reads_layer0 && !self.checks_rows(),
        }
    }

    /// Hints the opening reads of `cluster`, at `position` in the ranking, and of the clusters
    /// ranked after it. The cluster is the one just pulled or one to come.
    fn look_ahead(&mut self, position: usize, cluster: usize) {
        if !self.ahead.enabled() {
            return;
        }
        let reads = self.open_reads();
        let (first, upcoming) = (self.pulled, self.ranked.upcoming());
        let limit = self.meter.clusters_after_next();
        self.ahead.advance(
            &mut self.hinted,
            position,
            first + upcoming.len(),
            limit.saturating_sub(position.saturating_sub(first)),
            |item| {
                reads.prefetch(if item == position {
                    cluster
                } else {
                    upcoming[item - first].node.into()
                })
            },
        );
    }

    /// Counts an opened cluster that contributes no rows.
    fn skip_empty(&mut self) {
        self.counters.postings_skipped += 1;
        self.counters.clusters_skipped_empty += 1;
    }

    /// Ends the walk and reports what it counted.
    pub(crate) fn finish(self) -> RouterReport {
        RouterReport {
            counters: self.counters,
            routing: self.ranked.metrics(),
            probe: self.controller.finish(&self.meter),
        }
    }
}

impl ClusterSource for RouterClusters<'_> {
    fn work_meter(&mut self) -> &mut WorkMeter {
        &mut self.meter
    }

    fn next(&mut self) -> crate::Result<Option<ClusterRows<'_>>> {
        loop {
            let next = {
                let _routing = enter_vector_stage(VectorStage::Routing);
                self.ranked.next()
            };
            let Some(candidate) = next else {
                return Ok(None);
            };
            self.pulled += 1;
            if !self.visited.insert(candidate.node) {
                continue;
            }
            if !self.controller.admit(&self.meter) {
                return Ok(None);
            }
            self.look_ahead(self.pulled - 1, candidate.node as usize);

            self.meter.open();
            self.open_cluster(candidate)?;
            if self.current.kept() == 0 {
                self.skip_empty();
                continue;
            }
            return Ok(Some(self.current.rows(self.hands_docs)));
        }
    }

    /// Only rows that are checked are gated ahead: the payload of the others is hinted with the
    /// DocIds.
    fn peek(&mut self, ahead: usize) -> Option<ClusterRows<'_>> {
        if !self.checks_rows() {
            return None;
        }
        let mut kept = self.held.iter().filter(|held| held.kept() > 0).count();
        let mut rows = self.held.iter().map(GatedCluster::kept).sum();
        while kept <= ahead {
            if self.meter.exhausted_after(self.held.len(), rows) {
                return None;
            }
            let position = self.gated.max(self.pulled);
            let place = position - self.pulled;
            let Candidate { sim, node } = *self.ranked.upcoming().get(place)?;
            let candidate = Candidate { sim, node: node.0 };
            self.gated = position + 1;
            if !self.visited.contains(candidate.node) {
                self.look_ahead(position, candidate.node as usize);
                let gated = self.gate_ahead(candidate).map_or(0, |rows| rows.len());
                rows += gated;
                kept += usize::from(gated > 0);
            }
        }
        self.held
            .iter()
            .filter(|held| held.kept() > 0)
            .nth(ahead)
            .map(|held| held.rows(self.hands_docs))
    }

    fn admitted(&mut self, rows: usize) -> crate::Result<()> {
        self.meter.rows(rows);
        self.counters.eligible += rows;
        self.counters.postings_row += 1;
        Ok(())
    }
}
