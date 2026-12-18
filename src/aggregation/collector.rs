use std::sync::Arc;

use super::agg_req::Aggregations;
use super::agg_result::AggregationResults;
use super::buffered_sub_aggs::LowCardBufferedSubAggs;
use super::intermediate_agg_result::IntermediateAggregationResults;
use super::segment_agg_result::SegmentAggregationCollector;
use super::{AggContextParams, CountProgress};
// group buffering strategy is chosen explicitly by callers; no need to hash-group on the fly.
use crate::aggregation::agg_data::{
    build_aggregations_data_from_req, build_segment_agg_collectors,
    validate_doc_visibility_support, AggregationsSegmentCtx,
};
use crate::collector::{Collector, SegmentCollector};
use crate::index::SegmentReader;
use crate::{DocId, SegmentOrdinal, TantivyError};

/// The default max bucket count, before the aggregation fails.
pub const DEFAULT_BUCKET_LIMIT: u32 = 65000;

/// The default memory limit in bytes before the aggregation fails. 500MB
pub const DEFAULT_MEMORY_LIMIT: u64 = 500_000_000;

/// Collector for aggregations.
///
/// The collector collects all aggregations by the underlying aggregation request.
pub struct AggregationCollector {
    agg: Aggregations,
    context: AggContextParams,
}

impl AggregationCollector {
    /// Create collector from aggregation request.
    ///
    /// Aggregation fails when the limits in `AggregationLimits` is exceeded. (memory limit and
    /// bucket limit)
    pub fn from_aggs(agg: Aggregations, context: AggContextParams) -> Self {
        let context = context.tracking_counts_of(&agg);
        Self { agg, context }
    }

    /// What the row counts of the request have collected. `None` for a request the
    /// collector does not track, see [`CountProgress`].
    pub fn count_progress(&self) -> Option<&Arc<CountProgress>> {
        self.context.count_progress.as_ref()
    }
}

/// Collector for distributed aggregations.
///
/// The collector collects all aggregations by the underlying aggregation request.
///
/// # Purpose
/// AggregationCollector returns `IntermediateAggregationResults` and not the final
/// `AggregationResults`, so that results from different indices can be merged and then converted
/// into the final `AggregationResults` via the `into_final_result()` method.
pub struct DistributedAggregationCollector {
    agg: Aggregations,
    context: AggContextParams,
}

impl DistributedAggregationCollector {
    /// Create collector from aggregation request.
    ///
    /// Aggregation fails when the limits in `AggregationLimits` is exceeded. (memory limit and
    /// bucket limit)
    pub fn from_aggs(agg: Aggregations, context: AggContextParams) -> Self {
        let context = context.tracking_counts_of(&agg);
        Self { agg, context }
    }

    /// What the row counts of the request have collected. `None` for a request the
    /// collector does not track, see [`CountProgress`].
    pub fn count_progress(&self) -> Option<&Arc<CountProgress>> {
        self.context.count_progress.as_ref()
    }
}

fn supports_bitmap_collection(agg: &Aggregations) -> bool {
    let count_filter = super::bucket::FilterAggregation::new("*".to_string());
    agg.values().all(|agg| {
        use super::agg_req::AggregationVariants;
        let counts_every_document = match &agg.agg {
            AggregationVariants::Filter(filter) => filter == &count_filter,
            AggregationVariants::RowCount(_) => true,
            _ => false,
        };
        counts_every_document && agg.sub_aggregation.is_empty()
    })
}

impl Collector for DistributedAggregationCollector {
    type Fruit = IntermediateAggregationResults;

    type Child = AggregationSegmentCollector;

    fn for_segment(
        &self,
        segment_local_id: crate::SegmentOrdinal,
        reader: &crate::SegmentReader,
    ) -> crate::Result<Self::Child> {
        AggregationSegmentCollector::from_agg_req_and_reader(
            &self.agg,
            reader,
            segment_local_id,
            &self.context,
        )
    }

    fn requires_scoring(&self) -> bool {
        false
    }

    fn supports_bitmap_collection(&self) -> bool {
        supports_bitmap_collection(&self.agg)
    }

    fn merge_fruits(
        &self,
        segment_fruits: Vec<<Self::Child as SegmentCollector>::Fruit>,
    ) -> crate::Result<Self::Fruit> {
        merge_fruits(segment_fruits)
    }
}

impl Collector for AggregationCollector {
    type Fruit = AggregationResults;

    type Child = AggregationSegmentCollector;

    fn for_segment(
        &self,
        segment_local_id: crate::SegmentOrdinal,
        reader: &crate::SegmentReader,
    ) -> crate::Result<Self::Child> {
        AggregationSegmentCollector::from_agg_req_and_reader(
            &self.agg,
            reader,
            segment_local_id,
            &self.context,
        )
    }

    fn requires_scoring(&self) -> bool {
        false
    }

    fn supports_bitmap_collection(&self) -> bool {
        supports_bitmap_collection(&self.agg)
    }

    fn merge_fruits(
        &self,
        segment_fruits: Vec<<Self::Child as SegmentCollector>::Fruit>,
    ) -> crate::Result<Self::Fruit> {
        let res = merge_fruits(segment_fruits)?;
        res.into_final_result(self.agg.clone(), self.context.limits.clone())
    }
}

fn merge_fruits(
    mut segment_fruits: Vec<crate::Result<IntermediateAggregationResults>>,
) -> crate::Result<IntermediateAggregationResults> {
    if let Some(fruit) = segment_fruits.pop() {
        let mut fruit = fruit?;
        for next_fruit in segment_fruits {
            fruit.merge_fruits(next_fruit?)?;
        }
        Ok(fruit)
    } else {
        Ok(IntermediateAggregationResults::default())
    }
}

/// Documents an [`AggregationSegmentCollector`] collects between two reports to
/// [`super::CountProgress`].
const REPORT_COUNTS_EVERY: usize = 1024;

/// `AggregationSegmentCollector` does the aggregation collection on a segment.
pub struct AggregationSegmentCollector {
    aggs_with_accessor: AggregationsSegmentCtx,
    agg_collector: LowCardBufferedSubAggs,
    error: Option<TantivyError>,
    supports_bitmap_collection: bool,
    /// `None` for a request without a count progress.
    count_reporter: Option<CountReporter>,
}

/// Adds what the counts of a request collect in one segment to its [`CountProgress`].
struct CountReporter {
    progress: Arc<CountProgress>,
    /// Each count as of the last report.
    reported: Vec<u64>,
    /// Scratch space for the counts of a report.
    counts: Vec<u64>,
    unreported_docs: usize,
}

impl CountReporter {
    fn new(progress: Arc<CountProgress>) -> Self {
        Self {
            progress,
            reported: Vec::new(),
            counts: Vec::new(),
            unreported_docs: 0,
        }
    }

    /// Reports once enough documents were collected since the last report: a report
    /// walks the collectors, so it is not made for every block.
    fn collected(&mut self, docs: usize, collector: &dyn SegmentAggregationCollector) {
        self.unreported_docs += docs;
        if self.unreported_docs >= REPORT_COUNTS_EVERY {
            self.report(collector);
        }
    }

    /// Adds what the counts of `collector` have collected since the last report.
    fn report(&mut self, collector: &dyn SegmentAggregationCollector) {
        self.unreported_docs = 0;
        self.counts.clear();
        let counted = collector.collected_counts(Some(0), &mut self.counts);
        debug_assert!(
            counted,
            "a request with a count progress holds only filters and row counts"
        );
        if !counted {
            return;
        }
        self.reported.resize(self.counts.len(), 0);
        for (count, (collected, reported)) in self.counts.iter().zip(&mut self.reported).enumerate()
        {
            if collected > reported {
                self.progress.add(count, collected - *reported);
                *reported = *collected;
            }
        }
    }
}

impl AggregationSegmentCollector {
    /// Creates an `AggregationSegmentCollector from` an [`Aggregations`] request and a segment
    /// reader. Also includes validation, e.g. checking field types and existence.
    pub fn from_agg_req_and_reader(
        agg: &Aggregations,
        reader: &SegmentReader,
        segment_ordinal: SegmentOrdinal,
        context: &AggContextParams,
    ) -> crate::Result<Self> {
        let supports_bitmap_collection = supports_bitmap_collection(agg);
        let mut ordinary_reader;
        let reader = if supports_bitmap_collection {
            reader
        } else {
            ordinary_reader = reader.clone();
            ordinary_reader.bitmap_postings_enabled = false;
            &ordinary_reader
        };
        let agg_tree = build_aggregations_data_from_req(agg, reader, segment_ordinal, context)?;
        let mut agg_data = AggregationsSegmentCtx::new_for_segment(context.clone(), reader);
        if agg_data.doc_visibility.is_some() {
            validate_doc_visibility_support(&agg_tree)?;
        }
        let mut result =
            LowCardBufferedSubAggs::new(build_segment_agg_collectors(&mut agg_data, agg_tree)?);
        result
            .get_sub_agg_collector()
            .prepare_max_bucket(0, &agg_data)?; // prepare for bucket zero

        Ok(AggregationSegmentCollector {
            aggs_with_accessor: agg_data,
            agg_collector: result,
            error: None,
            supports_bitmap_collection,
            count_reporter: context.count_progress.clone().map(CountReporter::new),
        })
    }
}

impl AggregationSegmentCollector {
    /// Adds what the counts of the request have collected since the last report to the
    /// count progress, if the request has one.
    fn report_counts(&mut self) {
        if let Some(reporter) = &mut self.count_reporter {
            reporter.report(self.agg_collector.sub_agg_collector());
        }
    }
}

impl SegmentCollector for AggregationSegmentCollector {
    type Fruit = crate::Result<IntermediateAggregationResults>;

    #[inline]
    fn collect(&mut self, doc: DocId, _score: crate::Score) {
        if self.error.is_some() {
            return;
        }
        self.agg_collector.push(0, doc);
        match self
            .agg_collector
            .check_flush_local(&mut self.aggs_with_accessor)
        {
            // The counts only see a document once it is flushed.
            Ok(true) => self.report_counts(),
            Ok(false) => {}
            Err(e) => {
                self.error = Some(e);
            }
        }
    }
    fn collect_block(&mut self, docs: &[DocId]) {
        if self.error.is_some() {
            return;
        }

        match self.agg_collector.get_sub_agg_collector().collect(
            0,
            docs,
            &mut self.aggs_with_accessor,
        ) {
            Ok(_) => {
                if let Some(reporter) = &mut self.count_reporter {
                    reporter.collected(docs.len(), self.agg_collector.sub_agg_collector());
                }
            }
            Err(e) => {
                self.error = Some(e);
            }
        }
    }

    fn supports_bitmap_collection(&self) -> bool {
        self.supports_bitmap_collection
    }

    fn collect_bitmap(&mut self, base: DocId, mask: &crate::DocIdBitmap) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = self.agg_collector.get_sub_agg_collector().collect_bitmap(
            0,
            base,
            mask,
            &mut self.aggs_with_accessor,
        ) {
            self.error = Some(error);
            return;
        }
        self.report_counts();
    }

    fn harvest(mut self) -> Self::Fruit {
        if let Some(err) = self.error {
            return Err(err);
        }
        self.agg_collector.flush(&mut self.aggs_with_accessor)?;
        // The counts of documents that were still buffered for sub-aggregations.
        self.report_counts();

        let mut sub_aggregation_res = IntermediateAggregationResults::default();
        self.agg_collector
            .get_sub_agg_collector()
            .add_intermediate_aggregation_result(
                &self.aggs_with_accessor,
                &mut sub_aggregation_res,
                0,
            )?;

        Ok(sub_aggregation_res)
    }
}
