//! IVF merge: train centroids, assign every vector, encode the cluster blocks, and write the
//! `.vec` entries and `.centroids` slots.
//!
//! Per vector field, `merge_ivf` runs the stages in order:
//!
//! 1. `train`: a sample, read through a `MergeVectorSource`, to centroids and a router.
//! 2. `assign`: every vector to its clusters, one clusterer batch at a time. Each batch, still
//!    decoded, goes to a plain field's row collector or a quantized field's `RowEncoder`, which
//!    encodes the batch's rows into `records` sorted by (cluster, document). The stage returns
//!    `ClusterRows`: source addresses or encoded records.
//! 3. `data`: the Data entry's blocks, from rows read at those addresses or from the records.
//! 4. The ExactRows entry of a quantized field, then the IdMap entries and `.centroids` slots
//!    (`write`).
//!
//! A merge handed [`StreamedRows`] runs the same stages over one source, a flat reader over the
//! rows entry at the head of the target's `.vec`. That entry is the field's ExactRows, so stage 4
//! writes none.
//!
//! Dependencies run one way: `data` reads what `assign` returns, `assign` drives `encode`, and
//! both write or read `records`, which knows only the block slots and the directory's temporary
//! files.

use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(test)]
use quant::cascade::prepare_centroid;
#[cfg(test)]
use quant::cascade::LayerSpec;
#[cfg(test)]
use quant::model::Grid;

use crate::directory::CompositeWrite;
use crate::index::SegmentComponent;
use crate::plugin::{MergePhase, PluginMergeContext};
#[cfg(test)]
use crate::schema::Metric;
use crate::schema::{Field, FieldType, VectorDType, VectorOptions};
#[cfg(test)]
use crate::vector::clustering::decode_row;
use crate::vector::clustering::{IvfCentroids, IvfClusterer, IvfMatrix};
#[cfg(test)]
use crate::vector::distance::l2_squared;
use crate::vector::router::RouterKind;
use crate::vector::storage::header::{
    write_centroid_header, write_vector_header, VectorEntry, CENTROIDS_EXT, HEADER_LEN, VEC_EXT,
};
use crate::vector::storage::metadata::Assignment;
#[cfg(test)]
use crate::vector::storage::metadata::VectorColMetadata;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::write::checksum::write_hashed_on_pool;
use crate::vector::write::flat::{write_flat_rows, RowBytes};
use crate::vector::write::report::VectorBuildReport;
use crate::vector::write::rows::StreamedRows;
use crate::vector::write::{merge_source_rows, RowAddress};
use crate::vector::{VectorQuantizationConfig, ENTRY_ALIGN};
use crate::{DocId, TantivyError};

mod assign;
#[cfg(test)]
mod build_tests;
mod data;
mod encode;
mod encoded_blocks;
mod records;
mod source;
#[cfg(feature = "unstable")]
pub(crate) mod stage_bench;
pub(crate) mod stages;
#[cfg(test)]
mod tests;
mod train;
mod write;

use stages::Stage;

struct AssignedVector {
    cluster: usize,
    target_doc_id: DocId,
    source: RowAddress,
    /// Whether this is the document's primary row, the one its location map points at; a
    /// document's replica row is the same vector encoded against a second cluster.
    primary: bool,
}

/// Per-merge IVF build counters and timings, reported on `paradedb::ivf_build`.
#[derive(Default)]
struct IvfBuildTimings {
    /// Source vectors decoded for training, counting a vector again each time it is re-read.
    train_reads: usize,
    /// Source vectors decoded for assignment.
    assign_reads: usize,
    /// Source vectors read while encoding the clustered rows.
    encode_reads: usize,
    /// Source vectors read while writing the document-ordered full-precision rows.
    exact_reads: usize,
    replica_bytes: usize,
    pad_bytes: usize,
    /// Bytes written to the merged vector entries, including entry padding.
    /// File headers and the composite footer are excluded.
    vec_bytes: u64,
    train: Duration,
    router: Duration,
    assign: Duration,
    /// Everything outside train, router and assign; the four durations below are parts of it.
    other: Duration,
    /// Calling-thread read, normalize and decode of a plain field's cluster rows, and the rows
    /// streamed to the Data entry as they are read.
    encode_read: Duration,
    /// Copying, normalizing and encoding a quantized field's rows during the assign pass.
    encode: Duration,
    /// Writing the Data entry: metadata, block columns and block offsets, and a quantized field's
    /// record runs, spilled and merged.
    data_write: Duration,
    /// The ExactRows entry, its reads and its writes.
    exact: Duration,
}

impl IvfBuildTimings {
    /// Ends the assign stage after `elapsed`, of which `encode_and_write` was spent encoding rows
    /// and writing their records: that part counts in `other`, with the parts it is made of.
    fn end_assign(&mut self, elapsed: Duration, encode_and_write: Duration) {
        let encode_and_write = encode_and_write.min(elapsed);
        self.assign += elapsed - encode_and_write;
        self.other += encode_and_write;
    }
}

fn finish_stage(start: &mut Instant) -> Duration {
    let end = Instant::now();
    let elapsed = end.duration_since(*start);
    *start = end;
    elapsed
}

/// One vector field's merge inputs.
struct FieldMerge<'a> {
    ctx: &'a PluginMergeContext<'a>,
    field: Field,
    name: &'a str,
    opts: &'a VectorOptions,
    quantization: Option<&'a VectorQuantizationConfig>,
    /// The field's reader in each source segment. Streamed rows are the field's one source, read
    /// from the target's unfinished `.vec`.
    readers: Vec<Arc<VectorIndexReader>>,
    /// Whether the field's rows were streamed into the target's `.vec`.
    streamed: bool,
    num_target_docs: u32,
    /// IVF clusters each vector is assigned to: 1, or 2 with a replica row in a second cluster.
    replication: u8,
}

impl FieldMerge<'_> {
    /// Closes the reader over streamed rows, after the field's last read and before the field's
    /// first write: no read of the unfinished `.vec` overlaps a write to it.
    fn close_streamed_reader(&mut self) {
        if self.streamed {
            self.readers.clear();
        }
    }
}

#[cfg(test)]
fn quantization_runtime(
    config: &VectorQuantizationConfig,
    opts: &VectorOptions,
) -> crate::Result<(Vec<LayerSpec>, Vec<Grid>)> {
    Ok(VectorColMetadata::build_ivf(opts, Some(config))?.runtime())
}

/// Writes `ctx`'s target segment as IVF: centroids trained by `clusterer`, every vector assigned,
/// and a new `router` over the centroids. With `streamed` rows, the target's `.vec` already holds
/// the field's ExactRows entry, and its rows stand in for the sources' vectors. A build that runs
/// leaves its [`VectorBuildReport`] in `ctx`.
pub(crate) fn merge_ivf(
    ctx: &PluginMergeContext,
    clusterer: &dyn IvfClusterer,
    router: RouterKind,
    streamed: Option<(CompositeWrite, StreamedRows)>,
) -> crate::Result<()> {
    let build_start = Instant::now();
    let mut stage_start = build_start;
    let mut timings = IvfBuildTimings::default();
    if ctx.cancel.wants_cancel() {
        return Err(TantivyError::Cancelled);
    }

    let has_vector_field = ctx
        .schema
        .fields()
        .any(|(_, entry)| matches!(entry.field_type(), FieldType::Vector(_)));
    if !has_vector_field {
        return Ok(());
    }
    ctx.settings.validate_vector_replication()?;

    let num_target_docs: u32 = ctx.readers.iter().map(|r| r.num_docs()).sum();
    // An open `.vec` is finished even for a segment without documents.
    if num_target_docs == 0 && streamed.is_none() {
        return Ok(());
    }

    let directory = ctx.target_segment.index().directory();
    let vec_path = ctx
        .target_segment
        .relative_path(SegmentComponent::Custom(VEC_EXT.to_string()));
    let centroids_path = ctx
        .target_segment
        .relative_path(SegmentComponent::Custom(CENTROIDS_EXT.to_string()));
    let (mut vec_write, streamed) = match streamed {
        Some((vec_write, rows)) => {
            if rows.path != vec_path {
                return Err(TantivyError::InternalError(format!(
                    "vector rows streamed into {:?} cannot finish {vec_path:?}",
                    rows.path
                )));
            }
            (vec_write, Some(rows))
        }
        None => {
            let mut vec_file = directory.open_write_with(&vec_path, write_hashed_on_pool)?;
            write_vector_header(&mut vec_file)?;
            (CompositeWrite::wrap(vec_file), None)
        }
    };
    let mut centroids_file = directory.open_write_with(&centroids_path, write_hashed_on_pool)?;
    write_centroid_header(&mut centroids_file)?;
    let mut centroids_write = CompositeWrite::wrap(centroids_file);

    let mut id_maps = Vec::new();
    let mut fields = 0;
    let mut centroids = 0;
    let mut vectors = 0;
    for (field, entry) in ctx.schema.fields() {
        let opts = match entry.field_type() {
            FieldType::Vector(opts) => opts,
            _ => continue,
        };
        fields += 1;
        let quantization = ctx
            .settings
            .vector_quantization
            .iter()
            .find(|config| config.field == entry.name());
        if let Some(config) = quantization {
            config.validate(opts)?;
        }
        // The field's rows: the sources' vectors, or the streamed entry read back as one source.
        // The documents with a streamed row are kept for the field's ExactIdMap.
        let in_source_rows = stages::enter(Stage::SourceRows);
        let (field_readers, source_rows, streamed_present) = match &streamed {
            Some(rows) => {
                if rows.field != field || quantization.is_none() {
                    return Err(TantivyError::InternalError(format!(
                        "streamed vector rows do not belong to quantized field '{}'",
                        entry.name()
                    )));
                }
                let present = rows.present_docs();
                let reader =
                    rows.open_reader(&mut vec_write, directory, opts, num_target_docs, &present)?;
                let source_rows = StreamedRows::source_rows(&reader, num_target_docs, &present);
                (vec![Arc::new(reader)], source_rows, Some(present))
            }
            None => {
                let field_readers: Vec<_> = ctx
                    .readers
                    .iter()
                    .map(|reader| reader.vector_index(field))
                    .collect::<crate::Result<Vec<_>>>()?;
                let source_rows = merge_source_rows(ctx, &field_readers)?;
                (field_readers, source_rows, None)
            }
        };
        drop(in_source_rows);
        let vector_count = field_readers
            .iter()
            .map(|reader| reader.num_vectors())
            .sum::<usize>();
        vectors += vector_count;
        let mut merge = FieldMerge {
            ctx,
            field,
            name: entry.name(),
            opts,
            quantization,
            readers: field_readers,
            streamed: streamed.is_some(),
            num_target_docs,
            // Replica rows carry codes alone, so only a quantized field can hold them.
            replication: if quantization.is_some() {
                ctx.settings.vector_replication
            } else {
                1
            },
        };
        if vector_count == 0 {
            merge.close_streamed_reader();
            write::empty_field(&mut vec_write, &mut centroids_write, &merge, router)?;
            id_maps.push(write::FieldIdMaps::empty(&merge));
            continue;
        }

        match opts.dtype() {
            VectorDType::F32 => {
                timings.other += finish_stage(&mut stage_start);
                ctx.report_phase(MergePhase::VectorTrain);
                let trained =
                    train::train(&merge, clusterer, &source_rows, vector_count, &mut timings)?;
                timings.train += finish_stage(&mut stage_start);
                #[cfg(feature = "unstable")]
                if let Some(trained) = &trained {
                    stage_bench::capture_trained(trained)?;
                }
                let Some(trained) = trained else {
                    // Every vector-bearing doc was deleted. Write the same empty slots as the
                    // no-vectors path: the reader errors on slots missing from composites the
                    // other fields still write.
                    merge.close_streamed_reader();
                    write::empty_field(&mut vec_write, &mut centroids_write, &merge, router)?;
                    id_maps.push(write::FieldIdMaps::empty(&merge));
                    continue;
                };
                ctx.report_phase(MergePhase::VectorAssign);
                centroids += trained.num_centroids;
                let mut centroids = trained.centroids;
                let in_router = stages::enter(Stage::Router);
                let router = train::build_router(router, opts, &mut centroids)?;
                drop(in_router);
                let num_centroids = trained.num_centroids;
                timings.router += finish_stage(&mut stage_start);

                let in_bytes = stages::enter(Stage::CentroidBytes);
                let centroid_bytes = encode::encode_centroids(&merge, &centroids, num_centroids)?;
                drop(in_bytes);
                timings.other += finish_stage(&mut stage_start);

                let in_assign = stages::enter(Stage::Assign);
                let assigned = assign::assign(
                    &merge,
                    clusterer,
                    &source_rows,
                    &centroids,
                    &centroid_bytes,
                    &router,
                    &mut timings,
                )?;
                drop(in_assign);
                timings.end_assign(finish_stage(&mut stage_start), assigned.encode_and_write);
                ctx.report_phase(MergePhase::VectorWrite);
                // The assign pass encoded a quantized field's rows, so the entries written from
                // here read no streamed row.
                merge.close_streamed_reader();
                // The `.centroids` doc count: one primary row per document.
                debug_assert_eq!(assigned.primaries, trained.present_vectors);
                // The stored assignment says what the blocks hold: replica rows, or one row per
                // document when the clusterer produced no secondary.
                let assignment = if assigned.total > assigned.primaries {
                    Assignment::Soar
                } else {
                    Assignment::Nearest
                };
                let in_blocks = stages::enter(Stage::Blocks);
                let locations = data::write_data_entry(
                    &merge,
                    &mut vec_write,
                    assigned.rows,
                    num_centroids,
                    assignment,
                    &mut timings,
                )?;
                drop(in_blocks);
                #[cfg(feature = "unstable")]
                stage_bench::capture_locations(&locations)?;
                // A quantized field keeps its full-precision rows in document order, in their own
                // entry, normalized as the encode pass normalizes the rows it codes; the cluster
                // blocks carry codes and document ids only. Streamed rows are that entry, counted
                // here with the padding ahead of it.
                let exact_present =
                    if let (Some(rows), Some(present)) = (&streamed, streamed_present) {
                        timings.pad_bytes += rows.lead_pad;
                        timings.vec_bytes += rows.entry_len();
                        Some(present)
                    } else if quantization.is_some() {
                        let _stage = stages::enter(Stage::ExactRows);
                        let exact_start = Instant::now();
                        timings.pad_bytes += vec_write.align_next_field(ENTRY_ALIGN, HEADER_LEN)?;
                        let entry_start = vec_write.written_bytes();
                        let rows_w =
                            vec_write.for_field_with_idx(field, VectorEntry::ExactRows.index());
                        let present = write_flat_rows(
                            rows_w,
                            opts,
                            &source_rows,
                            &merge.readers,
                            RowBytes::Normalized,
                            ctx.cancel,
                        )?;
                        stages::full_rows(source_rows.iter().flatten().copied());
                        timings.exact_reads += present.len();
                        timings.vec_bytes += vec_write.written_bytes() - entry_start;
                        timings.exact += exact_start.elapsed();
                        Some(present)
                    } else {
                        None
                    };
                id_maps.push(write::FieldIdMaps {
                    field,
                    locations,
                    exact_present,
                    num_target_docs,
                });

                let _stage = stages::enter(Stage::CentroidSlots);
                write::centroid_slots(
                    &mut centroids_write,
                    &merge,
                    assigned.primaries,
                    &centroid_bytes,
                    num_centroids,
                    &router,
                )?;
            }
        }
    }

    let id_map_start = vec_write.written_bytes();
    let in_id_maps = stages::enter(Stage::IdMaps);
    write::id_maps(&mut vec_write, id_maps)?;
    drop(in_id_maps);
    timings.vec_bytes += vec_write.written_bytes() - id_map_start;
    let in_close = stages::enter(Stage::CloseVec);
    vec_write.close()?;
    drop(in_close);
    let in_close = stages::enter(Stage::CloseCentroids);
    centroids_write.close()?;
    drop(in_close);
    timings.other += finish_stage(&mut stage_start);
    let report = VectorBuildReport {
        vectors: vectors as u64,
        lists: centroids as u64,
        bytes: timings.vec_bytes,
        train: timings.train,
        route: timings.router,
        assign: timings.assign,
        write: timings.other,
    };
    log::info!(
        target: "paradedb::ivf_build",
        "ivf_build timings_ms train={} router={} assign={} other={} total={} \
         fields={} centroids={} vectors={} train_reads={} assign_reads={} \
         encode_reads={} exact_reads={} replica_bytes={} vec_bytes={} pad_bytes={} \
         encode_read_ms={} encode_ms={} data_write_ms={} exact_ms={}",
        report.train.as_millis(),
        report.route.as_millis(),
        report.assign.as_millis(),
        report.write.as_millis(),
        stage_start.duration_since(build_start).as_millis(),
        fields,
        report.lists,
        report.vectors,
        timings.train_reads,
        timings.assign_reads,
        timings.encode_reads,
        timings.exact_reads,
        timings.replica_bytes,
        report.bytes,
        timings.pad_bytes,
        timings.encode_read.as_millis(),
        timings.encode.as_millis(),
        timings.data_write.as_millis(),
        timings.exact.as_millis(),
    );
    if let Some(slot) = ctx.vector_build_report {
        *slot.lock().unwrap() = Some(report);
    }
    Ok(())
}

/// An empty centroid matrix of `opts`'s dimension.
fn no_centroids(opts: &VectorOptions) -> IvfCentroids {
    IvfCentroids::F32(IvfMatrix {
        values: Vec::new(),
        rows: 0,
        dims: opts.dim(),
    })
}
