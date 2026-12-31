//! Runs one stage of a captured build at a time, for the stage bench.
//!
//! A build is captured by naming a directory with [`capture_into`]: at each stage's boundary the
//! merge then writes what the stage starts from, as arrays, with a digest of them. [`StageBench`]
//! opens the same source segments without merging and runs a [`Unit`] from those arrays on the
//! merge's own code. Train and Blocks then check what they left against the digest of the next
//! boundary; the other units are timed and not checked.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::records::{RecordLayout, RecordRuns};
use super::stages::{self, Stage};
use super::train::Trained;
use super::*;
use crate::directory::{Directory, ManagedDirectory};
use crate::index::{Index, Segment, SegmentId};
use crate::indexer::doc_id_mapping::SegmentDocIdMapping;
use crate::indexer::merger::IndexMerger;
use crate::vector::router::BuiltRouter;
use crate::vector::storage::metadata::VectorColMetadata;
use crate::vector::write::ivf::assign::ClusterRows;
use crate::vector::BlockAddress;

// --- Arrays ---

/// A plain value whose bytes are written as they are in memory.
pub(super) trait Plain: Copy + Default {}
impl Plain for u8 {}
impl Plain for u32 {}
impl Plain for u64 {}
impl Plain for f32 {}

fn as_bytes<T: Plain>(values: &[T]) -> &[u8] {
    // SAFETY: every `Plain` type is an integer or a float, which have no padding, so the slice's
    // memory is `size_of_val(values)` initialized bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// Named arrays: files in a directory, or only their digest.
pub(super) struct Arrays {
    dir: Option<PathBuf>,
    digest: u64,
}

impl Arrays {
    /// Keeps the digest of what is put, and no array.
    fn digest() -> Self {
        Arrays {
            dir: None,
            digest: 0,
        }
    }

    /// Adds an array, which counts toward the digest.
    pub(super) fn put<T: Plain>(&mut self, name: &str, values: &[T]) -> io::Result<()> {
        self.digest = digest(self.digest, as_bytes(values));
        self.aside(name, values)
    }

    /// Adds an array that does not count toward the digest.
    pub(super) fn aside<T: Plain>(&mut self, name: &str, values: &[T]) -> io::Result<()> {
        match &self.dir {
            Some(dir) => fs::write(dir.join(name), as_bytes(values)),
            None => Ok(()),
        }
    }

    pub(super) fn get<T: Plain>(&self, name: &str) -> io::Result<Vec<T>> {
        let path = self.dir.as_ref().expect("arrays on disk").join(name);
        let mut file = File::open(path)?;
        let bytes = file.metadata()?.len() as usize;
        let mut values = vec![T::default(); bytes / std::mem::size_of::<T>()];
        // SAFETY: `values` is `size_of_val(&values[..])` initialized bytes, and every bit pattern
        // is a value of a `Plain` type.
        let target = unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(&values[..]),
            )
        };
        file.read_exact(target)?;
        Ok(values)
    }
}

/// Folds `bytes` into `seed`: four lanes of multiply and rotate over 8-byte words.
fn digest(seed: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |lane: u64, word: u64| (lane ^ word).wrapping_mul(PRIME).rotate_left(29);
    let mut lanes = [seed, seed ^ 1, seed ^ 2, seed ^ 3];
    let (chunks, rest) = bytes.as_chunks::<32>();
    let mut tail = [0; 32];
    tail[..rest.len()].copy_from_slice(rest);
    for chunk in chunks.iter().chain([&tail]) {
        for (lane, word) in lanes.iter_mut().zip(chunk.as_chunks::<8>().0) {
            *lane = mix(*lane, u64::from_le_bytes(*word));
        }
    }
    lanes.into_iter().fold(bytes.len() as u64, mix)
}

// --- Capture ---

static CAPTURE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Captures the next merge into `dir`, or stops capturing.
pub fn capture_into(dir: Option<&Path>) {
    *CAPTURE.lock().unwrap() = dir.map(Path::to_path_buf);
}

/// Hands `save` the arrays of boundary `name` when the merge is captured.
fn capture(name: &str, save: impl FnOnce(&mut Arrays) -> io::Result<()>) -> crate::Result<()> {
    let Some(dir) = CAPTURE.lock().unwrap().clone() else {
        return Ok(());
    };
    let dir = dir.join(name);
    fs::create_dir_all(&dir)?;
    let mut out = Arrays {
        dir: Some(dir),
        digest: 0,
    };
    save(&mut out)?;
    out.aside("digest", &[out.digest])?;
    Ok(())
}

/// Keeps the encoded records the assign stage ends with, for the Blocks unit to start from. They
/// count toward no digest: the Assign unit is not checked.
pub(super) fn capture_records(mut runs: RecordRuns) -> io::Result<RecordRuns> {
    let kept = capture("records", |out| runs.save(out));
    kept.map_err(|error| io::Error::other(error.to_string()))?;
    Ok(runs)
}

/// Keeps the centroids a build trained.
pub(super) fn capture_trained(trained: &Trained) -> crate::Result<()> {
    capture("trained", |out| save_trained(trained, out))
}

fn save_trained(trained: &Trained, out: &mut Arrays) -> io::Result<()> {
    let IvfCentroids::F32(centroids) = &trained.centroids;
    out.put("centroids", &centroids.values)?;
    out.aside("present", &[trained.present_vectors as u64])
}

/// Keeps the locations the Data entry ends with.
pub(super) fn capture_locations(locations: &[BlockAddress]) -> crate::Result<()> {
    capture("locations", |out| {
        out.put("locations", &flat_locations(locations))
    })
}

fn flat_locations(locations: &[BlockAddress]) -> Vec<u32> {
    locations.iter().flat_map(|at| [at.block, at.row]).collect()
}

/// The boundaries a captured merge kept.
struct Captured(PathBuf);

impl Captured {
    fn open(&self, name: &str) -> io::Result<Arrays> {
        Ok(Arrays {
            dir: Some(self.0.join(name)),
            digest: 0,
        })
    }

    /// Fails unless `out` holds the arrays kept as `name`.
    fn check(&self, name: &str, out: &Arrays) -> crate::Result<()> {
        let kept = self.open(name)?.get::<u64>("digest")?[0];
        match kept == out.digest {
            true => Ok(()),
            false => Err(TantivyError::InternalError(format!(
                "a stage run alone differs from the captured boundary {name}"
            ))),
        }
    }
}

// --- Units ---

/// The parts of a build that run alone. A unit is one stage, or stages that hand each other a
/// batch at a time; the clock tells them apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unit {
    SourceRows,
    /// The sample, its coarse clusters and their final ones.
    Train,
    Router,
    CentroidBytes,
    /// Every row to its clusters, encoded.
    Assign,
    /// The encoded records in cluster order, written as blocks.
    Blocks,
    ExactRows,
    /// The centroid slots, the id maps and closing both files.
    Tail,
}

impl Unit {
    pub const ALL: [Unit; 8] = [
        Unit::SourceRows,
        Unit::Train,
        Unit::Router,
        Unit::CentroidBytes,
        Unit::Assign,
        Unit::Blocks,
        Unit::ExactRows,
        Unit::Tail,
    ];
}

/// The source segments of a captured build, opened and not merged.
pub struct StageBench<'a> {
    index: &'a Index,
    merger: IndexMerger,
    mapping: SegmentDocIdMapping,
}

impl<'a> StageBench<'a> {
    /// Opens `segments` of `index` as a merge opens them.
    pub fn open(index: &'a Index, segments: &[SegmentId]) -> crate::Result<StageBench<'a>> {
        let metas = index.searchable_segment_metas()?;
        let segments: Vec<Segment> = segments
            .iter()
            .map(|id| {
                let meta = metas.iter().find(|meta| meta.id() == *id);
                index.segment(meta.expect("a searchable segment").clone())
            })
            .collect();
        let directory = index.directory().clone();
        let merger = IndexMerger::open(
            index.schema(),
            index.settings().clone(),
            &segments,
            Box::new(move || directory.wants_cancel()),
            false,
        )?;
        let mapping = merger.get_doc_id_from_concatenated_data()?;
        Ok(StageBench {
            index,
            merger,
            mapping,
        })
    }

    /// Runs `unit` from the boundaries kept in `captured`. Work that readies the unit's input is
    /// charged to the clock's outermost stage, the unit's own to the stages it enters.
    pub fn run(&self, unit: Unit, captured: &Path) -> crate::Result<()> {
        if unit == Unit::SourceRows {
            return self.with_source_rows(true, |_, _| Ok(()));
        }
        let captured = Captured(captured.to_path_buf());
        self.with_source_rows(false, |merge, source_rows| match unit {
            Unit::Train => self.train(merge, source_rows, &captured),
            _ => self.run_trained(unit, merge, source_rows, &captured),
        })
    }

    /// Trains the field's centroids and checks them against the captured ones.
    fn train(
        &self,
        merge: &FieldMerge,
        source_rows: &[Option<RowAddress>],
        captured: &Captured,
    ) -> crate::Result<()> {
        let vectors = merge.readers.iter().map(|reader| reader.num_vectors());
        let unit = stages::enter(Stage::VectorRest);
        let trained = train::train(
            merge,
            self.index.ivf_clusterer(),
            source_rows,
            vectors.sum(),
            &mut IvfBuildTimings::default(),
        )?;
        drop(unit);
        let mut out = Arrays::digest();
        save_trained(&trained.expect("a field with vectors"), &mut out)?;
        captured.check("trained", &out)
    }

    /// The centroids the captured build trained.
    fn trained(&self, merge: &FieldMerge, captured: &Captured) -> crate::Result<Trained> {
        let trained = captured.open("trained")?;
        let values = trained.get::<f32>("centroids")?;
        let dims = merge.opts.dim();
        let num_centroids = values.len() / dims;
        Ok(Trained {
            centroids: IvfCentroids::F32(IvfMatrix {
                values,
                rows: num_centroids,
                dims,
            }),
            num_centroids,
            present_vectors: trained.get::<u64>("present")?[0] as usize,
        })
    }

    /// Calls `with` with the merge of the vector field and its source rows, whose gathering is
    /// charged to its own stage when `timed`.
    fn with_source_rows<T>(
        &self,
        timed: bool,
        with: impl FnOnce(&FieldMerge, &[Option<RowAddress>]) -> crate::Result<T>,
    ) -> crate::Result<T> {
        let target = self.index.new_segment();
        let (schema, settings) = (self.index.schema(), self.index.settings());
        let cancel = {
            let directory = self.index.directory().clone();
            move || directory.wants_cancel()
        };
        let ctx = PluginMergeContext {
            readers: &self.merger.readers,
            doc_id_mapping: &self.mapping,
            target_segment: &target,
            schema: &schema,
            settings,
            ignore_store: false,
            cancel: &cancel,
            vector_rows: None,
            vector_build_report: None,
            progress: None,
        };
        let (field, entry) = schema
            .fields()
            .find(|(_, entry)| matches!(entry.field_type(), FieldType::Vector(_)))
            .expect("an index with a vector field");
        let FieldType::Vector(opts) = entry.field_type() else {
            unreachable!("the entry was found by its vector type");
        };
        let readers = ctx
            .readers
            .iter()
            .map(|reader| reader.vector_index(field))
            .collect::<crate::Result<Vec<_>>>()?;
        let in_source_rows = timed.then(|| stages::enter(Stage::SourceRows));
        let source_rows = merge_source_rows(&ctx, &readers)?;
        drop(in_source_rows);
        let quantization = settings
            .vector_quantization
            .iter()
            .find(|config| config.field == entry.name());
        let merge = FieldMerge {
            ctx: &ctx,
            field,
            name: entry.name(),
            opts,
            quantization,
            readers,
            streamed: false,
            num_target_docs: source_rows.len() as u32,
            replication: match quantization {
                Some(_) => settings.vector_replication,
                None => 1,
            },
        };
        with(&merge, &source_rows)
    }

    /// Runs a unit that follows training, from the captured centroids.
    fn run_trained(
        &self,
        unit: Unit,
        merge: &FieldMerge,
        source_rows: &[Option<RowAddress>],
        captured: &Captured,
    ) -> crate::Result<()> {
        let trained = self.trained(merge, captured)?;
        let num_centroids = trained.num_centroids;
        let mut centroids = trained.centroids;
        let in_router = (unit == Unit::Router).then(|| stages::enter(Stage::Router));
        let router = train::build_router(self.index.ivf_router(), merge.opts, &mut centroids)?;
        drop(in_router);
        let in_bytes = (unit == Unit::CentroidBytes).then(|| stages::enter(Stage::CentroidBytes));
        let centroid_bytes = encode::encode_centroids(merge, &centroids, num_centroids)?;
        drop(in_bytes);
        let directory = merge.ctx.target_segment.index().directory();
        let timings = &mut IvfBuildTimings::default();
        match unit {
            Unit::Assign => {
                let _unit = stages::enter(Stage::Assign);
                assign::assign(
                    merge,
                    self.index.ivf_clusterer(),
                    source_rows,
                    &centroids,
                    &centroid_bytes,
                    &router,
                    timings,
                )
                .map(drop)
            }
            Unit::Blocks => {
                let records = self.records(merge, captured)?;
                let mut out = Output::create(directory, "blocks.vec")?;
                let unit = stages::enter(Stage::VectorRest);
                let in_sort = stages::enter(Stage::RecordSort);
                let records = records.into_merged()?;
                drop(in_sort);
                let in_blocks = stages::enter(Stage::Blocks);
                let assignment = match merge.replication {
                    1 => Assignment::Nearest,
                    _ => Assignment::Soar,
                };
                let locations = data::write_data_entry(
                    merge,
                    &mut out.write,
                    ClusterRows::Encoded(records),
                    num_centroids,
                    assignment,
                    timings,
                )?;
                drop(in_blocks);
                drop(unit);
                let mut written = Arrays::digest();
                written.put("locations", &flat_locations(&locations))?;
                captured.check("locations", &written)?;
                out.discard(directory)
            }
            Unit::ExactRows => {
                let mut out = Output::create(directory, "exact.vec")?;
                let unit = stages::enter(Stage::VectorRest);
                let in_exact = stages::enter(Stage::ExactRows);
                let rows_w = out
                    .write
                    .for_field_with_idx(merge.field, VectorEntry::ExactRows.index());
                write_flat_rows(
                    rows_w,
                    merge.opts,
                    source_rows,
                    &merge.readers,
                    RowBytes::Normalized,
                    merge.ctx.cancel,
                )?;
                stages::full_rows(source_rows.iter().flatten().copied());
                drop(in_exact);
                let in_close = stages::enter(Stage::CloseVec);
                out.write.close()?;
                drop(in_close);
                drop(unit);
                delete(directory, "exact.vec")
            }
            Unit::Tail => self.tail(merge, source_rows, captured, &centroid_bytes, &router),
            Unit::SourceRows | Unit::Train | Unit::Router | Unit::CentroidBytes => Ok(()),
        }
    }

    /// The centroid slots, the id maps and the closing of both files, from the captured
    /// locations.
    fn tail(
        &self,
        merge: &FieldMerge,
        source_rows: &[Option<RowAddress>],
        captured: &Captured,
        centroid_bytes: &[u8],
        router: &BuiltRouter,
    ) -> crate::Result<()> {
        let trained = self.trained(merge, captured)?;
        let directory = merge.ctx.target_segment.index().directory();
        let flat = captured.open("locations")?.get::<u32>("locations")?;
        let locations = flat
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[block, row]| BlockAddress::new(block, row))
            .collect();
        let present = source_rows
            .iter()
            .enumerate()
            .filter_map(|(doc, row)| row.map(|_| doc as DocId))
            .collect();
        let mut vec_out = Output::create(directory, "tail.vec")?;
        let mut centroids_out = Output::create(directory, "tail.centroids")?;
        let unit = stages::enter(Stage::VectorRest);
        let in_slots = stages::enter(Stage::CentroidSlots);
        write::centroid_slots(
            &mut centroids_out.write,
            merge,
            trained.present_vectors,
            centroid_bytes,
            trained.num_centroids,
            router,
        )?;
        drop(in_slots);
        let in_id_maps = stages::enter(Stage::IdMaps);
        let maps = write::FieldIdMaps {
            field: merge.field,
            locations,
            exact_present: Some(present),
            num_target_docs: merge.num_target_docs,
        };
        write::id_maps(&mut vec_out.write, vec![maps])?;
        drop(in_id_maps);
        let in_close = stages::enter(Stage::CloseVec);
        vec_out.write.close()?;
        drop(in_close);
        let in_close = stages::enter(Stage::CloseCentroids);
        centroids_out.write.close()?;
        drop(in_close);
        drop(unit);
        delete(directory, "tail.vec")?;
        delete(directory, "tail.centroids")
    }

    /// The encoded records the captured build wrote its blocks from.
    fn records<'r>(
        &self,
        merge: &'r FieldMerge<'r>,
        captured: &Captured,
    ) -> crate::Result<RecordRuns<'r>> {
        let meta = VectorColMetadata::build_ivf(merge.opts, merge.quantization)?;
        let layout = RecordLayout::new(&meta.slots());
        let directory = merge.ctx.target_segment.index().directory();
        let mut runs = RecordRuns::new(directory, layout.len, usize::MAX);
        runs.load(&captured.open("records")?)?;
        Ok(runs)
    }
}

/// A file a unit writes as the merge writes its vector file.
struct Output {
    name: &'static str,
    write: CompositeWrite,
}

impl Output {
    fn create(directory: &ManagedDirectory, name: &'static str) -> crate::Result<Output> {
        let mut file = directory.open_write_with(Path::new(name), write_hashed_on_pool)?;
        write_vector_header(&mut file)?;
        Ok(Output {
            name,
            write: CompositeWrite::wrap(file),
        })
    }

    /// Deletes the file without waiting for its bytes to reach the disk.
    fn discard(self, directory: &dyn Directory) -> crate::Result<()> {
        drop(self.write);
        delete(directory, self.name)
    }
}

fn delete(directory: &dyn Directory, name: &str) -> crate::Result<()> {
    let deleted = directory.delete(Path::new(name));
    deleted.map_err(|error| TantivyError::InternalError(format!("{name}: {error}")))
}
