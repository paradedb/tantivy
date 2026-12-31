//! Unified vector storage plugin.
//!
//! [`VectorPlugin`] owns per-segment vector storage end-to-end:
//! - During indexing, accumulates raw vector bytes per doc and writes a single `.vec` file at
//!   segment finalize (always flat — clustering is a merge-time transform).
//! - During merge, picks one of two output formats by target doc count: below
//!   [`IndexSettings::vector_clustering_threshold`](crate::index::IndexSettings::vector_clustering_threshold)
//!   it copies vectors forward into a flat `.vec`; at or above the threshold it writes an IVF
//!   `.vec` (with `IdMap::DocLocations`) plus a `.centroids` file.
//! - A build may hand a merge the target's full-precision rows instead of leaving them in the
//!   sources: a [`VectorRowsWriter`](rows::VectorRowsWriter) appends them to the target's `.vec` in
//!   document order, and the merge declares that entry as the flat target's Data or the clustered
//!   target's ExactRows, reads its rows back for training and assignment, and writes the remaining
//!   entries after it.
//! - During reads, [`VectorIndexReader`](super::VectorIndexReader) opens the field's `.vec` slots
//!   (and the `.centroids` sidecar when present) via
//!   [`SegmentReader::vector_index`](crate::SegmentReader::vector_index).
//!
//! Owning both flat and IVF extensions on one plugin keeps the "exactly one
//! format per segment" invariant right by construction: the dispatch is one
//! `if` inside one `merge()` method, not a cross-plugin coordination problem.

mod checksum;
pub(crate) mod flat;
pub(crate) mod ivf;
pub(crate) mod report;
pub(crate) mod rows;

use std::sync::Arc;

use crate::error::DataCorruption;
use crate::plugin::{
    MergePhase, PluginMergeContext, PluginWriter, PluginWriterContext, SegmentPlugin,
};
use crate::vector::storage::header::{VectorEntry, CENTROIDS_EXT, VEC_EXT};
use crate::vector::write::flat::{merge_flat, FlatVecWriter};
use crate::vector::write::ivf::merge_ivf;
use crate::vector::{BlockAddress, VectorIndexReader};
use crate::{DocAddress, DocId, SegmentOrdinal, TantivyError};

pub(crate) struct VectorPlugin;

/// A vector's physical location within one source segment and block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RowAddress {
    pub(crate) segment_ord: SegmentOrdinal,
    pub(crate) block_address: BlockAddress,
}

impl SegmentPlugin for VectorPlugin {
    fn extensions(&self) -> &[&str] {
        &[VEC_EXT, CENTROIDS_EXT]
    }

    fn create_writer(&self, ctx: &PluginWriterContext) -> crate::Result<Box<dyn PluginWriter>> {
        // Per-doc indexing only ever produces flatvec — clustering
        // exists exclusively as a merge-time transformation.
        Ok(Box::new(FlatVecWriter::for_schema(&ctx.segment.schema())))
    }

    fn merge_phase(&self) -> MergePhase<'_> {
        MergePhase::Vectors
    }

    fn merge(&self, ctx: PluginMergeContext) -> crate::Result<()> {
        // Target cardinality selects uniform or clustered storage.
        let target_docs: u32 = ctx.readers.iter().map(|r| r.num_docs()).sum();
        let threshold = ctx.settings.vector_clustering_threshold();
        let flat = (target_docs as usize) < threshold;
        // Streamed rows are the target's first entry: a flat target's Data, a clustered target's
        // ExactRows.
        let streamed = match ctx.vector_rows.and_then(|rows| rows.lock().unwrap().take()) {
            Some(rows) => {
                let kind = if flat {
                    VectorEntry::Data
                } else {
                    VectorEntry::ExactRows
                };
                Some(rows.finish(kind, target_docs)?)
            }
            None => None,
        };
        if flat {
            merge_flat(&ctx, streamed)
        } else {
            merge_ivf(
                &ctx,
                ctx.target_segment.index().ivf_clusterer(),
                ctx.target_segment.index().ivf_router(),
                streamed,
            )
        }
    }
}

/// Resolves target-document order to source rows using document columns or flat maps.
/// Target order fixes training samples and assignment batches independently of source clustering.
///
/// Returns one entry per target `DocId`, `None` for docs without a vector.
pub(crate) fn merge_source_rows(
    ctx: &PluginMergeContext,
    readers: &[Arc<VectorIndexReader>],
) -> crate::Result<Vec<Option<RowAddress>>> {
    // Indexed by source `DocAddress`; `None` for deleted docs.
    let mut target_doc_ids: Vec<Vec<Option<DocId>>> = ctx
        .readers
        .iter()
        .map(|reader| vec![None; reader.max_doc() as usize])
        .collect();
    let mut num_target_docs = 0;
    for (target_doc_id, source) in ctx.doc_id_mapping.iter_source_doc_addrs().enumerate() {
        target_doc_ids[source.segment_ord as usize][source.doc_id as usize] =
            Some(target_doc_id as DocId);
        num_target_docs += 1;
    }

    let mut source_rows = vec![None; num_target_docs];
    for (segment_ord, reader) in readers.iter().enumerate() {
        let segment_ord = segment_ord as SegmentOrdinal;
        for_each_row(reader, |block, row, doc_id| {
            if ctx.cancel.wants_cancel() {
                return Err(TantivyError::Cancelled);
            }
            let source = DocAddress::new(segment_ord, doc_id);
            let target_doc_id = target_doc_ids[source.segment_ord as usize]
                .get(source.doc_id as usize)
                .ok_or_else(|| {
                    DataCorruption::comment_only("DocIds contains a document outside the segment")
                })?;
            if let Some(target_doc_id) = *target_doc_id {
                source_rows[target_doc_id as usize] = Some(RowAddress {
                    segment_ord,
                    block_address: BlockAddress::new(block as u32, row as u32),
                });
            }
            Ok(())
        })?;
    }
    Ok(source_rows)
}

/// Enumerates source vectors with the block-local coordinates their rows are read at: the
/// document-ordered rows of a flat or quantized clustered field, each document once, or the
/// cluster rows of a plain clustered field.
fn for_each_row(
    reader: &VectorIndexReader,
    mut f: impl FnMut(usize, usize, DocId) -> crate::Result<()>,
) -> crate::Result<()> {
    if let Some(flat) = reader.flat_rows() {
        for row in 0..flat.num_rows() as u32 {
            let address = flat.address(row);
            f(
                address.block as usize,
                address.row as usize,
                flat.doc_at(row)?,
            )?;
        }
        return Ok(());
    }
    let mut docs = Vec::new();
    for block in 0..reader.num_blocks() {
        reader.read_doc_ids(block, &mut docs)?;
        for (row, &doc) in docs.iter().enumerate() {
            f(block, row, doc)?;
        }
    }
    Ok(())
}
