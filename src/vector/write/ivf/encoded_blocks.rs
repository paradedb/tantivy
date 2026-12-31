//! A quantized Data entry's blocks, put together from the encoded records.
//!
//! The merge thread reads a batch of clusters' records and writes a batch of blocks; the pool puts
//! the blocks of a batch together meanwhile, through [`Pool::pipeline`]. Every read and write
//! stays on the merge thread.

use std::ops::Range;

use rayon::prelude::*;

use super::data::BlockWriter;
use super::records::{MergedRecords, RecordHeader, RecordLayout};
use crate::vector::limits::BLOCK_BATCH_BYTES;
use crate::vector::pool::{BatchIo, Pool};
use crate::vector::storage::blocks::{block_len, column_range};
use crate::vector::storage::metadata::Slot;
use crate::vector::BlockAddress;
use crate::{DocId, TantivyError};

/// Writes quantized blocks in cluster order from the encoded records, and points each primary
/// row's document at it. A cluster without records has no block.
pub(super) fn write_encoded_blocks(
    records: &mut MergedRecords,
    blocks: &mut BlockWriter,
    locations: &mut [BlockAddress],
    num_centroids: usize,
) -> crate::Result<()> {
    let layout = RecordLayout::new(blocks.slots);
    let assembler = Assembler {
        slots: blocks.slots,
        layout: &layout,
    };
    let parallel = Pool::Current.threads() > 1;
    let mut io = EncodedBlocks {
        records,
        record_len: layout.len,
        clusters: 0..num_centroids,
        blocks,
        locations,
    };
    Pool::Current.pipeline(&mut io, |batch: &mut BlockBatch| {
        batch.assemble(&assembler, parallel);
        Ok(())
    })
}

/// The merge thread's side: reads the records of a batch of clusters, writes a batch of blocks.
struct EncodedBlocks<'a, 'b, 'w> {
    records: &'a mut MergedRecords,
    record_len: usize,
    /// The clusters not read yet.
    clusters: Range<usize>,
    blocks: &'a mut BlockWriter<'b, 'w>,
    locations: &'a mut [BlockAddress],
}

impl BatchIo<BlockBatch> for EncodedBlocks<'_, '_, '_> {
    /// Replaces `batch` with the next clusters: one, and others while their records take up to
    /// [`BLOCK_BATCH_BYTES`].
    fn read(&mut self, batch: &mut BlockBatch) -> crate::Result<bool> {
        batch.clusters.clear();
        batch.records.clear();
        let num_centroids = self.clusters.end;
        let mut held = 0;
        while batch.clusters.is_empty() || held < BLOCK_BATCH_BYTES {
            if self.blocks.cancel.wants_cancel() {
                return Err(TantivyError::Cancelled);
            }
            let Some(cluster) = self.clusters.next() else {
                break;
            };
            let first = batch.records.len() / self.record_len;
            while self.records.take_some(cluster as u32, &mut batch.records)? {
                if self.blocks.cancel.wants_cancel() {
                    return Err(TantivyError::Cancelled);
                }
            }
            let encoded = first..batch.records.len() / self.record_len;
            assert!(
                self.records.peek().is_none_or(
                    |(next, _)| cluster < next as usize && (next as usize) < num_centroids
                ),
                "encoded records out of cluster order"
            );
            held += encoded.len() * self.record_len;
            batch.clusters.push(ClusterInput { cluster, encoded });
        }
        assert!(
            !self.clusters.is_empty() || self.records.peek().is_none(),
            "encoded records past the last cluster"
        );
        Ok(!batch.clusters.is_empty())
    }

    /// Writes the blocks, and points the documents of their primary rows at them.
    fn write(&mut self, batch: &mut BlockBatch) -> crate::Result<()> {
        let rows = batch.clusters.iter().map(|input| input.encoded.len());
        self.blocks.write_blocks(rows, &batch.bytes)?;
        for (input, block) in batch.clusters.iter().zip(&batch.blocks) {
            for &(doc, row) in &block.primaries {
                self.locations[doc as usize] = BlockAddress::new(input.cluster as u32, row);
            }
        }
        Ok(())
    }
}

/// One cluster of a batch.
struct ClusterInput {
    cluster: usize,
    /// Its records among the batch's.
    encoded: Range<usize>,
}

/// Consecutive clusters on their way from the read to the write.
#[derive(Default)]
struct BlockBatch {
    clusters: Vec<ClusterInput>,
    /// The records of every cluster, in no order within a cluster.
    records: Vec<u8>,
    /// What each cluster's block was put together with, and past them room for larger batches.
    blocks: Vec<AssembledBlock>,
    /// The blocks as they are written, one after the other, their padding included.
    bytes: Vec<u8>,
}

impl BlockBatch {
    /// Puts the blocks together, a cluster per task on the pool when `parallel`.
    fn assemble(&mut self, assembler: &Assembler, parallel: bool) {
        let clusters = self.clusters.len();
        if self.blocks.len() < clusters {
            self.blocks.resize_with(clusters, AssembledBlock::default);
        }
        let blocks = &mut self.blocks[..clusters];
        let parts = assembler.divide(&self.clusters, &mut self.bytes);
        let records = &self.records[..];
        let fill = |((cluster, block), bytes)| assembler.fill(cluster, records, block, bytes);
        if parallel {
            let each = self.clusters.par_iter().zip(blocks).zip(parts);
            each.for_each(fill);
        } else {
            let each = self.clusters.iter().zip(blocks).zip(parts);
            each.for_each(fill);
        }
    }
}

/// The room one cluster's block is put together in.
#[derive(Default)]
struct AssembledBlock {
    /// The documents with their primary in the cluster, and its row.
    primaries: Vec<(DocId, u32)>,
    /// The cluster's records in document order: the document, above the record's position, above
    /// whether it is the document's primary.
    order: Vec<u64>,
}

/// Puts blocks together from their records. Holds no reader: the pool shares it.
struct Assembler<'a> {
    slots: &'a [Slot],
    layout: &'a RecordLayout,
}

impl Assembler<'_> {
    /// The part of `bytes`, sized for all of them, that the block of each of `clusters` takes.
    fn divide<'b>(&self, clusters: &[ClusterInput], bytes: &'b mut Vec<u8>) -> Vec<&'b mut [u8]> {
        let len = |cluster: &ClusterInput| assembled_len(self.slots, cluster.encoded.len());
        bytes.resize(clusters.iter().map(len).sum(), 0);
        let mut rest = &mut bytes[..];
        let part = |cluster| {
            let (part, after) = std::mem::take(&mut rest).split_at_mut(len(cluster));
            rest = after;
            part
        };
        clusters.iter().map(part).collect()
    }

    /// Fills `bytes` with the block of `cluster`: its rows ordered by document, column by column,
    /// with the padding between columns and after the last zeroed.
    fn fill(
        &self,
        cluster: &ClusterInput,
        records: &[u8],
        block: &mut AssembledBlock,
        mut bytes: &mut [u8],
    ) {
        let AssembledBlock { primaries, order } = block;
        primaries.clear();
        let rows = cluster.encoded.len();
        if rows == 0 {
            return;
        }
        let len = self.layout.len;
        let records = &records[cluster.encoded.start * len..cluster.encoded.end * len];
        order.clear();
        order.extend(records.chunks_exact(len).zip(0u64..).map(|(record, at)| {
            let RecordHeader { doc, primary, .. } = RecordHeader::read(record);
            u64::from(doc) << 32 | at << 1 | u64::from(primary)
        }));
        order.sort_unstable();
        debug_assert!(
            order.windows(2).all(|pair| pair[0] >> 32 < pair[1] >> 32),
            "a document has two rows in cluster {}",
            cluster.cluster
        );
        let mut at = 0;
        for (idx, slot) in self.slots.iter().enumerate() {
            let range = column_range(self.slots, rows, idx);
            let (padding, rest) = bytes.split_at_mut(range.start - at);
            padding.fill(0);
            let (column, rest) = rest.split_at_mut(range.len());
            (at, bytes) = (range.end, rest);
            if idx == self.layout.doc_ids_slot {
                fill_documents(order, column, primaries);
            } else {
                let offset = self.layout.offset(idx);
                let fields = order.iter().map(|&place| {
                    // The record's position, below the document.
                    let record = (place as u32 >> 1) as usize;
                    &records[record * len + offset..]
                });
                match slot.stride as usize {
                    2 => copy_fields::<2>(fields, column),
                    4 => copy_fields::<4>(fields, column),
                    stride => {
                        for (field, to) in fields.zip(column.chunks_exact_mut(stride)) {
                            to.copy_from_slice(&field[..stride]);
                        }
                    }
                }
            }
        }
        bytes.fill(0);
    }
}

/// Fills a block's column of documents from `order`, and notes the primaries among its rows. With
/// replicas about half the rows are primaries, in no pattern, so every row is noted and the next
/// row takes the place of one that is not.
fn fill_documents(order: &[u64], column: &mut [u8], primaries: &mut Vec<(DocId, u32)>) {
    primaries.resize(order.len(), (0, 0));
    let mut found = 0;
    for ((&place, to), row) in order.iter().zip(column.as_chunks_mut().0).zip(0u32..) {
        let doc = (place >> 32) as DocId;
        *to = doc.to_le_bytes();
        primaries[found] = (doc, row);
        found += usize::from(place & 1 == 1);
    }
    primaries.truncate(found);
}

/// Bytes of a block of `rows` rows; a cluster without rows has none.
pub(super) fn assembled_len(slots: &[Slot], rows: usize) -> usize {
    match rows {
        0 => 0,
        rows => block_len(slots, rows),
    }
}

/// Copies the `N` bytes each of `fields` starts with into `column`, one after the other.
fn copy_fields<'a, const N: usize>(fields: impl Iterator<Item = &'a [u8]>, column: &mut [u8]) {
    for (field, to) in fields.zip(column.as_chunks_mut::<N>().0) {
        *to = *field.first_chunk().expect("a record holds its fields");
    }
}
