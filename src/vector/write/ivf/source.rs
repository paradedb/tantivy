//! Merge-time [`VectorSource`]: sampled rows for train, every row for assign.

use std::ops::Range;
use std::sync::Arc;

use super::stages;
use crate::indexer::segment_updater::CancelSentinel;
use crate::vector::clustering::{
    decode_row_into, IvfMatrix, IvfTrainingBatch, IvfTrainingVectors, VectorSource,
};
use crate::vector::limits::{rows_within, ROW_BATCH_BYTES};
use crate::vector::storage::quantized::ReadScratch;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::write::RowAddress;
use crate::{DocId, TantivyError};

/// Merge rows scanned in source storage order.
pub(super) struct MergeVectorSource<'a> {
    rows: &'a [(RowAddress, DocId)],
    reader: RowReader<'a>,
    /// The rows a read at scan positions asks for.
    picked: Vec<(RowAddress, DocId)>,
    pub(super) reads: usize,
}

impl<'a> MergeVectorSource<'a> {
    pub(super) fn new(
        readers: &'a [Arc<VectorIndexReader>],
        rows: &'a [(RowAddress, DocId)],
        dim: usize,
        cancel: &'a dyn CancelSentinel,
    ) -> Self {
        MergeVectorSource {
            rows,
            reader: RowReader {
                readers,
                dim,
                cancel,
                scratch: ReadScratch::default(),
                order: Vec::new(),
            },
            picked: Vec::new(),
            reads: 0,
        }
    }
}

impl<'a> MergeVectorSource<'a> {
    /// The rows in `range` of scan order.
    fn requested(&self, range: Range<usize>) -> crate::Result<&'a [(RowAddress, DocId)]> {
        let rows = self.rows;
        rows.get(range.clone()).ok_or_else(|| {
            TantivyError::InvalidArgument(format!(
                "vector source range {range:?} is out of bounds for {} rows",
                rows.len()
            ))
        })
    }

    /// Replaces [`Self::picked`] with the rows at the scan positions `rows`.
    fn pick(&mut self, rows: &[u32]) -> crate::Result<()> {
        self.picked.clear();
        for &row in rows {
            let Some(&at) = self.rows.get(row as usize) else {
                return Err(TantivyError::InvalidArgument(format!(
                    "vector source row {row} is out of bounds for {} rows",
                    self.rows.len()
                )));
            };
            self.picked.push(at);
        }
        Ok(())
    }
}

/// Reads requested rows in storage order and decodes each into its request slot.
struct RowReader<'a> {
    readers: &'a [Arc<VectorIndexReader>],
    dim: usize,
    cancel: &'a dyn CancelSentinel,
    scratch: ReadScratch,
    /// Request slots sorted by source address.
    order: Vec<u32>,
}

impl RowReader<'_> {
    /// Decodes `requested` into a new batch in request order.
    fn load(&mut self, requested: &[(RowAddress, DocId)]) -> crate::Result<IvfTrainingVectors> {
        if self.cancel.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        let mut values = vec![0.0; requested.len() * self.dim];
        let mut doc_ids = vec![0; requested.len()];
        self.decode(requested, &mut values, Some(&mut doc_ids))?;
        Ok(IvfTrainingVectors::F32(IvfTrainingBatch {
            doc_ids,
            matrix: IvfMatrix {
                values,
                rows: requested.len(),
                dims: self.dim,
            },
        }))
    }

    /// Replaces `values` with `requested`, decoded in request order. Polls cancellation.
    fn decode_into(
        &mut self,
        requested: &[(RowAddress, DocId)],
        values: &mut Vec<f32>,
    ) -> crate::Result<()> {
        if self.cancel.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        let len = requested.len() * self.dim;
        if values.capacity() < len {
            // Every value is overwritten, so growing in place would copy for nothing.
            *values = vec![0.0; len];
        } else {
            values.resize(len, 0.0);
        }
        self.decode(requested, values, None)
    }

    /// Fills `values` (`requested.len() * dim`) and, when given, `doc_ids` (`requested.len()`) in
    /// request order. Each segment's rows are fetched ascending through planned reads, so a request
    /// of scattered positions costs one forward pass per segment.
    fn decode(
        &mut self,
        requested: &[(RowAddress, DocId)],
        values: &mut [f32],
        mut doc_ids: Option<&mut [DocId]>,
    ) -> crate::Result<()> {
        let dim = self.dim;
        debug_assert_eq!(values.len(), requested.len() * dim);
        if let Some(doc_ids) = &doc_ids {
            debug_assert_eq!(doc_ids.len(), requested.len());
        }
        let address = |slot: u32| requested[slot as usize].0;
        let _reading = stages::reading();
        stages::full_rows(requested.iter().map(|(from, _)| {
            let at = from.block_address;
            (from.segment_ord, at.block, at.row)
        }));
        self.order.clear();
        self.order.extend(0..requested.len() as u32);
        self.order.sort_unstable_by_key(|&slot| address(slot));

        let mut remaining = self.order.as_slice();
        while let Some(&first) = remaining.first() {
            let segment_ord = address(first).segment_ord;
            let block = address(first).block_address.block;
            let run_len = remaining.partition_point(|&slot| {
                address(slot).segment_ord == segment_ord
                    && address(slot).block_address.block == block
            });
            let (run, rest) = remaining.split_at(run_len);
            remaining = rest;
            let reader = &self.readers[segment_ord as usize];
            for chunk in run.chunks(rows_within(ROW_BATCH_BYTES, dim * size_of::<f32>())) {
                if self.cancel.wants_cancel() {
                    return Err(TantivyError::Cancelled);
                }
                self.scratch.rows.clear();
                self.scratch.rows.extend(
                    chunk
                        .iter()
                        .map(|&slot| address(slot).block_address.row as usize),
                );
                self.scratch.rows.dedup();
                let batch = reader.read_vector_rows_planned(block as usize, &mut self.scratch)?;
                let mut slots = chunk.iter().copied().peekable();
                for (row, bytes) in batch.iter() {
                    while let Some(slot) =
                        slots.next_if(|&slot| address(slot).block_address.row as usize == row)
                    {
                        let slot = slot as usize;
                        decode_row_into::<f32>(bytes, &mut values[slot * dim..(slot + 1) * dim])?;
                        if let Some(doc_ids) = doc_ids.as_deref_mut() {
                            doc_ids[slot] = requested[slot].1;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl VectorSource for MergeVectorSource<'_> {
    fn num_rows(&self) -> usize {
        self.rows.len()
    }

    fn read_range(&mut self, range: Range<usize>) -> crate::Result<IvfTrainingVectors> {
        let requested = self.requested(range)?;
        let batch = self.reader.load(requested)?;
        self.reads += requested.len();
        Ok(batch)
    }

    fn read_range_into(&mut self, range: Range<usize>, values: &mut Vec<f32>) -> crate::Result<()> {
        let requested = self.requested(range)?;
        self.reader.decode_into(requested, values)?;
        self.reads += requested.len();
        Ok(())
    }

    fn read_rows(&mut self, rows: &[u32]) -> crate::Result<IvfTrainingVectors> {
        self.pick(rows)?;
        let batch = self.reader.load(&self.picked)?;
        self.reads += rows.len();
        Ok(batch)
    }

    fn read_rows_into(&mut self, rows: &[u32], values: &mut Vec<f32>) -> crate::Result<()> {
        self.pick(rows)?;
        self.reader.decode_into(&self.picked, values)?;
        self.reads += rows.len();
        Ok(())
    }

    fn wants_cancel(&self) -> bool {
        self.reader.cancel.wants_cancel()
    }
}
