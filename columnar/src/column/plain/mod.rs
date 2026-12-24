//! Plain-encoded `Str` and `Bytes` columns.
//!
//! Unlike dictionary encoded columns, plain columns store the values themselves, without
//! term ordinals. This is better suited to columns with a high cardinality.
//!
//! Values are stored in self-contained blocks of at most 100,000 values and at most 10 MiB of raw
//! bytes, so reading a value only requires reading its block. A block is raw, compressed with
//! OnPair16 with its own dictionary, or fixed. A fixed block holds values of the same length
//! without offsets, so a reader can read one of its values without the rest of the block.
//!
//! Lookup of a value:
//! - doc -> value idx: the `ColumnIndex`, as for any other column.
//! - value idx -> block: the block index, loaded when the column is opened.
//! - block, slot -> bytes: the offsets of the block, or `slot * value_num_bytes` in a fixed block.
//!   An OnPair16 block decodes the bytes with its dictionary.
//!
//! The format is described in `LAYOUT.md`, next to this file.

mod block;
mod block_index;
mod serializer;

use std::ops::{Deref, Range};
use std::sync::Arc;
use std::{fmt, io};

use common::OwnedBytes;
use common::file_slice::FileSlice;
pub(crate) use serializer::{PLAIN_BLOCK_MAX_NUM_VALUES, PlainColumnSerializer};

use self::block::{
    BLOCK_KIND_FIXED, FIXED_HEADER_NUM_BYTES, append_fixed_values, fixed_block_value_num_bytes,
};
#[doc(hidden)]
pub use self::block::{PlainBlock, encode_block};
use self::block_index::PlainBlockIndex;
use crate::column_index::{ColumnIndex, open_column_index};
use crate::{Cardinality, DocId, RowId, Version};

/// Version of the layout of a plain column without fixed blocks.
const PLAIN_FORMAT_VERSION_WITHOUT_FIXED_BLOCKS: u8 = 1;

/// Version of the layout of a plain column with at least one fixed block. A reader that does not
/// know fixed blocks then fails when it opens the column, not when it reads a fixed block.
const PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS: u8 = 2;

/// `block_index_num_bytes: u32 | column_index_num_bytes: u32 | format_version: u8`
const PLAIN_FOOTER_NUM_BYTES: usize = 9;

/// A sparse read costs about as much as one page of a block load, in a directory that reads in
/// pages of 8 KB, as `pg_search` does.
const SPARSE_READ_COST_IN_BYTES: u64 = 8 << 10;

fn invalid_data(msg: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Returns the cost of the read of one candidate value, in values of a block scan, for a column
/// whose first block is a fixed block of `first_block_value_num_bytes` bytes per value, if any.
#[doc(hidden)]
pub fn plain_candidate_read_cost_in_values(first_block_value_num_bytes: Option<usize>) -> u64 {
    match first_block_value_num_bytes {
        Some(value_num_bytes) => (SPARSE_READ_COST_IN_BYTES / value_num_bytes.max(1) as u64).max(1),
        // Without sparse reads, a candidate loads its block.
        None => PLAIN_BLOCK_MAX_NUM_VALUES as u64,
    }
}

/// Returns the value length of the first block of the plain column `column_bytes` if it is a
/// fixed block. Reads only the header of the block.
pub(crate) fn first_block_fixed_value_num_bytes(
    column_bytes: &FileSlice,
) -> io::Result<Option<usize>> {
    if column_bytes.num_bytes().get_bytes()
        < (FIXED_HEADER_NUM_BYTES + PLAIN_FOOTER_NUM_BYTES) as u64
    {
        return Err(invalid_data("truncated plain column"));
    }
    // A column without blocks starts with a block index of 0 blocks, whose first byte is 0.
    let header = column_bytes.read_bytes_slice(0..FIXED_HEADER_NUM_BYTES)?;
    let (kind, value_num_bytes) = header.as_slice().split_at(1);
    if kind[0] != BLOCK_KIND_FIXED {
        return Ok(None);
    }
    let value_num_bytes: [u8; 4] = value_num_bytes.try_into().expect("a u32 follows the kind");
    Ok(Some(u32::from_le_bytes(value_num_bytes) as usize))
}

/// A plain-encoded `Bytes` column.
///
/// Cheap to clone. Reading values requires a [`PlainValueReader`], see
/// [`PlainBytesColumn::reader`] and [`PlainBytesColumn::sparse_reader`].
#[derive(Clone)]
pub struct PlainBytesColumn {
    inner: Arc<PlainBytesColumnInner>,
}

struct PlainBytesColumnInner {
    column_index: ColumnIndex,
    block_index: PlainBlockIndex,
    /// The blocks, read lazily, one at a time.
    blocks: FileSlice,
    has_fixed_blocks: bool,
}

impl fmt::Debug for PlainBytesColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlainBytesColumn")
            .field("cardinality", &self.get_cardinality())
            .field("num_values", &self.num_values())
            .field("num_blocks", &self.num_blocks())
            .finish()
    }
}

impl PlainBytesColumn {
    /// Returns a column without any value.
    pub fn empty(num_docs: u32) -> PlainBytesColumn {
        PlainBytesColumn::from_inner(PlainBytesColumnInner {
            column_index: ColumnIndex::Empty { num_docs },
            block_index: PlainBlockIndex::empty(),
            blocks: FileSlice::empty(),
            has_fixed_blocks: false,
        })
    }

    /// Opens a plain column. Only the footer, the block index and the column index are read.
    pub(crate) fn open(
        file_slice: FileSlice,
        format_version: Version,
    ) -> io::Result<PlainBytesColumn> {
        let num_bytes = file_slice.num_bytes().get_bytes() as usize;
        if num_bytes < PLAIN_FOOTER_NUM_BYTES {
            return Err(invalid_data("truncated plain column"));
        }
        let footer_start = num_bytes - PLAIN_FOOTER_NUM_BYTES;
        let footer_data = file_slice.read_bytes_slice(footer_start..num_bytes)?;
        let (footer_4_bytes, _) = footer_data.as_slice()[..8].as_chunks::<4>();
        let block_index_num_bytes = u32::from_le_bytes(footer_4_bytes[0]) as usize;
        let column_index_num_bytes = u32::from_le_bytes(footer_4_bytes[1]) as usize;
        let has_fixed_blocks = match footer_data.as_slice()[8] {
            PLAIN_FORMAT_VERSION_WITHOUT_FIXED_BLOCKS => false,
            PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS => true,
            plain_format_version => {
                return Err(invalid_data(format!(
                    "unknown plain column format version {plain_format_version}"
                )));
            }
        };
        let blocks_num_bytes = footer_start
            .checked_sub(block_index_num_bytes + column_index_num_bytes)
            .ok_or_else(|| invalid_data("truncated plain column"))?;
        let metadata: OwnedBytes = file_slice.read_bytes_slice(blocks_num_bytes..footer_start)?;
        let (block_index_bytes, column_index_bytes) = metadata.split(block_index_num_bytes);
        let block_index = PlainBlockIndex::open(block_index_bytes)?;
        let column_index =
            open_column_index(FileSlice::new(Arc::new(column_index_bytes)), format_version)?;
        if block_index.blocks_num_bytes() != blocks_num_bytes as u64 {
            return Err(invalid_data(
                "the plain block index does not match the blocks",
            ));
        }
        Ok(PlainBytesColumn::from_inner(PlainBytesColumnInner {
            column_index,
            block_index,
            blocks: file_slice.slice(0..blocks_num_bytes),
            has_fixed_blocks,
        }))
    }

    fn from_inner(inner: PlainBytesColumnInner) -> PlainBytesColumn {
        PlainBytesColumn {
            inner: Arc::new(inner),
        }
    }

    /// Returns the index mapping docs to value idxs.
    pub fn column_index(&self) -> &ColumnIndex {
        &self.inner.column_index
    }

    pub fn into_column_index(self) -> ColumnIndex {
        // Avoids the clone when this is the last reference to the column.
        match Arc::try_unwrap(self.inner) {
            Ok(inner) => inner.column_index,
            Err(inner) => inner.column_index.clone(),
        }
    }

    pub fn get_cardinality(&self) -> Cardinality {
        self.inner.column_index.get_cardinality()
    }

    /// Returns the number of values in the column.
    pub fn num_values(&self) -> u32 {
        self.inner.block_index.num_values()
    }

    /// Returns the number of docs in the column.
    pub fn num_docs(&self) -> u32 {
        // A full column has one value per doc.
        self.inner
            .column_index
            .num_docs()
            .unwrap_or_else(|| self.num_values())
    }

    /// Returns the number of blocks in the column.
    pub fn num_blocks(&self) -> u32 {
        self.inner.block_index.num_blocks()
    }

    /// Returns true if the column has a fixed block.
    pub fn has_fixed_blocks(&self) -> bool {
        self.inner.has_fixed_blocks
    }

    /// Returns the range of the blocks holding the values of `doc`.
    ///
    /// The range is empty if `doc` has no value. The values of a doc can span several blocks.
    pub fn block_range_for_doc(&self, doc: DocId) -> Range<u32> {
        let value_range = self.inner.column_index.value_row_ids(doc);
        if value_range.is_empty() {
            return 0..0;
        }
        let first_block = self.inner.block_index.block_containing(value_range.start);
        if value_range.len() == 1 {
            return first_block..first_block + 1;
        }
        let last_block = self.inner.block_index.block_containing(value_range.end - 1);
        first_block..last_block + 1
    }

    /// Returns a reader that loads the whole block of a value to read it.
    ///
    /// Use it for scans and for many values of each block.
    pub fn reader(&self) -> PlainValueReader {
        PlainValueReader {
            column: self.clone(),
            current_block: None,
            sparse_blocks: None,
            value_buffer: Vec::new(),
            value_offsets: Vec::new(),
        }
    }

    /// Returns a reader that reads a value of a fixed block without the rest of the block.
    ///
    /// Use it for a few values per block.
    pub fn sparse_reader(&self) -> PlainValueReader {
        if !self.inner.has_fixed_blocks {
            // A column without fixed blocks has no value to read on its own.
            return self.reader();
        }
        PlainValueReader {
            column: self.clone(),
            current_block: None,
            sparse_blocks: Some(vec![SparseBlock::Unread; self.num_blocks() as usize]),
            value_buffer: Vec::new(),
            value_offsets: Vec::new(),
        }
    }

    fn block_bytes(&self, block_id: u32) -> FileSlice {
        let byte_range = self.inner.block_index.byte_range(block_id);
        self.inner
            .blocks
            .slice(byte_range.start as usize..byte_range.end as usize)
    }

    fn load_block(&self, block_id: u32) -> io::Result<PlainBlock> {
        let byte_range = self.inner.block_index.byte_range(block_id);
        let block_bytes = self
            .inner
            .blocks
            .read_bytes_slice(byte_range.start as usize..byte_range.end as usize)?;
        let num_values = self.inner.block_index.value_range(block_id).len() as u32;
        Ok(PlainBlock::open(block_bytes, num_values))
    }

    /// Returns the value length of block `block_id` if it is a fixed block. Reads at most the
    /// header of the block.
    fn read_fixed_value_num_bytes(&self, block_id: u32) -> io::Result<Option<usize>> {
        let block_bytes = self.block_bytes(block_id);
        let block_num_bytes = block_bytes.num_bytes().get_bytes();
        let num_values = self.inner.block_index.value_range(block_id).len() as u32;
        let header = block_bytes.read_bytes_slice(0..FIXED_HEADER_NUM_BYTES)?;
        fixed_block_value_num_bytes(header.as_slice(), block_num_bytes, num_values)
    }
}

#[cfg(test)]
impl PlainBytesColumn {
    /// Returns the kind of each block.
    pub(crate) fn block_kinds(&self) -> Vec<&'static str> {
        (0..self.num_blocks())
            .map(|block_id| match self.load_block(block_id).unwrap() {
                PlainBlock::Raw(_) => "raw",
                PlainBlock::OnPair16(_) => "onpair16",
                PlainBlock::Fixed(_) => "fixed",
            })
            .collect()
    }
}

/// A plain-encoded `Str` column. Values are checked to be valid UTF-8 when they are read as
/// strings.
#[derive(Clone)]
pub struct PlainStrColumn(PlainBytesColumn);

impl fmt::Debug for PlainStrColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlainStrColumn")
            .field("cardinality", &self.get_cardinality())
            .field("num_values", &self.num_values())
            .field("num_blocks", &self.num_blocks())
            .finish()
    }
}

impl PlainStrColumn {
    pub fn wrap(plain_bytes_column: PlainBytesColumn) -> PlainStrColumn {
        PlainStrColumn(plain_bytes_column)
    }

    pub fn empty(num_docs: u32) -> PlainStrColumn {
        PlainStrColumn(PlainBytesColumn::empty(num_docs))
    }
}

impl Deref for PlainStrColumn {
    type Target = PlainBytesColumn;

    fn deref(&self) -> &PlainBytesColumn {
        &self.0
    }
}

impl From<PlainStrColumn> for PlainBytesColumn {
    fn from(plain_str_column: PlainStrColumn) -> PlainBytesColumn {
        plain_str_column.0
    }
}

/// Reads the values of a plain column.
///
/// Keeps the last block it loaded, so reading the values in increasing order loads each block
/// once. A reader is meant to be owned by a single consumer.
pub struct PlainValueReader {
    column: PlainBytesColumn,
    /// The block holding the last value read.
    current_block: Option<CurrentBlock>,
    /// For a sparse reader only, the kind of each block, by block id.
    sparse_blocks: Option<Vec<SparseBlock>>,
    /// Holds the value returned by `read_value` when it is not a view on a loaded block, and the
    /// values of a run of `for_each_value_run` that are not views.
    value_buffer: Vec<u8>,
    /// The offsets of the values of a run of `for_each_value_run` in `value_buffer`.
    value_offsets: Vec<u32>,
}

/// The values of a run of values of one block, see [`PlainValueReader::for_each_value_run`].
pub enum PlainValues<'a> {
    /// Values of `value_num_bytes` bytes each, concatenated.
    Fixed {
        bytes: &'a [u8],
        value_num_bytes: usize,
    },
    /// Value `i` is `data[offsets[i] as usize..offsets[i + 1] as usize]`.
    Offsets { data: &'a [u8], offsets: &'a [u32] },
}

/// The kind of a block, for a sparse reader.
#[derive(Clone, Copy)]
enum SparseBlock {
    /// The kind of the block is not known yet.
    Unread,
    Fixed {
        value_num_bytes: usize,
        /// The sparse reads of one visit of the block that cost about as much as its load.
        sparse_read_budget: u64,
    },
    /// A block loaded whole on each visit.
    Loaded,
}

struct CurrentBlock {
    block_id: u32,
    /// The first value idx of the block.
    value_start: RowId,
    num_values: u32,
    /// `num_values` for a loaded block and 0 for a sparse block, so that `seek` counts each read
    /// of a sparse block.
    num_loaded_values: u32,
    /// The sparse reads left before the next read loads the block.
    sparse_reads_left: u64,
    values: BlockValues,
}

enum BlockValues {
    Loaded(PlainBlock),
    /// A fixed block of a sparse reader. Each value is read on its own from `values`.
    Sparse {
        values: FileSlice,
        value_num_bytes: usize,
    },
}

impl BlockValues {
    /// Precondition: `slot` is less than the number of values of the block.
    #[inline]
    fn value<'a>(&'a self, slot: u32, buffer: &'a mut Vec<u8>) -> io::Result<&'a [u8]> {
        match self {
            BlockValues::Loaded(block) => Ok(block.value(slot, buffer)),
            BlockValues::Sparse { .. } => {
                buffer.clear();
                self.append_value(slot, buffer)?;
                Ok(buffer)
            }
        }
    }

    /// Precondition: `slot` is less than the number of values of the block.
    #[inline]
    fn append_value(&self, slot: u32, output: &mut Vec<u8>) -> io::Result<()> {
        match self {
            BlockValues::Loaded(block) => block.append_value(slot, output),
            BlockValues::Sparse {
                values,
                value_num_bytes,
            } => {
                let start = slot as usize * value_num_bytes;
                let value = values.read_bytes_slice(start..start + value_num_bytes)?;
                output.extend_from_slice(value.as_slice());
            }
        }
        Ok(())
    }

    /// Precondition: `slots.end` is at most the number of values of the block.
    fn append_value_range(
        &self,
        slots: Range<u32>,
        data: &mut Vec<u8>,
        end_offsets: &mut Vec<u32>,
    ) -> io::Result<()> {
        match self {
            BlockValues::Loaded(block) => block.append_value_range(slots, data, end_offsets),
            BlockValues::Sparse {
                values,
                value_num_bytes,
            } => {
                let byte_range =
                    slots.start as usize * value_num_bytes..slots.end as usize * value_num_bytes;
                let range_values = values.read_bytes_slice(byte_range)?;
                append_fixed_values(range_values.as_slice(), *value_num_bytes, data, end_offsets);
            }
        }
        Ok(())
    }
}

impl PlainValueReader {
    /// Returns the column read by this reader.
    pub fn column(&self) -> &PlainBytesColumn {
        &self.column
    }

    /// Makes `current_block` the block containing `value_idx`, loading it only if needed, and
    /// returns the position of the value in the block.
    ///
    /// Panics if `value_idx` is out of range.
    #[inline]
    fn seek(&mut self, value_idx: RowId) -> io::Result<u32> {
        if let Some(current_block) = &self.current_block {
            let slot = value_idx.wrapping_sub(current_block.value_start);
            if slot < current_block.num_loaded_values {
                return Ok(slot);
            }
        }
        self.seek_slow(value_idx)
    }

    fn seek_slow(&mut self, value_idx: RowId) -> io::Result<u32> {
        let in_current_block = self.current_block.as_ref().is_some_and(|current_block| {
            value_idx.wrapping_sub(current_block.value_start) < current_block.num_values
        });
        if !in_current_block {
            self.open_block_for_value(value_idx)?;
        }
        let current_block = self
            .current_block
            .as_mut()
            .expect("the block of the value is open");
        if let BlockValues::Sparse { .. } = current_block.values {
            if current_block.sparse_reads_left > 0 {
                current_block.sparse_reads_left -= 1;
            } else {
                let block = self.column.load_block(current_block.block_id)?;
                current_block.values = BlockValues::Loaded(block);
                current_block.num_loaded_values = current_block.num_values;
            }
        }
        Ok(value_idx - current_block.value_start)
    }

    fn open_block_for_value(&mut self, value_idx: RowId) -> io::Result<()> {
        assert!(
            value_idx < self.column.num_values(),
            "value idx {value_idx} out of range (num values: {})",
            self.column.num_values()
        );
        let block_index = &self.column.inner.block_index;
        // Values are usually read in increasing order.
        let next_block_id = self
            .current_block
            .as_ref()
            .map_or(0, |current_block| current_block.block_id + 1);
        let block_id = if next_block_id < block_index.num_blocks()
            && block_index.value_range(next_block_id).contains(&value_idx)
        {
            next_block_id
        } else {
            block_index.block_containing(value_idx)
        };
        let value_range = block_index.value_range(block_id);
        let (values, sparse_reads_left) = self.open_block_values(block_id)?;
        let num_values = value_range.len() as u32;
        let num_loaded_values = match values {
            BlockValues::Loaded(_) => num_values,
            BlockValues::Sparse { .. } => 0,
        };
        self.current_block = Some(CurrentBlock {
            block_id,
            value_start: value_range.start,
            num_values,
            num_loaded_values,
            sparse_reads_left,
            values,
        });
        Ok(())
    }

    /// Returns the values of block `block_id`, and the sparse reads left before a read loads it.
    fn open_block_values(&mut self, block_id: u32) -> io::Result<(BlockValues, u64)> {
        let Some(sparse_blocks) = &mut self.sparse_blocks else {
            return Ok((BlockValues::Loaded(self.column.load_block(block_id)?), 0));
        };
        let sparse_block = &mut sparse_blocks[block_id as usize];
        if let SparseBlock::Unread = sparse_block {
            let block_num_bytes = self.column.block_bytes(block_id).num_bytes().get_bytes();
            let sparse_read_budget = block_num_bytes / SPARSE_READ_COST_IN_BYTES;
            // A block with a budget under 2 costs no more to load than its header and one value.
            let value_num_bytes = if sparse_read_budget >= 2 {
                self.column.read_fixed_value_num_bytes(block_id)?
            } else {
                None
            };
            *sparse_block = match value_num_bytes {
                Some(value_num_bytes) => SparseBlock::Fixed {
                    value_num_bytes,
                    sparse_read_budget,
                },
                None => SparseBlock::Loaded,
            };
        }
        if let SparseBlock::Fixed {
            value_num_bytes,
            sparse_read_budget,
        } = *sparse_block
        {
            let values = self
                .column
                .block_bytes(block_id)
                .slice_from(FIXED_HEADER_NUM_BYTES);
            let values = BlockValues::Sparse {
                values,
                value_num_bytes,
            };
            return Ok((values, sparse_read_budget));
        }
        Ok((BlockValues::Loaded(self.column.load_block(block_id)?), 0))
    }

    /// Read bytes of the value for value_idx and append them to `output`.
    ///
    /// Output is NOT cleared beforehand.
    #[inline]
    pub fn append_value(&mut self, value_idx: RowId, output: &mut Vec<u8>) -> io::Result<()> {
        let slot = self.seek(value_idx)?;
        let current_block = self
            .current_block
            .as_ref()
            .expect("seek sets the current block");
        current_block.values.append_value(slot, output)
    }

    /// Returns the bytes of the value `value_idx`, valid until the next call on the reader.
    ///
    /// Unlike `append_value`, it does not copy the value when its block is loaded whole and is
    /// a raw or a fixed block.
    // A Top K reads one value per doc. The call costs more than the read of a value in a loaded
    // block.
    #[inline(always)]
    pub fn read_value(&mut self, value_idx: RowId) -> io::Result<&[u8]> {
        let slot = self.seek(value_idx)?;
        let current_block = self
            .current_block
            .as_ref()
            .expect("seek sets the current block");
        current_block.values.value(slot, &mut self.value_buffer)
    }

    /// Appends the values `value_range` to `data`, and the end of each one in `data` to
    /// `end_offsets`.
    ///
    /// With `end_offsets` starting as `[data.len()]`, value `i` of the range is at
    /// `data[end_offsets[i]..end_offsets[i + 1]]`.
    pub fn append_value_range(
        &mut self,
        value_range: Range<RowId>,
        data: &mut Vec<u8>,
        end_offsets: &mut Vec<u32>,
    ) -> io::Result<()> {
        assert!(
            value_range.end <= self.column.num_values(),
            "value range {value_range:?} out of range (num values: {})",
            self.column.num_values()
        );
        let mut value_idx = value_range.start;
        while value_idx < value_range.end {
            let slot = self.seek(value_idx)?;
            let current_block = self
                .current_block
                .as_ref()
                .expect("seek sets the current block");
            let num_values = (value_range.end - value_idx).min(current_block.num_values - slot);
            current_block
                .values
                .append_value_range(slot..slot + num_values, data, end_offsets)?;
            value_idx += num_values;
        }
        assert!(
            data.len() <= u32::MAX as usize,
            "the values of a plain column batch should fit in 4 GiB"
        );
        Ok(())
    }

    /// Calls `visit` with each run of the values `value_range` within one block, and with the idx
    /// of the first value of the run. Only the values of a block that is not fixed are copied into
    /// the reader's buffer.
    pub fn for_each_value_run(
        &mut self,
        value_range: Range<RowId>,
        mut visit: impl FnMut(RowId, PlainValues<'_>),
    ) -> io::Result<()> {
        assert!(
            value_range.end <= self.column.num_values(),
            "value range {value_range:?} out of range (num values: {})",
            self.column.num_values()
        );
        let mut value_idx = value_range.start;
        while value_idx < value_range.end {
            let slot = self.seek(value_idx)?;
            let current_block = self
                .current_block
                .as_ref()
                .expect("seek sets the current block");
            let num_values = (value_range.end - value_idx).min(current_block.num_values - slot);
            let slots = slot..slot + num_values;
            match &current_block.values {
                BlockValues::Loaded(block) => {
                    if let Some((bytes, value_num_bytes)) = block.fixed_values(slots.clone()) {
                        visit(
                            value_idx,
                            PlainValues::Fixed {
                                bytes,
                                value_num_bytes,
                            },
                        );
                    } else {
                        self.value_buffer.clear();
                        self.value_offsets.clear();
                        self.value_offsets.push(0);
                        block.append_value_range(
                            slots,
                            &mut self.value_buffer,
                            &mut self.value_offsets,
                        );
                        visit(
                            value_idx,
                            PlainValues::Offsets {
                                data: &self.value_buffer,
                                offsets: &self.value_offsets,
                            },
                        );
                    }
                }
                BlockValues::Sparse {
                    values,
                    value_num_bytes,
                } => {
                    let bytes = values.read_bytes_slice(
                        slots.start as usize * value_num_bytes
                            ..slots.end as usize * value_num_bytes,
                    )?;
                    visit(
                        value_idx,
                        PlainValues::Fixed {
                            bytes: bytes.as_slice(),
                            value_num_bytes: *value_num_bytes,
                        },
                    );
                }
            }
            value_idx += num_values;
        }
        Ok(())
    }

    /// Appends the value `value_idx` to `output`.
    ///
    /// Returns an `InvalidData` error if the value is not valid UTF-8. `output` is then left
    /// unchanged.
    pub fn append_str_value(&mut self, value_idx: RowId, output: &mut String) -> io::Result<()> {
        let value = self.read_value(value_idx)?;
        let value_str = std::str::from_utf8(value)
            .map_err(|_| invalid_data("plain str value is not valid utf-8"))?;
        output.push_str(value_str);
        Ok(())
    }

    /// Appends the first value of `doc` to `output`.
    ///
    /// Returns false if `doc` has no value.
    #[inline]
    pub fn append_first_value(&mut self, doc: DocId, output: &mut Vec<u8>) -> io::Result<bool> {
        let value_range = self.column.inner.column_index.value_row_ids(doc);
        if value_range.is_empty() {
            return Ok(false);
        }
        self.append_value(value_range.start, output)?;
        Ok(true)
    }

    /// Returns the first value of `doc` as `read_value` does, or `None` if `doc` has no value.
    #[inline]
    pub fn read_first_value(&mut self, doc: DocId) -> io::Result<Option<&[u8]>> {
        let value_range = self.column.inner.column_index.value_row_ids(doc);
        if value_range.is_empty() {
            return Ok(None);
        }
        self.read_value(value_range.start).map(Some)
    }

    /// Calls `callback` with each value of `doc`, in order.
    pub fn for_each_value(
        &mut self,
        doc: DocId,
        mut callback: impl FnMut(&[u8]),
    ) -> io::Result<()> {
        let value_range = self.column.inner.column_index.value_row_ids(doc);
        for value_idx in value_range {
            callback(self.read_value(value_idx)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use common::HasLen;
    use common::file_slice::FileHandle;

    use super::*;
    use crate::column_index::{
        SerializableColumnIndex, SerializableMultivalueIndex, SerializableOptionalIndex,
    };

    fn serialize_full_column(values: &[Vec<u8>]) -> Vec<u8> {
        let mut buffer = Vec::new();
        let mut serializer = PlainColumnSerializer::new(&mut buffer);
        for value in values {
            serializer.add_value(value).unwrap();
        }
        serializer.finish(SerializableColumnIndex::Full).unwrap();
        buffer
    }

    fn open(buffer: Vec<u8>) -> PlainBytesColumn {
        PlainBytesColumn::open(
            FileSlice::from(buffer),
            crate::columnar::PLAIN_CODEC_VERSION,
        )
        .unwrap()
    }

    fn values_for_test(num_values: usize) -> Vec<Vec<u8>> {
        (0..num_values)
            .map(|i| format!("value-{i}-{}", "abc".repeat(i % 7)).into_bytes())
            .collect()
    }

    #[test]
    fn test_full_column_roundtrip() {
        // Several blocks.
        let values = values_for_test(150_000);
        let column = open(serialize_full_column(&values));
        assert_eq!(column.num_values(), 150_000);
        assert_eq!(column.num_docs(), 150_000);
        // About 21 bytes per value: blocks are cut by the number of values.
        assert_eq!(column.num_blocks(), 2);
        assert_eq!(column.get_cardinality(), Cardinality::Full);
        let mut reader = column.reader();
        let mut value = Vec::new();
        for (value_idx, expected_value) in values.iter().enumerate() {
            value.clear();
            reader.append_value(value_idx as u32, &mut value).unwrap();
            assert_eq!(&value, expected_value);
        }
        // Random access, going backward.
        for value_idx in [149_999u32, 70_000, 3, 100_000, 99_999, 0] {
            value.clear();
            reader.append_value(value_idx, &mut value).unwrap();
            assert_eq!(value, values[value_idx as usize]);
        }
        // A range over the block boundary.
        let value_range = 99_990..100_010;
        let mut data = Vec::new();
        let mut end_offsets = vec![0u32];
        reader
            .append_value_range(value_range.clone(), &mut data, &mut end_offsets)
            .unwrap();
        let range_values: Vec<&[u8]> = end_offsets
            .windows(2)
            .map(|bounds| &data[bounds[0] as usize..bounds[1] as usize])
            .collect();
        assert_eq!(
            range_values,
            values[value_range.start as usize..value_range.end as usize]
        );
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_append_value_out_of_range_panics() {
        let values = values_for_test(3);
        let column = open(serialize_full_column(&values));
        let mut value = Vec::new();
        let _ = column.reader().append_value(3, &mut value);
    }

    #[test]
    fn test_optional_column_roundtrip() {
        let values = values_for_test(3);
        let docs_with_value: Vec<RowId> = vec![1, 4, 5];
        let mut buffer = Vec::new();
        let mut serializer = PlainColumnSerializer::new(&mut buffer);
        for value in &values {
            serializer.add_value(value).unwrap();
        }
        serializer
            .finish(SerializableColumnIndex::Optional(
                SerializableOptionalIndex {
                    non_null_row_ids: Box::new(&docs_with_value[..]),
                    num_rows: 7,
                },
            ))
            .unwrap();
        let column = open(buffer);
        assert_eq!(column.num_docs(), 7);
        assert_eq!(column.get_cardinality(), Cardinality::Optional);
        let mut reader = column.reader();
        let mut value = Vec::new();
        for doc in 0..7u32 {
            value.clear();
            let has_value = reader.append_first_value(doc, &mut value).unwrap();
            match docs_with_value
                .iter()
                .position(|&doc_with_value| doc_with_value == doc)
            {
                Some(value_idx) => {
                    assert!(has_value);
                    assert_eq!(value, values[value_idx]);
                }
                None => assert!(!has_value),
            }
        }
        assert_eq!(column.block_range_for_doc(4), 0..1);
        assert_eq!(column.block_range_for_doc(0), 0..0);
    }

    #[test]
    fn test_empty_column() {
        let mut buffer = Vec::new();
        let serializer = PlainColumnSerializer::new(&mut buffer);
        let no_docs: Vec<RowId> = Vec::new();
        serializer
            .finish(SerializableColumnIndex::Optional(
                SerializableOptionalIndex {
                    non_null_row_ids: Box::new(&no_docs[..]),
                    num_rows: 3,
                },
            ))
            .unwrap();
        let column = open(buffer);
        assert_eq!(column.num_values(), 0);
        assert_eq!(column.num_blocks(), 0);
        let mut value = Vec::new();
        assert!(!column.reader().append_first_value(1, &mut value).unwrap());
    }

    #[test]
    fn test_str_value() {
        let values = vec!["hello".as_bytes().to_vec(), vec![0xff, 0xfe]];
        let column = open(serialize_full_column(&values));
        let mut reader = column.reader();
        let mut value = String::from("prefix:");
        reader.append_str_value(0, &mut value).unwrap();
        assert_eq!(value, "prefix:hello");
        assert!(reader.append_str_value(1, &mut value).is_err());
        assert_eq!(value, "prefix:hello");
    }

    #[test]
    fn test_for_each_value() {
        let values = values_for_test(10);
        let column = open(serialize_full_column(&values));
        let mut reader = column.reader();
        let mut doc_values: Vec<Vec<u8>> = Vec::new();
        reader
            .for_each_value(3, |value| doc_values.push(value.to_vec()))
            .unwrap();
        assert_eq!(doc_values, vec![values[3].clone()]);
    }

    #[test]
    fn test_corrupted_footer() {
        let values = values_for_test(10);
        let mut buffer = serialize_full_column(&values);
        let last = buffer.len() - 1;
        buffer[last] = 3;
        let file_slice = FileSlice::from(buffer);
        assert!(PlainBytesColumn::open(file_slice, crate::columnar::PLAIN_CODEC_VERSION).is_err());
        let file_slice = FileSlice::from(vec![1u8, 2, 3]);
        assert!(PlainBytesColumn::open(file_slice, crate::columnar::PLAIN_CODEC_VERSION).is_err());
    }

    /// Pseudo random values of the lengths `value_lens`. They do not compress.
    fn pseudo_random_values(value_lens: impl Iterator<Item = usize>) -> Vec<Vec<u8>> {
        let mut state = 42u64;
        value_lens
            .map(|value_len| {
                (0..value_len)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (state >> 56) as u8
                    })
                    .collect()
            })
            .collect()
    }

    /// Pseudo random 16-byte values, like random UUIDs.
    pub(super) fn random_16_byte_values(num_values: usize) -> Vec<Vec<u8>> {
        pseudo_random_values(std::iter::repeat_n(16, num_values))
    }

    /// Time-ordered 16-byte values, like the version 7 UUIDs of a bulk load. Each value starts
    /// with a 6-byte big endian timestamp in milliseconds, the same for 256 values in a row.
    pub(super) fn time_ordered_16_byte_values(num_values: usize) -> Vec<Vec<u8>> {
        let mut values = random_16_byte_values(num_values);
        for (i, value) in values.iter_mut().enumerate() {
            let timestamp_millis = 1_766_000_000_000u64 + i as u64 / 256;
            value[..6].copy_from_slice(&timestamp_millis.to_be_bytes()[2..]);
            value[6] = 0x70 | (value[6] & 0x0f);
            value[8] = 0x80 | (value[8] & 0x3f);
        }
        values
    }

    fn one_value_per_doc(values: Vec<Vec<u8>>) -> Vec<Vec<Vec<u8>>> {
        values.into_iter().map(|value| vec![value]).collect()
    }

    /// Serializes a full or a multivalued column with the values of each doc.
    fn serialize_column(values_per_doc: &[Vec<Vec<u8>>]) -> Vec<u8> {
        let mut buffer = Vec::new();
        let mut serializer = PlainColumnSerializer::new(&mut buffer);
        for value in values_per_doc.iter().flatten() {
            serializer.add_value(value).unwrap();
        }
        let num_rows = values_per_doc.len() as u32;
        let docs_with_values: Vec<RowId> = (0..num_rows)
            .filter(|&doc| !values_per_doc[doc as usize].is_empty())
            .collect();
        let mut start_offsets: Vec<RowId> = vec![0];
        for doc_values in values_per_doc.iter().filter(|values| !values.is_empty()) {
            start_offsets.push(start_offsets[start_offsets.len() - 1] + doc_values.len() as u32);
        }
        let column_index = if values_per_doc.iter().all(|values| values.len() == 1) {
            SerializableColumnIndex::Full
        } else {
            SerializableColumnIndex::Multivalued(SerializableMultivalueIndex {
                doc_ids_with_values: SerializableOptionalIndex {
                    non_null_row_ids: Box::new(&docs_with_values[..]),
                    num_rows,
                },
                start_offsets: Box::new(&start_offsets[..]),
            })
        };
        serializer.finish(column_index).unwrap();
        buffer
    }

    /// Reads the values of a column in every way, and compares them with `values_per_doc`.
    fn check_reads(mut reader: PlainValueReader, values_per_doc: &[Vec<Vec<u8>>]) {
        let values: Vec<&[u8]> = values_per_doc
            .iter()
            .flatten()
            .map(|value| value.as_slice())
            .collect();
        let num_values = values.len() as u32;
        // In order, then backward over the blocks.
        let value_idxs = (0..num_values).chain((0..num_values).rev().step_by(9_973));
        let mut value = Vec::new();
        for value_idx in value_idxs {
            value.clear();
            reader.append_value(value_idx, &mut value).unwrap();
            assert_eq!(value, values[value_idx as usize]);
            assert_eq!(
                reader.read_value(value_idx).unwrap(),
                values[value_idx as usize]
            );
        }
        for value_range in [0..num_values, num_values / 3..num_values - num_values / 4] {
            let mut data = b"prefix".to_vec();
            let mut end_offsets = vec![data.len() as u32];
            reader
                .append_value_range(value_range.clone(), &mut data, &mut end_offsets)
                .unwrap();
            let range_values: Vec<&[u8]> = end_offsets
                .windows(2)
                .map(|bounds| &data[bounds[0] as usize..bounds[1] as usize])
                .collect();
            assert_eq!(
                range_values,
                values[value_range.start as usize..value_range.end as usize]
            );
        }
        for value_range in [0..num_values, num_values / 3..num_values - num_values / 4] {
            let mut run_values: Vec<Vec<u8>> = Vec::new();
            reader
                .for_each_value_run(value_range.clone(), |first_value_idx, values| {
                    assert_eq!(
                        first_value_idx as usize,
                        value_range.start as usize + run_values.len()
                    );
                    match values {
                        PlainValues::Fixed {
                            bytes,
                            value_num_bytes,
                        } => run_values.extend(bytes.chunks(value_num_bytes).map(<[u8]>::to_vec)),
                        PlainValues::Offsets { data, offsets } => {
                            run_values.extend(offsets.windows(2).map(|bounds| {
                                data[bounds[0] as usize..bounds[1] as usize].to_vec()
                            }))
                        }
                    }
                })
                .unwrap();
            assert_eq!(
                run_values,
                values[value_range.start as usize..value_range.end as usize]
            );
        }
        for (doc, doc_values) in values_per_doc.iter().enumerate() {
            value.clear();
            let has_value = reader.append_first_value(doc as DocId, &mut value).unwrap();
            assert_eq!(has_value, !doc_values.is_empty());
            if has_value {
                assert_eq!(value, doc_values[0]);
            }
            assert_eq!(
                reader.read_first_value(doc as DocId).unwrap(),
                doc_values.first().map(Vec::as_slice)
            );
            let mut read_doc_values: Vec<Vec<u8>> = Vec::new();
            reader
                .for_each_value(doc as DocId, |value| read_doc_values.push(value.to_vec()))
                .unwrap();
            assert_eq!(&read_doc_values, doc_values);
        }
    }

    #[test]
    fn test_fixed_length_full_column() {
        let values_per_doc = one_value_per_doc(random_16_byte_values(250_000));
        let column = open(serialize_column(&values_per_doc));
        assert_eq!(column.get_cardinality(), Cardinality::Full);
        assert_eq!(column.block_kinds(), ["fixed"; 3]);
        // The last block holds fewer values than the others.
        assert_eq!(column.inner.block_index.value_range(2), 200_000..250_000);
        check_reads(column.reader(), &values_per_doc);
        check_reads(column.sparse_reader(), &values_per_doc);
    }

    #[test]
    fn test_fixed_length_multivalued_column() {
        let mut values = time_ordered_16_byte_values(150_000).into_iter();
        let values_per_doc: Vec<Vec<Vec<u8>>> = (0..100_000)
            .map(|doc| values.by_ref().take(doc % 4).collect())
            .collect();
        let column = open(serialize_column(&values_per_doc));
        assert_eq!(column.get_cardinality(), Cardinality::Multivalued);
        assert_eq!(column.block_kinds(), ["fixed"; 2]);
        check_reads(column.reader(), &values_per_doc);
        check_reads(column.sparse_reader(), &values_per_doc);
    }

    #[test]
    fn test_fixed_and_other_blocks_column() {
        let mut values = random_16_byte_values(PLAIN_BLOCK_MAX_NUM_VALUES);
        values.extend(values_for_test(1_000));
        let values_per_doc = one_value_per_doc(values);
        let column = open(serialize_column(&values_per_doc));
        assert_eq!(column.block_kinds(), ["fixed", "onpair16"]);
        check_reads(column.reader(), &values_per_doc);
        check_reads(column.sparse_reader(), &values_per_doc);
    }

    #[derive(Debug, Default)]
    struct ReadCounts {
        num_reads: AtomicUsize,
        num_bytes_read: AtomicUsize,
    }

    impl ReadCounts {
        /// Returns the number of reads and of bytes read since the last call.
        fn take(&self) -> (usize, usize) {
            (
                self.num_reads.swap(0, Ordering::Relaxed),
                self.num_bytes_read.swap(0, Ordering::Relaxed),
            )
        }
    }

    #[derive(Debug)]
    struct CountingFile {
        bytes: OwnedBytes,
        read_counts: Arc<ReadCounts>,
    }

    impl HasLen for CountingFile {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    impl FileHandle for CountingFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.read_counts.num_reads.fetch_add(1, Ordering::Relaxed);
            self.read_counts
                .num_bytes_read
                .fetch_add(range.len(), Ordering::Relaxed);
            Ok(self.bytes.slice(range))
        }
    }

    /// Opens the column in `buffer`. The counts start after the open.
    fn open_with_read_counts(buffer: Vec<u8>) -> (PlainBytesColumn, Arc<ReadCounts>) {
        let read_counts = Arc::new(ReadCounts::default());
        let file = CountingFile {
            bytes: OwnedBytes::new(buffer),
            read_counts: read_counts.clone(),
        };
        let column = PlainBytesColumn::open(
            FileSlice::new(Arc::new(file)),
            crate::columnar::PLAIN_CODEC_VERSION,
        )
        .unwrap();
        read_counts.take();
        (column, read_counts)
    }

    #[test]
    fn test_sparse_reader_reads_only_the_values() {
        let values = random_16_byte_values(250_000);
        let (column, read_counts) = open_with_read_counts(serialize_full_column(&values));
        let mut reader = column.sparse_reader();
        let mut value = Vec::new();
        // Blocks 0, 0, 2, then 0 again. The header of each block is read once.
        for value_idx in [10, 20, 200_010, 30] {
            value.clear();
            reader.append_value(value_idx, &mut value).unwrap();
            assert_eq!(value, values[value_idx as usize]);
        }
        assert_eq!(read_counts.take(), (6, 2 * FIXED_HEADER_NUM_BYTES + 4 * 16));

        let mut data = Vec::new();
        let mut end_offsets = vec![0];
        reader
            .append_value_range(40..50, &mut data, &mut end_offsets)
            .unwrap();
        assert_eq!(data, values[40..50].concat());
        assert_eq!(read_counts.take(), (1, 10 * 16));

        let mut run_bytes = Vec::new();
        reader
            .for_each_value_run(50..60, |_, run| {
                let PlainValues::Fixed { bytes, .. } = run else {
                    panic!("the run of a fixed block holds fixed values");
                };
                run_bytes.extend_from_slice(bytes);
            })
            .unwrap();
        assert_eq!(run_bytes, values[50..60].concat());
        assert_eq!(read_counts.take(), (1, 10 * 16));

        value.clear();
        column.reader().append_value(10, &mut value).unwrap();
        assert_eq!(
            read_counts.take(),
            (1, FIXED_HEADER_NUM_BYTES + PLAIN_BLOCK_MAX_NUM_VALUES * 16)
        );
    }

    #[test]
    fn test_sparse_reader_loads_a_fixed_block_after_many_reads() {
        let values = random_16_byte_values(PLAIN_BLOCK_MAX_NUM_VALUES + 1);
        let (column, read_counts) = open_with_read_counts(serialize_full_column(&values));
        let block_num_bytes = FIXED_HEADER_NUM_BYTES + PLAIN_BLOCK_MAX_NUM_VALUES * 16;
        let sparse_read_budget = block_num_bytes / SPARSE_READ_COST_IN_BYTES as usize;
        let mut reader = column.sparse_reader();
        for value_idx in (0..3_000).map(|i| i * 30) {
            assert_eq!(
                reader.read_value(value_idx).unwrap(),
                values[value_idx as usize]
            );
        }
        // The header, the value reads of the budget, then the block.
        assert_eq!(
            read_counts.take(),
            (
                sparse_read_budget + 2,
                FIXED_HEADER_NUM_BYTES + sparse_read_budget * 16 + block_num_bytes
            )
        );
        // A read of block 1 ends the visit of block 0. The next visit has the whole budget.
        let block_1_value_idx = PLAIN_BLOCK_MAX_NUM_VALUES;
        assert_eq!(
            reader.read_value(block_1_value_idx as RowId).unwrap(),
            values[block_1_value_idx]
        );
        read_counts.take();
        assert_eq!(reader.read_value(10).unwrap(), values[10]);
        assert_eq!(read_counts.take(), (1, 16));
    }

    #[test]
    fn test_sparse_reader_loads_a_small_fixed_block() {
        // Blocks of about 1.6 KB and 9.6 KB, with a budget of 0 and 1 sparse reads.
        for num_values in [100, 600] {
            let values = random_16_byte_values(num_values);
            let (column, read_counts) = open_with_read_counts(serialize_full_column(&values));
            assert_eq!(column.block_kinds(), ["fixed"]);
            read_counts.take();
            let mut reader = column.sparse_reader();
            for value_idx in [10, 20] {
                assert_eq!(
                    reader.read_value(value_idx).unwrap(),
                    values[value_idx as usize]
                );
            }
            assert_eq!(
                read_counts.take(),
                (1, FIXED_HEADER_NUM_BYTES + num_values * 16)
            );
        }
    }

    #[test]
    fn test_first_block_fixed_value_num_bytes() {
        let mut fixed_last_values = values_for_test(PLAIN_BLOCK_MAX_NUM_VALUES);
        fixed_last_values.extend(random_16_byte_values(10));
        let columns = [
            (random_16_byte_values(1_000), Some(16)),
            (values_for_test(1_000), None),
            (fixed_last_values, None),
            (Vec::new(), None),
        ];
        for (values, expected) in columns {
            let column_bytes = FileSlice::from(serialize_full_column(&values));
            assert_eq!(
                first_block_fixed_value_num_bytes(&column_bytes).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn test_sparse_reader_loads_other_blocks() {
        let values = values_for_test(1_000);
        let (column, read_counts) = open_with_read_counts(serialize_full_column(&values));
        assert_eq!(column.block_kinds(), ["onpair16"]);
        read_counts.take();
        let mut value = Vec::new();
        column.sparse_reader().append_value(10, &mut value).unwrap();
        assert_eq!(value, values[10]);
        let block_num_bytes = column.inner.block_index.byte_range(0).end as usize;
        assert_eq!(read_counts.take(), (1, block_num_bytes));
    }

    #[test]
    fn test_format_version_tells_if_the_column_has_fixed_blocks() {
        let mut fixed_last_values = values_for_test(PLAIN_BLOCK_MAX_NUM_VALUES);
        fixed_last_values.extend(random_16_byte_values(10));
        let columns = [
            (
                values_for_test(1_000),
                PLAIN_FORMAT_VERSION_WITHOUT_FIXED_BLOCKS,
            ),
            (
                random_16_byte_values(1_000),
                PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS,
            ),
            (fixed_last_values, PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS),
        ];
        for (values, expected_version) in columns {
            let buffer = serialize_full_column(&values);
            assert_eq!(buffer.last(), Some(&expected_version));
            assert_eq!(
                open(buffer).block_kinds().contains(&"fixed"),
                expected_version == PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS
            );
        }
    }

    #[test]
    fn test_sparse_read_of_a_fixed_block_with_a_wrong_header() {
        // A block of 32 KB, large enough for the reader to read its header.
        let values = random_16_byte_values(2_000);
        for wrong_value_num_bytes in [0u32, 8] {
            let mut buffer = serialize_full_column(&values);
            buffer[1..FIXED_HEADER_NUM_BYTES].copy_from_slice(&wrong_value_num_bytes.to_le_bytes());
            let column = open(buffer);
            let mut value = Vec::new();
            let error = column
                .sparse_reader()
                .append_value(10, &mut value)
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
    }
}
