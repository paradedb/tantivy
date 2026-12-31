//! Plain-encoded `Str` and `Bytes` columns.
//!
//! Unlike dictionary encoded columns, plain columns store the values themselves, without
//! term ordinals. This is better suited to columns with a high cardinality.
//!
//! Fixed-width blocks need no offsets, so a reader can fetch a single value by position.
//! See `LAYOUT.md` for the block and column formats.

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
    FIXED_HEADER_NUM_BYTES, append_fixed_values, fixed_block_value_num_bytes, fixed_value_width,
};
#[doc(hidden)]
pub use self::block::{PlainBlock, encode_block};
use self::block_index::PlainBlockIndex;
use crate::column_index::{ColumnIndex, open_column_index};
use crate::{Cardinality, DocId, RowId, Version};

const PLAIN_FORMAT_VERSION_WITHOUT_FIXED_BLOCKS: u8 = 1;
// Older readers must reject the column before they encounter a fixed block.
const PLAIN_FORMAT_VERSION_WITH_FIXED_BLOCKS: u8 = 2;

/// `block_index_num_bytes: u32 | column_index_num_bytes: u32 | format_version: u8`
const PLAIN_FOOTER_NUM_BYTES: usize = 9;

// Some directories don't report their page size.
const SPARSE_READ_COST_IN_BYTES: u64 = 8 << 10;

fn invalid_data(msg: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// The planner needs the same unit for point reads and scans.
#[doc(hidden)]
pub fn plain_candidate_read_cost_in_values(first_block_value_num_bytes: Option<usize>) -> u64 {
    match first_block_value_num_bytes {
        Some(value_num_bytes) => (SPARSE_READ_COST_IN_BYTES / value_num_bytes.max(1) as u64).max(1),
        // Without sparse reads, a candidate loads its block.
        None => PLAIN_BLOCK_MAX_NUM_VALUES as u64,
    }
}

pub(crate) fn first_block_fixed_value_num_bytes(
    column_bytes: &FileSlice,
) -> io::Result<Option<usize>> {
    if column_bytes.num_bytes().get_bytes()
        < (FIXED_HEADER_NUM_BYTES + PLAIN_FOOTER_NUM_BYTES) as u64
    {
        return Err(invalid_data("truncated plain column"));
    }
    // An empty column starts with a zero block count, so it can't look like a fixed block.
    let header = column_bytes.read_bytes_slice(0..FIXED_HEADER_NUM_BYTES)?;
    fixed_value_width(&header)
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

    /// The first block can be compressed even if later blocks have a fixed width.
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

    /// For scans, one block load serves many reads.
    pub fn reader(&self) -> PlainValueReader {
        PlainValueReader {
            column: self.clone(),
            current_block: None,
            sparse_blocks: None,
            value_buffer: Vec::new(),
            value_offsets: Vec::new(),
        }
    }

    /// For scattered reads, a few fixed-width values can cost less than a whole block.
    pub fn sparse_reader(&self) -> PlainValueReader {
        let mut reader = self.reader();
        if self.has_fixed_blocks() {
            reader.sparse_blocks = Some(vec![SparseBlock::Unread; self.num_blocks() as usize]);
        }
        reader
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
        PlainBlock::try_open(block_bytes, num_values)
    }

    fn read_fixed_value_num_bytes(&self, block_id: u32) -> io::Result<Option<usize>> {
        let block_bytes = self.block_bytes(block_id);
        let block_num_bytes = block_bytes.num_bytes().get_bytes();
        let num_values = self.inner.block_index.value_range(block_id).len() as u32;
        let header = block_bytes.read_bytes_slice(0..FIXED_HEADER_NUM_BYTES)?;
        fixed_block_value_num_bytes(header.as_slice(), block_num_bytes, num_values)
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

/// Each reader keeps its last block so a scan loads each block only once.
pub struct PlainValueReader {
    column: PlainBytesColumn,
    current_block: Option<CurrentBlock>,
    // A sparse reader can revisit a block without reading its header again.
    sparse_blocks: Option<Vec<SparseBlock>>,
    value_buffer: Vec<u8>,
    value_offsets: Vec<u32>,
}

/// A run stays within one block because the next block can have a different width or codec.
pub enum PlainValues<'a> {
    Fixed {
        bytes: &'a [u8],
        value_num_bytes: usize,
    },
    /// The final offset lets callers slice the last value like any other.
    Offsets { data: &'a [u8], offsets: &'a [u32] },
}

#[derive(Clone, Copy)]
enum SparseBlock {
    Unread,
    Fixed {
        value_num_bytes: usize,
        page_budget: u64,
    },
    LoadWhole,
}

struct CurrentBlock {
    block_id: u32,
    value_start: RowId,
    num_values: u32,
    // Sparse reads must check the page budget even for the current block.
    num_loaded_values: u32,
    values: BlockValues,
}

enum BlockValues {
    Loaded(PlainBlock),
    Sparse {
        values: FileSlice,
        value_num_bytes: usize,
        pages_left: u64,
    },
}

fn sparse_read_pages(values: &FileSlice, bytes: Range<usize>) -> u64 {
    // A short value can cross a page boundary.
    match (
        values.storage_block_ord(bytes.start),
        values.storage_block_ord(bytes.end - 1),
    ) {
        (Some(first), Some(last)) => (last - first + 1) as u64,
        _ => (bytes.len() as u64).div_ceil(SPARSE_READ_COST_IN_BYTES),
    }
}

impl BlockValues {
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

    #[inline]
    fn append_value(&self, slot: u32, output: &mut Vec<u8>) -> io::Result<()> {
        match self {
            BlockValues::Loaded(block) => block.append_value(slot, output),
            BlockValues::Sparse {
                values,
                value_num_bytes,
                ..
            } => {
                let start = slot as usize * value_num_bytes;
                let value = values.read_bytes_slice(start..start + value_num_bytes)?;
                output.extend_from_slice(value.as_slice());
            }
        }
        Ok(())
    }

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
                ..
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

    #[inline]
    fn seek(&mut self, value_idx: RowId, count: u32) -> io::Result<Range<u32>> {
        if let Some(block) = &self.current_block {
            let slot = value_idx.wrapping_sub(block.value_start);
            if slot < block.num_loaded_values {
                return Ok(slot..slot + count.min(block.num_values - slot));
            }
        }
        self.seek_slow(value_idx, count)
    }

    fn seek_slow(&mut self, value_idx: RowId, count: u32) -> io::Result<Range<u32>> {
        let in_current_block = self.current_block.as_ref().is_some_and(|current_block| {
            value_idx.wrapping_sub(current_block.value_start) < current_block.num_values
        });
        if !in_current_block {
            self.open_block_for_value(value_idx)?;
        }
        let block = self
            .current_block
            .as_mut()
            .expect("the block of the value is open");
        let slot = value_idx - block.value_start;
        let slots = slot..slot + count.min(block.num_values - slot);
        if let BlockValues::Sparse {
            values,
            value_num_bytes,
            pages_left,
        } = &mut block.values
        {
            let width = *value_num_bytes;
            let bytes = slots.start as usize * width..slots.end as usize * width;
            let pages = sparse_read_pages(values, bytes);
            if pages <= *pages_left {
                *pages_left -= pages;
            } else {
                block.values = BlockValues::Loaded(self.column.load_block(block.block_id)?);
                block.num_loaded_values = block.num_values;
            }
        }
        Ok(slots)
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
        let values = self.open_block_values(block_id)?;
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
            values,
        });
        Ok(())
    }

    fn open_block_values(&mut self, block_id: u32) -> io::Result<BlockValues> {
        let Some(sparse_blocks) = &mut self.sparse_blocks else {
            return self.column.load_block(block_id).map(BlockValues::Loaded);
        };
        let sparse_block = &mut sparse_blocks[block_id as usize];
        if let SparseBlock::Unread = sparse_block {
            let block = self.column.block_bytes(block_id);
            let block_bytes = block.num_bytes().get_bytes();
            let page_bytes = block
                .storage_block_len()
                .map_or(SPARSE_READ_COST_IN_BYTES, |len| len as u64);
            let page_budget = block_bytes / page_bytes;
            // Reading the header and one value already costs two requests.
            let value_num_bytes =
                if page_budget >= 2 && block_bytes >= FIXED_HEADER_NUM_BYTES as u64 {
                    self.column.read_fixed_value_num_bytes(block_id)?
                } else {
                    None
                };
            *sparse_block = match value_num_bytes {
                Some(value_num_bytes) => SparseBlock::Fixed {
                    value_num_bytes,
                    page_budget,
                },
                None => SparseBlock::LoadWhole,
            };
        }
        if let SparseBlock::Fixed {
            value_num_bytes,
            page_budget,
        } = *sparse_block
        {
            let values = self
                .column
                .block_bytes(block_id)
                .slice_from(FIXED_HEADER_NUM_BYTES);
            return Ok(BlockValues::Sparse {
                values,
                value_num_bytes,
                pages_left: page_budget,
            });
        }
        self.column.load_block(block_id).map(BlockValues::Loaded)
    }

    /// Callers can reuse `output` to collect several values.
    #[inline]
    pub fn append_value(&mut self, value_idx: RowId, output: &mut Vec<u8>) -> io::Result<()> {
        let slot = self.seek(value_idx, 1)?.start;
        let current_block = self
            .current_block
            .as_ref()
            .expect("seek sets the current block");
        current_block.values.append_value(slot, output)
    }

    /// Loaded raw and fixed blocks let callers borrow a value without copying it.
    // Top K reads one key per doc, so the call can cost more than the read.
    #[inline(always)]
    pub fn read_value(&mut self, value_idx: RowId) -> io::Result<&[u8]> {
        let slot = self.seek(value_idx, 1)?.start;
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
            let slots = self.seek(value_idx, value_range.end - value_idx)?;
            let current_block = self
                .current_block
                .as_ref()
                .expect("seek sets the current block");
            value_idx += slots.len() as u32;
            current_block
                .values
                .append_value_range(slots, data, end_offsets)?;
        }
        assert!(
            data.len() <= u32::MAX as usize,
            "the values of a plain column batch should fit in 4 GiB"
        );
        Ok(())
    }

    /// `visit` receives the first row ID of each run so it can map matches back to docs.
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
            let slots = self.seek(value_idx, value_range.end - value_idx)?;
            let current_block = self
                .current_block
                .as_ref()
                .expect("seek sets the current block");
            let num_values = slots.len() as u32;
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
                    ..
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

    /// A missing value yields `None`, distinct from an empty byte string.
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
    use std::sync::Mutex;

    use common::HasLen;
    use common::file_slice::FileHandle;
    use rand::rngs::StdRng;
    use rand::{RngCore, SeedableRng};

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
        let buffer = serialize_full_column(&values);
        assert_eq!(buffer.last(), Some(&1));
        let column = open(buffer);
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
        assert_eq!(
            first_block_fixed_value_num_bytes(&FileSlice::from(buffer.clone())).unwrap(),
            None
        );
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

    fn random_values(count: usize, width: usize) -> Vec<Vec<u8>> {
        let mut rng = StdRng::seed_from_u64(42);
        let mut values = vec![vec![0; width]; count];
        for value in &mut values {
            rng.fill_bytes(value);
        }
        values
    }

    #[derive(Debug)]
    struct CountingFile {
        bytes: OwnedBytes,
        reads: Mutex<Vec<usize>>,
    }

    impl HasLen for CountingFile {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    impl FileHandle for CountingFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.reads.lock().unwrap().push(range.len());
            Ok(self.bytes.slice(range))
        }

        fn storage_block_len(&self) -> Option<usize> {
            Some(8 << 10)
        }
    }

    impl CountingFile {
        fn open(buffer: Vec<u8>) -> (PlainBytesColumn, Arc<Self>) {
            let file = Arc::new(Self {
                bytes: OwnedBytes::new(buffer),
                reads: Mutex::default(),
            });
            let column = PlainBytesColumn::open(
                FileSlice::new(file.clone()),
                crate::columnar::PLAIN_CODEC_VERSION,
            )
            .unwrap();
            file.take_reads();
            (column, file)
        }

        fn take_reads(&self) -> Vec<usize> {
            std::mem::take(&mut *self.reads.lock().unwrap())
        }
    }

    #[test]
    fn test_multivalued_doc_across_compressed_and_fixed_blocks() {
        let split = PLAIN_BLOCK_MAX_NUM_VALUES as u32;
        let mut values = values_for_test(split as usize);
        values.extend(random_values(2_048, 16));
        let mut buffer = Vec::new();
        let mut serializer = PlainColumnSerializer::new(&mut buffer);
        for value in &values {
            serializer.add_value(value).unwrap();
        }
        let starts = [0, split - 2, split + 2, values.len() as u32];
        let index = SerializableMultivalueIndex {
            doc_ids_with_values: SerializableOptionalIndex {
                non_null_row_ids: Box::new(&[0, 2, 3][..]),
                num_rows: 4,
            },
            start_offsets: Box::new(&starts[..]),
        };
        serializer
            .finish(SerializableColumnIndex::Multivalued(index))
            .unwrap();
        assert_eq!(buffer.last(), Some(&2));
        let (column, file) = CountingFile::open(buffer);
        assert_eq!(
            first_block_fixed_value_num_bytes(&FileSlice::new(file.clone())).unwrap(),
            None
        );
        assert_eq!(file.take_reads(), [5]);
        assert!(matches!(column.load_block(0), Ok(PlainBlock::OnPair16(_))));
        assert!(matches!(column.load_block(1), Ok(PlainBlock::Fixed(_))));
        let rows = column.column_index().value_row_ids(2);
        let expected = &values[rows.start as usize..rows.end as usize];
        for mut reader in [column.reader(), column.sparse_reader()] {
            assert_eq!(reader.read_first_value(1).unwrap(), None);
            let mut runs = Vec::new();
            reader
                .for_each_value_run(rows.clone(), |first, run| {
                    runs.push(first);
                    match run {
                        PlainValues::Offsets { data, offsets } => {
                            assert_eq!(offsets, [0, expected[0].len() as u32, data.len() as u32]);
                            assert_eq!(data, expected[..2].concat());
                        }
                        PlainValues::Fixed {
                            bytes,
                            value_num_bytes,
                        } => {
                            assert_eq!(value_num_bytes, 16);
                            assert_eq!(bytes, expected[2..].concat());
                        }
                    }
                })
                .unwrap();
            assert_eq!(runs, [split - 2, split]);
            let mut read = Vec::new();
            reader
                .for_each_value(2, |value| read.push(value.to_vec()))
                .unwrap();
            assert_eq!(read, expected);
        }
    }

    #[test]
    fn test_sparse_reader_reuses_fixed_headers() {
        let mut values = random_values(PLAIN_BLOCK_MAX_NUM_VALUES + 2_048, 16);
        // A shared timestamp makes `UUIDv7` keys compressible even with random suffixes.
        for (i, value) in values.iter_mut().enumerate() {
            let millis = 1_766_000_000_000u64 + i as u64 / 256;
            value[..6].copy_from_slice(&millis.to_be_bytes()[2..]);
            value[6] = 0x70 | (value[6] & 0x0f);
            value[8] = 0x80 | (value[8] & 0x3f);
        }
        let (column, file) = CountingFile::open(serialize_full_column(&values));
        assert_eq!(
            first_block_fixed_value_num_bytes(&FileSlice::new(file.clone())).unwrap(),
            Some(16)
        );
        assert_eq!(file.take_reads(), [5]);
        let mut reader = column.sparse_reader();
        for i in [10, 20, PLAIN_BLOCK_MAX_NUM_VALUES + 10, 30] {
            assert_eq!(reader.read_value(i as RowId).unwrap(), values[i]);
        }
        assert_eq!(file.take_reads(), [5, 16, 16, 5, 16, 16]);

        let mut data = b"prefix".to_vec();
        let mut offsets = vec![6];
        reader
            .append_value_range(40..42, &mut data, &mut offsets)
            .unwrap();
        assert_eq!(&data[6..], values[40..42].concat());
        assert_eq!(offsets, [6, 22, 38]);
        assert_eq!(file.take_reads(), [32]);

        let second = PLAIN_BLOCK_MAX_NUM_VALUES;
        for (i, value) in values.iter().enumerate().skip(second).take(10) {
            assert_eq!(reader.read_value(i as RowId).unwrap(), value);
        }
        assert_eq!(file.take_reads(), [16, 16, 16, 16, 5 + 2_048 * 16]);
        // Only the header stays cached between visits.
        reader.read_value(0).unwrap();
        reader.read_value(second as RowId).unwrap();
        assert_eq!(file.take_reads(), [16, 16]);
    }

    #[test]
    fn test_sparse_reader_counts_pages_for_ranges_and_wide_values() {
        let values = random_values(4, 16_384);
        let (column, file) = CountingFile::open(serialize_full_column(&values));
        let mut reader = column.sparse_reader();
        let mut data = Vec::new();
        reader
            .append_value_range(0..2, &mut data, &mut vec![0])
            .unwrap();
        assert_eq!(data, values[..2].concat());
        for i in [2, 3, 0] {
            assert_eq!(reader.read_value(i as RowId).unwrap(), values[i]);
        }
        // Each read spans an extra page because of the five-byte header.
        assert_eq!(file.take_reads(), [5, 32_768, 16_384, 5 + 4 * 16_384]);
        assert_eq!(reader.read_value(1).unwrap(), values[1]);
        assert!(file.take_reads().is_empty());
    }

    #[test]
    fn test_sparse_reader_loads_a_small_fixed_block_once() {
        let values = random_values(600, 16);
        let (column, file) = CountingFile::open(serialize_full_column(&values));
        let mut reader = column.sparse_reader();
        assert_eq!(reader.read_value(10).unwrap(), values[10]);
        assert_eq!(reader.read_value(20).unwrap(), values[20]);
        assert_eq!(file.take_reads(), [5 + 600 * 16]);
    }

    #[test]
    fn test_invalid_fixed_block_width() {
        for count in [100, 2_000] {
            let mut buffer = serialize_full_column(&random_values(count, 16));
            for width in [0u32, 8] {
                buffer[1..5].copy_from_slice(&width.to_le_bytes());
                if width == 0 {
                    let bytes = FileSlice::from(buffer.clone());
                    let error = first_block_fixed_value_num_bytes(&bytes).unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                }
                let column = open(buffer.clone());
                for mut reader in [column.reader(), column.sparse_reader()] {
                    let error = reader.read_value(10).unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                }
            }
        }
    }
}
