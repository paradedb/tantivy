use std::io::{self, Read, Write};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use common::file_slice::FileSlice;
use common::{BinarySerializable, FixedSize, HasLen, OwnedBytes};
use tantivy_bitpacker::{BitPacker, compute_num_bits};
use tantivy_fst::raw::Fst;
use tantivy_fst::raw::paged::{PagedFst, ReadBytes};
use tantivy_fst::{Automaton, IntoStreamer, Map, Streamer};

use super::{BlockAddr, BlockStartAddr};
use crate::TermOrdinal;
use crate::block_match_automaton::can_block_match_automaton;

#[derive(Debug, Clone)]
pub struct SSTableIndexV3 {
    fst_index: Arc<FstIndex>,
    block_addr_store: BlockAddrStore,
}

#[derive(Debug)]
struct FstBytes(FileSlice);

impl ReadBytes for FstBytes {
    type Bytes = OwnedBytes;
    fn num_bytes(&self) -> usize {
        self.0.len()
    }
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        self.0.read_bytes_slice(range)
    }
}

#[derive(Debug)]
struct FstIndex {
    file: FileSlice,
    paged: Option<PagedFst<FstBytes>>,
    resident: OnceLock<Map<OwnedBytes>>,
}

impl FstIndex {
    fn open(file: FileSlice) -> io::Result<Self> {
        let paged = if file.as_slice().is_none() {
            Some(PagedFst::new(FstBytes(file.clone()))?)
        } else {
            None
        };
        let index = Self {
            file,
            paged,
            resident: OnceLock::new(),
        };
        if index.paged.is_none() {
            index.resident()?;
        }
        Ok(index)
    }

    fn lower_bound(&self, key: &[u8]) -> io::Result<Option<u64>> {
        if let Some(resident) = self.resident.get() {
            return Ok(resident
                .range()
                .ge(key)
                .into_stream()
                .next()
                .map(|(_, id)| id));
        }
        Ok(self
            .paged
            .as_ref()
            .unwrap()
            .lower_bound(key)?
            .map(|out| out.value()))
    }

    // Automaton routing already visits the entire FST; retain the existing full-scan reader.
    fn resident(&self) -> io::Result<&Map<OwnedBytes>> {
        if self.resident.get().is_none() {
            let fst = Fst::new(self.file.read_bytes()?)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            let _ = self.resident.set(fst.into());
        }
        Ok(self.resident.get().unwrap())
    }
}

impl SSTableIndexV3 {
    /// Load an index from its binary representation
    pub fn load(data: FileSlice, fst_length: u64) -> io::Result<SSTableIndexV3> {
        if fst_length as usize > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid FST length",
            ));
        }
        let (fst_slice, block_addr_store_slice) = data.split(fst_length as usize);
        let fst_index = FstIndex::open(fst_slice)?;
        let block_addr_store = BlockAddrStore::open(block_addr_store_slice)?;
        Ok(SSTableIndexV3 {
            fst_index: Arc::new(fst_index),
            block_addr_store,
        })
    }

    /// Get the [`BlockAddr`] of the requested block.
    pub(crate) fn get_block(&self, block_id: u64) -> io::Result<Option<BlockAddr>> {
        self.block_addr_store.get(block_id)
    }

    pub(crate) fn visit_blocks_in_range(
        &self,
        range: std::ops::RangeInclusive<u64>,
        cb: impl FnMut(BlockAddr),
    ) -> io::Result<()> {
        self.block_addr_store.visit_range(range, cb)
    }

    /// Get the block id of the block that would contain `key`.
    ///
    /// Returns None if `key` is lexicographically after the last key recorded.
    pub(crate) fn locate_with_key(&self, key: &[u8]) -> io::Result<Option<u64>> {
        self.fst_index.lower_bound(key)
    }

    pub fn get_block_with_key(&self, key: &[u8]) -> io::Result<Option<BlockAddr>> {
        match self.locate_with_key(key)? {
            Some(id) => self.get_block(id),
            None => Ok(None),
        }
    }

    pub(crate) fn locate_with_ord(&self, ord: TermOrdinal) -> io::Result<u64> {
        Ok(self.block_addr_store.binary_search_ord(ord)?.0)
    }

    /// Get the [`BlockAddr`] of the block containing the `ord`-th term.
    pub(crate) fn get_block_with_ord(&self, ord: TermOrdinal) -> io::Result<BlockAddr> {
        Ok(self.block_addr_store.binary_search_ord(ord)?.1)
    }

    pub(crate) fn get_and_locate_with_ord(&self, ord: TermOrdinal) -> io::Result<(BlockAddr, u64)> {
        let (location, block_addr) = self.block_addr_store.binary_search_ord(ord)?;
        Ok((block_addr, location))
    }

    pub(crate) fn get_block_for_automaton<'a>(
        &'a self,
        automaton: &'a impl Automaton,
    ) -> io::Result<impl Iterator<Item = io::Result<(u64, BlockAddr)>> + 'a> {
        // this is more complicated than other index formats: we don't have a ready made list of
        // blocks, and instead need to stream-decode the sstable.

        Ok(GetBlockForAutomaton {
            streamer: self.fst_index.resident()?.stream(),
            block_addr_store: &self.block_addr_store,
            prev_key: None,
            automaton,
        })
    }
}

// TODO we iterate over the entire Map to find matching blocks,
// we could manually iterate on the underlying Fst and skip whole branches if our Automaton says
// cannot match. this isn't as bad as it sounds given the fst is a lot smaller than the rest of the
// sstable.
// To do that, we can't use tantivy_fst's Stream with an automaton, as we need to know 2 consecutive
// fst keys to form a proper opinion on whether this is a match, which we want translate into a
// single automaton
struct GetBlockForAutomaton<'a, A: Automaton> {
    streamer: tantivy_fst::map::Stream<'a>,
    block_addr_store: &'a BlockAddrStore,
    prev_key: Option<Vec<u8>>,
    automaton: &'a A,
}

impl<A: Automaton> Iterator for GetBlockForAutomaton<'_, A> {
    type Item = io::Result<(u64, BlockAddr)>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some((new_key, block_id)) = self.streamer.next() {
            if let Some(prev_key) = self.prev_key.as_mut() {
                if can_block_match_automaton(Some(prev_key), new_key, self.automaton) {
                    prev_key.clear();
                    prev_key.extend_from_slice(new_key);
                    return Some(
                        self.block_addr_store
                            .get(block_id)
                            .map(|addr| (block_id, addr.unwrap())),
                    );
                }
                prev_key.clear();
                prev_key.extend_from_slice(new_key);
            } else {
                self.prev_key = Some(new_key.to_owned());
                if can_block_match_automaton(None, new_key, self.automaton) {
                    return Some(
                        self.block_addr_store
                            .get(block_id)
                            .map(|addr| (block_id, addr.unwrap())),
                    );
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct SSTableIndexV3Empty {
    pub block_addr: BlockAddr,
}

impl SSTableIndexV3Empty {
    pub fn load(index_start_pos: usize) -> SSTableIndexV3Empty {
        SSTableIndexV3Empty {
            block_addr: BlockAddr {
                first_ordinal: 0,
                byte_range: 0..index_start_pos,
            },
        }
    }

    /// Get the [`BlockAddr`] of the requested block.
    pub(crate) fn get_block(&self, block_id: u64) -> Option<BlockAddr> {
        (block_id == 0).then(|| self.block_addr.clone())
    }

    pub(crate) fn visit_blocks_in_range(
        &self,
        range: std::ops::RangeInclusive<u64>,
        mut cb: impl FnMut(BlockAddr),
    ) {
        if range.contains(&0) {
            cb(self.block_addr.clone());
        }
    }

    /// Get the block id of the block that would contain `key`.
    ///
    /// Returns None if `key` is lexicographically after the last key recorded.
    pub(crate) fn locate_with_key(&self, _key: &[u8]) -> Option<u64> {
        Some(0)
    }

    /// Get the [`BlockAddr`] of the block that would contain `key`.
    ///
    /// Returns None if `key` is lexicographically after the last key recorded.
    pub fn get_block_with_key(&self, _key: &[u8]) -> Option<BlockAddr> {
        Some(self.block_addr.clone())
    }

    pub(crate) fn locate_with_ord(&self, _ord: TermOrdinal) -> u64 {
        0
    }

    /// Get the [`BlockAddr`] of the block containing the `ord`-th term.
    pub(crate) fn get_block_with_ord(&self, _ord: TermOrdinal) -> BlockAddr {
        self.block_addr.clone()
    }

    pub(crate) fn get_and_locate_with_ord(&self, _ord: TermOrdinal) -> (BlockAddr, u64) {
        (self.block_addr.clone(), 0)
    }
}

const STORE_BLOCK_LEN: usize = 128;

#[derive(Debug)]
struct BlockAddrBlockMetadata {
    offset: u64,
    ref_block_addr: BlockStartAddr,
    range_start_slope: u32,
    first_ordinal_slope: u32,
    range_start_nbits: u8,
    first_ordinal_nbits: u8,
    block_len: u16,
    // these fields are computed on deserialization, and not stored
    range_shift: i64,
    ordinal_shift: i64,
}

impl BlockAddrBlockMetadata {
    fn num_bits(&self) -> u8 {
        self.first_ordinal_nbits + self.range_start_nbits
    }

    fn deserialize_block_addr(&self, data: &[u8], inner_offset: usize) -> Option<BlockAddr> {
        if inner_offset == 0 {
            let range_end = self.ref_block_addr.byte_range_start
                + extract_bits(data, 0, self.range_start_nbits) as usize
                + self.range_start_slope as usize
                - self.range_shift as usize;
            return Some(self.ref_block_addr.to_block_addr(range_end));
        }
        let inner_offset = inner_offset - 1;
        if inner_offset >= self.block_len as usize {
            return None;
        }
        let num_bits = self.num_bits() as usize;

        let range_start_addr = num_bits * inner_offset;
        let ordinal_addr = range_start_addr + self.range_start_nbits as usize;
        let range_end_addr = range_start_addr + num_bits;

        if (range_end_addr + self.range_start_nbits as usize).div_ceil(8) > data.len() {
            return None;
        }

        let range_start = self.ref_block_addr.byte_range_start
            + extract_bits(data, range_start_addr, self.range_start_nbits) as usize
            + self.range_start_slope as usize * (inner_offset + 1)
            - self.range_shift as usize;
        let first_ordinal = self.ref_block_addr.first_ordinal
            + extract_bits(data, ordinal_addr, self.first_ordinal_nbits)
            + self.first_ordinal_slope as u64 * (inner_offset + 1) as u64
            - self.ordinal_shift as u64;
        let range_end = self.ref_block_addr.byte_range_start
            + extract_bits(data, range_end_addr, self.range_start_nbits) as usize
            + self.range_start_slope as usize * (inner_offset + 2)
            - self.range_shift as usize;

        Some(BlockAddr {
            first_ordinal,
            byte_range: range_start..range_end,
        })
    }

    fn bisect_for_ord(&self, data: &[u8], target_ord: TermOrdinal) -> (u64, BlockAddr) {
        let inner_target_ord = target_ord - self.ref_block_addr.first_ordinal;
        let num_bits = self.num_bits() as usize;
        let range_start_nbits = self.range_start_nbits as usize;
        let get_ord = |index| {
            extract_bits(
                data,
                num_bits * index as usize + range_start_nbits,
                self.first_ordinal_nbits,
            ) + self.first_ordinal_slope as u64 * (index + 1)
                - self.ordinal_shift as u64
        };

        let inner_offset = match binary_search(self.block_len as u64, |index| {
            get_ord(index).cmp(&inner_target_ord)
        }) {
            Ok(inner_offset) => inner_offset + 1,
            Err(inner_offset) => inner_offset,
        };
        // we can unwrap because inner_offset <= self.block_len
        (
            inner_offset,
            self.deserialize_block_addr(data, inner_offset as usize)
                .unwrap(),
        )
    }
}

// TODO move this function to tantivy_common?
#[inline(always)]
fn extract_bits(data: &[u8], addr_bits: usize, num_bits: u8) -> u64 {
    assert!(num_bits <= 56);
    let addr_byte = addr_bits / 8;
    let bit_shift = (addr_bits % 8) as u64;
    let val_unshifted_unmasked: u64 = if data.len() >= addr_byte + 8 {
        let b = data[addr_byte..addr_byte + 8].try_into().unwrap();
        u64::from_le_bytes(b)
    } else {
        // the buffer is not large enough.
        // Let's copy the few remaining bytes to a 8 byte buffer
        // padded with 0s.
        let mut buf = [0u8; 8];
        let data_to_copy = &data[addr_byte..];
        let nbytes = data_to_copy.len();
        buf[..nbytes].copy_from_slice(data_to_copy);
        u64::from_le_bytes(buf)
    };
    let val_shifted_unmasked = val_unshifted_unmasked >> bit_shift;
    let mask = (1u64 << u64::from(num_bits)) - 1;
    val_shifted_unmasked & mask
}

impl BinarySerializable for BlockAddrBlockMetadata {
    fn serialize<W: Write + ?Sized>(&self, write: &mut W) -> io::Result<()> {
        self.offset.serialize(write)?;
        self.ref_block_addr.serialize(write)?;
        self.range_start_slope.serialize(write)?;
        self.first_ordinal_slope.serialize(write)?;
        write.write_all(&[self.first_ordinal_nbits, self.range_start_nbits])?;
        self.block_len.serialize(write)?;
        self.num_bits();
        Ok(())
    }

    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
        let offset = u64::deserialize(reader)?;
        let ref_block_addr = BlockStartAddr::deserialize(reader)?;
        let range_start_slope = u32::deserialize(reader)?;
        let first_ordinal_slope = u32::deserialize(reader)?;
        let mut buffer = [0u8; 2];
        reader.read_exact(&mut buffer)?;
        let first_ordinal_nbits = buffer[0];
        let range_start_nbits = buffer[1];
        let block_len = u16::deserialize(reader)?;
        Ok(BlockAddrBlockMetadata {
            offset,
            ref_block_addr,
            range_start_slope,
            first_ordinal_slope,
            range_start_nbits,
            first_ordinal_nbits,
            block_len,
            range_shift: 1 << (range_start_nbits - 1),
            ordinal_shift: 1 << (first_ordinal_nbits - 1),
        })
    }
}

impl FixedSize for BlockAddrBlockMetadata {
    const SIZE_IN_BYTES: usize = u64::SIZE_IN_BYTES
        + BlockStartAddr::SIZE_IN_BYTES
        + 2 * u32::SIZE_IN_BYTES
        + 2
        + u16::SIZE_IN_BYTES;
}

#[derive(Debug, Clone)]
struct BlockAddrStore {
    block_meta_bytes: FileSlice,
    addr_bytes: FileSlice,
}

impl BlockAddrStore {
    fn open(file: FileSlice) -> io::Result<Self> {
        if file.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated block address store",
            ));
        }
        let (len_slice, main_slice) = file.split(8);
        let len = u64::deserialize(&mut len_slice.read_bytes()?)? as usize;
        if len > main_slice.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid block metadata length",
            ));
        }
        let (block_meta_bytes, addr_bytes) = main_slice.split(len);
        Ok(Self {
            block_meta_bytes,
            addr_bytes,
        })
    }

    fn get_block_meta(&self, id: usize) -> io::Result<Option<BlockAddrBlockMetadata>> {
        let start = id * BlockAddrBlockMetadata::SIZE_IN_BYTES;
        let end = start + BlockAddrBlockMetadata::SIZE_IN_BYTES;
        if end > self.block_meta_bytes.len() {
            return Ok(None);
        }
        let mut bytes = self.block_meta_bytes.read_bytes_slice(start..end)?;
        BlockAddrBlockMetadata::deserialize(&mut bytes).map(Some)
    }

    fn block_bytes(&self, meta: &BlockAddrBlockMetadata) -> io::Result<OwnedBytes> {
        let start = meta.offset as usize;
        let len = (meta.block_len as usize * meta.num_bits() as usize
            + meta.range_start_nbits as usize)
            .div_ceil(8);
        self.addr_bytes.read_bytes_slice(start..start + len)
    }

    fn get(&self, block_id: u64) -> io::Result<Option<BlockAddr>> {
        let Some(meta) = self.get_block_meta(block_id as usize / STORE_BLOCK_LEN)? else {
            return Ok(None);
        };
        let bytes = self.block_bytes(&meta)?;
        Ok(meta.deserialize_block_addr(&bytes, block_id as usize % STORE_BLOCK_LEN))
    }

    fn visit_range(
        &self,
        range: std::ops::RangeInclusive<u64>,
        mut cb: impl FnMut(BlockAddr),
    ) -> io::Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let start_id = *range.start() as usize;
        let end_id = *range.end() as usize;
        let first_store = start_id / STORE_BLOCK_LEN;
        let last_store = end_id / STORE_BLOCK_LEN;
        for store_id in first_store..=last_store {
            let Some(meta) = self.get_block_meta(store_id)? else {
                break;
            };
            let bytes = self.block_bytes(&meta)?;
            let inner_start = if store_id == first_store {
                start_id % STORE_BLOCK_LEN
            } else {
                0
            };
            let inner_end = if store_id == last_store {
                end_id % STORE_BLOCK_LEN
            } else {
                STORE_BLOCK_LEN - 1
            };
            for inner in inner_start..=inner_end {
                let Some(addr) = meta.deserialize_block_addr(&bytes, inner) else {
                    return Ok(());
                };
                cb(addr);
            }
        }
        Ok(())
    }

    fn binary_search_ord(&self, ord: TermOrdinal) -> io::Result<(u64, BlockAddr)> {
        let mut left = 0;
        let mut right = self.block_meta_bytes.len() / BlockAddrBlockMetadata::SIZE_IN_BYTES;
        while left < right {
            let mid = left + (right - left) / 2;
            if self
                .get_block_meta(mid)?
                .unwrap()
                .ref_block_addr
                .first_ordinal
                <= ord
            {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let id = left.saturating_sub(1);
        let meta = self.get_block_meta(id)?.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "empty block address store")
        })?;
        let (offset, addr) = meta.bisect_for_ord(&self.block_bytes(&meta)?, ord);
        Ok((id as u64 * STORE_BLOCK_LEN as u64 + offset, addr))
    }
}

fn binary_search(max: u64, cmp_fn: impl Fn(u64) -> std::cmp::Ordering) -> Result<u64, u64> {
    use std::cmp::Ordering::*;
    let mut size = max;
    let mut left = 0;
    let mut right = size;
    while left < right {
        let mid = left + size / 2;

        let cmp = cmp_fn(mid);

        if cmp == Less {
            left = mid + 1;
        } else if cmp == Greater {
            right = mid;
        } else {
            return Ok(mid);
        }

        size = right - left;
    }
    Err(left)
}

pub(crate) struct BlockAddrStoreWriter {
    buffer_block_metas: Vec<u8>,
    buffer_addrs: Vec<u8>,
    block_addrs: Vec<BlockAddr>,
}

impl BlockAddrStoreWriter {
    pub(crate) fn new() -> Self {
        BlockAddrStoreWriter {
            buffer_block_metas: Vec::new(),
            buffer_addrs: Vec::new(),
            block_addrs: Vec::with_capacity(STORE_BLOCK_LEN),
        }
    }

    pub(crate) fn flush_block(&mut self) -> io::Result<()> {
        if self.block_addrs.is_empty() {
            return Ok(());
        }
        let ref_block_addr = self.block_addrs[0].clone();

        for block_addr in &mut self.block_addrs {
            block_addr.byte_range.start -= ref_block_addr.byte_range.start;
            block_addr.first_ordinal -= ref_block_addr.first_ordinal;
        }

        // we are only called if block_addrs is not empty
        let mut last_block_addr = self.block_addrs.last().unwrap().clone();
        last_block_addr.byte_range.end -= ref_block_addr.byte_range.start;

        // we skip(1), so we never give an index of 0 to find_best_slope
        let (range_start_slope, range_start_nbits) = find_best_slope(
            self.block_addrs
                .iter()
                .map(|block| block.byte_range.start as u64)
                .chain(std::iter::once(last_block_addr.byte_range.end as u64))
                .enumerate()
                .skip(1),
        );

        // we skip(1), so we never give an index of 0 to find_best_slope
        let (first_ordinal_slope, first_ordinal_nbits) = find_best_slope(
            self.block_addrs
                .iter()
                .map(|block| block.first_ordinal)
                .enumerate()
                .skip(1),
        );

        let range_shift = 1 << (range_start_nbits - 1);
        let ordinal_shift = 1 << (first_ordinal_nbits - 1);

        let block_addr_block_meta = BlockAddrBlockMetadata {
            offset: self.buffer_addrs.len() as u64,
            ref_block_addr: ref_block_addr.to_block_start(),
            range_start_slope,
            first_ordinal_slope,
            range_start_nbits,
            first_ordinal_nbits,
            block_len: self.block_addrs.len() as u16 - 1,
            range_shift,
            ordinal_shift,
        };
        block_addr_block_meta.serialize(&mut self.buffer_block_metas)?;

        let mut bit_packer = BitPacker::new();

        for (i, block_addr) in self.block_addrs.iter().enumerate().skip(1) {
            let range_pred = (range_start_slope as usize * i) as i64;
            bit_packer.write(
                (block_addr.byte_range.start as i64 - range_pred + range_shift) as u64,
                range_start_nbits,
                &mut self.buffer_addrs,
            )?;
            let first_ordinal_pred = (first_ordinal_slope as u64 * i as u64) as i64;
            bit_packer.write(
                (block_addr.first_ordinal as i64 - first_ordinal_pred + ordinal_shift) as u64,
                first_ordinal_nbits,
                &mut self.buffer_addrs,
            )?;
        }

        let range_pred = (range_start_slope as usize * self.block_addrs.len()) as i64;
        bit_packer.write(
            (last_block_addr.byte_range.end as i64 - range_pred + range_shift) as u64,
            range_start_nbits,
            &mut self.buffer_addrs,
        )?;
        bit_packer.flush(&mut self.buffer_addrs)?;

        self.block_addrs.clear();
        Ok(())
    }

    pub(crate) fn write_block_meta(&mut self, block_addr: BlockAddr) -> io::Result<()> {
        self.block_addrs.push(block_addr);
        if self.block_addrs.len() >= STORE_BLOCK_LEN {
            self.flush_block()?;
        }
        Ok(())
    }

    pub(crate) fn serialize<W: std::io::Write>(&mut self, wrt: &mut W) -> io::Result<()> {
        self.flush_block()?;
        let len = self.buffer_block_metas.len() as u64;
        len.serialize(wrt)?;
        wrt.write_all(&self.buffer_block_metas)?;
        wrt.write_all(&self.buffer_addrs)?;
        Ok(())
    }
}

/// Given an iterator over (index, value), returns the slope, and number of bits needed to
/// represent the error to a prediction made by this slope.
///
/// The iterator may be empty, but all indexes in it must be non-zero.
fn find_best_slope(elements: impl Iterator<Item = (usize, u64)> + Clone) -> (u32, u8) {
    let slope_iterator = elements.clone();
    let derivation_iterator = elements;

    let mut min_slope_idx = 1;
    let mut min_slope_val = 0;
    let mut min_slope = u32::MAX;
    let mut max_slope_idx = 1;
    let mut max_slope_val = 0;
    let mut max_slope = 0;
    for (index, value) in slope_iterator {
        let slope = (value / index as u64) as u32;
        if slope <= min_slope {
            min_slope = slope;
            min_slope_idx = index;
            min_slope_val = value;
        }
        if slope >= max_slope {
            max_slope = slope;
            max_slope_idx = index;
            max_slope_val = value;
        }
    }

    // above is an heuristic giving the "highest" and "lowest" point. It's imperfect in that in that
    // a point that appear earlier might have a high slope derivation, but a smaller absolute
    // derivation than a latter point.
    // The actual best values can be obtained by using the symplex method, but the improvement is
    // likely minimal, and computation is way more complex.
    //
    // Assuming these point are the furthest up and down, we find the slope that would cause the
    // same positive derivation for the highest as negative derivation for the lowest.
    // A is the optimal slope. B is the derivation to the guess
    //
    // 0 = min_slope_val - min_slope_idx * A - B
    // 0 = max_slope_val - max_slope_idx * A + B
    //
    // 0 = min_slope_val + max_slope_val - (min_slope_idx + max_slope_idx) * A
    // (min_slope_val + max_slope_val) / (min_slope_idx + max_slope_idx) = A
    //
    // we actually add some correcting factor to have proper rounding, not truncation.

    let denominator = (min_slope_idx + max_slope_idx) as u64;
    let final_slope = ((min_slope_val + max_slope_val + denominator / 2) / denominator) as u32;

    // we don't solve for B because our choice of point is suboptimal, so it's actually a lower
    // bound and we need to iterate to find the actual worst value.

    let max_derivation: u64 = derivation_iterator
        .map(|(index, value)| (value as i64 - final_slope as i64 * index as i64).unsigned_abs())
        .max()
        .unwrap_or(0);

    (final_slope, compute_num_bits(max_derivation) + 1)
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::SSTableIndexBuilder;
    use crate::block_match_automaton::tests::EqBuffer;
    use crate::index::BlockMeta;

    #[test]
    fn test_sstable_index() {
        let mut sstable_builder = SSTableIndexBuilder::default();
        sstable_builder.add_block(b"aaa", 10..20, 0u64);
        sstable_builder.add_block(b"bbbbbbb", 20..30, 5u64);
        sstable_builder.add_block(b"ccc", 30..40, 10u64);
        sstable_builder.add_block(b"dddd", 40..50, 15u64);
        let mut buffer: Vec<u8> = Vec::new();
        let fst_len = sstable_builder.serialize(&mut buffer).unwrap();
        let sstable_index = SSTableIndexV3::load(FileSlice::from(buffer), fst_len).unwrap();
        assert_eq!(
            sstable_index.get_block_with_key(b"bbbde").unwrap(),
            Some(BlockAddr {
                first_ordinal: 10u64,
                byte_range: 30..40
            })
        );

        assert_eq!(sstable_index.locate_with_key(b"aa").unwrap().unwrap(), 0);
        assert_eq!(sstable_index.locate_with_key(b"aaa").unwrap().unwrap(), 0);
        assert_eq!(sstable_index.locate_with_key(b"aab").unwrap().unwrap(), 1);
        assert_eq!(sstable_index.locate_with_key(b"ccc").unwrap().unwrap(), 2);
        assert!(sstable_index.locate_with_key(b"e").unwrap().is_none());

        assert_eq!(sstable_index.locate_with_ord(0).unwrap(), 0);
        assert_eq!(sstable_index.locate_with_ord(1).unwrap(), 0);
        assert_eq!(sstable_index.locate_with_ord(4).unwrap(), 0);
        assert_eq!(sstable_index.locate_with_ord(5).unwrap(), 1);
        assert_eq!(sstable_index.locate_with_ord(100).unwrap(), 3);
    }

    #[test]
    fn test_sstable_with_corrupted_data() {
        let mut sstable_builder = SSTableIndexBuilder::default();
        sstable_builder.add_block(b"aaa", 10..20, 0u64);
        sstable_builder.add_block(b"bbbbbbb", 20..30, 5u64);
        sstable_builder.add_block(b"ccc", 30..40, 10u64);
        sstable_builder.add_block(b"dddd", 40..50, 15u64);
        let mut buffer: Vec<u8> = Vec::new();
        let fst_len = sstable_builder.serialize(&mut buffer).unwrap();
        buffer[2] = 9u8;
        let data_corruption_err = SSTableIndexV3::load(FileSlice::from(buffer), fst_len)
            .err()
            .unwrap();
        assert_eq!(data_corruption_err.kind(), io::ErrorKind::InvalidData);
    }

    //    use proptest::prelude::*;

    #[test]
    fn test_find_best_slop() {
        assert_eq!(super::find_best_slope(std::iter::empty()), (0, 1));
        assert_eq!(
            super::find_best_slope(std::iter::once((1, 12345))),
            (12345, 1)
        );
    }

    #[test]
    fn test_get_block_for_automaton() {
        let sstable_index_builder = SSTableIndexBuilder {
            blocks: vec![
                BlockMeta {
                    last_key_or_greater: vec![0, 1, 2],
                    block_addr: BlockAddr {
                        first_ordinal: 0,
                        byte_range: 0..10,
                    },
                },
                BlockMeta {
                    last_key_or_greater: vec![0, 2, 2],
                    block_addr: BlockAddr {
                        first_ordinal: 5,
                        byte_range: 10..20,
                    },
                },
                BlockMeta {
                    last_key_or_greater: vec![0, 3, 2],
                    block_addr: BlockAddr {
                        first_ordinal: 10,
                        byte_range: 20..30,
                    },
                },
            ],
        };

        let mut sstable_index_bytes = Vec::new();
        let fst_len = sstable_index_builder
            .serialize(&mut sstable_index_bytes)
            .unwrap();

        let sstable = SSTableIndexV3::load(FileSlice::from(sstable_index_bytes), fst_len).unwrap();

        let res = sstable
            .get_block_for_automaton(&EqBuffer(vec![0, 1, 1]))
            .unwrap()
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            res,
            vec![(
                0,
                BlockAddr {
                    first_ordinal: 0,
                    byte_range: 0..10
                }
            )]
        );
        let res = sstable
            .get_block_for_automaton(&EqBuffer(vec![0, 2, 1]))
            .unwrap()
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            res,
            vec![(
                1,
                BlockAddr {
                    first_ordinal: 5,
                    byte_range: 10..20
                }
            )]
        );
        let res = sstable
            .get_block_for_automaton(&EqBuffer(vec![0, 3, 1]))
            .unwrap()
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            res,
            vec![(
                2,
                BlockAddr {
                    first_ordinal: 10,
                    byte_range: 20..30
                }
            )]
        );
        let res = sstable
            .get_block_for_automaton(&EqBuffer(vec![0, 4, 1]))
            .unwrap()
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert!(res.is_empty());

        let complex_automaton = EqBuffer(vec![0, 1, 1]).union(EqBuffer(vec![0, 3, 1]));
        let res = sstable
            .get_block_for_automaton(&complex_automaton)
            .unwrap()
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            res,
            vec![
                (
                    0,
                    BlockAddr {
                        first_ordinal: 0,
                        byte_range: 0..10
                    }
                ),
                (
                    2,
                    BlockAddr {
                        first_ordinal: 10,
                        byte_range: 20..30
                    }
                )
            ]
        );
    }
}

#[cfg(test)]
mod paging_tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use common::file_slice::FileHandle;

    use super::*;
    use crate::SSTableIndexBuilder;

    #[derive(Debug)]
    struct RecordingFile {
        data: OwnedBytes,
        reads: Mutex<Vec<Range<usize>>>,
        fail: AtomicBool,
    }
    impl HasLen for RecordingFile {
        fn len(&self) -> usize {
            self.data.len()
        }
    }
    impl FileHandle for RecordingFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            if self.fail.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected read failure"));
            }
            self.reads.lock().unwrap().push(range.clone());
            Ok(self.data.slice(range))
        }
        fn storage_block_len(&self) -> Option<usize> {
            Some(8192)
        }
    }

    #[test]
    fn paging_reuses_existing_format_and_only_reads_relevant_pages() {
        let mut builder = SSTableIndexBuilder::default();
        let key = |i: u64| format!("term-{i:05}-{:016x}", i.wrapping_mul(0x9e3779b97f4a7c15));
        for i in 0..25000 {
            builder.add_block(
                key(i).as_bytes(),
                i as usize * 10..(i + 1) as usize * 10,
                i * 7,
            );
        }
        let mut bytes = Vec::new();
        let fst_len = builder.serialize(&mut bytes).unwrap();
        bytes.extend_from_slice(&fst_len.to_le_bytes());
        let eager = crate::SSTableIndex::open(3, 0, FileSlice::from(bytes.clone())).unwrap();
        let size = bytes.len();
        let prefix = 8191;
        let mut physical = vec![0; prefix];
        physical.extend_from_slice(&bytes);
        let file = Arc::new(RecordingFile {
            data: OwnedBytes::new(physical),
            reads: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
        });
        let paged =
            crate::SSTableIndex::open(3, 0, FileSlice::new(file.clone()).slice(prefix..)).unwrap();
        assert_eq!(
            file.reads
                .lock()
                .unwrap()
                .iter()
                .map(|range| range.len())
                .sum::<usize>(),
            48
        );
        assert_eq!(
            paged.get_block_with_key(key(23000).as_bytes()).unwrap(),
            eager.get_block_with_key(key(23000).as_bytes()).unwrap()
        );
        let reads = file.reads.lock().unwrap();
        let pages: BTreeSet<_> = reads
            .iter()
            .flat_map(|range| range.start / 8192..=(range.end - 1) / 8192)
            .collect();
        let fetched: usize = reads.iter().map(|range| range.len()).sum();
        println!(
            "index {size} bytes; open + lookup requested {fetched} bytes across {} storage pages \
             vs {} eager pages",
            pages.len(),
            (prefix + size).div_ceil(8192)
        );
        assert!(pages.len() < (size / 8192) / 4);
        assert!(fetched < size / 100);
        drop(reads);
        for i in [0, 1, 127, 128, 255, 256, 16000, 24999] {
            assert_eq!(
                paged.get_block_with_key(key(i).as_bytes()).unwrap(),
                eager.get_block_with_key(key(i).as_bytes()).unwrap()
            );
            assert_eq!(
                paged.get_block_with_ord(i * 7 + 3).unwrap(),
                eager.get_block_with_ord(i * 7 + 3).unwrap()
            );
        }
        assert!(paged.get_block_with_key(b"zzzz").unwrap().is_none());
        file.fail.store(true, Ordering::Relaxed);
        assert!(paged.get_block_with_key(b"term-10000").is_err());
        assert!(paged.get_block_with_ord(1000).is_err());
    }
    #[test]
    fn dictionary_propagates_lazy_routing_errors() {
        use crate::{Dictionary, MonotonicU64SSTable, SortedTermSlice};
        let mut writer = Dictionary::<MonotonicU64SSTable>::builder(Vec::new()).unwrap();
        for i in 0u64..10000 {
            writer
                .insert(format!("term-{i:05}").as_bytes(), &i)
                .unwrap();
        }
        let file = Arc::new(RecordingFile {
            data: OwnedBytes::new(writer.finish().unwrap()),
            reads: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
        });
        let dictionary =
            Dictionary::<MonotonicU64SSTable>::open(FileSlice::new(file.clone())).unwrap();
        assert_eq!(dictionary.get(b"term-05000").unwrap(), Some(5000));
        let mut stream = dictionary
            .range()
            .ge(b"term-04999")
            .le(b"term-05001")
            .into_stream()
            .unwrap();
        for value in 4999..=5001 {
            assert!(stream.advance());
            assert_eq!(*stream.value(), value);
        }
        assert!(!stream.advance());
        let keys = [b"term-05000", b"term-05001"];
        let values = dictionary
            .batch_term_info_exact(SortedTermSlice::new(&keys).unwrap())
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(values.len(), 2);

        // Gap-heavy sparse batch inside a block and dense batch (`k >= num_terms`) must avoid
        // per-key FST lookups on page-backed storage.
        let gap_keys: Vec<Vec<u8>> = (0..500u32)
            .map(|i| format!("term-05000-{i:04}").into_bytes())
            .collect();
        file.reads.lock().unwrap().clear();
        let gap_hits = dictionary
            .batch_term_info_exact(SortedTermSlice::new(&gap_keys).unwrap())
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert!(gap_hits.is_empty());
        let gap_reads = file.reads.lock().unwrap().len();
        assert!(
            gap_reads < 32,
            "gap-heavy batch should not perform per-key FST reads (got {gap_reads} reads for {} \
             keys)",
            gap_keys.len()
        );

        let dense_keys: Vec<Vec<u8>> = (0..10_000u64)
            .flat_map(|i| {
                [
                    format!("term-{i:05}").into_bytes(),
                    format!("term-{i:05}-miss").into_bytes(),
                ]
            })
            .collect();
        file.reads.lock().unwrap().clear();
        let dense_hits = dictionary
            .batch_term_info_exact(SortedTermSlice::new(&dense_keys).unwrap())
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(dense_hits.len(), 10_000);
        let dense_reads = file.reads.lock().unwrap().len();
        // ~10k terms span ~20-100 SSTable blocks; sequential streaming does <= 2 FST lookups plus
        // one block-addr + one data read per block, far below `dense_keys.len()` (20_000).
        assert!(
            dense_reads < 1_000,
            "dense batch should stream sequentially without per-key FST reads (got {dense_reads} \
             reads for {} keys)",
            dense_keys.len()
        );

        file.fail.store(true, Ordering::Relaxed);
        assert!(dictionary.get(b"term-05000").is_err());
        assert!(dictionary.range().ge(b"term-05000").into_stream().is_err());
        let keys = [b"term-05000", b"term-05001"];
        let mut batch = dictionary.batch_term_info_exact(SortedTermSlice::new(&keys).unwrap());
        assert!(batch.next().unwrap().is_err());
        assert!(batch.next().is_none());
    }
}
