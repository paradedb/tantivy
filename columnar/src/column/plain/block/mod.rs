//! Encoding and decoding of the blocks of a plain-encoded column.
//!
//! A block is self-contained: it can be decoded without reading any other block.
//! All integers are little endian.
//!
//! The first byte of a block is its kind:
//! - `BLOCK_KIND_RAW`: values stored as is, see `raw_block`.
//! - `BLOCK_KIND_ONPAIR16`: values compressed with OnPair16, see `onpair16_block`.
//! - `BLOCK_KIND_FIXED`: values of the same length stored as is, without offsets, see
//!   `fixed_block`.

mod fixed_block;
mod offsets;
mod onpair16_block;
mod raw_block;

use std::io;
use std::ops::Range;

use common::OwnedBytes;

use self::fixed_block::{FixedBlock, encode_fixed_block, read_value_num_bytes};
use self::onpair16_block::{OnPair16Block, encode_onpair16_block};
use self::raw_block::{RAW_HEADER_NUM_BYTES, RawBlock, encode_raw_block};
use super::invalid_data;

/// Kind of a block storing its values as is.
const BLOCK_KIND_RAW: u8 = 0;
/// Kind of a block compressed with OnPair16.
const BLOCK_KIND_ONPAIR16: u8 = 1;
/// Kind of a block whose values all have the same length.
pub(super) const BLOCK_KIND_FIXED: u8 = 2;

/// A fixed block lets a reader skip the other values of the block. A block of one value has none
/// to skip, so it stays raw or OnPair16.
const MIN_FIXED_BLOCK_NUM_VALUES: usize = 2;

/// Length of the header of a fixed block, its kind and its `value_num_bytes: u32`.
pub(super) const FIXED_HEADER_NUM_BYTES: usize = 5;

/// Blocks with fewer raw bytes than this are stored raw: an OnPair dictionary always contains the
/// 256 single-byte tokens, which does not pay off on small blocks.
const MIN_ONPAIR16_BLOCK_NUM_BYTES: usize = 4 << 10;

/// A fixed block needs no decode to read a value. OnPair16 has to halve the block to be used.
const MIN_ONPAIR16_TO_FIXED_RATIO: usize = 2;

/// Reads a little endian `u16` from the front of `bytes`, and advances `bytes` past it.
///
/// Precondition: `bytes` holds at least 2 bytes.
fn read_u16(bytes: &mut &[u8]) -> u16 {
    let (u16_bytes, rest) = bytes
        .split_first_chunk::<2>()
        .expect("not enough bytes to read a u16");
    *bytes = rest;
    u16::from_le_bytes(*u16_bytes)
}

/// Reads a little endian `u32` from the front of `bytes`, and advances `bytes` past it.
///
/// Precondition: `bytes` holds at least 4 bytes.
fn read_u32(bytes: &mut &[u8]) -> u32 {
    let (u32_bytes, rest) = bytes
        .split_first_chunk::<4>()
        .expect("not enough bytes to read a u32");
    *bytes = rest;
    u32::from_le_bytes(*u32_bytes)
}

/// Encodes the values of a block into `output`.
///
/// `bytes` holds the `n` values of the block, concatenated. `offsets` has `n + 1` entries, with
/// `offsets[0] == 0`: value `i` is `bytes[offsets[i]..offsets[i + 1]]`.
///
/// Picks the fixed, OnPair16 or raw kind for the block. `LAYOUT.md` has the rule.
/// Public for benchmarks only: not part of the stable API.
#[doc(hidden)]
pub fn encode_block(
    bytes: &[u8],
    offsets: &[u32],
    output: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> io::Result<()> {
    debug_assert_eq!(offsets.first().copied(), Some(0));
    debug_assert_eq!(offsets.last().copied(), Some(bytes.len() as u32));
    output.clear();
    if let Some(value_num_bytes) = fixed_value_num_bytes(offsets) {
        if bytes.len() >= MIN_ONPAIR16_BLOCK_NUM_BYTES {
            encode_onpair16_block(bytes, offsets, output);
            if output.len() * MIN_ONPAIR16_TO_FIXED_RATIO <= FIXED_HEADER_NUM_BYTES + bytes.len() {
                return Ok(());
            }
        }
        encode_fixed_block(bytes, value_num_bytes, output);
        return Ok(());
    }
    if bytes.len() < MIN_ONPAIR16_BLOCK_NUM_BYTES {
        return encode_raw_block(bytes, offsets, output);
    }
    encode_onpair16_block(bytes, offsets, output);
    if output.len() <= bytes.len() + RAW_HEADER_NUM_BYTES {
        // A raw block is at least that large.
        return Ok(());
    }
    encode_raw_block(bytes, offsets, scratch)?;
    if scratch.len() < output.len() {
        std::mem::swap(output, scratch);
    }
    Ok(())
}

/// Returns the length of the values described by `offsets` if there are at least
/// `MIN_FIXED_BLOCK_NUM_VALUES` values, all of the same non-zero length.
fn fixed_value_num_bytes(offsets: &[u32]) -> Option<u32> {
    let num_values = offsets.len().saturating_sub(1);
    if num_values < MIN_FIXED_BLOCK_NUM_VALUES {
        return None;
    }
    let value_num_bytes = offsets[1] - offsets[0];
    let is_fixed = value_num_bytes > 0
        && offsets
            .windows(2)
            .all(|bounds| bounds[1] - bounds[0] == value_num_bytes);
    is_fixed.then_some(value_num_bytes)
}

/// Returns the value length of a block if it is a fixed block, from the first
/// `FIXED_HEADER_NUM_BYTES` bytes of the block.
///
/// Returns an `InvalidData` error if the block is a fixed block that does not hold `num_values`
/// values in `block_num_bytes` bytes.
pub(super) fn fixed_block_value_num_bytes(
    block_start: &[u8],
    block_num_bytes: u64,
    num_values: u32,
) -> io::Result<Option<usize>> {
    if block_start.first() != Some(&BLOCK_KIND_FIXED) {
        return Ok(None);
    }
    read_value_num_bytes(block_start, block_num_bytes, num_values)
        .map(Some)
        .ok_or_else(|| invalid_data("invalid fixed plain block length"))
}

/// Appends `values`, values of `value_num_bytes` bytes each, to `data`, and the end of each one
/// in `data` to `end_offsets`.
pub(super) fn append_fixed_values(
    values: &[u8],
    value_num_bytes: usize,
    data: &mut Vec<u8>,
    end_offsets: &mut Vec<u32>,
) {
    let data_start = data.len();
    data.extend_from_slice(values);
    let num_values = values.len() / value_num_bytes;
    end_offsets.extend((1..=num_values).map(|i| (data_start + i * value_num_bytes) as u32));
}

/// The decoded metadata of a block. All of the buffers are zero-copy views on the block bytes,
/// except the dictionary offsets.
/// Public for benchmarks only: not part of the stable API.
#[doc(hidden)]
pub enum PlainBlock {
    OnPair16(OnPair16Block),
    Raw(RawBlock),
    Fixed(FixedBlock),
}

impl PlainBlock {
    /// Opens a block holding `num_values` values.
    ///
    /// Panics if `bytes` is corrupted.
    pub fn open(bytes: OwnedBytes, num_values: u32) -> PlainBlock {
        assert!(!bytes.is_empty(), "empty plain block");
        let kind: u8 = bytes[0];
        match kind {
            BLOCK_KIND_RAW => PlainBlock::Raw(RawBlock::open(bytes, num_values)),
            BLOCK_KIND_ONPAIR16 => PlainBlock::OnPair16(OnPair16Block::open(bytes, num_values)),
            BLOCK_KIND_FIXED => PlainBlock::Fixed(FixedBlock::open(bytes, num_values)),
            _ => panic!("unknown plain block kind {kind}"),
        }
    }

    /// Appends the bytes of the value at position `slot` in the block to `output`.
    ///
    /// Output is NOT cleared beforehand.
    #[inline]
    pub fn append_value(&self, slot: u32, output: &mut Vec<u8>) {
        match self {
            PlainBlock::OnPair16(onpair16_block) => onpair16_block.append_value(slot, output),
            PlainBlock::Raw(raw_block) => output.extend_from_slice(raw_block.value(slot)),
            PlainBlock::Fixed(fixed_block) => output.extend_from_slice(fixed_block.value(slot)),
        }
    }

    /// Returns the bytes of the value at position `slot` in the block.
    ///
    /// Raw and fixed blocks return a view on the block bytes. An OnPair16 block decodes the value
    /// into `buffer`.
    #[inline]
    pub fn value<'a>(&'a self, slot: u32, buffer: &'a mut Vec<u8>) -> &'a [u8] {
        match self {
            PlainBlock::OnPair16(onpair16_block) => {
                buffer.clear();
                onpair16_block.append_value(slot, buffer);
                buffer
            }
            PlainBlock::Raw(raw_block) => raw_block.value(slot),
            PlainBlock::Fixed(fixed_block) => fixed_block.value(slot),
        }
    }

    /// Returns the bytes of the values at positions `slots`, concatenated, and the length of each
    /// value, if the block is a fixed block.
    #[inline]
    pub fn fixed_values(&self, slots: Range<u32>) -> Option<(&[u8], usize)> {
        match self {
            PlainBlock::Fixed(fixed_block) => {
                Some((fixed_block.values(slots), fixed_block.value_num_bytes()))
            }
            PlainBlock::OnPair16(_) | PlainBlock::Raw(_) => None,
        }
    }

    // TODO add a batched version
    // pub(crate) fn append_value_batch(&self, slots: &[u32], concatenated_output: &mut Vec<u8>,
    // ouput_lens: &[u32]);

    /// Appends the values at positions `slots` to `data`, and the end of each one in `data` to
    /// `end_offsets`.
    pub fn append_value_range(
        &self,
        slots: Range<u32>,
        data: &mut Vec<u8>,
        end_offsets: &mut Vec<u32>,
    ) {
        match self {
            PlainBlock::OnPair16(onpair16_block) => {
                for slot in slots {
                    onpair16_block.append_value(slot, data);
                    end_offsets.push(data.len() as u32);
                }
            }
            PlainBlock::Raw(raw_block) => raw_block.append_value_range(slots, data, end_offsets),
            PlainBlock::Fixed(fixed_block) => {
                fixed_block.append_value_range(slots, data, end_offsets)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{random_16_byte_values, time_ordered_16_byte_values};
    use super::*;

    pub(super) fn concatenate_values(values: &[&[u8]]) -> (Vec<u8>, Vec<u32>) {
        let mut bytes = Vec::new();
        let mut offsets = vec![0u32];
        for value in values {
            bytes.extend_from_slice(value);
            offsets.push(bytes.len() as u32);
        }
        (bytes, offsets)
    }

    pub(super) fn log_lines(num_lines: usize) -> Vec<Vec<u8>> {
        (0..num_lines)
            .map(|i| {
                format!(
                    "2026-10-12T10:{:02}:{:02}Z INFO request handled path=/api/v1/items/{} \
                     status={} duration_ms={}",
                    (i / 60) % 60,
                    i % 60,
                    i * 7 % 1000,
                    [200, 404, 500][i % 3],
                    i % 97
                )
                .into_bytes()
            })
            .collect()
    }

    fn encode(values: &[&[u8]]) -> Vec<u8> {
        let (bytes, offsets) = concatenate_values(values);
        let mut output = Vec::new();
        let mut scratch = Vec::new();
        encode_block(&bytes, &offsets, &mut output, &mut scratch).unwrap();
        output
    }

    fn decode_all(block_bytes: Vec<u8>, num_values: usize) -> Vec<Vec<u8>> {
        let block = PlainBlock::open(OwnedBytes::new(block_bytes), num_values as u32);
        let values: Vec<Vec<u8>> = (0..num_values as u32)
            .map(|slot| {
                let mut value = Vec::new();
                block.append_value(slot, &mut value);
                value
            })
            .collect();
        for slots in [0..num_values, num_values / 3..num_values - num_values / 4] {
            let mut data = b"prefix".to_vec();
            let mut end_offsets = vec![data.len() as u32];
            block.append_value_range(
                slots.start as u32..slots.end as u32,
                &mut data,
                &mut end_offsets,
            );
            let range_values: Vec<&[u8]> = end_offsets
                .windows(2)
                .map(|bounds| &data[bounds[0] as usize..bounds[1] as usize])
                .collect();
            assert_eq!(range_values, values[slots]);
        }
        values
    }

    #[track_caller]
    fn test_roundtrip_aux(values: &[Vec<u8>], expected_kind: u8) {
        let value_refs: Vec<&[u8]> = values.iter().map(|value| value.as_slice()).collect();
        let block_bytes = encode(&value_refs);
        assert_eq!(block_bytes[0], expected_kind);
        assert_eq!(decode_all(block_bytes, values.len()), values);
    }

    #[test]
    fn test_small_block_is_raw() {
        let values: Vec<Vec<u8>> = vec![b"hello".to_vec(), b"".to_vec(), b"happy".to_vec()];
        test_roundtrip_aux(&values, BLOCK_KIND_RAW);
    }

    #[test]
    fn test_single_empty_value() {
        test_roundtrip_aux(&[Vec::new()], BLOCK_KIND_RAW);
    }

    #[test]
    fn test_compressible_block_is_onpair16() {
        let values = log_lines(2_000);
        let raw_num_bytes: usize = values.iter().map(Vec::len).sum();
        let value_refs: Vec<&[u8]> = values.iter().map(|value| value.as_slice()).collect();
        let block_bytes = encode(&value_refs);
        assert_eq!(block_bytes[0], BLOCK_KIND_ONPAIR16);
        assert!(block_bytes.len() < raw_num_bytes);
        assert_eq!(decode_all(block_bytes, values.len()), values);
    }

    #[test]
    fn test_onpair16_block_with_empty_values() {
        let mut values = log_lines(500);
        values.insert(0, Vec::new());
        values.insert(100, Vec::new());
        values.push(Vec::new());
        test_roundtrip_aux(&values, BLOCK_KIND_ONPAIR16);
    }

    #[test]
    fn test_incompressible_block_is_raw() {
        // Pseudo random bytes do not compress.
        let mut state = 42u64;
        let values: Vec<Vec<u8>> = (0..100)
            .map(|i| {
                (0..100 + i % 7)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (state >> 56) as u8
                    })
                    .collect()
            })
            .collect();
        test_roundtrip_aux(&values, BLOCK_KIND_RAW);
    }

    #[test]
    fn test_time_ordered_fixed_length_block_is_fixed() {
        test_roundtrip_aux(&time_ordered_16_byte_values(100_000), BLOCK_KIND_FIXED);
    }

    #[test]
    fn test_small_fixed_length_block_is_fixed() {
        test_roundtrip_aux(&[b"abc".to_vec(), b"def".to_vec()], BLOCK_KIND_FIXED);
    }

    #[test]
    fn test_compressible_fixed_length_block_is_onpair16() {
        let values = vec![b"0123456789abcdef0123456789ABCDEF".to_vec(); 1_000];
        test_roundtrip_aux(&values, BLOCK_KIND_ONPAIR16);
    }

    #[test]
    fn test_single_value_block_is_not_fixed() {
        test_roundtrip_aux(&random_16_byte_values(1), BLOCK_KIND_RAW);
    }

    #[test]
    fn test_empty_values_block_is_not_fixed() {
        test_roundtrip_aux(&vec![Vec::new(); 10], BLOCK_KIND_RAW);
    }

    /// Opens the block of 500 log lines, truncated to `truncated_len` bytes.
    fn open_truncated_block(truncated_len: usize) -> PlainBlock {
        let values = log_lines(500);
        let value_refs: Vec<&[u8]> = values.iter().map(|value| value.as_slice()).collect();
        let block_bytes = encode(&value_refs);
        let truncated_len = truncated_len.min(block_bytes.len() - 1);
        let truncated = OwnedBytes::new(block_bytes[..truncated_len].to_vec());
        PlainBlock::open(truncated, values.len() as u32)
    }

    #[test]
    #[should_panic(expected = "empty plain block")]
    fn test_empty_block_panics() {
        open_truncated_block(0);
    }

    #[test]
    #[should_panic]
    fn test_truncated_block_header_panics() {
        open_truncated_block(10);
    }

    #[test]
    #[should_panic]
    fn test_truncated_block_body_panics() {
        open_truncated_block(100);
    }

    #[test]
    #[should_panic(expected = "invalid codes length")]
    fn test_truncated_block_codes_panics() {
        // The block misses its last byte.
        open_truncated_block(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "unexpected number of offsets")]
    fn test_wrong_num_values_panics() {
        let values = log_lines(500);
        let value_refs: Vec<&[u8]> = values.iter().map(|value| value.as_slice()).collect();
        let block_bytes = OwnedBytes::new(encode(&value_refs));
        PlainBlock::open(block_bytes, values.len() as u32 + 1);
    }

    #[test]
    #[should_panic(expected = "unknown plain block kind")]
    fn test_unknown_block_kind_panics() {
        let mut block_bytes = encode(&[b"abc".as_slice()]);
        block_bytes[0] = 7;
        PlainBlock::open(OwnedBytes::new(block_bytes), 1);
    }
}
