//! Blocks of values that all have the same length, of at least 1 byte.
//!
//! The block has no offsets. Value `i` starts at `i * value_num_bytes` in the value bytes.
//!
//! ```text
//! offset  size                     field
//! 0       1                        kind = BLOCK_KIND_FIXED
//! 1       4                        value_num_bytes
//! 5       n * value_num_bytes      value bytes, concatenated
//! ```

use std::ops::Range;

use common::OwnedBytes;

use super::{BLOCK_KIND_FIXED, FIXED_HEADER_NUM_BYTES, append_fixed_values, read_u32};

/// Encodes a fixed block into `output`, replacing its content.
///
/// Precondition: `bytes` holds values of `value_num_bytes` bytes each, with
/// `value_num_bytes > 0`.
pub(super) fn encode_fixed_block(bytes: &[u8], value_num_bytes: u32, output: &mut Vec<u8>) {
    debug_assert!(value_num_bytes > 0);
    debug_assert!(bytes.len().is_multiple_of(value_num_bytes as usize));
    output.clear();
    output.reserve(FIXED_HEADER_NUM_BYTES + bytes.len());
    output.push(BLOCK_KIND_FIXED);
    output.extend_from_slice(&value_num_bytes.to_le_bytes());
    output.extend_from_slice(bytes);
}

/// Returns `None` if the header does not match the block length. Panics if `header` is truncated.
pub(super) fn read_value_num_bytes(
    header: &[u8],
    block_num_bytes: u64,
    num_values: u32,
) -> Option<usize> {
    assert!(
        header.len() >= FIXED_HEADER_NUM_BYTES,
        "truncated fixed plain block"
    );
    // Skip the block kind, checked by the caller.
    let mut value_num_bytes_bytes: &[u8] = &header[1..FIXED_HEADER_NUM_BYTES];
    let value_num_bytes = read_u32(&mut value_num_bytes_bytes) as u64;
    let is_valid = value_num_bytes > 0
        && FIXED_HEADER_NUM_BYTES as u64 + num_values as u64 * value_num_bytes == block_num_bytes;
    is_valid.then_some(value_num_bytes as usize)
}

#[doc(hidden)]
pub struct FixedBlock {
    /// The value bytes, without the header.
    values: OwnedBytes,
    /// Invariant, checked by `open`: `values.len() == num_values * value_num_bytes`.
    value_num_bytes: usize,
}

impl FixedBlock {
    /// Opens a fixed block holding `num_values` values.
    ///
    /// Precondition: the first byte of `bytes` is `BLOCK_KIND_FIXED`.
    /// Panics if `bytes` is corrupted.
    pub(super) fn open(bytes: OwnedBytes, num_values: u32) -> FixedBlock {
        let value_num_bytes = read_value_num_bytes(&bytes, bytes.len() as u64, num_values)
            .expect("invalid fixed plain block length");
        let (_, values) = bytes.split(FIXED_HEADER_NUM_BYTES);
        FixedBlock {
            values,
            value_num_bytes,
        }
    }

    /// Returns the bytes of the value at position `slot` in the block.
    #[inline]
    pub(super) fn value(&self, slot: u32) -> &[u8] {
        let start = slot as usize * self.value_num_bytes;
        &self.values.as_slice()[start..start + self.value_num_bytes]
    }

    /// Returns the length of each value of the block.
    pub(super) fn value_num_bytes(&self) -> usize {
        self.value_num_bytes
    }

    /// Returns the bytes of the values at positions `slots` in the block, concatenated.
    #[inline]
    pub(super) fn values(&self, slots: Range<u32>) -> &[u8] {
        &self.values.as_slice()
            [slots.start as usize * self.value_num_bytes..slots.end as usize * self.value_num_bytes]
    }

    /// Appends the values at positions `slots` to `data`, and the end of each one in `data` to
    /// `end_offsets`.
    pub(super) fn append_value_range(
        &self,
        slots: Range<u32>,
        data: &mut Vec<u8>,
        end_offsets: &mut Vec<u32>,
    ) {
        append_fixed_values(self.values(slots), self.value_num_bytes, data, end_offsets);
    }
}
