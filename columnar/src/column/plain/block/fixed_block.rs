use std::ops::Range;

use common::OwnedBytes;

use super::{BLOCK_KIND_FIXED, FIXED_HEADER_NUM_BYTES, append_fixed_values};

pub(super) fn encode_fixed_block(bytes: &[u8], value_num_bytes: u32, output: &mut Vec<u8>) {
    debug_assert!(value_num_bytes > 0);
    debug_assert!(bytes.len().is_multiple_of(value_num_bytes as usize));
    output.clear();
    output.reserve(FIXED_HEADER_NUM_BYTES + bytes.len());
    output.push(BLOCK_KIND_FIXED);
    output.extend_from_slice(&value_num_bytes.to_le_bytes());
    output.extend_from_slice(bytes);
}

#[doc(hidden)]
pub struct FixedBlock {
    values: OwnedBytes,
    value_num_bytes: usize,
}

impl FixedBlock {
    pub(super) fn new(bytes: OwnedBytes, value_num_bytes: usize) -> FixedBlock {
        let (_, values) = bytes.split(FIXED_HEADER_NUM_BYTES);
        FixedBlock {
            values,
            value_num_bytes,
        }
    }

    #[inline]
    pub(super) fn value(&self, slot: u32) -> &[u8] {
        let start = slot as usize * self.value_num_bytes;
        &self.values.as_slice()[start..start + self.value_num_bytes]
    }

    pub(super) fn value_num_bytes(&self) -> usize {
        self.value_num_bytes
    }

    #[inline]
    pub(super) fn values(&self, slots: Range<u32>) -> &[u8] {
        &self.values.as_slice()
            [slots.start as usize * self.value_num_bytes..slots.end as usize * self.value_num_bytes]
    }

    pub(super) fn append_value_range(
        &self,
        slots: Range<u32>,
        data: &mut Vec<u8>,
        end_offsets: &mut Vec<u32>,
    ) {
        append_fixed_values(self.values(slots), self.value_num_bytes, data, end_offsets);
    }
}
