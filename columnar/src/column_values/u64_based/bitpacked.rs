use std::io::{self, Write};
use std::num::NonZeroU64;
use std::ops::{Range, RangeInclusive};
use std::sync::{Arc, OnceLock};

use common::file_slice::FileSlice;
use common::{BinarySerializable, HasLen, OwnedBytes};
use fastdivide::DividerU64;
use tantivy_bitpacker::{BitPacker, BitUnpacker, compute_num_bits};

use crate::column_values::u64_based::{ColumnCodec, ColumnCodecEstimator, ColumnStats};
use crate::{ColumnValues, MonotonicallyMappableToU64, RowId};

/// A bitpacked column reader. `u8::MAX` uses the bit width stored in the column.
#[derive(Clone)]
pub struct BitpackedReader<const NUM_BITS: u8 = { u8::MAX }> {
    data: FileSlice,
    bit_unpacker: BitUnpacker,
    stats: ColumnStats,
    blocks: Arc<[OnceLock<Block>]>,
}

/// A single-block cache for point reads from one column.
#[derive(Default)]
pub struct ColumnValueCache {
    block: Option<(usize, Block)>,
}

impl<const NUM_BITS: u8> BitpackedReader<NUM_BITS> {
    #[inline(always)]
    fn unpacker(&self) -> BitUnpacker {
        if NUM_BITS == u8::MAX {
            self.bit_unpacker
        } else {
            BitUnpacker::new(NUM_BITS)
        }
    }

    fn read_block(&self, block_num: usize) -> Block {
        let block_range = self.unpacker().block(block_num, self.data.len());
        let offset = block_range.start;
        let data = self
            .data
            .slice(block_range)
            .read_bytes()
            .expect("Failed to read column values.");
        Block { offset, data }
    }

    #[inline(always)]
    fn load_block(&self, block_num: usize) -> &Block {
        self.blocks[block_num].get_or_init(|| self.read_block(block_num))
    }

    #[inline(always)]
    fn unpack_val(&self, doc: u32) -> u64 {
        let unpacker = self.unpacker();
        let block_num = unpacker.block_num(doc);

        if block_num == 0 && self.blocks.is_empty() {
            return 0;
        }

        let block = self.load_block(block_num);
        unpacker.get_from_subset(doc, block.offset, &block.data)
    }
}

struct Block {
    offset: usize,
    data: OwnedBytes,
}

#[inline(always)]
const fn div_ceil(n: u64, q: NonZeroU64) -> u64 {
    // copied from unstable rust standard library.
    let d = n / q.get();
    let r = n % q.get();
    if r > 0 { d + 1 } else { d }
}

// The bitpacked codec applies a linear transformation `f` over data that are bitpacked.
// f is defined by:
// f: bitpacked -> stats.min_value + stats.gcd * bitpacked
//
// In order to run range queries, we invert the transformation.
// `transform_range_before_linear_transformation` returns the range of values
// [min_bipacked_value..max_bitpacked_value] such that
// f(bitpacked) ∈ [min_value, max_value] <=> bitpacked ∈ [min_bitpacked_value, max_bitpacked_value]
fn transform_range_before_linear_transformation(
    stats: &ColumnStats,
    range: RangeInclusive<u64>,
) -> Option<RangeInclusive<u64>> {
    if range.is_empty() {
        return None;
    }
    let shifted_range =
        range.start().saturating_sub(stats.min_value)..=range.end().saturating_sub(stats.min_value);
    let start_before_gcd_multiplication: u64 = div_ceil(*shifted_range.start(), stats.gcd);
    let end_before_gcd_multiplication: u64 = *shifted_range.end() / stats.gcd;
    Some(start_before_gcd_multiplication..=end_before_gcd_multiplication)
}

impl<const NUM_BITS: u8> ColumnValues for BitpackedReader<NUM_BITS> {
    #[inline(always)]
    fn get_val(&self, doc: u32) -> u64 {
        self.stats.min_value + self.stats.gcd.get() * self.unpack_val(doc)
    }

    fn prefetch(&self, indexes: &[u32]) -> bool {
        let unpacker = self.unpacker();
        let mut blocks: Vec<usize> = indexes.iter().map(|&idx| unpacker.block_num(idx)).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let mut started = false;
        for block in blocks {
            // A column of one value has no blocks, and a loaded block is not read again.
            if self.blocks.get(block).is_some_and(|b| b.get().is_none()) {
                started |= self.data.prefetch(unpacker.block(block, self.data.len()));
            }
        }
        started
    }

    fn get_range(&self, start: u64, output: &mut [u64]) {
        debug_assert!(start <= u64::from(self.stats.num_rows));
        debug_assert!(output.len() as u64 <= u64::from(self.stats.num_rows) - start);
        if output.is_empty() {
            return;
        }
        let unpacker = self.unpacker();
        if NUM_BITS == 0 || unpacker.bit_width() == 0 {
            output.fill(self.stats.min_value);
            return;
        }
        let start_doc = start as u32;
        let end_doc = start_doc + output.len() as u32;
        let first_block = unpacker.block_num(start_doc);
        let last_block = unpacker.block_num(end_doc - 1);
        if first_block == last_block {
            let block = self.load_block(first_block);
            unpacker.get_range_from_subset(start_doc, block.offset, &block.data, output);
        } else {
            let data_range = unpacker.block_oblivious_range(start_doc..end_doc, self.data.len());
            let data_offset = data_range.start;
            let data_subset = self
                .data
                .slice(data_range)
                .read_bytes()
                .expect("Failed to read column values.");
            unpacker.get_range_from_subset(start_doc, data_offset, &data_subset, output);
        }
        let skip_processing = self.stats.gcd.get() == 1 && self.stats.min_value == 0;
        if !skip_processing {
            for val in output {
                *val = self.stats.min_value + self.stats.gcd.get() * *val;
            }
        }
    }

    fn get_val_with_cache(&self, doc: u32, cache: &mut ColumnValueCache) -> u64 {
        if self.data.is_empty() {
            return self.stats.min_value;
        }
        let unpacker = self.unpacker();
        let block_num = unpacker.block_num(doc);
        if cache.block.as_ref().is_none_or(|(id, _)| *id != block_num) {
            cache.block = None;
            cache.block = Some((block_num, self.read_block(block_num)));
        }
        let (_, block) = cache.block.as_ref().unwrap();
        self.stats.min_value
            + self.stats.gcd.get() * unpacker.get_from_subset(doc, block.offset, &block.data)
    }

    #[inline]
    fn min_value(&self) -> u64 {
        self.stats.min_value
    }
    #[inline]
    fn max_value(&self) -> u64 {
        self.stats.max_value
    }
    #[inline]
    fn num_vals(&self) -> RowId {
        self.stats.num_rows
    }

    fn get_row_ids_for_value_range(
        &self,
        range: RangeInclusive<u64>,
        doc_id_range: Range<u32>,
        positions: &mut Vec<u32>,
    ) {
        let Some(transformed_range) =
            transform_range_before_linear_transformation(&self.stats, range)
        else {
            positions.clear();
            return;
        };
        // TODO: This does not use the `self.blocks` cache, because callers are usually already
        // doing sequential, and fairly dense reads. Fix it to iterate over blocks if that
        // assumption turns out to be incorrect!
        let data_range = self
            .bit_unpacker
            .block_oblivious_range(doc_id_range.clone(), self.data.len());
        let data_offset = data_range.start;
        let data_subset = self
            .data
            .slice(data_range)
            .read_bytes()
            .expect("Failed to read column values.");
        self.bit_unpacker.get_ids_for_value_range_from_subset(
            transformed_range,
            doc_id_range,
            data_offset,
            &data_subset,
            positions,
        );
    }
}

fn num_bits(stats: &ColumnStats) -> u8 {
    compute_num_bits(stats.amplitude() / stats.gcd)
}

#[derive(Default)]
pub struct BitpackedCodecEstimator;

impl ColumnCodecEstimator for BitpackedCodecEstimator {
    fn collect(&mut self, _value: u64) {}

    fn estimate(&self, stats: &ColumnStats) -> Option<u64> {
        let num_bits_per_value = num_bits(stats);
        Some(stats.num_bytes() + (stats.num_rows as u64 * (num_bits_per_value as u64)).div_ceil(8))
    }

    fn serialize(
        &self,
        stats: &ColumnStats,
        vals: &mut dyn Iterator<Item = u64>,
        wrt: &mut dyn Write,
    ) -> io::Result<()> {
        stats.serialize(wrt)?;
        let num_bits = num_bits(stats);
        let mut bit_packer = BitPacker::new();
        let divider = DividerU64::divide_by(stats.gcd.get());
        for val in vals {
            bit_packer.write(divider.divide(val - stats.min_value), num_bits, wrt)?;
        }
        bit_packer.close(wrt)?;
        Ok(())
    }
}

pub struct BitpackedCodec;

impl ColumnCodec for BitpackedCodec {
    type ColumnValues = BitpackedReader;
    type Estimator = BitpackedCodecEstimator;

    /// Opens a fast field given a file.
    fn load(file_slice: FileSlice) -> io::Result<Self::ColumnValues> {
        let (stats, data) = ColumnStats::deserialize_from_tail(file_slice)?;

        let num_bits = num_bits(&stats);
        let bit_unpacker = BitUnpacker::new(num_bits);
        let block_count = bit_unpacker.block_count(data.len());
        Ok(BitpackedReader {
            data,
            bit_unpacker,
            stats,
            blocks: (0..block_count)
                .into_iter()
                .map(|_| OnceLock::new())
                .collect(),
        })
    }
}

/// Specialize widths with a meaningful decoding speedup; other widths share one decoder.
pub(super) fn load<T: MonotonicallyMappableToU64>(
    file_slice: FileSlice,
) -> io::Result<Arc<dyn ColumnValues<T>>> {
    let reader = BitpackedCodec::load(file_slice)?;
    macro_rules! specialize {
        ($($bits:literal),* $(,)?) => {
            match reader.bit_unpacker.bit_width() {
                $(
                    $bits => super::map_column_values::<_, T>(BitpackedReader::<$bits> {
                        data: reader.data,
                        bit_unpacker: reader.bit_unpacker,
                        stats: reader.stats,
                        blocks: reader.blocks,
                    }),
                )*
                _ => super::map_column_values::<_, T>(reader),
            }
        };
    }
    Ok(specialize!(1, 2, 3, 4, 5, 6, 7, 8, 16, 20, 24, 32, 64,))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use common::file_slice::FileHandle;

    use super::*;
    use crate::column_values::monotonic_mapping::{
        StrictlyMonotonicMappingInverter, StrictlyMonotonicMappingToInternal,
    };
    use crate::column_values::u64_based::tests::create_and_validate;
    use crate::column_values::{
        CodecType, load_u64_based_column_values, monotonic_map_column,
        serialize_u64_based_column_values,
    };

    #[test]
    fn caller_cache_does_not_populate_shared_blocks() {
        let values: Vec<_> = (0..100_000u64).collect();
        let mut bytes = Vec::new();
        serialize_u64_based_column_values(&&values[..], &[CodecType::Bitpacked], &mut bytes)
            .unwrap();
        let reader = Arc::new(BitpackedCodec::load(FileSlice::from(bytes).slice(1..)).unwrap());
        let column: Arc<dyn ColumnValues> = reader.clone();
        let mapped = monotonic_map_column::<_, _, u64, u64>(
            column,
            StrictlyMonotonicMappingInverter::from(StrictlyMonotonicMappingToInternal::<u64>::new()),
        );
        let mut cache = ColumnValueCache::default();
        for doc in [0, 50_000, 99_999, 0, 50_001] {
            assert_eq!(
                mapped.get_val_with_cache(doc, &mut cache),
                values[doc as usize]
            );
            assert!(reader.blocks.iter().all(|block| block.get().is_none()));
            assert_eq!(
                cache.block.as_ref().unwrap().0,
                reader.bit_unpacker.block_num(doc)
            );
        }
        assert_eq!(reader.get_val(99_999), values[99_999]);
    }

    /// A file that logs its reads and hints.
    #[derive(Debug, Default)]
    struct LoggedFile {
        bytes: Vec<u8>,
        reads: Mutex<Vec<Range<usize>>>,
        hints: Mutex<Vec<Range<usize>>>,
    }

    impl HasLen for LoggedFile {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    impl FileHandle for LoggedFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.reads.lock().unwrap().push(range.clone());
            Ok(OwnedBytes::new(self.bytes[range].to_vec()))
        }

        fn prefetch(&self, range: Range<usize>) -> bool {
            self.hints.lock().unwrap().push(range);
            true
        }
    }

    #[test]
    fn prefetch_hints_each_block_once() {
        let vals: Vec<u64> = (0..100_000u64).map(|i| i * 7919 % 1000).collect();
        let mut bytes = Vec::new();
        serialize_u64_based_column_values(&&vals[..], &[CodecType::Bitpacked], &mut bytes).unwrap();
        let file = Arc::new(LoggedFile {
            bytes,
            ..Default::default()
        });
        let column = load_u64_based_column_values::<u64>(FileSlice::new(file.clone())).unwrap();
        file.reads.lock().unwrap().clear();
        let rows = [3, 9, 60_000, 99_999];
        column.prefetch(&rows);
        let hints = std::mem::take(&mut *file.hints.lock().unwrap());
        assert_eq!(hints.len(), 3, "{hints:?}");
        let mut cache = ColumnValueCache::default();
        for row in rows {
            assert_eq!(
                column.get_val_with_cache(row, &mut cache),
                vals[row as usize]
            );
        }
        assert_eq!(*file.reads.lock().unwrap(), hints);
        column.get_val(3);
        column.prefetch(&rows);
        assert_eq!(*file.hints.lock().unwrap(), hints[1..]);
    }

    #[test]
    fn test_specialized_bit_widths() {
        for bits in (0..=56).chain(std::iter::once(64)) {
            let mask = u64::MAX.checked_shr(64 - bits as u32).unwrap_or(0);
            for gcd in [1, 3] {
                if gcd != 1 && mask > (u64::MAX - 7) / gcd {
                    continue;
                }
                let min_value = if bits == 64 { 0 } else { 7 };
                let vals: Vec<u64> = (0..257)
                    .map(|i| {
                        let packed = match i {
                            0 => 0,
                            1 => mask.min(1),
                            2 => mask,
                            _ => (i as u64).wrapping_mul(0x9e3779b97f4a7c15) & mask,
                        };
                        min_value + gcd * packed
                    })
                    .collect();
                let mut stats = super::super::StatsCollector::default();
                for &val in &vals {
                    stats.collect(val);
                }
                let mut buffer = Vec::new();
                BitpackedCodecEstimator
                    .serialize(&stats.stats(), &mut vals.iter().copied(), &mut buffer)
                    .unwrap();
                let data = FileSlice::from(buffer);
                let reader = load::<u64>(data.clone()).unwrap();
                let signed_reader = load::<i64>(data).unwrap();
                for start in 0..=vals.len() {
                    let mut output = vec![0; vals.len() - start];
                    reader.get_range(start as u64, &mut output);
                    assert_eq!(output, vals[start..]);
                    for (i, &val) in output.iter().enumerate() {
                        assert_eq!(reader.get_val((start + i) as u32), val);
                    }
                    let mut signed_output = vec![0; output.len()];
                    signed_reader.get_range(start as u64, &mut signed_output);
                    assert_eq!(
                        signed_output,
                        output.into_iter().map(i64::from_u64).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn test_with_codec_data_sets_simple() {
        create_and_validate::<BitpackedCodec>(&[4, 3, 12], "name");
    }

    #[test]
    fn test_with_codec_data_sets_simple_gcd() {
        create_and_validate::<BitpackedCodec>(&[1000, 2000, 3000], "name");
    }

    #[test]
    fn test_with_codec_data_sets() {
        let data_sets = crate::column_values::u64_based::tests::get_codec_test_datasets();
        for (mut data, name) in data_sets {
            create_and_validate::<BitpackedCodec>(&data, name);
            data.reverse();
            create_and_validate::<BitpackedCodec>(&data, name);
        }
    }

    #[test]
    fn bitpacked_fast_field_rand() {
        for _ in 0..500 {
            let mut data = (0..1 + rand::random::<u8>() as usize)
                .map(|_| rand::random::<i64>() as u64 / 2)
                .collect::<Vec<_>>();
            create_and_validate::<BitpackedCodec>(&data, "rand");
            data.reverse();
            create_and_validate::<BitpackedCodec>(&data, "rand");
        }
    }
}
