//! How many bytes the batches, buffers and reads of an IVF build hold.
//!
//! Each value is performance policy, chosen and not derived. None changes an output byte: a
//! batch's size changes when work happens and how much memory it holds, never what is written.
//! A limit on rows is stated in bytes and turned into rows where it is used, with
//! [`rows_within`], so it holds the same memory at every dimension.

/// Decoded row copies being encoded and encoded records not yet spilled, half each.
pub(crate) const DECODE_BUDGET_BYTES: usize = 256 << 20;

/// Decoded rows a training holds at once without a memory limit, and the most a batch streamed
/// past the rows it keeps holds under any limit: 40,960 rows at 768 dimensions.
pub(crate) const TRAINING_BUDGET_BYTES: usize = 120 << 20;

/// Raw rows one planned read holds while they decode, and decoded rows per batch of the default
/// assignment: 4,096 rows at 768 dimensions.
pub(crate) const ROW_BATCH_BYTES: usize = 12 << 20;

/// Decoded rows and encode scratch one encode tile holds, small enough to stay in cache.
pub(crate) const ENCODE_TILE_BYTES: usize = 1 << 20;

/// Most bytes of records whose blocks are put together in one batch, past its first cluster. Two
/// batches are in hand, each with its records and its blocks, and larger batches write no sooner.
/// A batch's blocks are written in pieces of twice this, one write unless a cluster is large.
pub(crate) const BLOCK_BATCH_BYTES: usize = 4 << 20;

/// Most bytes of consecutive source rows copied at once: enough that a write of them is
/// checksummed on the pool, and few enough to stay in a core's cache between the read and the
/// write. A build polls for cancellation between two copies.
pub(crate) const COPIED_BYTES: usize = 4 << 20;

/// Fewest bytes of one write worth checksumming on the pool, and the bytes one task checksums:
/// some hundred microseconds of checksum, a few times what waking the pool takes. The writer fills
/// its buffer again after the write and first takes it back from every core that read it, so the
/// fewer tasks, the sooner.
pub(crate) const POOLED_BYTES: usize = 1 << 20;

/// Most bytes one write of a block's buffered column hands the directory.
pub(crate) const COLUMN_WRITE_BYTES: usize = 1 << 20;

/// Most bytes one spilled run buffers while the merge reads it.
pub(crate) const RUN_READ_BYTES: usize = 256 << 10;

/// Most bytes buffered while a run is written.
pub(crate) const RUN_WRITE_BYTES: usize = 1 << 20;

/// Rows of `row_bytes` each that `limit` bytes hold; at least one.
pub(crate) fn rows_within(limit: usize, row_bytes: usize) -> usize {
    (limit / row_bytes.max(1)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At 768 dimensions the row limits hold the rows they were set for; at 4,096 they hold no
    /// more bytes, and a row wider than a limit still makes a batch of one.
    #[test]
    fn row_limits_hold_their_bytes_at_every_dimension() {
        let row_bytes = |dim: usize| dim * std::mem::size_of::<f32>();
        assert_eq!(rows_within(ROW_BATCH_BYTES, row_bytes(768)), 4_096);
        assert_eq!(rows_within(TRAINING_BUDGET_BYTES, row_bytes(768)), 40_960);
        for limit in [ROW_BATCH_BYTES, TRAINING_BUDGET_BYTES] {
            assert!(rows_within(limit, row_bytes(4_096)) * row_bytes(4_096) <= limit);
        }
        assert_eq!(rows_within(ROW_BATCH_BYTES, ROW_BATCH_BYTES + 1), 1);
    }
}
