//! Helpers for checking for cancellation while a merge builds a structure that grows with the
//! number of documents. The chunking itself lives in [`common::cancel`], which the `columnar`
//! crate also uses.

use crate::indexer::segment_updater::CancelSentinel;

/// Extends `vec` with `iter` in roughly
/// [`MEMORY_GROWTH_CHUNK_SIZE`](common::cancel::MEMORY_GROWTH_CHUNK_SIZE) bytes chunks, checking
/// for cancellation after each chunk
pub(crate) fn extend_cancellable<T>(
    vec: &mut Vec<T>,
    iter: impl IntoIterator<Item = T>,
    cancel: &dyn CancelSentinel,
) -> crate::Result<()> {
    common::cancel::extend_cancellable(vec, iter, &|| cancel.wants_cancel())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TantivyError;

    #[test]
    fn a_cancel_is_a_tantivy_cancel() {
        let mut vec: Vec<u32> = Vec::new();
        let result = extend_cancellable(&mut vec, 0..3, &|| true);
        assert!(matches!(result, Err(TantivyError::Cancelled)));
        assert_eq!(vec, [0, 1, 2]);
    }

    #[test]
    fn a_cancelled_io_error_is_a_tantivy_cancel() {
        let io_error: std::io::Error = common::cancel::Cancelled.into();
        assert!(matches!(
            TantivyError::from(io_error),
            TantivyError::Cancelled
        ));
        let eintr = std::io::Error::from(std::io::ErrorKind::Interrupted);
        assert!(matches!(
            TantivyError::from(eintr),
            TantivyError::IoError(_)
        ));
    }
}
