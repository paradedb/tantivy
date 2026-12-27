//! Helpers for checking for cancellation while building a structure that grows with the size of
//! what is being processed, such as the number of documents or terms of a merge.

use std::{fmt, io};

/// The amount of memory we want to allocate before checking for possible memory-based
/// cancellation
pub const MEMORY_GROWTH_CHUNK_SIZE: usize = 16 * 1024 * 1024;

/// The operation was cancelled.
///
/// Converted to an [`io::Error`] of kind [`io::ErrorKind::Interrupted`] that carries this value
/// as its payload, so a caller can tell a cancellation apart from any other interruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("operation cancelled")
    }
}

impl std::error::Error for Cancelled {}

impl From<Cancelled> for io::Error {
    fn from(cancelled: Cancelled) -> io::Error {
        io::Error::new(io::ErrorKind::Interrupted, cancelled)
    }
}

/// Returns true if `error` is a [`Cancelled`] converted to an [`io::Error`].
pub fn is_cancelled(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<Cancelled>())
}

/// Extends `vec` with `iter` in roughly `MEMORY_GROWTH_CHUNK_SIZE` bytes chunks, checking
/// for cancellation with `wants_cancel` after each chunk.
///
/// Returns `Err(Cancelled)` as soon as a check asks for cancellation. `vec` then holds the
/// elements added up to that point.
pub fn extend_cancellable<T>(
    vec: &mut Vec<T>,
    iter: impl IntoIterator<Item = T>,
    wants_cancel: &dyn Fn() -> bool,
) -> Result<(), Cancelled> {
    let chunk_len = (MEMORY_GROWTH_CHUNK_SIZE / size_of::<T>().max(1)).max(1);
    let mut iter = iter.into_iter().peekable();
    while iter.peek().is_some() {
        vec.extend(iter.by_ref().take(chunk_len));
        if wants_cancel() {
            return Err(Cancelled);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn extends_with_every_element() {
        let mut vec = vec![7u8];
        let len = 2 * MEMORY_GROWTH_CHUNK_SIZE + 3;
        extend_cancellable(&mut vec, (0..len).map(|i| i as u8), &|| false).unwrap();
        assert_eq!(vec.len(), len + 1);
        assert_eq!(vec[0], 7);
        assert!(vec[1..].iter().enumerate().all(|(i, &b)| b == i as u8));
    }

    #[test]
    fn an_empty_iterator_does_not_check() {
        let mut vec: Vec<u64> = Vec::new();
        extend_cancellable(&mut vec, std::iter::empty(), &|| true).unwrap();
        assert!(vec.is_empty());
    }

    #[test]
    fn checks_once_per_chunk_and_stops_when_cancelled() {
        let checks = Cell::new(0);
        // Cancels on the second check.
        let wants_cancel = || {
            checks.set(checks.get() + 1);
            checks.get() == 2
        };
        let chunk_len = MEMORY_GROWTH_CHUNK_SIZE / size_of::<u32>();
        let mut vec: Vec<u32> = Vec::new();
        let result = extend_cancellable(&mut vec, 0..(5 * chunk_len) as u32, &wants_cancel);
        assert_eq!(result, Err(Cancelled));
        assert_eq!(checks.get(), 2);
        assert_eq!(vec.len(), 2 * chunk_len);
    }

    #[test]
    fn a_cancelled_io_error_is_recognized() {
        let error: io::Error = Cancelled.into();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(is_cancelled(&error));
        assert!(!is_cancelled(&io::Error::from(io::ErrorKind::Interrupted)));
        assert!(!is_cancelled(&io::Error::new(
            io::ErrorKind::Interrupted,
            "eintr"
        )));
    }
}
