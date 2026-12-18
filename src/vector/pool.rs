//! The rayon pool an IVF build computes on, and the one way a build overlaps its reads and writes
//! with that work.
//!
//! The calling thread makes every read and write of a build; the pool works on bytes already in
//! memory. With one thread the two take turns, so a build keeps to one core.

/// The rayon pool a build computes on.
#[derive(Clone, Copy)]
pub(crate) enum Pool {
    /// The pool the calling thread runs in, or the global one.
    Current,
}

impl Pool {
    /// Threads the pool works with.
    pub(crate) fn threads(self) -> usize {
        match self {
            Pool::Current => rayon::current_num_threads(),
        }
    }

    /// Runs `compute` on the pool while `io` runs on the calling thread, and returns once both are
    /// done. With one thread, `compute` runs first.
    pub(crate) fn overlap<R>(self, compute: impl FnOnce() + Send, io: impl FnOnce() -> R) -> R {
        if self.threads() == 1 {
            compute();
            return io();
        }
        match self {
            Pool::Current => rayon::in_place_scope(|scope| {
                scope.spawn(|_| compute());
                io()
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    /// With several threads `compute` runs on a pool thread while `io` runs on the caller; with
    /// one, both run before `overlap` returns, `compute` first.
    #[test]
    fn io_stays_on_the_calling_thread() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let order = AtomicUsize::new(0);
            let (mut computed, mut io_at) = (None, 0);
            let read = pool.install(|| {
                let caller = thread::current().id();
                Pool::Current.overlap(
                    || computed = Some(order.fetch_add(1, Ordering::SeqCst)),
                    || {
                        assert_eq!(thread::current().id(), caller);
                        io_at = order.fetch_add(1, Ordering::SeqCst);
                        7
                    },
                )
            });
            assert_eq!(read, 7);
            assert!(computed.is_some(), "{threads} threads");
            if threads == 1 {
                assert_eq!((computed, io_at), (Some(0), 1));
            }
        }
    }
}
