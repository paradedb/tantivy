//! The rayon pool an IVF build computes on, and the one way a build overlaps its reads and writes
//! with that work.
//!
//! The calling thread makes every read and write of a build; the pool works on bytes already in
//! memory. With one thread the two take turns, so a build keeps to one core.

use std::sync::{Arc, OnceLock};

/// The pool behind [`training_pool`], once a build asked for it.
static TRAINING_POOL: OnceLock<Arc<rayon::ThreadPool>> = OnceLock::new();

/// The pool every superkmeans-rs model of a build computes on, started on first use with rayon's
/// default width. A model holds the pool it computes on, and the global pool cannot be lent.
///
/// Starting it starts all its threads, so only a training or an assignment asks for it.
pub(crate) fn training_pool() -> &'static Arc<rayon::ThreadPool> {
    TRAINING_POOL.get_or_init(|| {
        let pool = rayon::ThreadPoolBuilder::new().build();
        Arc::new(pool.expect("failed to start the IVF training pool"))
    })
}

/// Whether [`training_pool`] has started.
#[cfg(test)]
pub(crate) fn training_pool_started() -> bool {
    TRAINING_POOL.get().is_some()
}

/// The rayon pool a build computes on.
#[derive(Clone, Copy)]
pub(crate) enum Pool<'p> {
    /// The pool the calling thread runs in, or the global one.
    Current,
    /// A pool of its own, such as the [`training_pool`] superkmeans-rs models compute on.
    Of(&'p rayon::ThreadPool),
}

impl Pool<'_> {
    /// Threads the pool works with.
    pub(crate) fn threads(self) -> usize {
        match self {
            Pool::Current => rayon::current_num_threads(),
            Pool::Of(pool) => pool.current_num_threads(),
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
            Pool::Of(pool) => pool.in_place_scope(|scope| {
                scope.spawn(|_| compute());
                io()
            }),
        }
    }

    /// Works each batch `io` reads with `work` on the pool, while the calling thread writes the
    /// batch before it and then reads the one after into the same buffer: two batches in hand.
    /// With one thread, a batch is read, worked and written in turn: one batch in hand.
    pub(crate) fn pipeline<B: Default + Send>(
        self,
        io: &mut impl BatchIo<B>,
        mut work: impl FnMut(&mut B) -> crate::Result<()> + Send,
    ) -> crate::Result<()> {
        let mut working = B::default();
        if self.threads() == 1 {
            while io.read(&mut working)? {
                work(&mut working)?;
                io.write(&mut working)?;
            }
            return Ok(());
        }
        // `other` holds the batch worked last turn, written before the next read replaces it.
        let mut other = B::default();
        let mut worked_last = false;
        let mut more = io.read(&mut working)?;
        while more {
            let mut worked = Ok(());
            let read = self.overlap(
                || worked = work(&mut working),
                || {
                    if worked_last {
                        io.write(&mut other)?;
                    }
                    io.read(&mut other)
                },
            );
            worked?;
            more = read?;
            std::mem::swap(&mut working, &mut other);
            worked_last = true;
        }
        if worked_last {
            io.write(&mut other)?;
        }
        Ok(())
    }
}

/// The calling thread's side of a [`Pool::pipeline`].
pub(crate) trait BatchIo<B> {
    /// Replaces `batch` with the next one; returns whether there was one. Polls cancellation.
    fn read(&mut self, batch: &mut B) -> crate::Result<bool>;

    /// Writes a batch the pipeline's work finished.
    fn write(&mut self, batch: &mut B) -> crate::Result<()>;
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    /// Reads the numbers below `end` in batches of one, writes what the work made of them, and
    /// checks every read and write happens on the thread that made the reader.
    struct Counting {
        next: usize,
        end: usize,
        written: Vec<usize>,
        thread: thread::ThreadId,
        /// Batches read and not written yet, most at once.
        in_hand: (usize, usize),
    }

    impl BatchIo<Vec<usize>> for Counting {
        fn read(&mut self, batch: &mut Vec<usize>) -> crate::Result<bool> {
            assert_eq!(thread::current().id(), self.thread);
            batch.clear();
            if self.next == self.end {
                return Ok(false);
            }
            batch.push(self.next);
            self.next += 1;
            self.in_hand.0 += 1;
            self.in_hand.1 = self.in_hand.1.max(self.in_hand.0);
            Ok(true)
        }

        fn write(&mut self, batch: &mut Vec<usize>) -> crate::Result<()> {
            assert_eq!(thread::current().id(), self.thread);
            self.written.extend_from_slice(batch);
            self.in_hand.0 -= 1;
            Ok(())
        }
    }

    impl Counting {
        fn new(end: usize) -> Self {
            Counting {
                next: 0,
                end,
                written: Vec::new(),
                thread: thread::current().id(),
                in_hand: (0, 0),
            }
        }
    }

    /// Every batch is worked once and written in the order it was read, with one batch in hand at
    /// one thread and two at several, whether there are no batches, one or many.
    #[test]
    fn a_pipeline_writes_every_batch_in_order() {
        for (threads, most_in_hand) in [(1, 1), (4, 2)] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for end in [0, 1, 2, 7] {
                let io = pool.install(|| {
                    let mut io = Counting::new(end);
                    let times_ten = |batch: &mut Vec<usize>| {
                        batch.iter_mut().for_each(|at| *at *= 10);
                        Ok(())
                    };
                    Pool::Current.pipeline(&mut io, times_ten).map(|()| io)
                });
                let io = io.unwrap();
                let expected: Vec<usize> = (0..end).map(|at| at * 10).collect();
                assert_eq!(io.written, expected, "{threads} threads, {end} batches");
                assert_eq!(io.in_hand.0, 0);
                if end > 1 {
                    assert_eq!(
                        io.in_hand.1, most_in_hand,
                        "{threads} threads, {end} batches"
                    );
                }
            }
        }
    }

    /// A pool of its own works every batch on its threads when it has several, though the caller
    /// runs in no pool, and reads and writes stay on the caller.
    #[test]
    fn a_pool_of_its_own_works_on_its_threads() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(Pool::Of(&pool).threads(), threads);
            let mut io = Counting::new(7);
            let on_pool = AtomicUsize::new(0);
            let times_ten = |batch: &mut Vec<usize>| {
                if pool.current_thread_index().is_some() {
                    on_pool.fetch_add(1, Ordering::SeqCst);
                }
                batch.iter_mut().for_each(|at| *at *= 10);
                Ok(())
            };
            Pool::Of(&pool).pipeline(&mut io, times_ten).unwrap();
            let expected: Vec<usize> = (0..7).map(|at| at * 10).collect();
            assert_eq!(io.written, expected, "{threads} threads");
            let worked_on_pool = if threads == 1 { 0 } else { 7 };
            assert_eq!(on_pool.into_inner(), worked_on_pool, "{threads} threads");
        }
    }

    /// An error from the work ends the pipeline with that error, after the batches before it.
    #[test]
    fn a_pipeline_stops_at_an_error() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (failed, written) = pool.install(|| {
                let mut io = Counting::new(5);
                let third_fails = |batch: &mut Vec<usize>| match batch[0] {
                    2 => Err(crate::TantivyError::Cancelled),
                    _ => Ok(()),
                };
                (Pool::Current.pipeline(&mut io, third_fails), io.written)
            });
            assert!(matches!(failed, Err(crate::TantivyError::Cancelled)));
            assert_eq!(written, [0, 1], "{threads} threads");
        }
    }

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
