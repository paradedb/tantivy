//! Storage reads of vector components, charged to the running search stage.
use std::cell::Cell;
use std::ops::Range;

use common::{HasLen, OwnedBytes};

use crate::directory::FileSlice;
use crate::vector::telemetry::charge_read;

/// The vector data requested by the current storage read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VectorReadKind {
    /// Document addressing, metadata, or unclassified reads.
    #[default]
    Other,
    /// Original vector rows, including exact scans and reranking.
    FullPrecision,
    /// Quantized codes and their associated norms and sidecars.
    QuantizedLayer(u8),
}

thread_local! {
    static READ_KIND: Cell<VectorReadKind> = const { Cell::new(VectorReadKind::Other) };
}

/// The requested data kind, independent of the current search stage.
pub fn current_vector_read_kind() -> VectorReadKind {
    READ_KIND.get()
}

struct ReadKindGuard(VectorReadKind);

impl Drop for ReadKindGuard {
    fn drop(&mut self) {
        READ_KIND.set(self.0);
    }
}

/// Summable physical read requests; storage blocks count repetitions across requests.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct VectorIoStats {
    /// Successful byte-read requests.
    pub reads: u64,
    /// Total requested bytes, including padding in bands.
    pub bytes_read: u64,
    /// Sum of physical storage blocks touched per request, when geometry is known.
    pub storage_blocks: u64,
}

/// Reads vector bytes and charges the request to the running search stage.
pub(crate) trait VectorRead {
    fn read_vector_bytes(&self, kind: VectorReadKind) -> std::io::Result<OwnedBytes>;
    fn read_vector_bytes_slice(
        &self,
        range: Range<usize>,
        kind: VectorReadKind,
    ) -> std::io::Result<OwnedBytes>;
}
impl VectorRead for FileSlice {
    fn read_vector_bytes(&self, kind: VectorReadKind) -> std::io::Result<OwnedBytes> {
        self.read_vector_bytes_slice(0..self.len(), kind)
    }

    fn read_vector_bytes_slice(
        &self,
        range: Range<usize>,
        kind: VectorReadKind,
    ) -> std::io::Result<OwnedBytes> {
        assert!(range.start <= range.end, "invalid vector byte range");
        let _kind = ReadKindGuard(READ_KIND.replace(kind));
        let bytes = self.read_bytes_slice(range.clone())?;
        let mut storage_blocks = 0;
        if !range.is_empty() {
            if let (Some(first), Some(last)) = (
                self.storage_block_ord(range.start),
                self.storage_block_ord(range.end - 1),
            ) {
                storage_blocks = (last - first + 1) as u64;
            }
        }
        charge_read(range.len() as u64, storage_blocks);
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::test_support::BlockTrackedBytes;
    use super::*;
    use crate::vector::telemetry::{enter_vector_stage, measure};
    use crate::vector::VectorStage;

    #[test]
    fn ranged_reads_preserve_origin_and_charge_only_requested_bytes() -> std::io::Result<()> {
        let reads = Arc::new(Mutex::new(Vec::new()));
        let slice = FileSlice::new(Arc::new(BlockTrackedBytes {
            bytes: (0..64).collect(),
            reads: Arc::clone(&reads),
            block_len: 8,
        }))
        .slice(11..53);
        let (bytes, totals) = measure(|| {
            let _stage = enter_vector_stage(VectorStage::LayerScan(2));
            slice.read_vector_bytes_slice(3..16, VectorReadKind::QuantizedLayer(2))
        });
        assert_eq!(&*bytes?, &(14..27).collect::<Vec<u8>>());
        assert_eq!(*reads.lock().unwrap(), [14..27]);
        let io = totals.io(VectorStage::LayerScan(2));
        assert_eq!((io.reads, io.bytes_read, io.storage_blocks), (1, 13, 3));
        assert_eq!(current_vector_read_kind(), VectorReadKind::Other);

        let (bytes, totals) = measure(|| {
            let _stage = enter_vector_stage(VectorStage::LayerScan(2));
            slice.read_vector_bytes_slice(42..42, VectorReadKind::QuantizedLayer(2))
        });
        assert!(bytes?.is_empty());
        let io = totals.io(VectorStage::LayerScan(2));
        assert_eq!((io.reads, io.bytes_read, io.storage_blocks), (1, 0, 0));
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::io;
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use common::{HasLen, OwnedBytes};

    use crate::directory::error::{DeleteError, OpenReadError, OpenWriteError};
    use crate::directory::{
        Directory, FileHandle, InnerWritePtr, RamDirectory, TempFilePtr, WatchCallback, WatchHandle,
    };
    use crate::vector::{
        current_vector_read_kind, current_vector_stage, VectorReadKind, VectorStage,
    };

    /// Ranges read, in order.
    pub(crate) type TrackedReads = Arc<Mutex<Vec<Range<usize>>>>;

    /// In-memory bytes that log every range read and report a storage block length.
    #[derive(Debug)]
    pub(crate) struct BlockTrackedBytes {
        pub(crate) bytes: Vec<u8>,
        pub(crate) reads: TrackedReads,
        pub(crate) block_len: usize,
    }

    impl HasLen for BlockTrackedBytes {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    impl FileHandle for BlockTrackedBytes {
        fn read_bytes(&self, range: Range<usize>) -> std::io::Result<OwnedBytes> {
            self.reads.lock().unwrap().push(range.clone());
            Ok(OwnedBytes::new(self.bytes[range].to_vec()))
        }

        fn storage_block_len(&self) -> Option<usize> {
            Some(self.block_len)
        }
    }

    pub(crate) const PAGE_BYTES: usize = 8192;

    type ReadLog = Arc<Mutex<Vec<(VectorStage, Range<usize>)>>>;

    /// Prefetched ranges, each after the number of reads logged before it.
    type HintLog = Arc<Mutex<Vec<(usize, Range<usize>)>>>;

    thread_local! {
        static LOG_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    }

    /// Builds trace fixtures before the probe's read log is armed, restoring nested state on exit.
    pub(crate) fn with_unarmed_log<T>(prepare: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                LOG_ARMED.set(self.0);
            }
        }
        let _restore = Restore(LOG_ARMED.replace(false));
        prepare()
    }

    /// Records vector read requests against a PostgreSQL-sized page geometry.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct PagedDirectory {
        inner: RamDirectory,
        pub(crate) reads: ReadLog,
        pub(crate) centroid_reads: ReadLog,
        pub(crate) read_kinds: Arc<Mutex<Vec<VectorReadKind>>>,
        /// Hints on the vector file; every one reports that it started I/O.
        pub(crate) hints: HintLog,
    }
    #[derive(Debug)]
    struct PagedFile {
        inner: Arc<dyn FileHandle>,
        reads: ReadLog,
        hints: HintLog,
        read_kinds: Arc<Mutex<Vec<VectorReadKind>>>,
    }
    impl HasLen for PagedFile {
        fn len(&self) -> usize {
            self.inner.len()
        }
    }
    impl FileHandle for PagedFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            let bytes = self.inner.read_bytes(range.clone())?;
            if LOG_ARMED.get() {
                self.read_kinds
                    .lock()
                    .unwrap()
                    .push(current_vector_read_kind());
                self.reads
                    .lock()
                    .unwrap()
                    .push((current_vector_stage(), range));
            }
            Ok(bytes)
        }
        fn prefetch(&self, range: Range<usize>) -> bool {
            let reads = self.reads.lock().unwrap().len();
            self.hints.lock().unwrap().push((reads, range));
            true
        }
        fn storage_block_len(&self) -> Option<usize> {
            Some(PAGE_BYTES)
        }
    }
    impl Directory for PagedDirectory {
        fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
            let inner = self.inner.get_file_handle(path)?;
            if path.extension().is_some_and(|ext| ext == "vec") {
                Ok(Arc::new(PagedFile {
                    inner,
                    reads: self.reads.clone(),
                    hints: self.hints.clone(),
                    read_kinds: self.read_kinds.clone(),
                }))
            } else if path.extension().is_some_and(|ext| ext == "centroids") {
                Ok(Arc::new(PagedFile {
                    inner,
                    reads: self.centroid_reads.clone(),
                    hints: Arc::default(),
                    read_kinds: Arc::default(),
                }))
            } else {
                Ok(inner)
            }
        }
        fn delete(&self, path: &Path) -> Result<(), DeleteError> {
            self.inner.delete(path)
        }
        fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
            self.inner.exists(path)
        }
        fn open_write_inner(&self, path: &Path) -> Result<InnerWritePtr, OpenWriteError> {
            self.inner.open_write_inner(path)
        }
        fn open_temp_file(&self) -> io::Result<TempFilePtr> {
            self.inner.open_temp_file()
        }
        fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
            self.inner.atomic_read(path)
        }
        fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
            self.inner.atomic_write(path, data)
        }
        fn sync_directory(&self) -> io::Result<()> {
            self.inner.sync_directory()
        }
        fn watch(&self, callback: WatchCallback) -> crate::Result<WatchHandle> {
            self.inner.watch(callback)
        }
    }

    /// Where a page of a [`ColdDirectory`] is.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Page {
        /// Asked for by a hint; a read of it still waits.
        Asked,
        InMemory,
    }

    /// The pages of a [`ColdDirectory`]'s files that are not absent.
    #[derive(Debug, Default)]
    struct ColdPages {
        pages: HashMap<(PathBuf, usize), Page>,
        waits: usize,
        /// Whether the thread runs a step in [`ColdDirectory::passes`], whose reads fail where
        /// they would wait, and whether one failed.
        in_passes: bool,
        failed: bool,
        /// Hints given for each file.
        hints: HashMap<PathBuf, usize>,
        /// Pages read outside such a step before anything asked for them.
        unhinted: usize,
    }

    impl ColdPages {
        /// Waits for storage once: every page asked for arrives.
        fn wait(&mut self) {
            self.waits += 1;
            self.pages
                .values_mut()
                .for_each(|page| *page = Page::InMemory);
        }
    }

    thread_local! {
        static COLD: RefCell<ColdPages> = RefCell::default();
    }

    /// Files over simulated storage that serves any number of requests at once. A hint asks for
    /// pages without waiting; a read of a page not in memory waits until every page asked for has
    /// arrived. The state is this thread's.
    #[derive(Clone, Debug)]
    pub(crate) struct ColdDirectory {
        inner: Arc<dyn Directory>,
    }

    impl ColdDirectory {
        pub(crate) fn new(inner: impl Directory) -> Self {
            Self::evict();
            Self {
                inner: Arc::new(inner),
            }
        }

        /// Empties memory and the counts.
        pub(crate) fn evict() {
            COLD.take();
        }

        /// How often a read waited for storage since the last eviction.
        pub(crate) fn waits() -> usize {
            COLD.with_borrow(|cold| cold.waits)
        }

        /// How many pages were read before anything asked for them since the last eviction.
        pub(crate) fn unhinted() -> usize {
            COLD.with_borrow(|cold| cold.unhinted)
        }

        /// How many pages of the files whose names end in `ext` were asked for since then.
        pub(crate) fn asked(ext: &str) -> usize {
            COLD.with_borrow(|cold| {
                let files = cold.pages.keys().map(|(path, _)| path.to_string_lossy());
                files.filter(|path| path.ends_with(ext)).count()
            })
        }

        /// How many hints the files whose names end in `ext` took since then.
        pub(crate) fn hints(ext: &str) -> usize {
            COLD.with_borrow(|cold| {
                let files = cold.hints.iter();
                let files = files.filter(|(path, _)| path.to_string_lossy().ends_with(ext));
                files.map(|(_, hints)| hints).sum()
            })
        }

        /// Runs `step` until none of its reads fails, waiting once between two runs. A step inside
        /// another's is part of it.
        pub(crate) fn passes(step: &mut dyn FnMut()) {
            if COLD.with_borrow(|cold| cold.in_passes) {
                return step();
            }
            for run in 0.. {
                assert!(run < 32, "the step never ends");
                COLD.with_borrow_mut(|cold| (cold.in_passes, cold.failed) = (true, false));
                step();
                let failed = COLD.with_borrow_mut(|cold| {
                    cold.in_passes = false;
                    if cold.failed {
                        cold.wait();
                    }
                    cold.failed
                });
                if !failed {
                    return;
                }
            }
        }
    }

    #[derive(Debug)]
    struct ColdFile {
        inner: Arc<dyn FileHandle>,
        path: PathBuf,
    }

    impl ColdFile {
        fn pages(&self, range: Range<usize>) -> impl Iterator<Item = (PathBuf, usize)> + '_ {
            let pages = range.start / PAGE_BYTES..range.end.div_ceil(PAGE_BYTES);
            pages.map(|page| (self.path.clone(), page))
        }
    }

    impl HasLen for ColdFile {
        fn len(&self) -> usize {
            self.inner.len()
        }
    }

    impl FileHandle for ColdFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            let fails = COLD.with_borrow_mut(|cold| {
                let (mut waits, mut unhinted) = (false, 0);
                for page in self.pages(range.clone()) {
                    waits |= cold.pages.get(&page) != Some(&Page::InMemory);
                    cold.pages.entry(page).or_insert_with(|| {
                        unhinted += 1;
                        Page::Asked
                    });
                }
                if waits && cold.in_passes {
                    cold.failed = true;
                    return true;
                }
                cold.unhinted += unhinted;
                if waits {
                    cold.wait();
                }
                false
            });
            if fails {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            self.inner.read_bytes(range)
        }

        fn prefetch(&self, range: Range<usize>) -> bool {
            COLD.with_borrow_mut(|cold| {
                *cold.hints.entry(self.path.clone()).or_default() += 1;
                let mut started = false;
                for page in self.pages(range) {
                    cold.pages.entry(page).or_insert_with(|| {
                        started = true;
                        Page::Asked
                    });
                }
                started
            })
        }

        fn storage_block_len(&self) -> Option<usize> {
            Some(PAGE_BYTES)
        }
    }

    impl Directory for ColdDirectory {
        fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
            Ok(Arc::new(ColdFile {
                inner: self.inner.get_file_handle(path)?,
                path: path.to_path_buf(),
            }))
        }
        fn delete(&self, path: &Path) -> Result<(), DeleteError> {
            self.inner.delete(path)
        }
        fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
            self.inner.exists(path)
        }
        fn open_write_inner(&self, path: &Path) -> Result<InnerWritePtr, OpenWriteError> {
            self.inner.open_write_inner(path)
        }
        fn open_temp_file(&self) -> io::Result<TempFilePtr> {
            self.inner.open_temp_file()
        }
        fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
            self.inner.atomic_read(path)
        }
        fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
            self.inner.atomic_write(path, data)
        }
        fn sync_directory(&self) -> io::Result<()> {
            self.inner.sync_directory()
        }
        fn watch(&self, callback: WatchCallback) -> crate::Result<WatchHandle> {
            self.inner.watch(callback)
        }
    }
}
