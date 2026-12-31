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

    /// While a merge-thread guard lives, the directory answers its thread and panics on another;
    /// once the guard drops, every thread is answered.
    #[test]
    fn merge_thread_directory_panics_off_the_guarded_thread() -> crate::Result<()> {
        use std::io::Write;
        use std::path::Path;

        use super::test_support::MergeThreadDirectory;
        use crate::directory::{Directory, TerminatingWrite};

        let panics_elsewhere =
            |access: &(dyn Fn() + Sync)| std::thread::scope(|s| s.spawn(access).join().is_err());
        let directory = MergeThreadDirectory::default();
        let path = Path::new("file");
        let mut writer = directory.open_write(path)?;
        writer.write_all(b"bytes")?;
        writer.terminate()?;
        let file = directory.get_file_handle(path)?;

        let guard = directory.merge_thread();
        assert_eq!(file.read_bytes(0..5)?.as_slice(), b"bytes");
        assert!(panics_elsewhere(&|| drop(file.read_bytes(0..5))));
        assert!(panics_elsewhere(&|| drop(directory.open_temp_file())));
        assert!(MergeThreadDirectory::on_merge_thread());
        assert!(panics_elsewhere(&|| {
            directory.wants_cancel();
        }));
        assert!(file.as_slice().is_none(), "no access goes around the check");
        drop(guard);
        assert!(!panics_elsewhere(&|| drop(file.read_bytes(0..5).unwrap())));
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::{self, Read, Seek, SeekFrom, Write};
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use common::{HasLen, OwnedBytes};

    use crate::directory::error::{DeleteError, OpenReadError, OpenWriteError};
    use crate::directory::{
        AntiCallToken, Directory, FileHandle, FileSlice, InnerWritePtr, RamDirectory, TempFilePtr,
        TerminatingWrite, WatchCallback, WatchHandle,
    };
    use crate::index::{SegmentId, SegmentMeta};
    use crate::schema::Document;
    use crate::vector::reader_thread::ReaderThreadDirectory;
    use crate::vector::{
        current_vector_read_kind, current_vector_stage, VectorReadKind, VectorStage,
    };
    use crate::IndexWriter;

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
    }
    #[derive(Debug)]
    struct PagedFile {
        inner: Arc<dyn FileHandle>,
        reads: ReadLog,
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
                    read_kinds: self.read_kinds.clone(),
                }))
            } else if path.extension().is_some_and(|ext| ext == "centroids") {
                Ok(Arc::new(PagedFile {
                    inner,
                    reads: self.centroid_reads.clone(),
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

    // --- Merge thread ---

    thread_local! {
        static ON_MERGE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// A RAM directory that, while a [`MergeThread`] guard of it is alive, panics on every access
    /// from a thread other than the guard's: a read of any file, a write, a temporary file, the
    /// cancel check and the log. The panic names the operation and the file.
    ///
    /// Its file handles expose no slice, so every read goes through `read_bytes`.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct MergeThreadDirectory {
        inner: RamDirectory,
        enforcing: Arc<AtomicBool>,
    }

    /// Makes the thread it was taken on the only one its directory accepts, until dropped.
    pub(crate) struct MergeThread {
        enforcing: Arc<AtomicBool>,
        was_on: bool,
    }

    impl Drop for MergeThread {
        fn drop(&mut self) {
            self.enforcing.store(false, Ordering::SeqCst);
            ON_MERGE_THREAD.set(self.was_on);
        }
    }

    impl MergeThreadDirectory {
        /// Starts rejecting every thread but the calling one.
        pub(crate) fn merge_thread(&self) -> MergeThread {
            self.enforcing.store(true, Ordering::SeqCst);
            MergeThread {
                enforcing: Arc::clone(&self.enforcing),
                was_on: ON_MERGE_THREAD.replace(true),
            }
        }

        /// Whether the calling thread is the one a live guard was taken on.
        pub(crate) fn on_merge_thread() -> bool {
            ON_MERGE_THREAD.get()
        }

        /// This directory behind a [`ReaderThreadDirectory`], so that every file is also used
        /// only on the thread that opened it.
        pub(crate) fn guarded(&self) -> ReaderThreadDirectory {
            ReaderThreadDirectory::new(self.clone())
        }

        /// Merges `segments` in the foreground, with the calling thread the only one the
        /// directory accepts until the merge returns.
        pub(crate) fn merge<D: Document>(
            &self,
            writer: &mut IndexWriter<D>,
            segments: &[SegmentId],
        ) -> crate::Result<Option<SegmentMeta>> {
            let _merge_thread = self.merge_thread();
            writer.merge_foreground(segments, false)
        }
    }

    /// Panics when `enforcing` and the calling thread is not the merge thread.
    fn check_thread(enforcing: &AtomicBool, operation: &str, file: &dyn std::fmt::Debug) {
        if enforcing.load(Ordering::SeqCst) && !ON_MERGE_THREAD.get() {
            panic!("{operation} of {file:?} off the merge thread");
        }
    }

    #[derive(Debug)]
    struct MergeThreadFile {
        inner: Arc<dyn FileHandle>,
        path: PathBuf,
        enforcing: Arc<AtomicBool>,
    }

    impl HasLen for MergeThreadFile {
        fn len(&self) -> usize {
            self.inner.len()
        }
    }

    impl FileHandle for MergeThreadFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            check_thread(&self.enforcing, "read_bytes", &self.path);
            self.inner.read_bytes(range)
        }
    }

    struct MergeThreadWriter {
        inner: InnerWritePtr,
        path: PathBuf,
        enforcing: Arc<AtomicBool>,
    }

    impl Write for MergeThreadWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            check_thread(&self.enforcing, "write", &self.path);
            self.inner.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            check_thread(&self.enforcing, "flush", &self.path);
            self.inner.flush()
        }
    }

    impl TerminatingWrite for MergeThreadWriter {
        fn terminate_ref(&mut self, token: AntiCallToken) -> io::Result<()> {
            check_thread(&self.enforcing, "terminate", &self.path);
            self.inner.terminate_ref(token)
        }

        fn checkpoint(&mut self) -> io::Result<()> {
            check_thread(&self.enforcing, "checkpoint", &self.path);
            self.inner.checkpoint()
        }
    }

    struct MergeThreadTempFile {
        inner: TempFilePtr,
        enforcing: Arc<AtomicBool>,
    }

    impl Read for MergeThreadTempFile {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            check_thread(&self.enforcing, "read", &"a temporary file");
            self.inner.read(buf)
        }
    }

    impl Write for MergeThreadTempFile {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            check_thread(&self.enforcing, "write", &"a temporary file");
            self.inner.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            check_thread(&self.enforcing, "flush", &"a temporary file");
            self.inner.flush()
        }
    }

    impl Seek for MergeThreadTempFile {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            check_thread(&self.enforcing, "seek", &"a temporary file");
            self.inner.seek(pos)
        }
    }

    impl Directory for MergeThreadDirectory {
        fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
            Ok(Arc::new(MergeThreadFile {
                inner: self.inner.get_file_handle(path)?,
                path: path.to_path_buf(),
                enforcing: Arc::clone(&self.enforcing),
            }))
        }
        fn open_unfinished(&self, path: &Path, len: usize) -> Result<FileSlice, OpenReadError> {
            Ok(FileSlice::new(Arc::new(MergeThreadFile {
                inner: Arc::new(self.inner.open_unfinished(path, len)?),
                path: path.to_path_buf(),
                enforcing: Arc::clone(&self.enforcing),
            })))
        }
        fn delete(&self, path: &Path) -> Result<(), DeleteError> {
            check_thread(&self.enforcing, "delete", &path);
            self.inner.delete(path)
        }
        fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
            self.inner.exists(path)
        }
        fn open_write_inner(&self, path: &Path) -> Result<InnerWritePtr, OpenWriteError> {
            check_thread(&self.enforcing, "open_write", &path);
            Ok(Box::new(MergeThreadWriter {
                inner: self.inner.open_write_inner(path)?,
                path: path.to_path_buf(),
                enforcing: Arc::clone(&self.enforcing),
            }))
        }
        fn open_temp_file(&self) -> io::Result<TempFilePtr> {
            check_thread(&self.enforcing, "open_temp_file", &"a temporary file");
            Ok(Box::new(MergeThreadTempFile {
                inner: self.inner.open_temp_file()?,
                enforcing: Arc::clone(&self.enforcing),
            }))
        }
        fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
            check_thread(&self.enforcing, "atomic_read", &path);
            self.inner.atomic_read(path)
        }
        fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
            check_thread(&self.enforcing, "atomic_write", &path);
            self.inner.atomic_write(path, data)
        }
        fn sync_directory(&self) -> io::Result<()> {
            self.inner.sync_directory()
        }
        fn watch(&self, callback: WatchCallback) -> crate::Result<WatchHandle> {
            self.inner.watch(callback)
        }
        fn wants_cancel(&self) -> bool {
            check_thread(&self.enforcing, "wants_cancel", &"the directory");
            self.inner.wants_cancel()
        }
        fn log(&self, message: &str) {
            check_thread(&self.enforcing, "log", &"the directory");
            self.inner.log(message);
        }
    }
}
