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
    use std::io;
    use std::ops::Range;
    use std::path::Path;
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

    /// Records vector and fast field read requests against a PostgreSQL-sized page geometry.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct PagedDirectory {
        inner: RamDirectory,
        pub(crate) reads: ReadLog,
        pub(crate) centroid_reads: ReadLog,
        pub(crate) fast_reads: ReadLog,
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
            } else if path.extension().is_some_and(|ext| ext == "fast") {
                Ok(Arc::new(PagedFile {
                    inner,
                    reads: self.fast_reads.clone(),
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
}
