//! A directory whose files are read and written only on the thread that opened them, for tests.
//!
//! Inside Postgres a merge's index pages are pinned through the backend's own state, so a read or a
//! write from a worker thread panics there and nowhere else. This directory panics on it
//! everywhere.

use std::collections::HashSet;
use std::fmt::Debug;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, ThreadId};

use common::{HasLen, OwnedBytes};

use crate::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use crate::directory::{
    AntiCallToken, Directory, DirectoryLock, FileHandle, FileSlice, InnerWritePtr, Lock,
    TempFilePtr, TerminatingWrite, WatchCallback, WatchHandle,
};

/// Wraps a directory. A file handle, writer or temporary file it returns panics when another
/// thread than the one it was opened on reads or writes it.
#[derive(Clone, Debug)]
pub(crate) struct ReaderThreadDirectory {
    inner: Box<dyn Directory>,
}

impl ReaderThreadDirectory {
    pub(crate) fn new(inner: impl Into<Box<dyn Directory>>) -> Self {
        ReaderThreadDirectory {
            inner: inner.into(),
        }
    }

    /// Settings for an index in this directory: the doc store compresses on the thread that
    /// opened its file, as it does inside Postgres.
    pub(crate) fn index_settings() -> crate::index::IndexSettings {
        crate::index::IndexSettings {
            docstore_compress_dedicated_thread: false,
            ..Default::default()
        }
    }
}

/// The thread a file was opened on.
#[derive(Debug)]
struct Opened {
    path: PathBuf,
    on: ThreadId,
}

impl Opened {
    fn here(path: &Path) -> Opened {
        Opened {
            path: path.to_path_buf(),
            on: thread::current().id(),
        }
    }

    /// Panics on another thread than the one the file was opened on; `access` names what it does.
    fn check(&self, access: &str) {
        let here = thread::current();
        assert!(
            self.on == here.id(),
            "{:?} was opened on {:?} and is {access} on {:?} ({})",
            self.path,
            self.on,
            here.id(),
            here.name().unwrap_or("unnamed")
        );
    }
}

#[derive(Debug)]
struct ReadFile {
    inner: Arc<dyn FileHandle>,
    opened: Opened,
}

impl HasLen for ReadFile {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl FileHandle for ReadFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        self.opened.check("read");
        self.inner.read_bytes(range)
    }

    fn read_byte(&self, offset: usize) -> io::Result<u8> {
        self.opened.check("read");
        self.inner.read_byte(offset)
    }

    fn storage_block_len(&self) -> Option<usize> {
        self.inner.storage_block_len()
    }
}

struct WrittenFile {
    inner: InnerWritePtr,
    opened: Opened,
}

impl Write for WrittenFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.opened.check("written");
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.opened.check("flushed");
        self.inner.flush()
    }
}

impl TerminatingWrite for WrittenFile {
    fn terminate_ref(&mut self, token: AntiCallToken) -> io::Result<()> {
        self.opened.check("closed");
        self.inner.terminate_ref(token)
    }

    fn checkpoint(&mut self) -> io::Result<()> {
        self.opened.check("checkpointed");
        self.inner.checkpoint()
    }
}

struct SpillFile {
    inner: TempFilePtr,
    opened: Opened,
}

impl Read for SpillFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.opened.check("read");
        self.inner.read(buf)
    }
}

impl Write for SpillFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.opened.check("written");
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.opened.check("flushed");
        self.inner.flush()
    }
}

impl Seek for SpillFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl Directory for ReaderThreadDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        Ok(Arc::new(ReadFile {
            inner: self.inner.get_file_handle(path)?,
            opened: Opened::here(path),
        }))
    }

    fn open_unfinished(&self, path: &Path, len: usize) -> Result<FileSlice, OpenReadError> {
        Ok(FileSlice::new(Arc::new(ReadFile {
            inner: Arc::new(self.inner.open_unfinished(path, len)?),
            opened: Opened::here(path),
        })))
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        self.inner.delete(path)
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        self.inner.exists(path)
    }

    fn open_write_inner(&self, path: &Path) -> Result<InnerWritePtr, OpenWriteError> {
        Ok(Box::new(WrittenFile {
            inner: self.inner.open_write_inner(path)?,
            opened: Opened::here(path),
        }))
    }

    fn open_temp_file(&self) -> io::Result<TempFilePtr> {
        Ok(Box::new(SpillFile {
            inner: self.inner.open_temp_file()?,
            opened: Opened::here(Path::new("a temporary file")),
        }))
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

    fn acquire_lock(&self, lock: &Lock) -> Result<DirectoryLock, LockError> {
        self.inner.acquire_lock(lock)
    }

    fn watch(&self, callback: WatchCallback) -> crate::Result<WatchHandle> {
        self.inner.watch(callback)
    }

    fn list_managed_files(&self) -> crate::Result<HashSet<PathBuf>> {
        self.inner.list_managed_files()
    }

    fn wants_cancel(&self) -> bool {
        self.inner.wants_cancel()
    }

    fn log(&self, message: &str) {
        self.inner.log(message);
    }

    fn bufwriter_capacity(&self) -> usize {
        self.inner.bufwriter_capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::RamDirectory;

    fn panics_elsewhere(access: impl FnOnce() + Send) -> bool {
        thread::scope(|scope| scope.spawn(access).join().is_err())
    }

    /// Files answer on the thread that opened them and panic on another, read or written. A
    /// temporary file is not `Send`, so the compiler keeps it on its thread.
    #[test]
    fn files_panic_off_the_thread_that_opened_them() {
        let directory = ReaderThreadDirectory::new(RamDirectory::create());
        let path = Path::new("file");
        let mut writer = directory.open_write_inner(path).unwrap();
        writer.write_all(b"bytes").unwrap();
        assert!(panics_elsewhere(|| writer.write_all(b"more").unwrap()));
        assert!(panics_elsewhere(|| writer.flush().unwrap()));
        assert!(panics_elsewhere(|| writer.checkpoint().unwrap()));
        writer.terminate().unwrap();
        let other = directory.open_write_inner(Path::new("other")).unwrap();
        assert!(panics_elsewhere(|| other.terminate().unwrap()));

        let file = directory.get_file_handle(path).unwrap();
        assert_eq!(file.read_bytes(0..5).unwrap().as_slice(), b"bytes");
        assert!(panics_elsewhere(|| drop(file.read_bytes(0..5).unwrap())));
        assert!(file.as_slice().is_none(), "no access goes around the check");
    }
}
