use std::fs::File;
use std::ops::{Deref, Range, RangeBounds};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::{fmt, io};

use async_trait::async_trait;
#[cfg(feature = "quickwit")]
use futures_util::stream::{self, BoxStream, StreamExt};
use ownedbytes::{OwnedBytes, StableDeref};

use crate::{ByteCount, HasLen};

/// Objects that represents files sections in tantivy.
///
/// By contract, whatever happens to the directory file, as long as a FileHandle
/// is alive, the data associated with it cannot be altered or destroyed.
///
/// The underlying behavior is therefore specific to the `Directory` that
/// created it. Despite its name, a [`FileSlice`] may or may not directly map to an actual file
/// on the filesystem.

#[async_trait]
pub trait FileHandle: 'static + Send + Sync + HasLen + fmt::Debug {
    /// Reads a slice of bytes.
    ///
    /// This method may panic if the range requested is invalid.
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes>;

    #[doc(hidden)]
    async fn read_bytes_async(&self, _byte_range: Range<usize>) -> io::Result<OwnedBytes> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Async read is not supported.",
        ))
    }

    /// Streams one complete buffer per range, in input order, including duplicates and empty
    /// ranges. Backends may coalesce reads but should yield requested bytes as they arrive,
    /// without buffering an entire merged read. Dropping the stream cancels further reads.
    /// The default calls `read_bytes_async` for one range at a time. Invalid ranges may panic.
    #[cfg(feature = "quickwit")]
    fn stream_ranges(
        &self,
        ranges: Box<dyn Iterator<Item = Range<usize>> + Send>,
    ) -> BoxStream<'_, io::Result<OwnedBytes>> {
        stream::iter(ranges)
            .then(move |range| self.read_bytes_async(range))
            .boxed()
    }

    /// Reads a single byte without allocating OwnedBytes.
    ///
    /// Default implementation goes through `read_bytes()`.
    /// Implementations backed by block caches can override this for
    /// zero-allocation access.
    fn read_byte(&self, offset: usize) -> io::Result<u8> {
        let data = self.read_bytes(offset..offset + 1)?;
        Ok(data[0])
    }

    /// Returns a direct reference to the underlying bytes if available.
    ///
    /// In-memory implementations can return `Some` to allow zero-copy access.
    /// Implementations backed by external storage (e.g. Postgres, disk without mmap)
    /// should return `None` (the default).
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    /// Asks the backend to start reading `range`, which a later `read_bytes` is expected to cover,
    /// and returns without waiting. Returns whether the backend started any I/O: `false` means the
    /// bytes are already at hand, or that the backend takes no hints, which is the default.
    ///
    /// A hint never fails and never changes what a read returns.
    fn prefetch(&self, _range: Range<usize>) -> bool {
        false
    }

    /// Logical byte capacity of one independently pinnable storage block.
    ///
    /// Backends with page-granular caches expose their payload size so range
    /// consumers can group sparse reads by the backend's real pin unit. The
    /// default keeps ordinary files and in-memory handles storage-agnostic.
    fn storage_block_len(&self) -> Option<usize> {
        None
    }
}

#[derive(Debug)]
/// A File with it's length included.
pub struct WrapFile {
    file: File,
    len: usize,
}
impl WrapFile {
    /// Creates a new WrapFile and stores its length.
    pub fn new(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        Ok(WrapFile { file, len })
    }
}

#[async_trait]
impl FileHandle for WrapFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        let file_len = self.len();

        // Calculate the actual range to read, ensuring it stays within file boundaries
        let start = range.start;
        let end = range.end.min(file_len);

        // Ensure the start is before the end of the range
        if start >= end {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Invalid range"));
        }

        let mut buffer = vec![0; end - start];

        #[cfg(unix)]
        {
            use std::os::unix::prelude::FileExt;
            self.file.read_exact_at(&mut buffer, start as u64)?;
        }

        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek};
            let mut file = self.file.try_clone()?; // Clone the file to read from it separately
            // Seek to the start position in the file
            file.seek(io::SeekFrom::Start(start as u64))?;
            // Read the data into the buffer
            file.read_exact(&mut buffer)?;
        }

        Ok(OwnedBytes::new(buffer))
    }
    // todo implement async
}
impl HasLen for WrapFile {
    fn len(&self) -> usize {
        self.len
    }
}

#[async_trait]
impl FileHandle for &'static [u8] {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        let bytes = &self[range];
        Ok(OwnedBytes::new(bytes))
    }

    async fn read_bytes_async(&self, byte_range: Range<usize>) -> io::Result<OwnedBytes> {
        Ok(self.read_bytes(byte_range)?)
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl<B> From<B> for FileSlice
where B: StableDeref + Deref<Target = [u8]> + 'static + Send + Sync
{
    fn from(bytes: B) -> FileSlice {
        FileSlice::new(Arc::new(OwnedBytes::new(bytes)))
    }
}

/// Logical slice of read only file in tantivy.
///
/// It can be cloned and sliced cheaply.
#[derive(Clone)]
pub struct FileSlice {
    data: Arc<dyn FileHandle>,
    range: Range<usize>,
}

impl fmt::Debug for FileSlice {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "FileSlice({:?}, {:?})", self.data, self.range)
    }
}

impl FileSlice {
    pub fn stream_file_chunks(&self) -> impl Iterator<Item = io::Result<OwnedBytes>> + '_ {
        let len = self.range.end;
        let mut start = self.range.start;
        std::iter::from_fn(move || {
            /// Returns chunks of 1MB of data from the FileHandle.
            const CHUNK_SIZE: usize = 1024 * 1024; // 1MB

            if start < len {
                let end = (start + CHUNK_SIZE).min(len);
                let range = start..end;
                let chunk = self.data.read_bytes(range);
                start += CHUNK_SIZE;
                match chunk {
                    Ok(chunk) => Some(Ok(chunk)),
                    Err(e) => Some(Err(e)),
                }
            } else {
                None
            }
        })
    }
}

/// Takes a range, a `RangeBounds` object, and returns
/// a `Range` that corresponds to the relative application of the
/// `RangeBounds` object to the original `Range`.
///
/// For instance, combine_ranges(`[2..11)`, `[5..7]`) returns `[7..10]`
/// as it reads, what is the sub-range that starts at the 5 element of
/// `[2..11)` and ends at the 9th element included.
///
/// This function panics, if the result would suggest something outside
/// of the bounds of the original range.
fn combine_ranges<R: RangeBounds<usize>>(orig_range: Range<usize>, rel_range: R) -> Range<usize> {
    let start: usize = orig_range.start
        + match rel_range.start_bound().cloned() {
            std::ops::Bound::Included(rel_start) => rel_start,
            std::ops::Bound::Excluded(rel_start) => rel_start + 1,
            std::ops::Bound::Unbounded => 0,
        };
    assert!(start <= orig_range.end);
    let end: usize = match rel_range.end_bound().cloned() {
        std::ops::Bound::Included(rel_end) => orig_range.start + rel_end + 1,
        std::ops::Bound::Excluded(rel_end) => orig_range.start + rel_end,
        std::ops::Bound::Unbounded => orig_range.end,
    };
    assert!(end >= start);
    assert!(end <= orig_range.end);
    start..end
}

impl FileSlice {
    /// Creates a FileSlice from a path.
    pub fn open(path: &Path) -> io::Result<FileSlice> {
        let wrap_file = WrapFile::new(File::open(path)?)?;
        Ok(FileSlice::new(Arc::new(wrap_file)))
    }

    /// Wraps a FileHandle.
    pub fn new(file_handle: Arc<dyn FileHandle>) -> Self {
        let num_bytes = file_handle.len();
        FileSlice::new_with_num_bytes(file_handle, num_bytes)
    }

    /// Wraps a FileHandle.
    #[doc(hidden)]
    #[must_use]
    pub fn new_with_num_bytes(file_handle: Arc<dyn FileHandle>, num_bytes: usize) -> Self {
        FileSlice {
            data: file_handle,
            range: 0..num_bytes,
        }
    }

    /// Creates a fileslice that is just a view over a slice of the data.
    ///
    /// # Panics
    ///
    /// Panics if `byte_range.end` exceeds the filesize.
    #[must_use]
    #[inline]
    pub fn slice<R: RangeBounds<usize>>(&self, byte_range: R) -> FileSlice {
        FileSlice {
            data: self.data.clone(),
            range: combine_ranges(self.range.clone(), byte_range),
        }
    }

    /// Returns the smallest slice covering all of `file_slices`.
    ///
    /// Returns `None` if `file_slices` is empty, or if the slices do not share the same
    /// underlying file handle. Slices share a handle when they are derived (with `slice`,
    /// `split`, ...) from the same `FileSlice`.
    ///
    /// Bytes in the gaps between the slices are part of the result.
    ///
    /// Reading the covering slice once, instead of each slice separately, is useful when
    /// the directory caches reads: later reads of the slices can then be served from the
    /// cache.
    pub fn covering_slice(file_slices: &[FileSlice]) -> Option<FileSlice> {
        let (first_slice, other_slices) = file_slices.split_first()?;
        let mut start = first_slice.range.start;
        let mut end = first_slice.range.end;
        for file_slice in other_slices {
            // `Arc::ptr_eq` ignores the vtable part of the `dyn FileHandle` pointer.
            if !Arc::ptr_eq(&first_slice.data, &file_slice.data) {
                return None;
            }
            start = start.min(file_slice.range.start);
            end = end.max(file_slice.range.end);
        }
        Some(FileSlice {
            data: first_slice.data.clone(),
            range: start..end,
        })
    }

    /// Creates an empty FileSlice
    pub fn empty() -> FileSlice {
        const EMPTY_SLICE: &[u8] = &[];
        FileSlice::from(EMPTY_SLICE)
    }

    /// Returns a `OwnedBytes` with all of the data in the `FileSlice`.
    ///
    /// The behavior is strongly dependent on the implementation of the underlying
    /// `Directory` and the `FileSliceTrait` it creates.
    /// In particular, it is  up to the `Directory` implementation
    /// to handle caching if needed.
    pub fn read_bytes(&self) -> io::Result<OwnedBytes> {
        self.data.read_bytes(self.range.clone())
    }

    #[doc(hidden)]
    pub async fn read_bytes_async(&self) -> io::Result<OwnedBytes> {
        self.data.read_bytes_async(self.range.clone()).await
    }

    /// Reads a single byte without allocating OwnedBytes.
    pub fn read_byte(&self, offset: usize) -> io::Result<u8> {
        if let Some(slice) = self.as_slice() {
            slice
                .get(offset)
                .copied()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset out of bounds"))
        } else {
            self.data.read_byte(self.range.start + offset)
        }
    }

    /// Returns a direct reference to the underlying bytes if the implementation supports it.
    ///
    /// Returns `None` if the underlying storage doesn't support zero-copy access.
    pub fn as_slice(&self) -> Option<&[u8]> {
        let all = self.data.as_slice()?;
        Some(&all[self.range.clone()])
    }

    /// Hints that `range` of this slice is read soon; see [`FileHandle::prefetch`].
    ///
    /// # Panics
    ///
    /// Panics if `range` exceeds the slice.
    pub fn prefetch(&self, range: Range<usize>) -> bool {
        if range.is_empty() {
            return false;
        }
        self.data
            .prefetch(combine_ranges(self.range.clone(), range))
    }

    /// Storage-block ordinal containing `offset`, accounting for this
    /// slice's absolute position in the underlying file handle.
    pub fn storage_block_ord(&self, offset: usize) -> Option<usize> {
        assert!(offset < self.len(), "offset exceeds the fileslice length");
        let block_len = self.data.storage_block_len()?;
        debug_assert!(block_len > 0);
        Some((self.range.start + offset) / block_len)
    }

    /// Logical byte capacity of one independently readable storage block.
    pub fn storage_block_len(&self) -> Option<usize> {
        self.data.storage_block_len()
    }

    /// Relative byte range of the storage block containing `offset`, clipped to this slice.
    /// Alignment accounts for the slice's absolute position in the underlying file handle.
    pub fn storage_block_range(&self, offset: usize) -> Option<Range<usize>> {
        assert!(offset < self.len(), "offset exceeds the fileslice length");
        let block_len = self.data.storage_block_len()?;
        debug_assert!(block_len > 0);
        let start = (self.range.start + offset) / block_len * block_len;
        let end = start.saturating_add(block_len).min(self.range.end);
        Some(start.saturating_sub(self.range.start)..end - self.range.start)
    }

    /// Reads a specific slice of data.
    ///
    /// This is equivalent to running `file_slice.slice(from, to).read_bytes()`.
    pub fn read_bytes_slice(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        assert!(
            range.end <= self.len(),
            "end of requested range exceeds the fileslice length ({} > {})",
            range.end,
            self.len()
        );
        self.data
            .read_bytes(self.range.start + range.start..self.range.start + range.end)
    }

    #[doc(hidden)]
    pub async fn read_bytes_slice_async(&self, byte_range: Range<usize>) -> io::Result<OwnedBytes> {
        assert!(
            self.range.start + byte_range.end <= self.range.end,
            "`to` exceeds the fileslice length"
        );
        self.data
            .read_bytes_async(
                self.range.start + byte_range.start..self.range.start + byte_range.end,
            )
            .await
    }

    /// Splits the FileSlice at the given offset and return two file slices.
    /// `file_slice[..split_offset]` and `file_slice[split_offset..]`.
    ///
    /// This operation is cheap and must not copy any underlying data.
    pub fn split(self, left_len: usize) -> (FileSlice, FileSlice) {
        let left = self.slice_to(left_len);
        let right = self.slice_from(left_len);
        (left, right)
    }

    /// Splits the file slice at the given offset and return two file slices.
    /// `file_slice[..split_offset]` and `file_slice[split_offset..]`.
    pub fn split_from_end(self, right_len: usize) -> (FileSlice, FileSlice) {
        let left_len = self.len() - right_len;
        self.split(left_len)
    }

    /// Like `.slice(...)` but enforcing only the `from`
    /// boundary.
    ///
    /// Equivalent to `.slice(from_offset, self.len())`
    #[must_use]
    pub fn slice_from(&self, from_offset: usize) -> FileSlice {
        self.slice(from_offset..self.len())
    }

    /// Returns a slice from the end.
    ///
    /// Equivalent to `.slice(self.len() - from_offset, self.len())`
    #[must_use]
    pub fn slice_from_end(&self, from_offset: usize) -> FileSlice {
        self.slice(self.len() - from_offset..self.len())
    }

    /// Like `.slice(...)` but enforcing only the `to`
    /// boundary.
    ///
    /// Equivalent to `.slice(0, to_offset)`
    #[must_use]
    pub fn slice_to(&self, to_offset: usize) -> FileSlice {
        self.slice(0..to_offset)
    }

    /// Returns the byte count of the FileSlice.
    pub fn num_bytes(&self) -> ByteCount {
        self.range.len().into()
    }
}

#[async_trait]
impl FileHandle for FileSlice {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        self.read_bytes_slice(range)
    }

    async fn read_bytes_async(&self, byte_range: Range<usize>) -> io::Result<OwnedBytes> {
        self.read_bytes_slice_async(byte_range).await
    }

    #[cfg(feature = "quickwit")]
    fn stream_ranges(
        &self,
        ranges: Box<dyn Iterator<Item = Range<usize>> + Send>,
    ) -> BoxStream<'_, io::Result<OwnedBytes>> {
        let offset = self.range.start;
        self.data.stream_ranges(Box::new(
            ranges.map(move |range| offset + range.start..offset + range.end),
        ))
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.as_slice()
    }

    fn prefetch(&self, range: Range<usize>) -> bool {
        FileSlice::prefetch(self, range)
    }
}

impl HasLen for FileSlice {
    fn len(&self) -> usize {
        self.range.len()
    }
}

#[async_trait]
impl FileHandle for OwnedBytes {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        Ok(self.slice(range))
    }

    async fn read_bytes_async(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        self.read_bytes(range)
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(OwnedBytes::as_slice(self))
    }
}

pub struct DeferredFileSlice {
    opener: Arc<dyn Fn() -> io::Result<FileSlice> + Send + Sync + 'static>,
    file_slice: OnceLock<std::io::Result<FileSlice>>,
}

impl DeferredFileSlice {
    pub fn new(opener: impl Fn() -> io::Result<FileSlice> + Send + Sync + 'static) -> Self {
        DeferredFileSlice {
            opener: Arc::new(opener),
            file_slice: OnceLock::default(),
        }
    }

    pub fn open(&self) -> io::Result<&FileSlice> {
        match self.file_slice.get_or_init(|| (self.opener)()) {
            Ok(file_slice) => Ok(file_slice),
            Err(e) => Err(io::Error::new(io::ErrorKind::Other, e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::{Bound, Range};
    use std::sync::{Arc, Mutex};
    use std::{fmt, io};

    use super::{FileHandle, FileSlice};
    use crate::file_slice::combine_ranges;
    use crate::{HasLen, OwnedBytes};

    #[test]
    fn test_file_slice() -> io::Result<()> {
        let file_slice = FileSlice::new(Arc::new(b"abcdef".as_ref()));
        assert_eq!(file_slice.len(), 6);
        assert_eq!(file_slice.slice_from(2).read_bytes()?.as_slice(), b"cdef");
        assert_eq!(file_slice.slice_to(2).read_bytes()?.as_slice(), b"ab");
        assert_eq!(
            file_slice
                .slice_from(1)
                .slice_to(2)
                .read_bytes()?
                .as_slice(),
            b"bc"
        );
        {
            let (left, right) = file_slice.clone().split(0);
            assert_eq!(left.read_bytes()?.as_slice(), b"");
            assert_eq!(right.read_bytes()?.as_slice(), b"abcdef");
        }
        {
            let (left, right) = file_slice.clone().split(2);
            assert_eq!(left.read_bytes()?.as_slice(), b"ab");
            assert_eq!(right.read_bytes()?.as_slice(), b"cdef");
        }
        {
            let (left, right) = file_slice.clone().split_from_end(0);
            assert_eq!(left.read_bytes()?.as_slice(), b"abcdef");
            assert_eq!(right.read_bytes()?.as_slice(), b"");
        }
        {
            let (left, right) = file_slice.split_from_end(2);
            assert_eq!(left.read_bytes()?.as_slice(), b"abcd");
            assert_eq!(right.read_bytes()?.as_slice(), b"ef");
        }
        Ok(())
    }

    #[cfg(feature = "quickwit")]
    mod streaming {
        use std::ops::Range;

        use async_trait::async_trait;
        use futures_util::FutureExt;
        use futures_util::stream::{BoxStream, TryStreamExt};

        use super::*;
        use crate::OwnedBytes;

        fn assert_stream_items(
            mut stream: BoxStream<'_, io::Result<OwnedBytes>>,
            expected: &[&[u8]],
        ) {
            let mut next = || stream.try_next().now_or_never().unwrap().unwrap();
            for &item in expected {
                let bytes = next().expect("missing stream item");
                assert_eq!(bytes.as_slice(), item);
            }
            assert!(next().is_none());
        }

        #[test]
        fn nested_slices() {
            #[derive(Debug)]
            struct StreamOnlyHandle;

            impl HasLen for StreamOnlyHandle {
                fn len(&self) -> usize {
                    8
                }
            }

            #[async_trait]
            impl FileHandle for StreamOnlyHandle {
                fn read_bytes(&self, _: Range<usize>) -> io::Result<OwnedBytes> {
                    panic!("expected a streaming read");
                }

                fn stream_ranges(
                    &self,
                    ranges: Box<dyn Iterator<Item = Range<usize>> + Send>,
                ) -> BoxStream<'_, io::Result<OwnedBytes>> {
                    static BYTES: &[u8] = b"abcdefgh";
                    BYTES.stream_ranges(ranges)
                }
            }

            let inner = FileSlice::new(Arc::new(StreamOnlyHandle)).slice(1..8);
            let outer = FileSlice::new(Arc::new(inner)).slice(1..6);
            let ranges = [2..4, 0..1];
            let stream = outer.stream_ranges(Box::new(ranges.into_iter()));
            assert_stream_items(stream, &[b"ef", b"c"]);
        }

        #[test]
        fn in_memory() {
            let handles: [Box<dyn FileHandle>; 2] = [
                Box::new(b"abcdef".as_slice()),
                Box::new(OwnedBytes::new(b"abcdef".to_vec())),
            ];
            for handle in handles {
                let ranges = [1..4, 6..6, 1..4];
                let stream = handle.stream_ranges(Box::new(ranges.into_iter()));
                assert_stream_items(stream, &[b"bcd", b"", b"bcd"]);
            }
        }
    }

    #[test]
    fn test_file_slice_trait_slice_len() {
        let blop: &'static [u8] = b"abc";
        let owned_bytes: Box<dyn FileHandle> = Box::new(blop);
        assert_eq!(owned_bytes.len(), 3);
    }

    struct BlockHandle(&'static [u8]);

    impl fmt::Debug for BlockHandle {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("BlockHandle")
        }
    }

    impl HasLen for BlockHandle {
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    #[async_trait::async_trait]
    impl FileHandle for BlockHandle {
        fn read_bytes(&self, range: std::ops::Range<usize>) -> io::Result<OwnedBytes> {
            Ok(OwnedBytes::new(&self.0[range]))
        }

        fn storage_block_len(&self) -> Option<usize> {
            Some(4)
        }
    }

    /// Logs the ranges it is asked to prefetch, and starts I/O for those past byte 4.
    #[derive(Debug, Default)]
    struct HintedHandle(Mutex<Vec<Range<usize>>>);

    impl HasLen for HintedHandle {
        fn len(&self) -> usize {
            12
        }
    }

    #[async_trait::async_trait]
    impl FileHandle for HintedHandle {
        fn read_bytes(&self, _: Range<usize>) -> io::Result<OwnedBytes> {
            panic!("a hint reads nothing");
        }

        fn prefetch(&self, range: Range<usize>) -> bool {
            let started = range.end > 4;
            self.0.lock().unwrap().push(range);
            started
        }
    }

    #[test]
    fn prefetch_reaches_the_handle_at_file_offsets() {
        let handle = Arc::new(HintedHandle::default());
        let slice = FileSlice::new(handle.clone()).slice(1..11).slice_from(1);
        let nested = FileSlice::new(Arc::new(slice.clone())).slice(1..8);
        assert!(!slice.prefetch(0..2));
        assert!(slice.prefetch(0..3));
        assert!(!slice.prefetch(5..5));
        assert!(nested.prefetch(2..4));
        assert_eq!(*handle.0.lock().unwrap(), [2..4, 2..5, 5..7]);
        assert!(!FileSlice::from(b"abc".to_vec()).prefetch(0..3));
    }

    #[test]
    fn storage_block_ord_includes_parent_slice_offset() {
        let file = FileSlice::new(Arc::new(BlockHandle(b"abcdefghijkl")));
        let slot = file.slice(3..11);
        assert_eq!(slot.storage_block_ord(0), Some(0));
        assert_eq!(slot.storage_block_ord(1), Some(1));
        assert_eq!(slot.storage_block_ord(5), Some(2));
    }

    #[test]
    fn storage_block_range_includes_parent_slice_offset() {
        let file = FileSlice::new(Arc::new(BlockHandle(b"abcdefghijkl")));
        let slot = file.slice(1..11).slice_from(2);
        assert_eq!(slot.storage_block_range(0), Some(0..1));
        assert_eq!(slot.storage_block_range(1), Some(1..5));
        assert_eq!(slot.storage_block_range(4), Some(1..5));
        assert_eq!(slot.storage_block_range(5), Some(5..8));
        assert_eq!(slot.storage_block_range(7), Some(5..8));
        assert_eq!(FileSlice::from(&b"abc"[..]).storage_block_range(1), None);
    }

    #[test]
    fn test_slice_simple_read() -> io::Result<()> {
        let slice = FileSlice::new(Arc::new(&b"abcdef"[..]));
        assert_eq!(slice.len(), 6);
        assert_eq!(slice.read_bytes()?.as_ref(), b"abcdef");
        assert_eq!(slice.slice(1..4).read_bytes()?.as_ref(), b"bcd");
        Ok(())
    }

    #[test]
    fn test_slice_read_slice() -> io::Result<()> {
        let slice_deref = FileSlice::new(Arc::new(&b"abcdef"[..]));
        assert_eq!(slice_deref.read_bytes_slice(1..4)?.as_ref(), b"bcd");
        Ok(())
    }

    #[test]
    #[should_panic(expected = "end of requested range exceeds the fileslice length (10 > 6)")]
    fn test_slice_read_slice_invalid_range_exceeds() {
        let slice_deref = FileSlice::new(Arc::new(&b"abcdef"[..]));
        assert_eq!(
            slice_deref.read_bytes_slice(0..10).unwrap().as_ref(),
            b"bcd"
        );
    }

    #[test]
    fn test_combine_range() {
        assert_eq!(combine_ranges(1..3, 0..1), 1..2);
        assert_eq!(combine_ranges(1..3, 1..), 2..3);
        assert_eq!(combine_ranges(1..4, ..2), 1..3);
        assert_eq!(combine_ranges(3..10, 2..5), 5..8);
        assert_eq!(combine_ranges(2..11, 5..=7), 7..10);
        assert_eq!(
            combine_ranges(2..11, (Bound::Excluded(5), Bound::Unbounded)),
            8..11
        );
    }

    #[test]
    #[should_panic]
    fn test_combine_range_panics() {
        let _ = combine_ranges(3..5, 1..4);
    }

    #[test]
    fn test_covering_slice_empty() {
        assert!(FileSlice::covering_slice(&[]).is_none());
    }

    #[test]
    fn test_covering_slice_single_slice() {
        let file_slice = FileSlice::new(Arc::new(&b"abcdef"[..]));
        let covering_slice = FileSlice::covering_slice(&[file_slice.slice(1..4)]).unwrap();
        assert_eq!(covering_slice.read_bytes().unwrap().as_slice(), b"bcd");
    }

    #[test]
    fn test_covering_slice_adjacent_slices() {
        let file_slice = FileSlice::new(Arc::new(&b"abcdef"[..]));
        let slices = [
            file_slice.slice(1..2),
            file_slice.slice(2..4),
            file_slice.slice(4..5),
        ];
        let covering_slice = FileSlice::covering_slice(&slices).unwrap();
        assert_eq!(covering_slice.read_bytes().unwrap().as_slice(), b"bcde");
    }

    #[test]
    fn test_covering_slice_with_gaps_and_any_order() {
        let file_slice = FileSlice::new(Arc::new(&b"abcdefgh"[..]));
        let slices = [file_slice.slice(5..6), file_slice.slice(1..2)];
        let covering_slice = FileSlice::covering_slice(&slices).unwrap();
        assert_eq!(covering_slice.read_bytes().unwrap().as_slice(), b"bcdef");
    }

    #[test]
    fn test_covering_slice_of_nested_slices() {
        // Slicing a slice keeps the original handle, and offsets stay absolute.
        let file_slice = FileSlice::new(Arc::new(&b"abcdefgh"[..]));
        let nested_slice = file_slice.slice(2..8).slice(1..3);
        let slices = [nested_slice, file_slice.slice(6..7)];
        let covering_slice = FileSlice::covering_slice(&slices).unwrap();
        assert_eq!(covering_slice.read_bytes().unwrap().as_slice(), b"defg");
    }

    #[test]
    fn test_covering_slice_mismatched_handles() {
        let file_slice = FileSlice::new(Arc::new(&b"abcdef"[..]));
        let other_file_slice = FileSlice::new(Arc::new(&b"abcdef"[..]));
        let slices = [file_slice.slice(0..2), other_file_slice.slice(2..4)];
        assert!(FileSlice::covering_slice(&slices).is_none());
    }
}
