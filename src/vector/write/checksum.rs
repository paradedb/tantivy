//! A build's large writes, checksummed on the pool while the calling thread writes them.

use std::io::{self, Write};

use crc32fast::Hasher;
use rayon::prelude::*;

use crate::vector::limits::POOLED_BYTES;
use crate::vector::pool::Pool;

/// Writes `buf` through `writer` and feeds what was written to `hasher`, as a footer's checksum
/// takes it. With several threads, a write of at least [`POOLED_BYTES`] is checksummed on the pool
/// in pieces of that size while the calling thread writes it; the pieces join in file order, so
/// the checksum is the one a plain write gives.
pub(crate) fn write_hashed_on_pool(
    writer: &mut dyn Write,
    hasher: &mut Hasher,
    buf: &[u8],
) -> io::Result<usize> {
    if buf.len() < POOLED_BYTES || Pool::Current.threads() == 1 {
        let count = writer.write(buf)?;
        hasher.update(&buf[..count]);
        return Ok(count);
    }
    let mut pooled = None;
    let count =
        Pool::Current.overlap(|| pooled = Some(checksum_pieces(buf)), || writer.write(buf))?;
    match pooled {
        Some(pooled) if count == buf.len() => hasher.combine(&pooled),
        // A short write keeps the checksum of what it wrote.
        _ => hasher.update(&buf[..count]),
    }
    Ok(count)
}

/// The checksum of `bytes`, taken in pieces of [`POOLED_BYTES`] and joined in their order.
fn checksum_pieces(bytes: &[u8]) -> Hasher {
    let pieces = bytes.par_chunks(POOLED_BYTES).map(|piece| {
        let mut hasher = Hasher::new();
        hasher.update(piece);
        hasher
    });
    pieces.reduce(Hasher::new, |mut first, next| {
        first.combine(&next);
        first
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::directory::footer::Footer;
    use crate::directory::{Directory, ManagedDirectory, RamDirectory, TerminatingWrite};

    /// A file's bytes, then the footer of their checksum: what every writer writes.
    fn body_and_footer(body: &[u8]) -> Vec<u8> {
        let mut file = body.to_vec();
        Footer::new(crc32fast::hash(body))
            .append_footer(&mut file)
            .unwrap();
        file
    }

    /// Writes `bytes` in two writes split at `first`, through the hook when `hooked`.
    fn written(bytes: &[u8], first: usize, hooked: bool) -> crate::Result<Vec<u8>> {
        let files = RamDirectory::create();
        let directory = ManagedDirectory::wrap(Box::new(files.clone()))?;
        let path = Path::new("file");
        let mut file = match hooked {
            true => directory.open_write_with(path, write_hashed_on_pool)?,
            false => directory.open_write(path)?,
        };
        file.write_all(&bytes[..first])?;
        file.write_all(&bytes[first..])?;
        file.terminate()?;
        Ok(files.open_read(path)?.read_bytes()?.to_vec())
    }

    /// A file written through the hook, and one written without it, are its bytes and the footer
    /// of their checksum, at one thread or several, however the bytes divide into writes.
    #[test]
    fn a_footer_is_the_same_from_the_pool() -> crate::Result<()> {
        let large = POOLED_BYTES;
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            for len in [0, 1, large - 1, large, large + 1, 5 * large + 12_345] {
                let bytes: Vec<u8> = (0..len as u32)
                    .map(|at| (at.wrapping_mul(2_654_435_761) >> 24) as u8)
                    .collect();
                let expected = body_and_footer(&bytes);
                for first in [0, len / 7, len] {
                    for hooked in [false, true] {
                        assert!(
                            pool.install(|| written(&bytes, first, hooked))? == expected,
                            "{threads} threads, {len} bytes, {first} written first, hooked \
                             {hooked}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// No module of the directory names the pool, so a writer the hook is not handed to checksums
    /// on its own thread.
    #[test]
    fn the_directory_never_names_the_pool() {
        let mut pending = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src/directory")];
        let mut checked = 0;
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    let source = std::fs::read_to_string(&path).unwrap();
                    assert!(!source.contains("rayon"), "{} names rayon", path.display());
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    /// A short write keeps the checksum of the bytes it wrote.
    #[test]
    fn a_short_write_checksums_what_it_wrote() -> io::Result<()> {
        struct Half(Vec<u8>);
        impl Write for Half {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let half = buf.len().div_ceil(2);
                self.0.extend_from_slice(&buf[..half]);
                Ok(half)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let bytes: Vec<u8> = (0..3 * POOLED_BYTES as u32).map(|at| at as u8).collect();
        let (mut half, mut hasher) = (Half(Vec::new()), Hasher::new());
        let count = pool.install(|| write_hashed_on_pool(&mut half, &mut hasher, &bytes))?;
        assert_eq!(
            (count, hasher.finalize()),
            (half.0.len(), crc32fast::hash(&half.0))
        );
        Ok(())
    }
}
