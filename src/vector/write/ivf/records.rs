//! Encoded rows between the assign pass and the Data entry: fixed-width records sorted by
//! (cluster, document), buffered in memory and spilled to temporary files as sorted runs, then
//! merged back in that order.
//!
//! A record is the cluster (`u32`), the target document (`u32`) and the primary flag (`u8`),
//! little-endian, followed by the row's bytes for every non-DocIds slot of the block, in slot
//! order.

use std::cmp::Reverse;
use std::collections::binary_heap::PeekMut;
use std::collections::BinaryHeap;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};

use rayon::prelude::*;

use crate::directory::{Directory, TempFilePtr};
use crate::vector::limits::{RUN_READ_BYTES, RUN_WRITE_BYTES};
use crate::vector::pool::Pool;
use crate::vector::storage::metadata::{Slot, SlotType};
use crate::DocId;

/// Bytes of a record before its slot bytes: cluster, document, primary flag.
const RECORD_HEADER: usize = 9;

/// Bookkeeping per buffered record while it is sorted: its key and position.
pub(super) const RECORD_SORT_BYTES: usize = 16;

/// Where each slot's row bytes sit in a record.
pub(super) struct RecordLayout {
    pub(super) len: usize,
    /// `(slot index, offset, stride)` of every slot a record carries, in slot order.
    pub(super) fields: Vec<(usize, usize, usize)>,
    pub(super) doc_ids_slot: usize,
}

impl RecordLayout {
    /// The layout for blocks of `slots`: every slot but DocIds, whose value is the header's
    /// document. Blocks that hold rows have no record layout.
    pub(super) fn new(slots: &[Slot]) -> Self {
        let mut len = RECORD_HEADER;
        let mut fields = Vec::new();
        let mut doc_ids_slot = None;
        for (idx, slot) in slots.iter().enumerate() {
            match slot.slot_type {
                SlotType::DocIds => doc_ids_slot = Some(idx),
                SlotType::Rows { .. } => panic!("encoded records never carry rows"),
                _ => {
                    fields.push((idx, len, slot.stride as usize));
                    len += slot.stride as usize;
                }
            }
        }
        RecordLayout {
            len,
            fields,
            doc_ids_slot: doc_ids_slot.expect("clustered blocks carry document ids"),
        }
    }

    /// Where `slot`, which a record carries, sits in one.
    pub(super) fn offset(&self, slot: usize) -> usize {
        let field = self.fields.iter().find(|&&(carried, ..)| carried == slot);
        field.expect("a record carries the slot").1
    }
}

/// What a record says about its row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordHeader {
    pub(super) cluster: u32,
    pub(super) doc: DocId,
    /// Whether this is the document's primary row, the one its location points at.
    pub(super) primary: bool,
}

impl RecordHeader {
    pub(super) fn write(self, record: &mut [u8]) {
        record[..4].copy_from_slice(&self.cluster.to_le_bytes());
        record[4..8].copy_from_slice(&self.doc.to_le_bytes());
        record[8] = u8::from(self.primary);
    }

    pub(super) fn read(record: &[u8]) -> Self {
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        RecordHeader {
            cluster: word(0),
            doc: word(4),
            primary: record[8] != 0,
        }
    }
}

/// A record's position in (cluster, document) order.
fn key(record: &[u8]) -> u64 {
    let RecordHeader { cluster, doc, .. } = RecordHeader::read(record);
    (u64::from(cluster) << 32) | u64::from(doc)
}

/// Records buffered in memory, spilled as sorted runs once the buffer is full.
pub(super) struct RecordRuns<'d> {
    directory: &'d dyn Directory,
    record_len: usize,
    /// Records the buffer holds before it spills.
    capacity: usize,
    /// The records buffered, in the order they were added, and past them room for more.
    records: Vec<u8>,
    /// Bytes of `records` the buffered ones take.
    filled: usize,
    /// Spilled runs, each a temporary file and its record count.
    runs: Vec<(TempFilePtr, usize)>,
}

impl<'d> RecordRuns<'d> {
    pub(super) fn new(directory: &'d dyn Directory, record_len: usize, capacity: usize) -> Self {
        RecordRuns {
            directory,
            record_len,
            capacity: capacity.max(1),
            records: Vec::new(),
            filled: 0,
            runs: Vec::new(),
        }
    }

    fn buffered(&self) -> usize {
        self.filled / self.record_len
    }

    /// Room for the first of `n` more records: as many as fill the buffer, which is spilled as a
    /// run once it is full. Every run is full, so the records left in memory are as many as they
    /// can be. The slice may hold bytes of records already spilled: the caller writes every byte.
    pub(super) fn append(&mut self, n: usize) -> io::Result<&mut [u8]> {
        if self.buffered() == self.capacity {
            self.spill()?;
        }
        let n = n.min(self.capacity - self.buffered());
        let start = self.filled;
        self.filled += n * self.record_len;
        if self.records.len() < self.filled {
            self.records.resize(self.filled, 0);
        }
        Ok(&mut self.records[start..self.filled])
    }

    /// The buffered records' positions in (cluster, document) order, keyed and sorted on the pool.
    fn sorted_order(&self) -> Vec<u32> {
        let records = &self.records[..self.filled];
        let keyed = |(at, record): (usize, &[u8])| (key(record), at as u32);
        // On one thread the standard sort is the faster of the two.
        let keyed: Vec<(u64, u32)> = match Pool::Current.threads() {
            1 => {
                let records = records.chunks_exact(self.record_len);
                let mut keyed: Vec<_> = records.enumerate().map(keyed).collect();
                keyed.sort_unstable();
                keyed
            }
            _ => {
                let records = records.par_chunks_exact(self.record_len);
                let mut keyed: Vec<_> = records.enumerate().map(keyed).collect();
                keyed.par_sort_unstable();
                keyed
            }
        };
        keyed.into_iter().map(|(_, at)| at).collect()
    }

    /// Writes the buffer, sorted, to a temporary file of its own and empties it.
    fn spill(&mut self) -> io::Result<()> {
        let order = self.sorted_order();
        let mut file = self.directory.open_temp_file()?;
        {
            let mut writer = BufWriter::with_capacity(RUN_WRITE_BYTES.min(self.filled), &mut file);
            for &at in &order {
                let at = at as usize * self.record_len;
                writer.write_all(&self.records[at..at + self.record_len])?;
            }
            writer.flush()?;
        }
        self.runs.push((file, order.len()));
        self.filled = 0;
        Ok(())
    }

    /// Every record in (cluster, document) order: the spilled runs and the records still
    /// buffered, which stay in memory.
    pub(super) fn into_merged(mut self) -> io::Result<MergedRecords> {
        let record_len = self.record_len;
        let order = self.sorted_order();
        self.records.truncate(self.filled);
        let mut sources = Vec::with_capacity(self.runs.len() + 1);
        for (mut file, records) in self.runs {
            file.seek(SeekFrom::Start(0))?;
            sources.push(Source::Run {
                file,
                unread: records * record_len,
                buffer: Vec::new(),
                at: 0,
            });
        }
        sources.push(Source::Memory {
            records: self.records,
            order,
            next: 0,
        });
        let mut heap = BinaryHeap::with_capacity(sources.len());
        for (at, source) in sources.iter_mut().enumerate() {
            if source.load(record_len)? {
                heap.push(Reverse((key(source.record(record_len)), at)));
            }
        }
        Ok(MergedRecords {
            record_len,
            sources,
            heap,
        })
    }
}

#[cfg(feature = "unstable")]
impl RecordRuns<'_> {
    /// Keeps the spilled runs and the buffered records.
    pub(super) fn save(&mut self, out: &mut super::stage_bench::Arrays) -> io::Result<()> {
        let lens: Vec<u64> = self.runs.iter().map(|&(_, len)| len as u64).collect();
        out.aside("run-lens", &lens)?;
        for (at, (file, _)) in self.runs.iter_mut().enumerate() {
            let mut run = Vec::new();
            file.seek(SeekFrom::Start(0))?;
            file.read_to_end(&mut run)?;
            out.aside(&format!("run-{at}"), &run)?;
        }
        out.aside("buffered", &self.records[..self.filled])
    }

    /// The runs [`Self::save`] kept: each in a temporary file of its own, the buffered records in
    /// memory.
    pub(super) fn load(&mut self, from: &super::stage_bench::Arrays) -> io::Result<()> {
        for (at, len) in from.get::<u64>("run-lens")?.into_iter().enumerate() {
            let mut file = self.directory.open_temp_file()?;
            file.write_all(&from.get::<u8>(&format!("run-{at}"))?)?;
            self.runs.push((file, len as usize));
        }
        self.records = from.get("buffered")?;
        self.filled = self.records.len();
        Ok(())
    }
}

/// One sorted input of the merge.
enum Source {
    Run {
        file: TempFilePtr,
        /// Bytes of the file past the ones read into `buffer`.
        unread: usize,
        /// Whole records, read from the file at once.
        buffer: Vec<u8>,
        /// Where the source's record starts in `buffer`.
        at: usize,
    },
    Memory {
        records: Vec<u8>,
        order: Vec<u32>,
        /// Position in `order` of the source's record.
        next: usize,
    },
}

impl Source {
    /// Makes the source's record readable. Returns whether it has one left.
    fn load(&mut self, record_len: usize) -> io::Result<bool> {
        match self {
            Source::Run {
                file,
                unread,
                buffer,
                at,
            } => {
                if *at == buffer.len() {
                    let whole = (RUN_READ_BYTES / record_len).max(1) * record_len;
                    buffer.resize(whole.min(*unread), 0);
                    file.read_exact(buffer)?;
                    *unread -= buffer.len();
                    *at = 0;
                }
                Ok(*at < buffer.len())
            }
            Source::Memory { order, next, .. } => Ok(*next < order.len()),
        }
    }

    /// The source's record, once [`Self::load`] found one.
    fn record(&self, record_len: usize) -> &[u8] {
        match self {
            Source::Run { buffer, at, .. } => &buffer[*at..*at + record_len],
            Source::Memory {
                records,
                order,
                next,
            } => &records[order[*next] as usize * record_len..][..record_len],
        }
    }

    /// Appends the source's records of `cluster`, the cluster of its record, to `out`: as many as
    /// are in memory, and at most [`RUN_READ_BYTES`] of them.
    fn take_cluster(&mut self, cluster: u32, record_len: usize, out: &mut Vec<u8>) {
        let is_next = |record: &[u8]| RecordHeader::read(record).cluster == cluster;
        match self {
            Source::Run { buffer, at, .. } => {
                let records = buffer[*at..].chunks_exact(record_len);
                let taken = records.take_while(|record| is_next(record)).count() * record_len;
                out.extend_from_slice(&buffer[*at..*at + taken]);
                *at += taken;
            }
            Source::Memory {
                records,
                order,
                next,
            } => {
                let most = (RUN_READ_BYTES / record_len).max(1);
                let record = |&at: &u32| &records[at as usize * record_len..][..record_len];
                let records = order[*next..].iter().take(most).map(record);
                for record in records.take_while(|record| is_next(record)) {
                    out.extend_from_slice(record);
                    *next += 1;
                }
            }
        }
    }
}

/// The k-way merge of sorted runs, handed out a cluster at a time.
pub(super) struct MergedRecords {
    record_len: usize,
    sources: Vec<Source>,
    /// The key of each source's record, smallest first; an exhausted source has none.
    heap: BinaryHeap<Reverse<(u64, usize)>>,
}

impl MergedRecords {
    /// Appends records of `cluster` to `out` while it is the next cluster: some of one source's,
    /// in document order. Returns whether there were any. The records of a cluster are out of the
    /// merge once there are none, each source's in order but the sources' not merged.
    pub(super) fn take_some(&mut self, cluster: u32, out: &mut Vec<u8>) -> io::Result<bool> {
        let Some(mut smallest) = self.heap.peek_mut() else {
            return Ok(false);
        };
        let Reverse((next, at)) = *smallest;
        if (next >> 32) as u32 != cluster {
            return Ok(false);
        }
        let source = &mut self.sources[at];
        source.take_cluster(cluster, self.record_len, out);
        if source.load(self.record_len)? {
            smallest.0 .0 = key(source.record(self.record_len));
        } else {
            PeekMut::pop(smallest);
        }
        Ok(true)
    }

    /// The cluster and document of the next record, which stays in the merge.
    pub(super) fn peek(&self) -> Option<(u32, DocId)> {
        let next = self.heap.peek();
        next.map(|Reverse((key, _))| ((key >> 32) as u32, *key as DocId))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::RamDirectory;

    /// Records come back from the merge a cluster at a time, each once with its bytes, whether
    /// they stayed in memory or were spilled across many runs, however they were appended. Every
    /// run is full.
    #[test]
    fn merge_yields_every_record_by_cluster() -> io::Result<()> {
        const RECORD_LEN: usize = RECORD_HEADER + 3;
        let records: Vec<(RecordHeader, [u8; 3])> = (0..500u32)
            .map(|i| {
                let header = RecordHeader {
                    cluster: i * 7_919 % 13,
                    doc: i * 104_729 % 1_009,
                    primary: i % 3 == 0,
                };
                (header, [i as u8, (i >> 8) as u8, 0xA5])
            })
            .collect();
        let mut expected = records.clone();
        expected.sort_by_key(|(header, _)| (header.cluster, header.doc));
        let read = |record: &[u8]| {
            let payload = <[u8; 3]>::try_from(&record[RECORD_HEADER..]).unwrap();
            (RecordHeader::read(record), payload)
        };
        let directory = RamDirectory::default();
        for (capacity, chunk, runs) in [(1_000, 64, 0), (37, 5, 13), (30, 64, 16), (1, 1, 499)] {
            let mut buffer = RecordRuns::new(&directory, RECORD_LEN, capacity);
            for mut group in records.chunks(chunk) {
                while !group.is_empty() {
                    let region = buffer.append(group.len())?;
                    let (fits, rest) = group.split_at(region.len() / RECORD_LEN);
                    for ((header, payload), record) in
                        fits.iter().zip(region.chunks_exact_mut(RECORD_LEN))
                    {
                        header.write(record);
                        record[RECORD_HEADER..].copy_from_slice(payload);
                    }
                    group = rest;
                }
            }
            assert_eq!(buffer.runs.len(), runs, "capacity {capacity}");
            let mut merged = buffer.into_merged()?;
            let mut actual = Vec::new();
            for cluster in 0..13 {
                assert_eq!(merged.peek().map(|(next, _)| next), Some(cluster));
                let mut taken = Vec::new();
                while merged.take_some(cluster, &mut taken)? {}
                let first = actual.len();
                let records = taken.as_chunks::<RECORD_LEN>().0;
                actual.extend(records.iter().map(|record| read(record)));
                assert!(actual[first..]
                    .iter()
                    .all(|(row, _)| row.cluster == cluster));
                actual[first..].sort_by_key(|(header, _)| header.doc);
            }
            assert_eq!(merged.peek(), None);
            assert_eq!(actual, expected, "capacity {capacity}");
        }
        Ok(())
    }
}
