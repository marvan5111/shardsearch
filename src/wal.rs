//! Write-ahead log for vector inserts.
//!
//! File layout:
//! ```text
//! header : "SSWAL002" (8 bytes) | dim (u32 LE)
//! record : payload_len (u32 LE) | crc32(payload) (u32 LE) | payload
//! payload: record_type (u8, 1 = insert) | epoch (u64 LE) | dim x f32 LE
//!
//! `epoch` is the replication epoch of the leader that first wrote the entry (0 on a standalone node).
//! Replicas compare it to find where two logs diverge.
//! ```
//!
//! Recovery replays records in order and stops at the first record that is short,
//! has an unexpected length, or fails its checksum. Everything from that point on is
//! truncated, so a crash in the middle of an append never leaves garbage in front of
//! later writes. A failed append rolls the file back for the same reason.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"SSWAL002";
const HEADER_LEN: u64 = 12;
const REC_INSERT: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncPolicy {
    /// fsync before every append returns: an acknowledged write survives a crash or power loss.
    Always,
    /// Never fsync (the OS flushes eventually). Survives a process crash, not power loss.
    Never,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recovery {
    /// Records successfully replayed.
    pub records: u64,
    /// Bytes dropped from the end of the log because they were torn or corrupt.
    pub truncated_bytes: u64,
}

pub struct Wal {
    file: File,
    path: PathBuf,
    dim: usize,
    sync: SyncPolicy,
    len: u64,
}

fn bad_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg.into())
}

/// Reads exactly `buf.len()` bytes. Ok(false) means the file ended first (clean EOF or torn tail).
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    match r.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

fn sync_dir(path: &Path) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

impl Wal {
    /// Opens (or creates) the log at `path`, calling `apply` for every valid record in order.
    pub fn open(path: &Path, dim: usize, sync: SyncPolicy, mut apply: impl FnMut(u64, &[f32])) -> io::Result<(Wal, Recovery)> {
        assert!(dim > 0);
        let mut file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
        let file_len = file.metadata()?.len();
        let mut rec = Recovery::default();

        if file_len < HEADER_LEN {
            // New file, or a crash while the header was being written: nothing durable yet.
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            let mut header = Vec::with_capacity(HEADER_LEN as usize);
            header.extend_from_slice(MAGIC);
            header.extend_from_slice(&(dim as u32).to_le_bytes());
            file.write_all(&header)?;
            file.sync_all()?;
            sync_dir(path)?;
            let wal = Wal { file, path: path.to_path_buf(), dim, sync, len: HEADER_LEN };
            return Ok((wal, rec));
        }

        let mut reader = BufReader::new(file.try_clone()?);
        let mut header = [0u8; HEADER_LEN as usize];
        reader.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(bad_data(format!("{}: not a ShardSearch WAL (bad magic)", path.display())));
        }
        let file_dim = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        if file_dim != dim {
            return Err(bad_data(format!("{}: WAL dimension is {file_dim}, but {dim} was requested", path.display())));
        }

        let payload_len = 1 + 8 + dim * 4;
        let mut good_end = HEADER_LEN;
        let mut payload = vec![0u8; payload_len];
        let mut vec_buf = vec![0f32; dim];
        loop {
            let mut head = [0u8; 8];
            if !read_full(&mut reader, &mut head)? {
                break;
            }
            let len = u32::from_le_bytes(head[0..4].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(head[4..8].try_into().unwrap());
            if len != payload_len || !read_full(&mut reader, &mut payload)? {
                break;
            }
            if crc32fast::hash(&payload) != crc || payload[0] != REC_INSERT {
                break;
            }
            let epoch = u64::from_le_bytes(payload[1..9].try_into().unwrap());
            for (dst, src) in vec_buf.iter_mut().zip(payload[9..].chunks_exact(4)) {
                *dst = f32::from_le_bytes(src.try_into().unwrap());
            }
            apply(epoch, &vec_buf);
            rec.records += 1;
            good_end += 8 + payload_len as u64;
        }

        if good_end < file_len {
            rec.truncated_bytes = file_len - good_end;
            file.set_len(good_end)?;
            file.sync_all()?;
        }
        file.seek(SeekFrom::Start(good_end))?;
        Ok((Wal { file, path: path.to_path_buf(), dim, sync, len: good_end }, rec))
    }

    fn record_len(&self) -> u64 {
        (8 + 1 + 8 + self.dim * 4) as u64
    }

    /// Number of records currently in the log.
    pub fn records(&self) -> u64 {
        (self.len - HEADER_LEN) / self.record_len()
    }

    /// Appends one insert record. With `SyncPolicy::Always` it is durable when this returns.
    /// On error the log is rolled back to its previous length.
    pub fn append(&mut self, epoch: u64, v: &[f32]) -> io::Result<()> {
        assert_eq!(v.len(), self.dim, "dimension mismatch");
        let payload_len = 1 + 8 + self.dim * 4;
        let mut buf = Vec::with_capacity(8 + payload_len);
        buf.extend_from_slice(&(payload_len as u32).to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]); // crc placeholder
        buf.push(REC_INSERT);
        buf.extend_from_slice(&epoch.to_le_bytes());
        for f in v {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        let crc = crc32fast::hash(&buf[8..]);
        buf[4..8].copy_from_slice(&crc.to_le_bytes());

        let result = self.file.write_all(&buf).and_then(|_| match self.sync {
            SyncPolicy::Always => self.file.sync_data(),
            SyncPolicy::Never => Ok(()),
        });
        match result {
            Ok(()) => {
                self.len += buf.len() as u64;
                Ok(())
            }
            Err(e) => {
                // Remove any partial record so later appends are not hidden behind it.
                let _ = self.file.set_len(self.len);
                let _ = self.file.seek(SeekFrom::Start(self.len));
                Err(e)
            }
        }
    }

    /// Drops the log back to its first `n` records and makes that durable.
    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        let new_len = HEADER_LEN + n * self.record_len();
        assert!(new_len <= self.len, "cannot truncate to more records than exist");
        self.file.set_len(new_len)?;
        self.file.seek(SeekFrom::Start(new_len))?;
        if self.sync == SyncPolicy::Always {
            self.file.sync_all()?;
        }
        self.len = new_len;
        Ok(())
    }

    /// Removes the record appended last (used when replication of it failed).
    pub fn rollback_last(&mut self) -> io::Result<()> {
        let n = self.records();
        assert!(n > 0, "nothing to roll back");
        self.truncate_records(n - 1)
    }

    pub fn len_bytes(&self) -> u64 {
        self.len
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecs(n: usize, dim: usize) -> Vec<Vec<f32>> {
        (0..n).map(|i| (0..dim).map(|j| (i * 31 + j) as f32 * 0.5).collect()).collect()
    }

    fn write_all(path: &Path, dim: usize, data: &[Vec<f32>], sync: SyncPolicy) {
        let (mut w, _) = Wal::open(path, dim, sync, |_, _| {}).unwrap();
        for v in data {
            w.append(0, v).unwrap();
        }
    }

    fn replay(path: &Path, dim: usize) -> (Vec<Vec<f32>>, Recovery) {
        let mut got = Vec::new();
        let (_, rec) = Wal::open(path, dim, SyncPolicy::Never, |_, v| got.push(v.to_vec())).unwrap();
        (got, rec)
    }

    #[test]
    fn roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        let data = vecs(50, 6);
        write_all(&p, 6, &data, SyncPolicy::Always);
        let (got, rec) = replay(&p, 6);
        assert_eq!(got, data);
        assert_eq!(rec, Recovery { records: 50, truncated_bytes: 0 });
    }

    #[test]
    fn torn_tail_is_truncated_and_log_stays_usable() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        let data = vecs(5, 4);
        write_all(&p, 4, &data, SyncPolicy::Never);
        let full = std::fs::metadata(&p).unwrap().len();
        // Cut the last record in half, as a crash mid-write would.
        OpenOptions::new().write(true).open(&p).unwrap().set_len(full - 9).unwrap();

        let (got, rec) = replay(&p, 4);
        assert_eq!(got, data[..4].to_vec());
        assert_eq!(rec.records, 4);
        assert!(rec.truncated_bytes > 0);

        // Appending after recovery must produce a log that replays all 5 records again.
        let (mut w, _) = Wal::open(&p, 4, SyncPolicy::Never, |_, _| {}).unwrap();
        w.append(0, &data[4]).unwrap();
        drop(w);
        let (got, rec) = replay(&p, 4);
        assert_eq!(got, data);
        assert_eq!(rec.truncated_bytes, 0);
    }

    #[test]
    fn corrupt_record_stops_replay_there() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        let data = vecs(6, 4);
        write_all(&p, 4, &data, SyncPolicy::Never);
        let rec_len = 8 + 1 + 8 + 4 * 4;
        let mut bytes = std::fs::read(&p).unwrap();
        // Flip one bit inside record #3 (index 2).
        let off = HEADER_LEN as usize + 2 * rec_len + 12;
        bytes[off] ^= 0x01;
        std::fs::write(&p, bytes).unwrap();

        let (got, rec) = replay(&p, 4);
        assert_eq!(got, data[..2].to_vec());
        assert_eq!(rec.records, 2);
        assert_eq!(rec.truncated_bytes, 4 * rec_len as u64);
    }

    #[test]
    fn garbage_appended_after_valid_records_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        let data = vecs(3, 4);
        write_all(&p, 4, &data, SyncPolicy::Never);
        OpenOptions::new().append(true).open(&p).unwrap().write_all(&[0xAB; 37]).unwrap();
        let (got, rec) = replay(&p, 4);
        assert_eq!(got, data);
        assert_eq!(rec.truncated_bytes, 37);
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        write_all(&p, 4, &vecs(2, 4), SyncPolicy::Never);
        let err = Wal::open(&p, 8, SyncPolicy::Never, |_, _| {}).err().unwrap();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn wrong_magic_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        std::fs::write(&p, b"this is definitely not a wal file").unwrap();
        assert!(Wal::open(&p, 4, SyncPolicy::Never, |_, _| {}).is_err());
    }

    #[test]
    fn partial_header_is_reinitialised() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        std::fs::write(&p, b"SSWA").unwrap();
        let (got, rec) = replay(&p, 4);
        assert!(got.is_empty());
        assert_eq!(rec.records, 0);
        write_all(&p, 4, &vecs(2, 4), SyncPolicy::Never);
        assert_eq!(replay(&p, 4).0.len(), 2);
    }

    #[test]
    fn epochs_roundtrip_and_truncate_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        let data = vecs(6, 4);
        let (mut w, _) = Wal::open(&p, 4, SyncPolicy::Always, |_, _| {}).unwrap();
        for (i, v) in data.iter().enumerate() {
            w.append(1 + i as u64 / 2, v).unwrap(); // epochs 1,1,2,2,3,3
        }
        assert_eq!(w.records(), 6);
        w.rollback_last().unwrap();
        assert_eq!(w.records(), 5);
        w.truncate_records(3).unwrap();
        w.append(7, &data[3]).unwrap();
        drop(w);
        let mut got = Vec::new();
        let (_, rec) = Wal::open(&p, 4, SyncPolicy::Never, |e, v| got.push((e, v.to_vec()))).unwrap();
        assert_eq!(rec, Recovery { records: 4, truncated_bytes: 0 });
        let epochs: Vec<u64> = got.iter().map(|g| g.0).collect();
        assert_eq!(epochs, vec![1, 1, 2, 7]);
        assert_eq!(got[3].1, data[3]);
    }

    #[test]
    fn empty_log_reopens_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wal");
        write_all(&p, 4, &[], SyncPolicy::Never);
        let (got, rec) = replay(&p, 4);
        assert!(got.is_empty());
        assert_eq!(rec, Recovery::default());
    }
}
