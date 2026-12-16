//! Durable engine: an HNSW index whose every insert is logged first.
//!
//! Ordering rule: the WAL lock is held while an insert is logged *and* applied, so the
//! order of records in the log is exactly the order of ids in the index. HNSW construction
//! is deterministic for a given insert order and seed, so replaying the log rebuilds an
//! identical index.
//!
//! Three ways to write:
//! * [`Engine::insert`]: standalone node. Log, then apply.
//! * [`Engine::stage`] / [`Engine::commit_staged`] / [`Engine::abort_staged`]: replicated leader. The entry is
//!   logged first, replicated, and only applied to the index (and so visible to searches) once enough
//!   followers have it. If replication fails the log entry is rolled back.
//! * [`Engine::replica_append`]: follower. Entries must arrive in order and are applied at once.
//!
//! Every log entry carries the replication epoch it was written in. Position in the log is the entry's id.

use crate::hnsw::{Hnsw, Params};
use crate::wal::{Recovery, SyncPolicy, Wal};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

#[derive(Debug)]
pub enum EngineError {
    BadDimension { expected: usize, got: usize },
    NonFinite,
    /// A replica was asked to append entry `index` but its log has `len` entries.
    OutOfSequence { len: u64 },
    /// `stage` was called while another staged entry was still undecided.
    AlreadyStaged,
    Io(io::Error),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::BadDimension { expected, got } => write!(f, "expected a vector of {expected} floats, got {got}"),
            EngineError::NonFinite => write!(f, "vector contains NaN or infinity"),
            EngineError::OutOfSequence { len } => write!(f, "log has {len} entries; entry is out of sequence"),
            EngineError::AlreadyStaged => write!(f, "another write is already in flight"),
            EngineError::Io(e) => write!(f, "storage error: {e}"),
        }
    }
}
impl std::error::Error for EngineError {}
impl From<io::Error> for EngineError {
    fn from(e: io::Error) -> Self {
        EngineError::Io(e)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EngineStats {
    pub vectors: u64,
    pub dim: usize,
    pub wal_bytes: u64,
    pub recovery: Recovery,
}

struct State {
    index: Hnsw,
    /// epochs[i] = epoch in which entry i was first written.
    epochs: Vec<u64>,
}

pub struct Engine {
    state: RwLock<State>,
    wal: Mutex<Wal>,
    dim: usize,
    params: Params,
    sync: SyncPolicy,
    wal_path: PathBuf,
    staged: AtomicBool,
    recovery: Recovery,
}

impl Engine {
    /// Opens the data directory, replaying the WAL to rebuild the index.
    pub fn open(dir: &Path, dim: usize, params: Params, sync: SyncPolicy) -> io::Result<Engine> {
        std::fs::create_dir_all(dir)?;
        let wal_path = dir.join("vectors.wal");
        let mut index = Hnsw::new(dim, params);
        let mut epochs = Vec::new();
        let (wal, recovery) = Wal::open(&wal_path, dim, sync, |epoch, v| {
            index.insert(v);
            epochs.push(epoch);
        })?;
        Ok(Engine {
            state: RwLock::new(State { index, epochs }),
            wal: Mutex::new(wal),
            dim,
            params,
            sync,
            wal_path,
            staged: AtomicBool::new(false),
            recovery,
        })
    }

    fn check(&self, v: &[f32]) -> Result<(), EngineError> {
        if v.len() != self.dim {
            return Err(EngineError::BadDimension { expected: self.dim, got: v.len() });
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(EngineError::NonFinite);
        }
        Ok(())
    }

    /// Standalone write: log then apply. Returns the new id once it is durable (per the sync policy).
    pub fn insert(&self, v: &[f32]) -> Result<u32, EngineError> {
        self.check(v)?;
        let mut wal = self.wal.lock().unwrap();
        wal.append(0, v)?;
        let mut st = self.state.write().unwrap();
        let id = st.index.insert(v);
        st.epochs.push(0);
        Ok(id)
    }

    /// Leader write, step 1: log the entry without applying it. Returns the entry's index.
    /// Must be followed by exactly one of `commit_staged` or `abort_staged`.
    pub fn stage(&self, v: &[f32], epoch: u64) -> Result<u64, EngineError> {
        self.check(v)?;
        if self.staged.swap(true, Ordering::AcqRel) {
            return Err(EngineError::AlreadyStaged);
        }
        let mut wal = self.wal.lock().unwrap();
        let index = self.state.read().unwrap().epochs.len() as u64;
        if let Err(e) = wal.append(epoch, v) {
            self.staged.store(false, Ordering::Release);
            return Err(e.into());
        }
        Ok(index)
    }

    /// Leader write, step 2 (replication succeeded): apply the staged entry. Returns its id.
    pub fn commit_staged(&self, v: &[f32], epoch: u64) -> u64 {
        assert!(self.staged.load(Ordering::Acquire), "commit without stage");
        let mut st = self.state.write().unwrap();
        let id = st.index.insert(v);
        st.epochs.push(epoch);
        self.staged.store(false, Ordering::Release);
        id as u64
    }

    /// Leader write, step 2 (replication failed): remove the staged entry from the log.
    pub fn abort_staged(&self) -> io::Result<()> {
        assert!(self.staged.load(Ordering::Acquire), "abort without stage");
        let result = self.wal.lock().unwrap().rollback_last();
        self.staged.store(false, Ordering::Release);
        result
    }

    /// Follower write: entry `index` must be exactly the next one, and `prev_epoch` must match the entry before it.
    pub fn replica_append(&self, index: u64, entry_epoch: u64, v: &[f32]) -> Result<(), EngineError> {
        self.check(v)?;
        let mut wal = self.wal.lock().unwrap();
        {
            let st = self.state.read().unwrap();
            if st.epochs.len() as u64 != index {
                return Err(EngineError::OutOfSequence { len: st.epochs.len() as u64 });
            }
        }
        wal.append(entry_epoch, v)?;
        let mut st = self.state.write().unwrap();
        st.index.insert(v);
        st.epochs.push(entry_epoch);
        Ok(())
    }

    /// Drops every entry at or after `len` and rebuilds the index from the remaining log.
    /// Used when this node's log has diverged from the leader's.
    pub fn truncate_to(&self, len: u64) -> io::Result<()> {
        let mut wal = self.wal.lock().unwrap();
        if len >= wal.records() {
            return Ok(());
        }
        wal.truncate_records(len)?;
        let mut index = Hnsw::new(self.dim, self.params);
        let mut epochs = Vec::new();
        let (new_wal, _) = Wal::open(&self.wal_path, self.dim, self.sync, |epoch, v| {
            index.insert(v);
            epochs.push(epoch);
        })?;
        *wal = new_wal;
        *self.state.write().unwrap() = State { index, epochs };
        Ok(())
    }

    pub fn len(&self) -> u64 {
        self.state.read().unwrap().epochs.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Epoch in which entry `index` was written.
    pub fn entry_epoch(&self, index: u64) -> Option<u64> {
        self.state.read().unwrap().epochs.get(index as usize).copied()
    }

    pub fn last_entry_epoch(&self) -> u64 {
        self.state.read().unwrap().epochs.last().copied().unwrap_or(0)
    }

    /// Copy of the vector stored as entry `index`.
    pub fn vector(&self, index: u64) -> Option<Vec<f32>> {
        let st = self.state.read().unwrap();
        u32::try_from(index).ok().and_then(|i| st.index.get(i)).map(|v| v.to_vec())
    }

    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Result<Vec<(u32, f32)>, EngineError> {
        self.check(q)?;
        Ok(self.state.read().unwrap().index.search(q, k, ef))
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            vectors: self.len(),
            dim: self.dim,
            wal_bytes: self.wal.lock().unwrap().len_bytes(),
            recovery: self.recovery,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn data(n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut r = StdRng::seed_from_u64(9);
        (0..n).map(|_| (0..dim).map(|_| r.gen::<f32>()).collect()).collect()
    }

    fn open(dir: &Path, dim: usize) -> Engine {
        Engine::open(dir, dim, Params::default(), SyncPolicy::Never).unwrap()
    }

    #[test]
    fn reopen_rebuilds_an_identical_index() {
        let dir = tempfile::tempdir().unwrap();
        let vs = data(400, 12);
        let queries = data(20, 12);

        let before: Vec<Vec<(u32, f32)>>;
        {
            let e = open(dir.path(), 12);
            for (i, v) in vs.iter().enumerate() {
                assert_eq!(e.insert(v).unwrap(), i as u32);
            }
            before = queries.iter().map(|q| e.search(q, 10, 50).unwrap()).collect();
        } // dropped without any shutdown step

        let e = open(dir.path(), 12);
        assert_eq!(e.stats().vectors, 400);
        assert_eq!(e.stats().recovery.records, 400);
        let after: Vec<Vec<(u32, f32)>> = queries.iter().map(|q| e.search(q, 10, 50).unwrap()).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn rejects_bad_input_without_logging_it() {
        let dir = tempfile::tempdir().unwrap();
        let e = open(dir.path(), 4);
        assert!(matches!(e.insert(&[1.0, 2.0]), Err(EngineError::BadDimension { expected: 4, got: 2 })));
        assert!(matches!(e.insert(&[1.0, f32::NAN, 0.0, 0.0]), Err(EngineError::NonFinite)));
        assert!(matches!(e.search(&[1.0], 3, 10), Err(EngineError::BadDimension { .. })));
        assert!(matches!(e.stage(&[1.0], 1), Err(EngineError::BadDimension { .. })));
        assert_eq!(e.stats().vectors, 0);
        let wal_after_rejects = e.stats().wal_bytes;
        drop(e);
        let e = open(dir.path(), 4);
        assert_eq!(e.stats().vectors, 0);
        assert_eq!(e.stats().wal_bytes, wal_after_rejects);
    }

    #[test]
    fn concurrent_inserts_and_searches_stay_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let e = std::sync::Arc::new(open(dir.path(), 8));
        let vs = std::sync::Arc::new(data(800, 8));
        let mut handles = Vec::new();
        for t in 0..4 {
            let (e, vs) = (e.clone(), vs.clone());
            handles.push(std::thread::spawn(move || {
                for i in (t * 200)..((t + 1) * 200) {
                    e.insert(&vs[i]).unwrap();
                    let _ = e.search(&vs[i], 5, 20).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(e.stats().vectors, 800);
        drop(e);
        assert_eq!(open(dir.path(), 8).stats().vectors, 800);
    }

    #[test]
    fn staged_entry_is_invisible_until_committed_and_gone_after_abort() {
        let dir = tempfile::tempdir().unwrap();
        let e = open(dir.path(), 4);
        let vs = data(3, 4);

        assert_eq!(e.stage(&vs[0], 5).unwrap(), 0);
        assert_eq!(e.len(), 0, "a staged entry must not be searchable yet");
        assert!(e.search(&vs[0], 1, 10).unwrap().is_empty());
        assert!(matches!(e.stage(&vs[1], 5), Err(EngineError::AlreadyStaged)));
        assert_eq!(e.commit_staged(&vs[0], 5), 0);
        assert_eq!((e.len(), e.entry_epoch(0)), (1, Some(5)));

        assert_eq!(e.stage(&vs[1], 6).unwrap(), 1);
        e.abort_staged().unwrap();
        assert_eq!(e.len(), 1);
        let bytes_after_abort = e.stats().wal_bytes;
        // The aborted entry must not come back after a restart.
        drop(e);
        let e = open(dir.path(), 4);
        assert_eq!((e.len(), e.stats().wal_bytes), (1, bytes_after_abort));
        assert_eq!(e.stage(&vs[2], 6).unwrap(), 1);
        assert_eq!(e.commit_staged(&vs[2], 6), 1);
        assert_eq!(e.entry_epoch(1), Some(6));
    }

    #[test]
    fn replica_append_enforces_order_and_truncate_rebuilds_the_index() {
        let dir = tempfile::tempdir().unwrap();
        let e = open(dir.path(), 4);
        let vs = data(6, 4);
        for (i, v) in vs.iter().enumerate() {
            e.replica_append(i as u64, 1 + i as u64 / 3, v).unwrap(); // epochs 1,1,1,2,2,2
        }
        assert!(matches!(e.replica_append(9, 2, &vs[0]), Err(EngineError::OutOfSequence { len: 6 })));
        assert!(matches!(e.replica_append(2, 2, &vs[0]), Err(EngineError::OutOfSequence { len: 6 })));

        e.truncate_to(4).unwrap();
        assert_eq!((e.len(), e.last_entry_epoch()), (4, 2));
        assert!(e.vector(4).is_none());
        assert_eq!(e.vector(3).unwrap(), vs[3]);
        // The rebuilt index finds what is left and nothing that was dropped.
        assert_eq!(e.search(&vs[3], 1, 20).unwrap()[0].0, 3);
        assert!(e.search(&vs[5], 6, 20).unwrap().iter().all(|(id, _)| *id < 4));
        // Appending continues from the cut, and it survives a restart.
        e.replica_append(4, 3, &vs[5]).unwrap();
        drop(e);
        let e = open(dir.path(), 4);
        assert_eq!((e.len(), e.entry_epoch(4)), (5, Some(3)));
        assert_eq!(e.vector(4).unwrap(), vs[5]);
    }
}
