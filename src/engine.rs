//! Durable engine: an HNSW index whose every insert is logged first.
//!
//! Ordering rule: the WAL lock is held while an insert is logged *and* applied, so the
//! order of records in the log is exactly the order of ids in the index. HNSW construction
//! is deterministic for a given insert order and seed, so replaying the log rebuilds an
//! identical index.

use crate::hnsw::{Hnsw, Params};
use crate::wal::{Recovery, SyncPolicy, Wal};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::{Mutex, RwLock};

#[derive(Debug)]
pub enum EngineError {
    BadDimension { expected: usize, got: usize },
    NonFinite,
    Io(io::Error),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::BadDimension { expected, got } => write!(f, "expected a vector of {expected} floats, got {got}"),
            EngineError::NonFinite => write!(f, "vector contains NaN or infinity"),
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

pub struct Engine {
    index: RwLock<Hnsw>,
    wal: Mutex<Wal>,
    dim: usize,
    recovery: Recovery,
}

impl Engine {
    /// Opens the data directory, replaying the WAL to rebuild the index.
    pub fn open(dir: &Path, dim: usize, params: Params, sync: SyncPolicy) -> io::Result<Engine> {
        std::fs::create_dir_all(dir)?;
        let mut index = Hnsw::new(dim, params);
        let (wal, recovery) = Wal::open(&dir.join("vectors.wal"), dim, sync, |v| {
            index.insert(v);
        })?;
        Ok(Engine { index: RwLock::new(index), wal: Mutex::new(wal), dim, recovery })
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

    /// Logs then indexes the vector. Returns its id once it is durable (per the sync policy).
    pub fn insert(&self, v: &[f32]) -> Result<u32, EngineError> {
        self.check(v)?;
        let mut wal = self.wal.lock().unwrap();
        wal.append(v)?;
        let id = self.index.write().unwrap().insert(v);
        Ok(id)
    }

    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Result<Vec<(u32, f32)>, EngineError> {
        self.check(q)?;
        Ok(self.index.read().unwrap().search(q, k, ef))
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            vectors: self.index.read().unwrap().len() as u64,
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

    #[test]
    fn reopen_rebuilds_an_identical_index() {
        let dir = tempfile::tempdir().unwrap();
        let vs = data(400, 12);
        let queries = data(20, 12);
        let params = Params::default();

        let before: Vec<Vec<(u32, f32)>>;
        {
            let e = Engine::open(dir.path(), 12, params, SyncPolicy::Never).unwrap();
            for (i, v) in vs.iter().enumerate() {
                assert_eq!(e.insert(v).unwrap(), i as u32);
            }
            before = queries.iter().map(|q| e.search(q, 10, 50).unwrap()).collect();
        } // dropped without any shutdown step

        let e = Engine::open(dir.path(), 12, params, SyncPolicy::Never).unwrap();
        assert_eq!(e.stats().vectors, 400);
        assert_eq!(e.stats().recovery.records, 400);
        let after: Vec<Vec<(u32, f32)>> = queries.iter().map(|q| e.search(q, 10, 50).unwrap()).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn rejects_bad_input_without_logging_it() {
        let dir = tempfile::tempdir().unwrap();
        let e = Engine::open(dir.path(), 4, Params::default(), SyncPolicy::Never).unwrap();
        assert!(matches!(e.insert(&[1.0, 2.0]), Err(EngineError::BadDimension { expected: 4, got: 2 })));
        assert!(matches!(e.insert(&[1.0, f32::NAN, 0.0, 0.0]), Err(EngineError::NonFinite)));
        assert!(matches!(e.search(&[1.0], 3, 10), Err(EngineError::BadDimension { .. })));
        assert_eq!(e.stats().vectors, 0);
        let wal_after_rejects = e.stats().wal_bytes;
        drop(e);
        let e = Engine::open(dir.path(), 4, Params::default(), SyncPolicy::Never).unwrap();
        assert_eq!(e.stats().vectors, 0);
        assert_eq!(e.stats().wal_bytes, wal_after_rejects);
    }

    #[test]
    fn concurrent_inserts_and_searches_stay_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let e = std::sync::Arc::new(Engine::open(dir.path(), 8, Params::default(), SyncPolicy::Never).unwrap());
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
        let e = Engine::open(dir.path(), 8, Params::default(), SyncPolicy::Never).unwrap();
        assert_eq!(e.stats().vectors, 800);
    }
}
