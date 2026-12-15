//! ShardSearch: a distributed vector search engine.
//! Milestone 1: single-node HNSW index with exact-search ground truth.
//! Milestone 2: write-ahead log, crash recovery and a gRPC API.

pub mod brute;
pub mod distance;
pub mod engine;
pub mod hnsw;
pub mod service;
pub mod wal;

pub use engine::{Engine, EngineError};
pub use hnsw::{Hnsw, Params};
pub use wal::SyncPolicy;
