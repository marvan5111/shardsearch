//! ShardSearch: a distributed vector search engine.
//! Milestone 1: single-node HNSW index with exact-search ground truth.
//! Milestone 2: write-ahead log, crash recovery and a gRPC API.
//! Milestone 3: sharding router with parallel fan-out and top-k merge.
//! Milestone 4: leader/follower replication with epoch fencing, log repair and router-driven failover.

pub mod brute;
pub mod datagen;
pub mod distance;
pub mod engine;
pub mod hnsw;
pub mod rag;
pub mod replication;
pub mod router;
pub mod service;
pub mod wal;

pub use engine::{Engine, EngineError};
pub use hnsw::{Hnsw, Params};
pub use wal::SyncPolicy;
