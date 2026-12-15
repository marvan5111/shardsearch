//! ShardSearch: a distributed vector search engine.
//! Milestone 1: single-node HNSW index with exact-search ground truth.

pub mod brute;
pub mod distance;
pub mod hnsw;

pub use hnsw::{Hnsw, Params};
