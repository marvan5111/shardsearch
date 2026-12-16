//! gRPC front end for the engine.

use crate::engine::{Engine, EngineError};
use crate::replication::Replication;
use std::sync::Arc;
use tonic::{Request, Response, Status};

pub mod pb {
    tonic::include_proto!("shardsearch.v1");
}

use pb::vector_service_server::VectorService;
pub use pb::vector_service_server::VectorServiceServer;

pub struct VectorSvc {
    engine: Arc<Engine>,
    default_ef: usize,
    repl: Option<Arc<Replication>>,
}

impl VectorSvc {
    /// A standalone node: writes are logged locally and nothing is replicated.
    pub fn new(engine: Arc<Engine>, default_ef: usize) -> Self {
        VectorSvc { engine, default_ef, repl: None }
    }

    /// A replicated node: client requests are served only while it is the leader.
    pub fn replicated(engine: Arc<Engine>, default_ef: usize, repl: Arc<Replication>) -> Self {
        VectorSvc { engine, default_ef, repl: Some(repl) }
    }
}

fn to_status(e: EngineError) -> Status {
    match e {
        EngineError::BadDimension { .. } | EngineError::NonFinite => Status::invalid_argument(e.to_string()),
        EngineError::OutOfSequence { .. } | EngineError::AlreadyStaged | EngineError::Io(_) => Status::internal(e.to_string()),
    }
}

#[tonic::async_trait]
impl VectorService for VectorSvc {
    async fn insert(&self, req: Request<pb::InsertRequest>) -> Result<Response<pb::InsertResponse>, Status> {
        let v = req.into_inner().vector;
        if let Some(repl) = &self.repl {
            let id = repl.leader_insert(v).await?;
            return Ok(Response::new(pb::InsertResponse { id }));
        }
        let engine = self.engine.clone();
        // fsync and index updates block, so keep them off the async worker threads.
        let id = tokio::task::spawn_blocking(move || engine.insert(&v))
            .await
            .map_err(|e| Status::internal(format!("insert task failed: {e}")))?
            .map_err(to_status)?;
        Ok(Response::new(pb::InsertResponse { id: id as u64 }))
    }

    async fn search(&self, req: Request<pb::SearchRequest>) -> Result<Response<pb::SearchResponse>, Status> {
        let r = req.into_inner();
        if r.k == 0 {
            return Err(Status::invalid_argument("k must be at least 1"));
        }
        if let Some(repl) = &self.repl {
            repl.require_leader()?;
        }
        let ef = if r.ef == 0 { self.default_ef } else { r.ef as usize };
        let engine = self.engine.clone();
        let hits = tokio::task::spawn_blocking(move || engine.search(&r.vector, r.k as usize, ef))
            .await
            .map_err(|e| Status::internal(format!("search task failed: {e}")))?
            .map_err(to_status)?;
        let neighbors = hits.into_iter().map(|(id, distance)| pb::Neighbor { id: id as u64, distance }).collect();
        Ok(Response::new(pb::SearchResponse { neighbors, shards_failed: 0 }))
    }

    async fn stats(&self, _: Request<pb::StatsRequest>) -> Result<Response<pb::StatsResponse>, Status> {
        let s = self.engine.stats();
        Ok(Response::new(pb::StatsResponse {
            vectors: s.vectors,
            dim: s.dim as u32,
            wal_bytes: s.wal_bytes,
            recovered_records: s.recovery.records,
            truncated_bytes: s.recovery.truncated_bytes,
            shards_total: 1,
            shards_up: 1,
        }))
    }
}
