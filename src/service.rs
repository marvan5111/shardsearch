//! gRPC front end for the engine.

use crate::engine::{Engine, EngineError};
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
}

impl VectorSvc {
    pub fn new(engine: Arc<Engine>, default_ef: usize) -> Self {
        VectorSvc { engine, default_ef }
    }
}

fn to_status(e: EngineError) -> Status {
    match e {
        EngineError::BadDimension { .. } | EngineError::NonFinite => Status::invalid_argument(e.to_string()),
        EngineError::Io(_) => Status::internal(e.to_string()),
    }
}

#[tonic::async_trait]
impl VectorService for VectorSvc {
    async fn insert(&self, req: Request<pb::InsertRequest>) -> Result<Response<pb::InsertResponse>, Status> {
        let v = req.into_inner().vector;
        let engine = self.engine.clone();
        // fsync and index updates block, so keep them off the async worker threads.
        let id = tokio::task::spawn_blocking(move || engine.insert(&v))
            .await
            .map_err(|e| Status::internal(format!("insert task failed: {e}")))?
            .map_err(to_status)?;
        Ok(Response::new(pb::InsertResponse { id }))
    }

    async fn search(&self, req: Request<pb::SearchRequest>) -> Result<Response<pb::SearchResponse>, Status> {
        let r = req.into_inner();
        if r.k == 0 {
            return Err(Status::invalid_argument("k must be at least 1"));
        }
        let ef = if r.ef == 0 { self.default_ef } else { r.ef as usize };
        let engine = self.engine.clone();
        let hits = tokio::task::spawn_blocking(move || engine.search(&r.vector, r.k as usize, ef))
            .await
            .map_err(|e| Status::internal(format!("search task failed: {e}")))?
            .map_err(to_status)?;
        let neighbors = hits.into_iter().map(|(id, distance)| pb::Neighbor { id, distance }).collect();
        Ok(Response::new(pb::SearchResponse { neighbors }))
    }

    async fn stats(&self, _: Request<pb::StatsRequest>) -> Result<Response<pb::StatsResponse>, Status> {
        let s = self.engine.stats();
        Ok(Response::new(pb::StatsResponse {
            vectors: s.vectors,
            dim: s.dim as u32,
            wal_bytes: s.wal_bytes,
            recovered_records: s.recovery.records,
            truncated_bytes: s.recovery.truncated_bytes,
        }))
    }
}
