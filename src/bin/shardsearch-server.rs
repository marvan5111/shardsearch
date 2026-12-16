//! ShardSearch node: a durable HNSW index behind gRPC.
//!
//! cargo run --release --bin shardsearch-server -- --dir ./data --dim 128 --addr 127.0.0.1:50051

use shardsearch::replication::Replication;
use shardsearch::service::pb::replica_service_server::ReplicaServiceServer;
use shardsearch::service::{VectorServiceServer, VectorSvc};
use shardsearch::{Engine, Params, SyncPolicy};
use std::path::PathBuf;
use std::sync::Arc;

struct Args {
    dir: PathBuf,
    dim: usize,
    addr: std::net::SocketAddr,
    m: usize,
    efc: usize,
    ef: usize,
    sync: SyncPolicy,
    replicated: bool,
    min_sync: usize,
    repl_timeout_ms: u64,
}

fn parse_args() -> Args {
    let mut a = Args {
        dir: PathBuf::from("./data"),
        dim: 128,
        addr: "127.0.0.1:50051".parse().unwrap(),
        m: 16,
        efc: 200,
        ef: 64,
        sync: SyncPolicy::Always,
        replicated: false,
        min_sync: 1,
        repl_timeout_ms: 1000,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        if argv[i] == "--replicated" {
            a.replicated = true;
            i += 1;
            continue;
        }
        let val = argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", argv[i])).clone();
        match argv[i].as_str() {
            "--dir" => a.dir = PathBuf::from(val),
            "--dim" => a.dim = val.parse().expect("--dim"),
            "--addr" => a.addr = val.parse().expect("--addr"),
            "--m" => a.m = val.parse().expect("--m"),
            "--efc" => a.efc = val.parse().expect("--efc"),
            "--ef" => a.ef = val.parse().expect("--ef"),
            "--min-sync" => a.min_sync = val.parse().expect("--min-sync"),
            "--repl-timeout-ms" => a.repl_timeout_ms = val.parse().expect("--repl-timeout-ms"),
            "--sync" => {
                a.sync = match val.as_str() {
                    "always" => SyncPolicy::Always,
                    "never" => SyncPolicy::Never,
                    other => panic!("--sync must be 'always' or 'never', got {other}"),
                }
            }
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args();
    let started = std::time::Instant::now();
    let params = Params { m: a.m, ef_construction: a.efc, seed: 42 };
    let engine = Arc::new(Engine::open(&a.dir, a.dim, params, a.sync)?);
    let s = engine.stats();
    eprintln!(
        "recovered {} records in {:.2}s ({} bytes of torn or corrupt tail dropped); {} vectors, dim {}",
        s.recovery.records,
        started.elapsed().as_secs_f64(),
        s.recovery.truncated_bytes,
        s.vectors,
        s.dim
    );
    eprintln!("sync policy: {:?}; listening on {}", a.sync, a.addr);
    let mut builder = tonic::transport::Server::builder();
    if a.replicated {
        let repl = Replication::open(engine.clone(), &a.dir, a.min_sync, std::time::Duration::from_millis(a.repl_timeout_ms))?;
        eprintln!("replicated node, starts unassigned until the router assigns a role; min-sync {}", a.min_sync);
        builder
            .add_service(VectorServiceServer::new(VectorSvc::replicated(engine, a.ef, repl.clone())))
            .add_service(ReplicaServiceServer::from_arc(repl))
            .serve(a.addr)
            .await?;
    } else {
        builder.add_service(VectorServiceServer::new(VectorSvc::new(engine, a.ef))).serve(a.addr).await?;
    }
    Ok(())
}
