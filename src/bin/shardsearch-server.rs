//! ShardSearch node: a durable HNSW index behind gRPC.
//!
//! cargo run --release --bin shardsearch-server -- --dir ./data --dim 128 --addr 127.0.0.1:50051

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
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let val = argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", argv[i])).clone();
        match argv[i].as_str() {
            "--dir" => a.dir = PathBuf::from(val),
            "--dim" => a.dim = val.parse().expect("--dim"),
            "--addr" => a.addr = val.parse().expect("--addr"),
            "--m" => a.m = val.parse().expect("--m"),
            "--efc" => a.efc = val.parse().expect("--efc"),
            "--ef" => a.ef = val.parse().expect("--ef"),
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
    tonic::transport::Server::builder()
        .add_service(VectorServiceServer::new(VectorSvc::new(engine, a.ef)))
        .serve(a.addr)
        .await?;
    Ok(())
}
