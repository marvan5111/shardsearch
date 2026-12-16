//! Sharding router and cluster coordinator in front of several ShardSearch nodes.
//!
//! Standalone nodes, one group each:
//!   shardsearch-router --addr 127.0.0.1:50100 --shards http://127.0.0.1:50101,http://127.0.0.1:50102
//! Replicated groups: replicas of one group are joined with '+', groups with ',':
//!   shardsearch-router --shards http://127.0.0.1:50101+http://127.0.0.1:50102,http://127.0.0.1:50103+http://127.0.0.1:50104
//! Options: --allow-partial, --timeout-ms 2000, --failover-wait-ms 8000, --tick-ms 200

use shardsearch::router::{Router, RouterConfig};
use shardsearch::service::VectorServiceServer;
use std::time::Duration;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut addr: std::net::SocketAddr = "127.0.0.1:50100".parse()?;
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut cfg = RouterConfig::default();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        if argv[i] == "--allow-partial" {
            cfg.allow_partial = true;
            i += 1;
            continue;
        }
        let flag = argv[i].as_str();
        let val = argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {flag}")).clone();
        match flag {
            "--addr" => addr = val.parse()?,
            "--shards" => {
                groups = val
                    .split(',')
                    .map(|g| g.split('+').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect::<Vec<_>>())
                    .filter(|g| !g.is_empty())
                    .collect()
            }
            "--timeout-ms" => cfg.timeout = Duration::from_millis(val.parse()?),
            "--failover-wait-ms" => cfg.failover_wait = Duration::from_millis(val.parse()?),
            "--tick-ms" => cfg.tick = Duration::from_millis(val.parse()?),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    if groups.is_empty() {
        eprintln!("--shards is required, e.g. --shards http://127.0.0.1:50101,http://127.0.0.1:50102");
        std::process::exit(2);
    }
    let router = Router::new(&groups, cfg)?;
    router.start_coordinator();
    let replicas: usize = groups.iter().map(|g| g.len()).sum();
    eprintln!(
        "router over {} group(s) / {replicas} node(s), timeout {:?}, partial results {}; listening on {addr}",
        router.shard_count(),
        cfg.timeout,
        if cfg.allow_partial { "allowed" } else { "not allowed" }
    );
    tonic::transport::Server::builder().add_service(VectorServiceServer::from_arc(router)).serve(addr).await?;
    Ok(())
}
