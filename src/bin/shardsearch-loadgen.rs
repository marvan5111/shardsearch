//! Load generator: measures insert and search latency and throughput over gRPC.
//!
//! cargo run --release --bin shardsearch-loadgen -- --addr http://127.0.0.1:50051 --dim 128 \
//!     --inserts 20000 --searches 20000 --concurrency 16

use rand::{rngs::StdRng, Rng, SeedableRng};
use shardsearch::service::pb::{vector_service_client::VectorServiceClient, InsertRequest, SearchRequest, StatsRequest};
use std::time::Instant;

struct Args {
    addr: String,
    dim: usize,
    inserts: usize,
    searches: usize,
    concurrency: usize,
    k: u32,
    ef: u32,
}

fn parse_args() -> Args {
    let mut a = Args { addr: "http://127.0.0.1:50051".into(), dim: 128, inserts: 10_000, searches: 10_000, concurrency: 16, k: 10, ef: 0 };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let val = argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", argv[i])).clone();
        match argv[i].as_str() {
            "--addr" => a.addr = val,
            "--dim" => a.dim = val.parse().expect("--dim"),
            "--inserts" => a.inserts = val.parse().expect("--inserts"),
            "--searches" => a.searches = val.parse().expect("--searches"),
            "--concurrency" => a.concurrency = val.parse().expect("--concurrency"),
            "--k" => a.k = val.parse().expect("--k"),
            "--ef" => a.ef = val.parse().expect("--ef"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
}

fn random_vec(r: &mut StdRng, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| r.gen::<f32>()).collect()
}

fn report(name: &str, mut lat_us: Vec<f64>, secs: f64) {
    lat_us.sort_by(|a, b| a.total_cmp(b));
    let p = |q: f64| lat_us[((lat_us.len() as f64 - 1.0) * q).round() as usize];
    println!("| {name} | {} | {:.0} | {:.0} | {:.0} | {:.0} |", lat_us.len(), lat_us.len() as f64 / secs, p(0.50), p(0.99), p(1.0));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = parse_args();
    let client = VectorServiceClient::connect(a.addr.clone()).await?;
    println!("server: {}, dim {}, concurrency {}", a.addr, a.dim, a.concurrency);
    println!("\n| phase | requests | per second | p50 (us) | p99 (us) | max (us) |\n|---|---|---|---|---|---|");

    for phase in ["insert", "search"] {
        let total = if phase == "insert" { a.inserts } else { a.searches };
        if total == 0 {
            continue;
        }
        let per_task = total / a.concurrency.max(1);
        let t = Instant::now();
        let mut tasks = Vec::new();
        for task in 0..a.concurrency {
            let mut c = client.clone();
            let (dim, k, ef) = (a.dim, a.k, a.ef);
            let is_insert = phase == "insert";
            tasks.push(tokio::spawn(async move {
                let mut r = StdRng::seed_from_u64(1000 + task as u64 + if is_insert { 0 } else { 77 });
                let mut lat = Vec::with_capacity(per_task);
                for _ in 0..per_task {
                    let v = random_vec(&mut r, dim);
                    let t0 = Instant::now();
                    if is_insert {
                        c.insert(InsertRequest { vector: v }).await.expect("insert failed");
                    } else {
                        c.search(SearchRequest { vector: v, k, ef }).await.expect("search failed");
                    }
                    lat.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                lat
            }));
        }
        let mut all = Vec::new();
        for t in tasks {
            all.extend(t.await?);
        }
        report(phase, all, t.elapsed().as_secs_f64());
    }

    let s = client.clone().stats(StatsRequest {}).await?.into_inner();
    println!("\nserver now holds {} vectors, WAL {} bytes", s.vectors, s.wal_bytes);
    Ok(())
}
