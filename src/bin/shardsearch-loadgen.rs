//! Load generator: measures insert and search latency and throughput over gRPC, and optionally recall.
//!
//! cargo run --release --bin shardsearch-loadgen -- --addr http://127.0.0.1:50051 --dim 128 \
//!     --inserts 20000 --searches 20000 --concurrency 16 --recall 200
//!
//! `--recall Q` checks the first Q search queries against an exact scan of everything this run inserted.
//! It is only meaningful against an empty server or cluster, and the tool refuses to report it otherwise.

use shardsearch::brute::exact_knn;
use shardsearch::datagen::clustered;
use shardsearch::service::pb::{vector_service_client::VectorServiceClient, InsertRequest, SearchRequest, StatsRequest};
use std::sync::Arc;
use std::time::Instant;

struct Args {
    addr: String,
    dim: usize,
    inserts: usize,
    searches: usize,
    concurrency: usize,
    k: u32,
    ef: u32,
    recall: usize,
}

fn parse_args() -> Args {
    let mut a = Args { addr: "http://127.0.0.1:50051".into(), dim: 128, inserts: 10_000, searches: 10_000, concurrency: 16, k: 10, ef: 0, recall: 0 };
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
            "--recall" => a.recall = val.parse().expect("--recall"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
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
    let stats_before = client.clone().stats(StatsRequest {}).await?.into_inner();
    println!("server: {}, dim {}, concurrency {}, {} vectors already stored", a.addr, a.dim, a.concurrency, stats_before.vectors);

    // Data and queries share cluster centres (seed 7), as in the index benchmark.
    let data = Arc::new(clustered(a.inserts, a.dim, 7, 1));
    let queries = Arc::new(clustered(a.searches, a.dim, 7, 2));
    let mut inserted_ids: Vec<u64> = vec![0; a.inserts];

    println!("\n| phase | requests | per second | p50 (us) | p99 (us) | max (us) |\n|---|---|---|---|---|---|");

    // Insert phase: task t inserts vectors t, t+C, t+2C, ...
    if a.inserts > 0 {
        let t = Instant::now();
        let mut tasks = Vec::new();
        for task in 0..a.concurrency {
            let mut c = client.clone();
            let (data, dim, conc) = (data.clone(), a.dim, a.concurrency);
            tasks.push(tokio::spawn(async move {
                let mut lat = Vec::new();
                let mut ids = Vec::new();
                for idx in (task..data.len() / dim).step_by(conc) {
                    let v = data[idx * dim..(idx + 1) * dim].to_vec();
                    let t0 = Instant::now();
                    let id = c.insert(InsertRequest { vector: v }).await.expect("insert failed").into_inner().id;
                    lat.push(t0.elapsed().as_secs_f64() * 1e6);
                    ids.push((idx, id));
                }
                (lat, ids)
            }));
        }
        let mut all = Vec::new();
        for t in tasks {
            let (lat, ids) = t.await?;
            all.extend(lat);
            for (idx, id) in ids {
                inserted_ids[idx] = id;
            }
        }
        report("insert", all, t.elapsed().as_secs_f64());
    }

    // Search phase: task t takes queries t, t+C, ... and keeps the answers for the recall check.
    let mut answers: Vec<Vec<u64>> = vec![Vec::new(); a.searches];
    if a.searches > 0 {
        let t = Instant::now();
        let mut tasks = Vec::new();
        for task in 0..a.concurrency {
            let mut c = client.clone();
            let (queries, dim, conc, k, ef) = (queries.clone(), a.dim, a.concurrency, a.k, a.ef);
            tasks.push(tokio::spawn(async move {
                let mut lat = Vec::new();
                let mut out = Vec::new();
                for idx in (task..queries.len() / dim).step_by(conc) {
                    let v = queries[idx * dim..(idx + 1) * dim].to_vec();
                    let t0 = Instant::now();
                    let r = c.search(SearchRequest { vector: v, k, ef }).await.expect("search failed").into_inner();
                    lat.push(t0.elapsed().as_secs_f64() * 1e6);
                    out.push((idx, r.neighbors.into_iter().map(|n| n.id).collect::<Vec<u64>>()));
                }
                (lat, out)
            }));
        }
        let mut all = Vec::new();
        for t in tasks {
            let (lat, out) = t.await?;
            all.extend(lat);
            for (idx, ids) in out {
                answers[idx] = ids;
            }
        }
        report("search", all, t.elapsed().as_secs_f64());
    }

    let s = client.clone().stats(StatsRequest {}).await?.into_inner();
    println!("\nserver now holds {} vectors ({} of {} shards answering), WAL {} bytes", s.vectors, s.shards_up, s.shards_total, s.wal_bytes);

    if a.recall > 0 {
        let q = a.recall.min(a.searches);
        if stats_before.vectors != 0 || s.vectors != a.inserts as u64 {
            println!("\nrecall check skipped: it needs an empty server, so that the stored vectors are exactly the ones this run inserted.");
        } else {
            let mut hits = 0usize;
            for qi in 0..q {
                let truth = exact_knn(&data, a.dim, &queries[qi * a.dim..(qi + 1) * a.dim], a.k as usize);
                let truth_ids: Vec<u64> = truth.iter().map(|&i| inserted_ids[i as usize]).collect();
                hits += answers[qi].iter().filter(|id| truth_ids.contains(id)).count();
            }
            println!(
                "\nrecall@{}: {:.4} ({} queries, ef {}, exact scan over {} vectors)",
                a.k,
                hits as f64 / (q * a.k as usize) as f64,
                q,
                if a.ef == 0 { "server default".to_string() } else { a.ef.to_string() },
                a.inserts
            );
        }
    }
    Ok(())
}
