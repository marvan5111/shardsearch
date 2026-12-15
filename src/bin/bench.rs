//! Benchmark: recall@k, latency percentiles and QPS for the HNSW index.
//!
//! Synthetic (default):  cargo run --release --bin bench -- --n 100000 --dim 128
//! Real data (SIFT1M):   cargo run --release --bin bench -- --base sift_base.fvecs --query sift_query.fvecs

use rand::{rngs::StdRng, Rng, SeedableRng};
use shardsearch::{brute::exact_knn, Hnsw, Params};
use std::io::Read;
use std::time::Instant;

struct Args {
    n: usize,
    dim: usize,
    queries: usize,
    k: usize,
    m: usize,
    efc: usize,
    efs: Vec<usize>,
    base: Option<String>,
    query: Option<String>,
    dump: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args { n: 100_000, dim: 128, queries: 1000, k: 10, m: 16, efc: 200, efs: vec![10, 20, 40, 80, 160, 320], base: None, query: None, dump: None };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let val = |i: usize| argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", argv[i])).clone();
        match argv[i].as_str() {
            "--n" => a.n = val(i).parse().expect("--n"),
            "--dim" => a.dim = val(i).parse().expect("--dim"),
            "--queries" => a.queries = val(i).parse().expect("--queries"),
            "--k" => a.k = val(i).parse().expect("--k"),
            "--m" => a.m = val(i).parse().expect("--m"),
            "--efc" => a.efc = val(i).parse().expect("--efc"),
            "--ef" => a.efs = val(i).split(',').map(|x| x.parse().expect("--ef")).collect(),
            "--base" => a.base = Some(val(i)),
            "--query" => a.query = Some(val(i)),
            "--dump" => a.dump = Some(val(i)),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
}

/// Read a .fvecs file: repeated [dim: i32][dim x f32]. Returns (dim, flat data).
fn read_fvecs(path: &str) -> (usize, Vec<f32>) {
    let mut bytes = Vec::new();
    std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")).read_to_end(&mut bytes).unwrap();
    let dim = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let stride = 4 + dim * 4;
    assert!(bytes.len() % stride == 0, "corrupt fvecs file");
    let mut out = Vec::with_capacity(bytes.len() / stride * dim);
    for row in bytes.chunks_exact(stride) {
        for f in row[4..].chunks_exact(4) {
            out.push(f32::from_le_bytes(f.try_into().unwrap()));
        }
    }
    (dim, out)
}

fn write_fvecs(path: &str, dim: usize, data: &[f32]) {
    let mut out = Vec::with_capacity(data.len() * 4 + data.len() / dim * 4);
    for row in data.chunks_exact(dim) {
        out.extend_from_slice(&(dim as i32).to_le_bytes());
        for f in row {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    std::fs::write(path, out).unwrap_or_else(|e| panic!("{path}: {e}"));
}

fn gauss(r: &mut StdRng) -> f32 {
    let u1: f32 = r.gen_range(f32::MIN_POSITIVE..1.0);
    let u2: f32 = r.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Clustered Gaussian mixture: closer to real embeddings than uniform noise.
fn synthetic(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut r = StdRng::seed_from_u64(seed);
    let centers: Vec<f32> = (0..256 * dim).map(|_| gauss(&mut r) * 2.0).collect();
    let mut out = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let c = r.gen_range(0..256) * dim;
        for j in 0..dim {
            out.push(centers[c + j] + gauss(&mut r) * 0.6);
        }
    }
    out
}

fn pct(sorted_us: &[f64], p: f64) -> f64 {
    let idx = ((sorted_us.len() as f64 - 1.0) * p).round() as usize;
    sorted_us[idx]
}

fn main() {
    let a = parse_args();
    let (dim, base, queries) = match (&a.base, &a.query) {
        (Some(b), Some(q)) => {
            let (d1, base) = read_fvecs(b);
            let (d2, mut queries) = read_fvecs(q);
            assert_eq!(d1, d2, "base/query dimension mismatch");
            queries.truncate(a.queries * d1);
            (d1, base, queries)
        }
        _ => (a.dim, synthetic(a.n, a.dim, 1), synthetic(a.queries, a.dim, 2)),
    };
    if let Some(prefix) = &a.dump {
        write_fvecs(&format!("{prefix}_base.fvecs"), dim, &base);
        write_fvecs(&format!("{prefix}_query.fvecs"), dim, &queries);
    }
    let n = base.len() / dim;
    let nq = queries.len() / dim;
    let source = if a.base.is_some() { "fvecs files" } else { "synthetic clustered Gaussians" };
    println!("data: {source}, n={n}, dim={dim}, queries={nq}, k={}", a.k);
    println!("index: M={}, ef_construction={}", a.m, a.efc);

    let t = Instant::now();
    let mut idx = Hnsw::new(dim, Params { m: a.m, ef_construction: a.efc, seed: 42 });
    for v in base.chunks_exact(dim) {
        idx.insert(v);
    }
    let build = t.elapsed().as_secs_f64();
    println!("build: {build:.1}s ({:.0} inserts/s)", n as f64 / build);

    let t = Instant::now();
    let truth: Vec<Vec<u32>> = queries.chunks_exact(dim).map(|q| exact_knn(&base, dim, q, a.k)).collect();
    println!("ground truth (exact scan): {:.1}s, {:.0} us/query", t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() * 1e6 / nq as f64);

    println!("\n| ef_search | recall@{k} | p50 (us) | p99 (us) | QPS (1 thread) |\n|---|---|---|---|---|", k = a.k);
    for &ef in &a.efs {
        // warm-up
        for q in queries.chunks_exact(dim).take(50) {
            std::hint::black_box(idx.search(q, a.k, ef));
        }
        let mut lat = Vec::with_capacity(nq);
        let mut hits = 0usize;
        let t_all = Instant::now();
        for (qi, q) in queries.chunks_exact(dim).enumerate() {
            let t = Instant::now();
            let res = idx.search(q, a.k, ef);
            lat.push(t.elapsed().as_secs_f64() * 1e6);
            hits += res.iter().filter(|(id, _)| truth[qi].contains(id)).count();
        }
        let secs = t_all.elapsed().as_secs_f64();
        lat.sort_by(|x, y| x.total_cmp(y));
        println!(
            "| {ef} | {:.4} | {:.0} | {:.0} | {:.0} |",
            hits as f64 / (nq * a.k) as f64,
            pct(&lat, 0.50),
            pct(&lat, 0.99),
            nq as f64 / secs
        );
    }
}
