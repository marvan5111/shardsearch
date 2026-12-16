//! End-to-end tests of the sharded cluster: real shard processes and a real router process.

use rand::{rngs::StdRng, Rng, SeedableRng};
use shardsearch::router::split_id;
use shardsearch::service::pb::{vector_service_client::VectorServiceClient, InsertRequest, SearchRequest, StatsRequest};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tonic::transport::Channel;
use tonic::Code;

const DIM: usize = 16;
type Client = VectorServiceClient<Channel>;

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn start_shard(dir: &Path, port: u16) -> Child {
    Command::new(env!("CARGO_BIN_EXE_shardsearch-server"))
        .args(["--dir", dir.to_str().unwrap(), "--dim", &DIM.to_string(), "--addr", &format!("127.0.0.1:{port}"), "--sync", "always"])
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

fn start_router(port: u16, shard_ports: &[u16], allow_partial: bool) -> Child {
    let shards: Vec<String> = shard_ports.iter().map(|p| format!("http://127.0.0.1:{p}")).collect();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shardsearch-router"));
    cmd.args(["--addr", &format!("127.0.0.1:{port}"), "--shards", &shards.join(","), "--timeout-ms", "1500"]);
    if allow_partial {
        cmd.arg("--allow-partial");
    }
    cmd.stderr(Stdio::null()).spawn().unwrap()
}

async fn connect(port: u16) -> Client {
    for _ in 0..200 {
        if let Ok(c) = VectorServiceClient::connect(format!("http://127.0.0.1:{port}")).await {
            return c;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("nothing listening on {port}");
}

fn kill9(mut c: Child) {
    c.kill().unwrap();
    c.wait().unwrap();
}

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut r = StdRng::seed_from_u64(seed);
    (0..n).map(|_| (0..DIM).map(|_| r.gen::<f32>()).collect()).collect()
}

struct Cluster {
    dirs: Vec<tempfile::TempDir>,
    shard_ports: Vec<u16>,
    shards: Vec<Option<Child>>,
    router: Option<Child>,
    router_port: u16,
}

impl Cluster {
    async fn start(n: usize, allow_partial: bool) -> (Cluster, Client) {
        let dirs: Vec<_> = (0..n).map(|_| tempfile::tempdir().unwrap()).collect();
        let shard_ports: Vec<u16> = (0..n).map(|_| free_port()).collect();
        let shards = dirs.iter().zip(&shard_ports).map(|(d, p)| Some(start_shard(d.path(), *p))).collect();
        let router_port = free_port();
        let router = Some(start_router(router_port, &shard_ports, allow_partial));
        let client = connect(router_port).await;
        for p in &shard_ports {
            connect(*p).await; // wait until every shard is up
        }
        (Cluster { dirs, shard_ports, shards, router, router_port }, client)
    }
    fn kill_shard(&mut self, i: usize) {
        kill9(self.shards[i].take().unwrap());
    }
    fn restart_shard(&mut self, i: usize) {
        self.shards[i] = Some(start_shard(self.dirs[i].path(), self.shard_ports[i]));
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        for s in self.shards.iter_mut().flatten() {
            let _ = s.kill();
            let _ = s.wait();
        }
        if let Some(r) = self.router.as_mut() {
            let _ = r.kill();
            let _ = r.wait();
        }
        let _ = self.router_port;
    }
}

async fn shard_count_of(port: u16) -> u64 {
    connect(port).await.stats(StatsRequest {}).await.unwrap().into_inner().vectors
}

#[tokio::test(flavor = "multi_thread")]
async fn inserts_spread_evenly_and_every_vector_is_findable_by_its_global_id() {
    let (cluster, mut c) = Cluster::start(3, false).await;
    let vs = vectors(300, 1);
    let mut ids = Vec::new();
    for v in &vs {
        ids.push(c.insert(InsertRequest { vector: v.clone() }).await.unwrap().into_inner().id);
    }
    // Round-robin: 100 vectors per shard, ids decode to (shard, local) with local ids 0..100 on each shard.
    let mut per_shard = [0u64; 3];
    for id in &ids {
        per_shard[split_id(*id).0] += 1;
    }
    assert_eq!(per_shard, [100, 100, 100]);
    for (i, p) in cluster.shard_ports.iter().enumerate() {
        assert_eq!(shard_count_of(*p).await, 100, "shard {i}");
    }
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    assert_eq!((s.vectors, s.shards_total, s.shards_up), (300, 3, 3));

    for (i, v) in vs.iter().enumerate().step_by(5) {
        let hits = c.search(SearchRequest { vector: v.clone(), k: 1, ef: 60 }).await.unwrap().into_inner().neighbors;
        assert_eq!((hits[0].id, hits[0].distance), (ids[i], 0.0), "vector {i}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_search_matches_exact_search() {
    let (_cluster, mut c) = Cluster::start(4, false).await;
    let vs = vectors(1200, 2);
    let mut ids = Vec::new();
    for v in &vs {
        ids.push(c.insert(InsertRequest { vector: v.clone() }).await.unwrap().into_inner().id);
    }
    let l2 = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>();
    let (mut hit, mut total) = (0, 0);
    for q in vectors(60, 3) {
        let mut exact: Vec<(f32, usize)> = vs.iter().enumerate().map(|(i, v)| (l2(&q, v), i)).collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0));
        let truth: Vec<u64> = exact.iter().take(10).map(|(_, i)| ids[*i]).collect();
        let got = c.search(SearchRequest { vector: q, k: 10, ef: 100 }).await.unwrap().into_inner();
        assert_eq!(got.shards_failed, 0);
        assert!(got.neighbors.windows(2).all(|w| w[0].distance <= w[1].distance), "merged list must be sorted");
        hit += got.neighbors.iter().filter(|n| truth.contains(&n.id)).count();
        total += 10;
    }
    let recall = hit as f64 / total as f64;
    assert!(recall > 0.95, "sharded recall too low: {recall}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dead_shard_fails_searches_by_default_and_recovers_when_restarted() {
    let (mut cluster, mut c) = Cluster::start(3, false).await;
    let vs = vectors(90, 4);
    let mut ids = Vec::new();
    for v in &vs {
        ids.push(c.insert(InsertRequest { vector: v.clone() }).await.unwrap().into_inner().id);
    }
    cluster.kill_shard(1);

    let err = c.search(SearchRequest { vector: vs[0].clone(), k: 3, ef: 50 }).await.unwrap_err();
    assert_eq!(err.code(), Code::Unavailable, "{err}");

    // Inserts skip the dead shard instead of failing.
    for v in vectors(30, 5) {
        let id = c.insert(InsertRequest { vector: v }).await.unwrap().into_inner().id;
        assert_ne!(split_id(id).0, 1, "an insert landed on the dead shard");
    }
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    assert_eq!((s.shards_total, s.shards_up), (3, 2));

    // The shard replays its log on restart, so nothing it acknowledged is lost.
    cluster.restart_shard(1);
    connect(cluster.shard_ports[1]).await;
    let hits = c.search(SearchRequest { vector: vs[1].clone(), k: 1, ef: 50 }).await.unwrap().into_inner();
    assert_eq!(hits.shards_failed, 0);
    assert_eq!((hits.neighbors[0].id, hits.neighbors[0].distance), (ids[1], 0.0));
    assert_eq!(c.stats(StatsRequest {}).await.unwrap().into_inner().shards_up, 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_mode_answers_from_surviving_shards_and_says_so() {
    let (mut cluster, mut c) = Cluster::start(3, true).await;
    let vs = vectors(90, 6);
    let mut ids = Vec::new();
    for v in &vs {
        ids.push(c.insert(InsertRequest { vector: v.clone() }).await.unwrap().into_inner().id);
    }
    cluster.kill_shard(2);
    let on_dead = ids.iter().position(|id| split_id(*id).0 == 2).unwrap();
    let on_live = ids.iter().position(|id| split_id(*id).0 == 0).unwrap();

    let r = c.search(SearchRequest { vector: vs[on_live].clone(), k: 5, ef: 50 }).await.unwrap().into_inner();
    assert_eq!(r.shards_failed, 1);
    assert_eq!(r.neighbors[0].id, ids[on_live]);
    assert!(r.neighbors.iter().all(|n| split_id(n.id).0 != 2), "results must not mention the dead shard");

    // A vector that lived only on the dead shard cannot be the exact match any more.
    let r = c.search(SearchRequest { vector: vs[on_dead].clone(), k: 1, ef: 50 }).await.unwrap().into_inner();
    assert_eq!(r.shards_failed, 1);
    assert_ne!(r.neighbors[0].id, ids[on_dead]);
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_requests_are_rejected_not_retried_around_the_cluster() {
    let (_cluster, mut c) = Cluster::start(2, false).await;
    let err = c.insert(InsertRequest { vector: vec![1.0, 2.0] }).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    let err = c.search(SearchRequest { vector: vec![1.0], k: 3, ef: 0 }).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert_eq!(c.stats(StatsRequest {}).await.unwrap().into_inner().vectors, 0);
}
