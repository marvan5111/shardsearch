//! End-to-end replication tests: real node processes, a real router (which is also the coordinator).
//! Failures are real too: nodes are killed with SIGKILL.

use rand::{rngs::StdRng, Rng, SeedableRng};
use shardsearch::service::pb::{
    replica_service_client::ReplicaServiceClient, vector_service_client::VectorServiceClient, AddFollowerRequest, FenceRequest, InsertRequest,
    NodeStatusRequest, NodeStatusResponse, PromoteRequest, SearchRequest,
};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tonic::transport::Channel;
use tonic::Code;

const DIM: usize = 16;
type Data = VectorServiceClient<Channel>;
type Ctl = ReplicaServiceClient<Channel>;

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn url(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

fn start_node(dir: &Path, port: u16, min_sync: usize) -> Child {
    Command::new(env!("CARGO_BIN_EXE_shardsearch-server"))
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "--dim",
            &DIM.to_string(),
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--sync",
            "never",
            "--replicated",
            "--min-sync",
            &min_sync.to_string(),
            "--repl-timeout-ms",
            "1000",
        ])
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

fn start_router(port: u16, groups: &[Vec<u16>]) -> Child {
    let spec: Vec<String> = groups.iter().map(|g| g.iter().map(|p| url(*p)).collect::<Vec<_>>().join("+")).collect();
    Command::new(env!("CARGO_BIN_EXE_shardsearch-router"))
        .args(["--addr", &format!("127.0.0.1:{port}"), "--shards", &spec.join(","), "--timeout-ms", "1500", "--tick-ms", "100"])
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

async fn data(port: u16) -> Data {
    for _ in 0..200 {
        if let Ok(c) = VectorServiceClient::connect(url(port)).await {
            return c;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("nothing listening on {port}");
}

async fn ctl(port: u16) -> Ctl {
    for _ in 0..200 {
        if let Ok(c) = ReplicaServiceClient::connect(url(port)).await {
            return c;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("nothing listening on {port}");
}

async fn status(port: u16) -> Option<NodeStatusResponse> {
    let mut c = ReplicaServiceClient::connect(url(port)).await.ok()?;
    tokio::time::timeout(Duration::from_millis(800), c.status(NodeStatusRequest {})).await.ok()?.ok().map(|r| r.into_inner())
}

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut r = StdRng::seed_from_u64(seed);
    (0..n).map(|_| (0..DIM).map(|_| r.gen::<f32>()).collect()).collect()
}

fn kill9(c: &mut Option<Child>) {
    if let Some(mut c) = c.take() {
        c.kill().unwrap();
        c.wait().unwrap();
    }
}

/// Polls `f` until it returns Some or the deadline passes.
async fn eventually<T, F: std::future::Future<Output = Option<T>>>(what: &str, secs: u64, mut f: impl FnMut() -> F) -> T {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        if let Some(t) = f().await {
            return t;
        }
        assert!(Instant::now() < end, "timed out waiting for: {what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

struct Group {
    _dirs: Vec<tempfile::TempDir>,
    dir_paths: Vec<std::path::PathBuf>,
    ports: Vec<u16>,
    nodes: Vec<Option<Child>>,
    router: Option<Child>,
    router_port: u16,
    min_sync: usize,
}

impl Group {
    /// One replicated group of `n` nodes behind a router.
    async fn start(n: usize, min_sync: usize) -> (Group, Data) {
        let dirs: Vec<_> = (0..n).map(|_| tempfile::tempdir().unwrap()).collect();
        let dir_paths = dirs.iter().map(|d| d.path().to_path_buf()).collect::<Vec<_>>();
        let ports: Vec<u16> = (0..n).map(|_| free_port()).collect();
        let nodes = dir_paths.iter().zip(&ports).map(|(d, p)| Some(start_node(d, *p, min_sync))).collect();
        for p in &ports {
            ctl(*p).await;
        }
        let router_port = free_port();
        let router = Some(start_router(router_port, std::slice::from_ref(&ports)));
        let client = data(router_port).await;
        (Group { _dirs: dirs, dir_paths, ports, nodes, router, router_port, min_sync }, client)
    }

    /// Port of the node that currently believes it is leader at the highest epoch.
    async fn leader_port(&self) -> Option<u16> {
        let mut best: Option<(u64, u16)> = None;
        for (i, p) in self.ports.iter().enumerate() {
            if self.nodes[i].is_none() {
                continue;
            }
            if let Some(s) = status(*p).await {
                if s.role == "leader" && best.is_none_or(|(e, _)| s.epoch > e) {
                    best = Some((s.epoch, *p));
                }
            }
        }
        best.map(|(_, p)| p)
    }

    async fn wait_for_leader(&self) -> u16 {
        eventually("a leader", 15, || async { self.leader_port().await }).await
    }

    fn index_of(&self, port: u16) -> usize {
        self.ports.iter().position(|p| *p == port).unwrap()
    }

    fn kill_node(&mut self, port: u16) {
        let i = self.index_of(port);
        kill9(&mut self.nodes[i]);
    }

    fn restart_node(&mut self, port: u16) {
        let i = self.index_of(port);
        self.nodes[i] = Some(start_node(&self.dir_paths[i], port, self.min_sync));
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        for n in self.nodes.iter_mut().flatten() {
            let _ = n.kill();
            let _ = n.wait();
        }
        if let Some(r) = self.router.as_mut() {
            let _ = r.kill();
            let _ = r.wait();
        }
        let _ = self.router_port;
    }
}

/// Inserts and retries (a failover can briefly refuse writes). Returns the id once acknowledged.
async fn insert_retrying(c: &mut Data, v: &[f32]) -> u64 {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        match c.insert(InsertRequest { vector: v.to_vec() }).await {
            Ok(r) => return r.into_inner().id,
            Err(e) => {
                assert!(Instant::now() < end, "insert never succeeded: {e}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

/// True if `v` is in the cluster: nearest neighbour at distance 0.
async fn is_present(c: &mut Data, v: &[f32]) -> bool {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        match c.search(SearchRequest { vector: v.to_vec(), k: 1, ef: 64 }).await {
            Ok(r) => return r.into_inner().neighbors.first().is_some_and(|n| n.distance < 1e-9),
            Err(e) => {
                assert!(Instant::now() < end, "search never succeeded: {e}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_group_elects_a_leader_and_replicates_every_write() {
    let (g, mut c) = Group::start(3, 1).await;
    let leader = g.wait_for_leader().await;
    let vs = vectors(60, 1);
    for v in &vs {
        insert_retrying(&mut c, v).await;
    }
    // Every follower ends up with the same log (the third may lag until the next write, so wait for it).
    for p in &g.ports {
        let s = eventually("follower to catch up", 10, || async { status(*p).await.filter(|s| s.len == 60) }).await;
        assert_eq!(s.role, if *p == leader { "leader" } else { "follower" }, "port {p}");
    }
    let epochs: Vec<u64> = futures_status(&g).await.iter().map(|s| s.epoch).collect();
    assert!(epochs.iter().all(|e| *e == epochs[0]), "all nodes on one epoch: {epochs:?}");
    for v in &vs {
        assert!(is_present(&mut c, v).await);
    }
}

async fn futures_status(g: &Group) -> Vec<NodeStatusResponse> {
    let mut out = Vec::new();
    for p in &g.ports {
        out.push(status(*p).await.expect("node up"));
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn killing_the_leader_loses_no_acknowledged_write_and_writes_continue() {
    let (mut g, mut c) = Group::start(3, 1).await;
    let old = g.wait_for_leader().await;
    let before = vectors(80, 2);
    for v in &before {
        insert_retrying(&mut c, v).await;
    }
    g.kill_node(old);
    let t = Instant::now();
    // The router fails over by itself; the first write after the kill waits for it.
    let after = vectors(40, 3);
    insert_retrying(&mut c, &after[0]).await;
    let failover = t.elapsed();
    for v in &after[1..] {
        insert_retrying(&mut c, v).await;
    }
    let new = g.wait_for_leader().await;
    assert_ne!(new, old, "a different node leads now");
    for v in before.iter().chain(&after) {
        assert!(is_present(&mut c, v).await, "an acknowledged vector is missing");
    }
    eprintln!("failover to first successful write: {failover:?}");
    assert!(failover < Duration::from_secs(8), "failover took {failover:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn killing_the_leader_under_concurrent_load_loses_no_acknowledged_write() {
    let (mut g, c) = Group::start(3, 1).await;
    let old = g.wait_for_leader().await;
    let acked: Arc<Mutex<Vec<Vec<f32>>>> = Arc::new(Mutex::new(Vec::new()));
    let mut tasks = Vec::new();
    for w in 0..8u64 {
        let (mut c, acked) = (c.clone(), acked.clone());
        tasks.push(tokio::spawn(async move {
            let vs = vectors(60, 100 + w);
            for v in vs {
                // Not retried: if it fails during the failover it simply is not counted as acknowledged.
                if c.insert(InsertRequest { vector: v.clone() }).await.is_ok() {
                    acked.lock().unwrap().push(v);
                } else {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
            }
        }));
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    g.kill_node(old);
    for t in tasks {
        t.await.unwrap();
    }
    let acked = acked.lock().unwrap().clone();
    assert!(acked.len() > 100, "load made progress: {} acked", acked.len());
    let mut c = c;
    for v in &acked {
        assert!(is_present(&mut c, v).await, "an acknowledged vector is missing after failover");
    }
    eprintln!("{} acknowledged inserts, all present after killing the leader mid-load", acked.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_old_leader_that_comes_back_rejoins_as_a_follower_and_catches_up() {
    let (mut g, mut c) = Group::start(3, 1).await;
    let old = g.wait_for_leader().await;
    for v in &vectors(30, 4) {
        insert_retrying(&mut c, v).await;
    }
    g.kill_node(old);
    let during = vectors(50, 5);
    for v in &during {
        insert_retrying(&mut c, v).await;
    }
    g.restart_node(old);
    let leader = g.wait_for_leader().await;
    assert_ne!(leader, old);
    let leader_len = status(leader).await.unwrap().len;
    assert_eq!(leader_len, 80);
    let s = eventually("old leader to catch up", 15, || async { status(old).await.filter(|s| s.len == leader_len && s.role == "follower") }).await;
    assert_eq!(s.last_entry_epoch, status(leader).await.unwrap().last_entry_epoch);
}

// ------------------------------------------------------------------ direct node tests (no router)

struct Pair {
    _dirs: Vec<tempfile::TempDir>,
    ports: Vec<u16>,
    nodes: Vec<Option<Child>>,
}

impl Pair {
    async fn start(min_sync: usize) -> Pair {
        let dirs: Vec<_> = (0..2).map(|_| tempfile::tempdir().unwrap()).collect();
        let ports: Vec<u16> = (0..2).map(|_| free_port()).collect();
        let nodes = dirs.iter().zip(&ports).map(|(d, p)| Some(start_node(d.path(), *p, min_sync))).collect();
        for p in &ports {
            ctl(*p).await;
        }
        Pair { _dirs: dirs, ports, nodes }
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        for n in self.nodes.iter_mut().flatten() {
            let _ = n.kill();
            let _ = n.wait();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_deposed_leader_is_fenced_and_cannot_acknowledge_writes() {
    let p = Pair::start(0).await; // min-sync 0: the stale leader cannot be stopped by missing acks, only by the epoch check
    let (a, b) = (p.ports[0], p.ports[1]);
    let (mut ca, mut cb) = (ctl(a).await, ctl(b).await);
    ca.promote(PromoteRequest { epoch: 1, followers: vec![url(b)] }).await.unwrap();
    let mut da = data(a).await;
    for v in &vectors(3, 6) {
        da.insert(InsertRequest { vector: v.clone() }).await.unwrap();
    }
    assert_eq!(status(b).await.unwrap().len, 3);
    // B takes over at a higher epoch while A is, from its own point of view, still the leader.
    cb.promote(PromoteRequest { epoch: 2, followers: vec![url(a)] }).await.unwrap();
    let err = da.insert(InsertRequest { vector: vectors(1, 7)[0].clone() }).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition, "{err}");
    let s = status(a).await.unwrap();
    assert_eq!(s.len, 3, "the stale leader did not keep the write");
    assert_eq!(s.role, "follower", "it stepped down");
    assert_eq!(s.epoch, 2);
    // And the new leader still works.
    let mut db = data(b).await;
    db.insert(InsertRequest { vector: vectors(1, 8)[0].clone() }).await.unwrap();
    assert_eq!(status(b).await.unwrap().len, 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_diverged_log_is_cut_back_to_the_agreement_point_and_replaced() {
    let p = Pair::start(0).await;
    let (a, b) = (p.ports[0], p.ports[1]);
    let (mut ca, mut cb) = (ctl(a).await, ctl(b).await);
    let (mut da, mut db) = (data(a).await, data(b).await);
    // Both nodes lead their own epoch with no followers, so both accept writes that the other never sees.
    ca.promote(PromoteRequest { epoch: 1, followers: vec![] }).await.unwrap();
    let only_a = vectors(5, 10);
    for v in &only_a {
        da.insert(InsertRequest { vector: v.clone() }).await.unwrap();
    }
    cb.promote(PromoteRequest { epoch: 2, followers: vec![] }).await.unwrap();
    let only_b = vectors(5, 11);
    for v in &only_b {
        db.insert(InsertRequest { vector: v.clone() }).await.unwrap();
    }
    let (sa, sb) = (status(a).await.unwrap(), status(b).await.unwrap());
    assert_eq!((sa.len, sb.len), (5, 5), "same length, different contents");
    assert_ne!(sa.last_entry_epoch, sb.last_entry_epoch);

    // B (the newer epoch) wins: A is fenced and re-attached.
    ca.fence(FenceRequest { epoch: 2 }).await.unwrap();
    cb.add_follower(AddFollowerRequest { epoch: 2, addr: url(a) }).await.unwrap();
    let sa = status(a).await.unwrap();
    assert_eq!((sa.len, sa.last_entry_epoch), (5, 2));

    // Prove the contents, not just the counters: make A the leader and look for B's vectors and for none of its old ones.
    ca.promote(PromoteRequest { epoch: 3, followers: vec![] }).await.unwrap();
    for v in &only_b {
        let r = da.search(SearchRequest { vector: v.clone(), k: 1, ef: 64 }).await.unwrap().into_inner();
        assert!(r.neighbors[0].distance < 1e-9, "B's vector is on A after the repair");
    }
    for v in &only_a {
        let r = da.search(SearchRequest { vector: v.clone(), k: 1, ef: 64 }).await.unwrap().into_inner();
        assert!(r.neighbors[0].distance > 1e-9, "A's own diverged vector is gone");
    }
}
