//! End-to-end durability tests. These start the real server binary and kill it with SIGKILL.

use rand::{rngs::StdRng, Rng, SeedableRng};
use shardsearch::service::pb::{vector_service_client::VectorServiceClient, InsertRequest, SearchRequest, StatsRequest};
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tonic::transport::Channel;

const DIM: usize = 16;

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn start_server(dir: &Path, port: u16) -> Child {
    Command::new(env!("CARGO_BIN_EXE_shardsearch-server"))
        .args(["--dir", dir.to_str().unwrap(), "--dim", &DIM.to_string(), "--addr", &format!("127.0.0.1:{port}"), "--sync", "always"])
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to start server binary")
}

async fn connect(port: u16) -> VectorServiceClient<Channel> {
    for _ in 0..200 {
        if let Ok(c) = VectorServiceClient::connect(format!("http://127.0.0.1:{port}")).await {
            return c;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("server did not come up");
}

fn kill9(mut child: Child) {
    child.kill().expect("SIGKILL"); // std's Child::kill sends SIGKILL on Unix
    child.wait().unwrap();
}

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut r = StdRng::seed_from_u64(seed);
    (0..n).map(|_| (0..DIM).map(|_| r.gen::<f32>()).collect()).collect()
}

async fn assert_finds(c: &mut VectorServiceClient<Channel>, id: u64, v: &[f32]) {
    let hits = c.search(SearchRequest { vector: v.to_vec(), k: 1, ef: 50 }).await.unwrap().into_inner().neighbors;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, id, "acknowledged vector {id} is missing after restart");
    assert_eq!(hits[0].distance, 0.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn kill_dash_9_loses_no_acknowledged_insert() {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;

    let vs = vectors(300, 1);
    for (i, v) in vs.iter().enumerate() {
        let id = c.insert(InsertRequest { vector: v.clone() }).await.unwrap().into_inner().id;
        assert_eq!(id, i as u64);
    }
    kill9(server);

    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    assert_eq!(s.vectors, 300);
    assert_eq!(s.recovered_records, 300);
    assert_eq!(s.truncated_bytes, 0);
    for i in (0..300).step_by(7) {
        assert_finds(&mut c, i as u64, &vs[i]).await;
    }
    kill9(server);
}

#[tokio::test(flavor = "multi_thread")]
async fn torn_write_at_the_tail_is_dropped_and_new_writes_survive() {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;
    let vs = vectors(100, 2);
    for v in &vs {
        c.insert(InsertRequest { vector: v.clone() }).await.unwrap();
    }
    kill9(server);

    // Simulate a crash in the middle of the next append: a partial record at the end of the log.
    std::fs::OpenOptions::new().append(true).open(dir.path().join("vectors.wal")).unwrap().write_all(&[0x55; 23]).unwrap();

    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    assert_eq!((s.vectors, s.truncated_bytes), (100, 23));
    let extra = vectors(1, 3).remove(0);
    assert_eq!(c.insert(InsertRequest { vector: extra.clone() }).await.unwrap().into_inner().id, 100);
    kill9(server);

    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    assert_eq!((s.vectors, s.truncated_bytes), (101, 0));
    assert_finds(&mut c, 100, &extra).await;
    kill9(server);
}

#[tokio::test(flavor = "multi_thread")]
async fn kill_dash_9_under_concurrent_load() {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let server = start_server(dir.path(), port);
    let c = connect(port).await;

    // Eight writers insert until the server dies. Record every insert the server acknowledged.
    type Acked = Arc<Mutex<Vec<(u64, Vec<f32>)>>>;
    let acked: Acked = Arc::new(Mutex::new(Vec::new()));
    let mut writers = Vec::new();
    for w in 0..8u64 {
        let (mut c, acked) = (c.clone(), acked.clone());
        writers.push(tokio::spawn(async move {
            let mut r = StdRng::seed_from_u64(100 + w);
            loop {
                let v: Vec<f32> = (0..DIM).map(|_| r.gen::<f32>()).collect();
                match c.insert(InsertRequest { vector: v.clone() }).await {
                    Ok(resp) => acked.lock().unwrap().push((resp.into_inner().id, v)),
                    Err(_) => break, // server was killed
                }
            }
        }));
    }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    kill9(server);
    for w in writers {
        let _ = w.await;
    }
    let acked = acked.lock().unwrap().clone();
    assert!(acked.len() > 50, "load phase too short to be meaningful: {} acks", acked.len());

    let port = free_port();
    let server = start_server(dir.path(), port);
    let mut c = connect(port).await;
    let s = c.stats(StatsRequest {}).await.unwrap().into_inner();
    // Inserts whose reply was lost in the crash may or may not be present, but none acknowledged may be missing.
    assert!(s.vectors >= acked.len() as u64, "{} vectors after restart, but {} were acknowledged", s.vectors, acked.len());
    for (id, v) in acked.iter().step_by((acked.len() / 200).max(1)) {
        assert_finds(&mut c, *id, v).await;
    }
    println!("acked before kill: {}, present after restart: {}", acked.len(), s.vectors);
    kill9(server);
}
