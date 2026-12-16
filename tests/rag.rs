//! RAG demo end to end: a real node, ingest a small corpus with the real binary, and ask questions.
use std::io::Write;
use std::process::{Command, Stdio};

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// Kills the server when dropped, so a failing assertion cannot leave it running (it would hold cargo's output open).
struct Kill(std::process::Child);
impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn ingested_documents_are_retrieved_by_their_topic() {
    let tmp = tempfile::tempdir().unwrap();
    let docs = tmp.path().join("docs");
    std::fs::create_dir(&docs).unwrap();
    let write = |name: &str, body: &str| std::fs::File::create(docs.join(name)).unwrap().write_all(body.as_bytes()).unwrap();
    write(
        "failover.md",
        "When the leader stops answering, the coordinator promotes the follower with the longest log to be the new leader at a higher epoch.",
    );
    write(
        "durability.md",
        "Every insert is written to the write-ahead log with a checksum before it is applied, so a crash cannot lose acknowledged writes.",
    );
    write(
        "indexing.md",
        "The HNSW graph keeps layers of nearest neighbours, and a query descends from the sparse top layer to the dense bottom layer.",
    );
    write("ignored.bin", "this extension is not ingested");

    let port = free_port();
    let _server = Kill(
        Command::new(env!("CARGO_BIN_EXE_shardsearch-server"))
            .args(["--dir", tmp.path().join("data").to_str().unwrap(), "--dim", "256", "--addr", &format!("127.0.0.1:{port}")])
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let addr = format!("http://127.0.0.1:{port}");
    let store = tmp.path().join("chunks.tsv");
    let rag = |args: &[&str]| {
        let mut last = None;
        for _ in 0..100 {
            let out = Command::new(env!("CARGO_BIN_EXE_shardsearch-rag"))
                .args(args)
                .args(["--addr", &addr, "--store", store.to_str().unwrap()])
                .output()
                .unwrap();
            if out.status.success() || !String::from_utf8_lossy(&out.stderr).contains("cannot reach") {
                return out;
            }
            last = Some(out);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        last.unwrap()
    };

    let out = rag(&["ingest", docs.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("ingested 3 chunks from 3 files"));

    for (question, expected) in [
        ("what happens when the leader dies and who gets promoted", "failover.md"),
        ("is a write lost if the process crashes", "durability.md"),
        ("how do nearest neighbour layers speed up a query", "indexing.md"),
    ] {
        let out = rag(&["ask", "--k", "1", question]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.lines().next().unwrap().contains(expected), "question {question:?} got:\n{text}");
    }
    let out = rag(&["ask", "--k", "2", "--prompt", "what is promoted on failover"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Question: what is promoted on failover") && text.contains("[1] ("), "{text}");
}
