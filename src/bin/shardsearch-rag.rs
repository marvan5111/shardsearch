//! RAG demo on top of a ShardSearch cluster: retrieval over your own text files.
//!
//!   shardsearch-rag ingest --addr http://127.0.0.1:50100 --store chunks.tsv docs/ README.md
//!   shardsearch-rag ask    --addr http://127.0.0.1:50100 --store chunks.tsv --k 4 "how does failover work?"
//!   shardsearch-rag ask ... --prompt "question"      # print a ready-to-send LLM prompt instead of a ranked list
//!
//! Ingest splits files into chunks, embeds each, inserts the vector and remembers `id -> (file, text)` in the store file.
//! `--addr` and `--store` default to the environment variables SHARDSEARCH_ADDR and SHARDSEARCH_STORE.
//! Ask embeds the question, searches the cluster and prints the matching chunks. It does not call a language model:
//! `--prompt` prints the context-stuffed prompt you would send to one. The embedder is lexical (see `shardsearch::rag`).

use shardsearch::rag::{chunk, decode_line, embed, encode_line, StoredChunk};
use shardsearch::service::pb::{vector_service_client::VectorServiceClient, InsertRequest, SearchRequest};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const EXTS: &[&str] = &["md", "txt", "rs", "toml", "proto", "yml", "yaml", "py", "sh"];

struct Args {
    cmd: String,
    addr: String,
    store: PathBuf,
    dim: usize,
    k: u32,
    chunk: usize,
    prompt: bool,
    rest: Vec<String>,
}

fn parse() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    let env_or = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let mut a = Args {
        cmd,
        addr: env_or("SHARDSEARCH_ADDR", "http://127.0.0.1:50100"),
        store: env_or("SHARDSEARCH_STORE", "chunks.tsv").into(),
        dim: 256,
        k: 4,
        chunk: 600,
        prompt: false,
        rest: vec![],
    };
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--prompt" => {
                a.prompt = true;
                i += 1;
            }
            f @ ("--addr" | "--store" | "--dim" | "--k" | "--chunk") => {
                let v = argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {f}")).clone();
                match f {
                    "--addr" => a.addr = v,
                    "--store" => a.store = v.into(),
                    "--dim" => a.dim = v.parse().expect("--dim"),
                    "--k" => a.k = v.parse().expect("--k"),
                    _ => a.chunk = v.parse().expect("--chunk"),
                }
                i += 2;
            }
            _ => {
                a.rest.push(argv[i].clone());
                i += 1;
            }
        }
    }
    a
}

fn collect(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(path).map(|r| r.flatten().map(|e| e.path()).collect()).unwrap_or_default();
        entries.sort();
        for e in entries {
            let name = e.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.starts_with('.') && name != "target" {
                collect(&e, out);
            }
        }
    } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| EXTS.contains(&e)) {
        out.push(path.to_path_buf());
    }
}

fn load_store(path: &Path) -> HashMap<u64, StoredChunk> {
    std::fs::read_to_string(path).unwrap_or_default().lines().filter_map(decode_line).map(|c| (c.id, c)).collect()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = parse();
    let client = VectorServiceClient::connect(a.addr.clone()).await.map_err(|e| format!("cannot reach {}: {e}", a.addr))?;
    match a.cmd.as_str() {
        "ingest" => {
            if a.rest.is_empty() {
                return Err("usage: ingest [--addr A] [--store FILE] PATH...".into());
            }
            let mut files = Vec::new();
            for p in &a.rest {
                collect(Path::new(p), &mut files);
            }
            let mut work: Vec<(String, String, Vec<f32>)> = Vec::new();
            for f in &files {
                let Ok(text) = std::fs::read_to_string(f) else { continue };
                for c in chunk(&text, a.chunk) {
                    if let Some(v) = embed(&c, a.dim) {
                        work.push((f.display().to_string(), c, v));
                    }
                }
            }
            let mut store = std::fs::OpenOptions::new().create(true).append(true).open(&a.store)?;
            let mut done = 0usize;
            for batch in work.chunks(16) {
                let mut set = tokio::task::JoinSet::new();
                for (i, (_, _, v)) in batch.iter().enumerate() {
                    let (mut c, v) = (client.clone(), v.clone());
                    set.spawn(async move { (i, c.insert(InsertRequest { vector: v }).await.map(|r| r.into_inner().id)) });
                }
                let mut ids = vec![None; batch.len()];
                while let Some(r) = set.join_next().await {
                    let (i, res) = r?;
                    ids[i] = Some(res.map_err(|e| format!("insert failed: {}", e.message()))?);
                }
                use std::io::Write;
                for ((source, text, _), id) in batch.iter().zip(ids) {
                    writeln!(store, "{}", encode_line(&StoredChunk { id: id.unwrap(), source: source.clone(), text: text.clone() }))?;
                }
                done += batch.len();
            }
            println!("ingested {done} chunks from {} files into {}", files.len(), a.store.display());
        }
        "ask" => {
            let question = a.rest.join(" ");
            let Some(q) = embed(&question, a.dim) else { return Err("the question has no searchable words".into()) };
            let mut c = client;
            let hits = c.search(SearchRequest { vector: q, k: a.k, ef: 0 }).await?.into_inner();
            let store = load_store(&a.store);
            if hits.shards_failed > 0 {
                eprintln!("warning: {} shard(s) did not answer; results are partial", hits.shards_failed);
            }
            let found: Vec<(&StoredChunk, f32)> = hits.neighbors.iter().filter_map(|n| store.get(&n.id).map(|c| (c, n.distance))).collect();
            if found.is_empty() {
                return Err(format!("no matching chunks (is {} the store written by `ingest`?)", a.store.display()).into());
            }
            if a.prompt {
                println!("Answer the question using only the context below. If the context does not contain the answer, say so.\n");
                for (i, (c, _)) in found.iter().enumerate() {
                    println!("[{}] ({})\n{}\n", i + 1, c.source, c.text);
                }
                println!("Question: {question}");
            } else {
                for (i, (c, d)) in found.iter().enumerate() {
                    println!("{}. distance={:.3} source={}", i + 1, d, c.source);
                    for line in c.text.lines().take(6) {
                        println!("   {line}");
                    }
                }
            }
        }
        _ => return Err("usage: shardsearch-rag ingest|ask [options] ...".into()),
    }
    Ok(())
}
