//! Building blocks for the RAG demo: a deterministic text embedder, a chunker and the chunk store file.
//!
//! The embedder is **lexical** (hashed bag of words and word pairs), not a neural model. It needs no model download and
//! no network, so the demo runs anywhere, but it matches shared vocabulary, not meaning: "car" will not find "automobile".
//! ShardSearch itself only stores vectors, so a neural embedder (any model that outputs a fixed-size vector) can be
//! swapped in without touching the search engine; only `embed` and the `--dim` flag change.

use std::collections::HashMap;

/// Common words that carry no topic; dropped before hashing.
const STOP: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why", "with", "do", "does", "can", "not", "if", "then", "so", "we", "you", "i",
    // generic words that appear everywhere and would otherwise dominate a lexical match
    "work", "works", "use", "used", "using", "make", "makes", "also", "each", "any", "all", "only", "will", "would", "should", "may", "one", "there",
    "their", "they", "them", "these", "those", "such", "into", "about", "more", "most", "other", "because", "but", "than", "been", "about",
];

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // final avalanche so that low bits (the bucket) and the top bit (the sign) are independent
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}

/// Very crude English stemmer: strips common endings so "promote", "promotes", "promoted" and "promoting" agree.
/// It is not a linguistic stemmer; it only has to be consistent between documents and questions.
fn stem(w: &str) -> String {
    let mut w = w.to_string();
    for suffix in ["ing", "ed", "es"] {
        if w.len() > suffix.len() + 3 && w.ends_with(suffix) {
            w.truncate(w.len() - suffix.len());
            break;
        }
    }
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        w.pop();
    }
    if w.len() > 4 && w.ends_with('e') {
        w.pop();
    }
    w
}

fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_lowercase())
        .filter(|w| !STOP.contains(&w.as_str()))
        .map(|w| stem(&w))
        .collect()
}

/// Embeds `text` into a unit-length vector of `dim` floats, or `None` if it has no usable words.
/// Squared L2 distance between two such vectors is `2 - 2 * cosine similarity`, so nearest means most similar.
pub fn embed(text: &str, dim: usize) -> Option<Vec<f32>> {
    assert!(dim >= 8, "dim too small");
    let toks = tokens(text);
    if toks.is_empty() {
        return None;
    }
    // term frequencies of single words (weight 1) and adjacent pairs (weight 0.5)
    let mut tf: HashMap<String, (f32, f32)> = HashMap::new();
    for t in &toks {
        tf.entry(t.clone()).or_insert((0.0, 1.0)).0 += 1.0;
    }
    for w in toks.windows(2) {
        tf.entry(format!("{} {}", w[0], w[1])).or_insert((0.0, 0.5)).0 += 1.0;
    }
    let mut v = vec![0f32; dim];
    for (feature, (count, weight)) in tf {
        let h = fnv1a(&feature);
        let sign = if h >> 63 == 0 { 1.0 } else { -1.0 };
        v[(h % dim as u64) as usize] += sign * weight * (1.0 + count.ln()); // sublinear term frequency
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        return None;
    }
    v.iter_mut().for_each(|x| *x /= norm);
    Some(v)
}

/// Splits text into chunks of roughly `target` characters on paragraph boundaries; an over-long paragraph is cut at
/// whitespace. Chunks are trimmed and never empty.
pub fn chunk(text: &str, target: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let t = cur.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        cur.clear();
    };
    for para in text.split("\n\n") {
        let mut rest = para.trim();
        while rest.chars().count() > target * 3 / 2 {
            // cut near `target` characters, then back up to whitespace
            let mut cut = rest.char_indices().nth(target).map(|(i, _)| i).unwrap_or(rest.len());
            if let Some(ws) = rest[..cut].rfind(char::is_whitespace) {
                if ws > 0 {
                    cut = ws;
                }
            }
            flush(&mut cur, &mut out);
            out.push(rest[..cut].trim().to_string());
            rest = rest[cut..].trim_start();
        }
        if rest.is_empty() {
            continue;
        }
        if !cur.is_empty() && cur.chars().count() + rest.chars().count() > target {
            flush(&mut cur, &mut out);
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(rest);
    }
    flush(&mut cur, &mut out);
    out
}

/// One stored chunk: which vector id it belongs to, where it came from and its text.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct StoredChunk {
    pub id: u64,
    pub source: String,
    pub text: String,
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t").replace('\r', "\\r")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(o) => out.push(o),
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The store is one line per chunk: `id <TAB> source <TAB> text`, with tabs and newlines in fields escaped.
pub fn encode_line(c: &StoredChunk) -> String {
    format!("{}\t{}\t{}", c.id, escape(&c.source), escape(&c.text))
}

pub fn decode_line(line: &str) -> Option<StoredChunk> {
    let mut p = line.splitn(3, '\t');
    Some(StoredChunk { id: p.next()?.parse().ok()?, source: unescape(p.next()?), text: unescape(p.next()?) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d2(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    #[test]
    fn embeddings_are_deterministic_and_unit_length() {
        let a = embed("The leader replicates every write to its followers.", 256).unwrap();
        let b = embed("The leader replicates every write to its followers.", 256).unwrap();
        assert_eq!(a, b);
        assert!((a.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(d2(&a, &b), 0.0);
    }

    #[test]
    fn texts_about_the_same_thing_are_closer_than_unrelated_ones() {
        let q = embed("how does leader failover work", 256).unwrap();
        let on = embed("Failover: the coordinator promotes a follower when the leader stops answering.", 256).unwrap();
        let off = embed("HNSW builds a layered graph of nearest neighbours for approximate search.", 256).unwrap();
        assert!(d2(&q, &on) < d2(&q, &off));
    }

    #[test]
    fn inflected_forms_of_a_word_match() {
        let a = embed("promotes", 128).unwrap();
        for w in ["promoted", "promote", "promoting"] {
            assert_eq!(a, embed(w, 128).unwrap(), "{w}");
        }
    }

    #[test]
    fn no_usable_words_gives_none() {
        assert!(embed("", 64).is_none());
        assert!(embed("the a of -- ...", 64).is_none());
    }

    #[test]
    fn chunks_respect_the_size_and_lose_nothing() {
        let para = "word ".repeat(100); // 500 chars
        let text = format!("{para}\n\n{para}\n\nshort tail\n\n{}", "x".repeat(2000));
        let chunks = chunk(&text, 600);
        assert!(chunks.iter().all(|c| !c.is_empty() && c.chars().count() <= 900), "{:?}", chunks.iter().map(|c| c.len()).collect::<Vec<_>>());
        let joined: String = chunks.join(" ");
        assert_eq!(joined.matches("short tail").count(), 1);
        assert_eq!(joined.matches('x').count(), 2000);
    }

    #[test]
    fn store_lines_roundtrip_awkward_text() {
        let c = StoredChunk { id: (3u64 << 32) | 17, source: "dir\\a b/file.md".into(), text: "line1\nline2\twith tab\\ and backslash\r\n".into() };
        let line = encode_line(&c);
        assert!(!line.contains('\n'));
        assert_eq!(decode_line(&line).unwrap(), c);
    }
}
