//! HNSW (Malkov & Yashunin) implemented from scratch.
//!
//! Single-threaded build, read-only concurrent search (`&self`), L2 metric.
//! Neighbour selection uses the diversity heuristic (Algorithm 4 in the paper).

use crate::distance::l2_sq;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Max links per node on layers >= 1 (layer 0 allows 2*m).
    pub m: usize,
    /// Candidate list size while building.
    pub ef_construction: usize,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params { m: 16, ef_construction: 200, seed: 42 }
    }
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    d: f32,
    id: u32,
}
impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.d == o.d && self.id == o.id
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.d.total_cmp(&o.d).then(self.id.cmp(&o.id))
    }
}

/// Generation-stamped visited set: clearing is O(1).
struct Visited {
    marks: Vec<u32>,
    cur: u32,
}
impl Visited {
    fn new() -> Self {
        Visited { marks: Vec::new(), cur: 0 }
    }
    fn reset(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.marks.iter_mut().for_each(|m| *m = 0);
            self.cur = 1;
        }
    }
    /// Returns true if `id` was already visited; marks it either way.
    #[inline]
    fn check_and_set(&mut self, id: u32) -> bool {
        let m = &mut self.marks[id as usize];
        if *m == self.cur {
            true
        } else {
            *m = self.cur;
            false
        }
    }
}

thread_local! {
    static VISITED: RefCell<Visited> = RefCell::new(Visited::new());
}

pub struct Hnsw {
    dim: usize,
    params: Params,
    data: Vec<f32>,
    /// links[node][layer] = neighbour ids
    links: Vec<Vec<Vec<u32>>>,
    entry: Option<u32>,
    max_level: usize,
    level_mult: f64,
    rng: StdRng,
}

impl Hnsw {
    pub fn new(dim: usize, params: Params) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert!(params.m >= 2, "m must be at least 2");
        Hnsw {
            dim,
            params,
            data: Vec::new(),
            links: Vec::new(),
            entry: None,
            max_level: 0,
            level_mult: 1.0 / (params.m as f64).ln(),
            rng: StdRng::seed_from_u64(params.seed),
        }
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn vec(&self, id: u32) -> &[f32] {
        let s = id as usize * self.dim;
        &self.data[s..s + self.dim]
    }

    fn random_level(&mut self) -> usize {
        let u: f64 = self.rng.gen_range(f64::MIN_POSITIVE..1.0);
        (-u.ln() * self.level_mult).floor() as usize
    }

    /// Best-first search on one layer. Returns up to `ef` results, nearest first.
    fn search_layer(&self, q: &[f32], eps: &[Cand], ef: usize, layer: usize, vis: &mut Visited) -> Vec<Cand> {
        vis.reset(self.len());
        let mut cand: BinaryHeap<Reverse<Cand>> = BinaryHeap::new();
        let mut top: BinaryHeap<Cand> = BinaryHeap::new();
        for &e in eps {
            vis.check_and_set(e.id);
            cand.push(Reverse(e));
            top.push(e);
            if top.len() > ef {
                top.pop();
            }
        }
        while let Some(Reverse(c)) = cand.pop() {
            if top.len() >= ef && c.d > top.peek().unwrap().d {
                break;
            }
            for &nb in &self.links[c.id as usize][layer] {
                if vis.check_and_set(nb) {
                    continue;
                }
                let d = l2_sq(q, self.vec(nb));
                if top.len() < ef || d < top.peek().unwrap().d {
                    let c2 = Cand { d, id: nb };
                    cand.push(Reverse(c2));
                    top.push(c2);
                    if top.len() > ef {
                        top.pop();
                    }
                }
            }
        }
        top.into_sorted_vec()
    }

    /// Diversity heuristic: keep a candidate only if it is closer to the query
    /// than to every neighbour already kept. `cands` must be sorted nearest first.
    fn select_neighbors(&self, cands: &[Cand], m: usize) -> Vec<Cand> {
        let mut out: Vec<Cand> = Vec::with_capacity(m);
        for &c in cands {
            if out.len() >= m {
                break;
            }
            let cv = self.vec(c.id);
            if out.iter().all(|s| l2_sq(cv, self.vec(s.id)) > c.d) {
                out.push(c);
            }
        }
        out
    }

    /// Recompute the link list of `node` on `layer` after it overflowed.
    fn shrunk_links(&self, node: u32, layer: usize, mmax: usize) -> Vec<u32> {
        let nv = self.vec(node);
        let mut cands: Vec<Cand> = self.links[node as usize][layer]
            .iter()
            .map(|&id| Cand { d: l2_sq(nv, self.vec(id)), id })
            .collect();
        cands.sort();
        self.select_neighbors(&cands, mmax).into_iter().map(|c| c.id).collect()
    }

    /// Insert a vector; returns its id (ids are assigned sequentially from 0).
    pub fn insert(&mut self, v: &[f32]) -> u32 {
        assert_eq!(v.len(), self.dim, "dimension mismatch");
        assert!(self.len() < u32::MAX as usize, "index full");
        let id = self.len() as u32;
        let level = self.random_level();
        self.data.extend_from_slice(v);
        self.links.push(vec![Vec::new(); level + 1]);

        let Some(entry) = self.entry else {
            self.entry = Some(id);
            self.max_level = level;
            return id;
        };

        let q = v.to_vec();
        // Borrow the thread-local visited set for the whole insert (put back below).
        let mut vis = VISITED.with(|c| std::mem::replace(&mut *c.borrow_mut(), Visited::new()));
        let mut ep = vec![Cand { d: l2_sq(&q, self.vec(entry)), id: entry }];
        for l in (level + 1..=self.max_level).rev() {
            ep = self.search_layer(&q, &ep, 1, l, &mut vis);
            ep.truncate(1);
        }
        for l in (0..=level.min(self.max_level)).rev() {
            let w = self.search_layer(&q, &ep, self.params.ef_construction, l, &mut vis);
            let mmax = if l == 0 { self.params.m * 2 } else { self.params.m };
            let chosen = self.select_neighbors(&w, self.params.m);
            self.links[id as usize][l] = chosen.iter().map(|c| c.id).collect();
            for c in &chosen {
                self.links[c.id as usize][l].push(id);
                if self.links[c.id as usize][l].len() > mmax {
                    let new_links = self.shrunk_links(c.id, l, mmax);
                    self.links[c.id as usize][l] = new_links;
                }
            }
            ep = w;
        }
        VISITED.with(|c| *c.borrow_mut() = vis);

        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(id);
        }
        id
    }

    /// Approximate k nearest neighbours of `q`: `(id, squared distance)`, nearest first.
    /// `ef` is the search-time candidate list size (larger = better recall, slower).
    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        assert_eq!(q.len(), self.dim, "dimension mismatch");
        let Some(entry) = self.entry else { return Vec::new() };
        if k == 0 {
            return Vec::new();
        }
        VISITED.with(|cell| {
            let mut vis = cell.borrow_mut();
            let mut ep = vec![Cand { d: l2_sq(q, self.vec(entry)), id: entry }];
            for l in (1..=self.max_level).rev() {
                ep = self.search_layer(q, &ep, 1, l, &mut vis);
                ep.truncate(1);
            }
            let mut res = self.search_layer(q, &ep, ef.max(k), 0, &mut vis);
            res.truncate(k);
            res.into_iter().map(|c| (c.id, c.d)).collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brute::exact_knn;

    fn random_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut r = StdRng::seed_from_u64(seed);
        (0..n * dim).map(|_| r.gen::<f32>()).collect()
    }

    #[test]
    fn empty_index_returns_nothing() {
        let h = Hnsw::new(4, Params::default());
        assert!(h.search(&[0.0; 4], 5, 20).is_empty());
    }

    #[test]
    fn single_element() {
        let mut h = Hnsw::new(2, Params::default());
        h.insert(&[1.0, 1.0]);
        let r = h.search(&[0.0, 0.0], 3, 10);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, 0);
    }

    #[test]
    fn finds_exact_match() {
        let dim = 16;
        let data = random_data(500, dim, 1);
        let mut h = Hnsw::new(dim, Params::default());
        for v in data.chunks_exact(dim) {
            h.insert(v);
        }
        for i in [0usize, 123, 499] {
            let r = h.search(&data[i * dim..(i + 1) * dim], 1, 50);
            assert_eq!(r[0].0 as usize, i);
            assert_eq!(r[0].1, 0.0);
        }
    }

    #[test]
    fn recall_is_high_on_random_data() {
        let (n, dim, k) = (3000, 32, 10);
        let data = random_data(n, dim, 7);
        let queries = random_data(100, dim, 8);
        let mut h = Hnsw::new(dim, Params { m: 16, ef_construction: 100, seed: 3 });
        for v in data.chunks_exact(dim) {
            h.insert(v);
        }
        let mut hit = 0;
        for q in queries.chunks_exact(dim) {
            let truth = exact_knn(&data, dim, q, k);
            let got: Vec<u32> = h.search(q, k, 100).into_iter().map(|x| x.0).collect();
            hit += got.iter().filter(|g| truth.contains(g)).count();
        }
        let recall = hit as f64 / (100 * k) as f64;
        assert!(recall > 0.95, "recall too low: {recall}");
    }

    #[test]
    fn results_sorted_and_unique() {
        let dim = 8;
        let data = random_data(400, dim, 5);
        let mut h = Hnsw::new(dim, Params::default());
        for v in data.chunks_exact(dim) {
            h.insert(v);
        }
        let r = h.search(&data[..dim], 20, 60);
        assert!(r.windows(2).all(|w| w[0].1 <= w[1].1));
        let mut ids: Vec<u32> = r.iter().map(|x| x.0).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), r.len());
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn wrong_dim_panics() {
        let mut h = Hnsw::new(4, Params::default());
        h.insert(&[1.0, 2.0]);
    }
}
