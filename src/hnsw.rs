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

/// Per-thread buffers reused across searches so the hot path does not allocate.
struct Scratch {
    vis: Visited,
    cand: BinaryHeap<Reverse<Cand>>,
    top: BinaryHeap<Cand>,
    out: Vec<Cand>,
    pending: Vec<u32>,
}
impl Scratch {
    fn new() -> Self {
        Scratch { vis: Visited::new(), cand: BinaryHeap::new(), top: BinaryHeap::new(), out: Vec::new(), pending: Vec::new() }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

#[inline(always)]
fn prefetch(p: *const f32) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: prefetch is a hint and never faults, even for invalid addresses.
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
        _mm_prefetch((p as *const i8).wrapping_add(64), _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

pub struct Hnsw {
    dim: usize,
    params: Params,
    data: Vec<f32>,
    /// Layer-0 links, flat: `s0` u32 per node = [count, neighbour ids...]. One contiguous array,
    /// so reading a node's neighbours is a single cache-friendly slice instead of pointer chasing.
    l0: Vec<u32>,
    /// Slots per node in `l0` (1 count + room for 2*m links plus one transient overflow link).
    s0: usize,
    /// upper[node][layer - 1] = neighbour ids on layers >= 1 (empty for the ~94% of nodes on layer 0 only).
    upper: Vec<Vec<Vec<u32>>>,
    count: usize,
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
            l0: Vec::new(),
            s0: 2 * params.m + 2,
            upper: Vec::new(),
            count: 0,
            entry: None,
            max_level: 0,
            level_mult: 1.0 / (params.m as f64).ln(),
            rng: StdRng::seed_from_u64(params.seed),
        }
    }

    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The stored vector for `id`, if it exists.
    pub fn get(&self, id: u32) -> Option<&[f32]> {
        ((id as usize) < self.count).then(|| self.vec(id))
    }

    #[inline]
    fn vec(&self, id: u32) -> &[f32] {
        let s = id as usize * self.dim;
        &self.data[s..s + self.dim]
    }

    #[inline]
    fn neighbors(&self, id: u32, layer: usize) -> &[u32] {
        if layer == 0 {
            let b = id as usize * self.s0;
            let n = self.l0[b] as usize;
            &self.l0[b + 1..b + 1 + n]
        } else {
            &self.upper[id as usize][layer - 1]
        }
    }

    fn set_neighbors(&mut self, id: u32, layer: usize, ids: &[u32]) {
        if layer == 0 {
            debug_assert!(ids.len() < self.s0);
            let b = id as usize * self.s0;
            self.l0[b] = ids.len() as u32;
            self.l0[b + 1..b + 1 + ids.len()].copy_from_slice(ids);
        } else {
            self.upper[id as usize][layer - 1] = ids.to_vec();
        }
    }

    fn push_neighbor(&mut self, id: u32, layer: usize, nb: u32) {
        if layer == 0 {
            let b = id as usize * self.s0;
            let n = self.l0[b] as usize;
            debug_assert!(n + 1 < self.s0);
            self.l0[b + 1 + n] = nb;
            self.l0[b] += 1;
        } else {
            self.upper[id as usize][layer - 1].push(nb);
        }
    }

    fn neighbor_count(&self, id: u32, layer: usize) -> usize {
        self.neighbors(id, layer).len()
    }

    fn random_level(&mut self) -> usize {
        let u: f64 = self.rng.gen_range(f64::MIN_POSITIVE..1.0);
        (-u.ln() * self.level_mult).floor() as usize
    }

    /// Best-first search on one layer. Leaves up to `ef` results, nearest first, in `s.out`.
    fn search_layer(&self, q: &[f32], eps: &[Cand], ef: usize, layer: usize, s: &mut Scratch) {
        s.vis.reset(self.len());
        s.cand.clear();
        s.top.clear();
        for &e in eps {
            s.vis.check_and_set(e.id);
            s.cand.push(Reverse(e));
            s.top.push(e);
            if s.top.len() > ef {
                s.top.pop();
            }
        }
        while let Some(Reverse(c)) = s.cand.pop() {
            if s.top.len() >= ef && c.d > s.top.peek().unwrap().d {
                break;
            }
            // Pass 1: find unvisited neighbours and start loading their vectors from memory.
            s.pending.clear();
            for &nb in self.neighbors(c.id, layer) {
                if !s.vis.check_and_set(nb) {
                    prefetch(self.vec(nb).as_ptr());
                    s.pending.push(nb);
                }
            }
            // Pass 2: by now most of those vectors are in cache.
            for i in 0..s.pending.len() {
                let nb = s.pending[i];
                let d = l2_sq(q, self.vec(nb));
                if s.top.len() < ef || d < s.top.peek().unwrap().d {
                    let c2 = Cand { d, id: nb };
                    s.cand.push(Reverse(c2));
                    s.top.push(c2);
                    if s.top.len() > ef {
                        s.top.pop();
                    }
                }
            }
        }
        s.out.clear();
        s.out.extend(s.top.drain());
        s.out.sort_unstable();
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
        let mut cands: Vec<Cand> = self
            .neighbors(node, layer)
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
        self.l0.resize(self.l0.len() + self.s0, 0);
        self.upper.push(vec![Vec::new(); level]);
        self.count += 1;

        let Some(entry) = self.entry else {
            self.entry = Some(id);
            self.max_level = level;
            return id;
        };

        let q = v.to_vec();
        // Borrow the thread-local scratch space for the whole insert (put back below).
        let mut s = SCRATCH.with(|c| std::mem::replace(&mut *c.borrow_mut(), Scratch::new()));
        let mut ep = vec![Cand { d: l2_sq(&q, self.vec(entry)), id: entry }];
        for l in (level + 1..=self.max_level).rev() {
            self.search_layer(&q, &ep, 1, l, &mut s);
            ep = s.out[..1].to_vec();
        }
        for l in (0..=level.min(self.max_level)).rev() {
            self.search_layer(&q, &ep, self.params.ef_construction, l, &mut s);
            let w = s.out.clone();
            let mmax = if l == 0 { self.params.m * 2 } else { self.params.m };
            let chosen = self.select_neighbors(&w, self.params.m);
            let ids: Vec<u32> = chosen.iter().map(|c| c.id).collect();
            self.set_neighbors(id, l, &ids);
            for c in &chosen {
                self.push_neighbor(c.id, l, id);
                if self.neighbor_count(c.id, l) > mmax {
                    let new_links = self.shrunk_links(c.id, l, mmax);
                    self.set_neighbors(c.id, l, &new_links);
                }
            }
            ep = w;
        }
        SCRATCH.with(|c| *c.borrow_mut() = s);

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
        SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            let mut ep = vec![Cand { d: l2_sq(q, self.vec(entry)), id: entry }];
            for l in (1..=self.max_level).rev() {
                self.search_layer(q, &ep, 1, l, &mut s);
                ep.clear();
                ep.push(s.out[0]);
            }
            self.search_layer(q, &ep, ef.max(k), 0, &mut s);
            s.out.iter().take(k).map(|c| (c.id, c.d)).collect()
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
