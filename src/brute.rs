//! Exact k-NN by linear scan. Used as ground truth for recall measurement.

use crate::distance::l2_sq;
use std::collections::BinaryHeap;

#[derive(PartialEq)]
struct Item(f32, u32);
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

/// Returns ids of the `k` nearest vectors to `q`, nearest first.
/// `data` is row-major with `dim` floats per vector.
pub fn exact_knn(data: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<u32> {
    assert!(dim > 0 && data.len().is_multiple_of(dim) && q.len() == dim);
    let mut heap: BinaryHeap<Item> = BinaryHeap::with_capacity(k + 1);
    for (i, v) in data.chunks_exact(dim).enumerate() {
        let d = l2_sq(q, v);
        if heap.len() < k {
            heap.push(Item(d, i as u32));
        } else if let Some(top) = heap.peek() {
            if d < top.0 {
                heap.pop();
                heap.push(Item(d, i as u32));
            }
        }
    }
    heap.into_sorted_vec().into_iter().map(|Item(_, id)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_nearest_in_order() {
        let data = vec![0.0, 0.0, 10.0, 10.0, 1.0, 1.0, 5.0, 5.0];
        let ids = exact_knn(&data, 2, &[0.9, 0.9], 3);
        assert_eq!(ids, vec![2, 0, 3]);
    }

    #[test]
    fn k_larger_than_n_returns_all() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(exact_knn(&data, 2, &[0.0, 0.0], 10).len(), 2);
    }

    #[test]
    fn empty_data() {
        assert!(exact_knn(&[], 4, &[0.0; 4], 5).is_empty());
    }
}
