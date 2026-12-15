//! Distance kernels. Written so LLVM auto-vectorizes them (8 independent accumulators).

/// Squared Euclidean distance. Slices must have equal length.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            let d = x[i] - y[i];
            acc[i] += d * d;
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive_for_odd_lengths() {
        for len in [0usize, 1, 7, 8, 9, 31, 128, 129] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5).collect();
            let b: Vec<f32> = (0..len).map(|i| 3.0 - (i as f32) * 0.25).collect();
            let naive: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            let fast = l2_sq(&a, &b);
            assert!((naive - fast).abs() <= 1e-3 * naive.max(1.0), "len {len}");
        }
    }

    #[test]
    fn zero_for_identical() {
        let a = vec![1.0f32; 50];
        assert_eq!(l2_sq(&a, &a), 0.0);
    }
}
