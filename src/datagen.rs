//! Synthetic data shared by the benchmark and the load generator.

use rand::{rngs::StdRng, Rng, SeedableRng};

/// Standard normal sample (Box-Muller).
pub fn gauss(r: &mut StdRng) -> f32 {
    let u1: f32 = r.gen_range(f32::MIN_POSITIVE..1.0);
    let u2: f32 = r.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Clustered Gaussian mixture with 256 clusters.
///
/// `centers_seed` fixes where the clusters are, `points_seed` picks the samples. Data and queries must share
/// `centers_seed` and differ in `points_seed`, so queries come from the same distribution as the data.
pub fn clustered(n: usize, dim: usize, centers_seed: u64, points_seed: u64) -> Vec<f32> {
    let mut cr = StdRng::seed_from_u64(centers_seed);
    let centers: Vec<f32> = (0..256 * dim).map(|_| gauss(&mut cr) * 2.0).collect();
    let mut r = StdRng::seed_from_u64(points_seed);
    let mut out = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let c = r.gen_range(0..256) * dim;
        for j in 0..dim {
            out.push(centers[c + j] + gauss(&mut r) * 0.6);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_share_clusters_with_data() {
        let dim = 8;
        let base = clustered(2000, dim, 7, 1);
        let q_same = clustered(50, dim, 7, 2);
        let q_other = clustered(50, dim, 8, 2);
        let nearest = |q: &[f32]| base.chunks_exact(dim).map(|b| crate::distance::l2_sq(q, b)).fold(f32::MAX, f32::min);
        let avg = |qs: &[f32]| qs.chunks_exact(dim).map(nearest).sum::<f32>() / 50.0;
        assert!(avg(&q_same) < avg(&q_other) * 0.5, "same-centre queries should sit much closer to the data");
    }
}
