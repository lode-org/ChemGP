//! Configuration distance metrics.
//!
//! Ports `distances.jl`: interatomic_distances, max_1d_log_distance, rmsd_distance.

use rgsafemath_core::{blue_norm2, ln_certified, ReproAcc};

/// Pairwise interatomic distances from a flat coordinate vector.
/// N atoms -> N*(N-1)/2 distances in canonical order (j < i).
pub fn interatomic_distances(x: &[f64]) -> Vec<f64> {
    let n = x.len() / 3;
    let n_pairs = n * (n - 1) / 2;
    let mut dists = Vec::with_capacity(n_pairs);

    for j in 0..n {
        let xj = &x[3 * j..3 * j + 3];
        for i in (j + 1)..n {
            let xi = &x[3 * i..3 * i + 3];
            dists.push(blue_norm2(&[xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]]));
        }
    }

    dists
}

/// MAX_1D_LOG distance: max |log(r1_k / r2_k)| over all interatomic distance pairs.
///
/// Rotationally and translationally invariant. Primary metric in gpr_optim.
pub fn max_1d_log_distance(x1: &[f64], x2: &[f64]) -> f64 {
    let d1 = interatomic_distances(x1);
    let d2 = interatomic_distances(x2);

    d1.iter()
        .zip(d2.iter())
        .map(|(a, b)| ln_certified(a / (b + 1e-18)).abs())
        .fold(0.0f64, f64::max)
}

/// RMSD between two flat coordinate vectors (no alignment), using certified frame RMSD when 3D.
pub fn rmsd_distance(x1: &[f64], x2: &[f64]) -> f64 {
    assert_eq!(x1.len(), x2.len());
    let (a_rows, a_rem) = x1.as_chunks::<3>();
    let (b_rows, b_rem) = x2.as_chunks::<3>();
    if a_rem.is_empty() && b_rem.is_empty() && !a_rows.is_empty() {
        return rgsafemath_core::frameops::frame_rmsd(a_rows, b_rows);
    }
    let n = x1.len() / 3;
    let mut acc = ReproAcc::new();
    for (&a, &b) in x1.iter().zip(x2.iter()) {
        let d = a - b;
        acc.add_prod(d, d);
    }
    (acc.finalize().max(0.0) / n as f64).sqrt()
}

/// Euclidean norm of the difference, using Blue's overflow-safe norm over differences.
pub fn euclidean_distance(x1: &[f64], x2: &[f64]) -> f64 {
    let diff: Vec<f64> = x1.iter().zip(x2.iter()).map(|(&a, &b)| a - b).collect();
    blue_norm2(&diff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_max_1d_log_self() {
        let x = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert!(max_1d_log_distance(&x, &x) < 1e-15);
    }

    #[test]
    fn test_rmsd() {
        let x1 = vec![0.0, 0.0, 0.0];
        let x2 = vec![1.0, 0.0, 0.0];
        assert!((rmsd_distance(&x1, &x2) - 1.0).abs() < 1e-12);
    }
}
