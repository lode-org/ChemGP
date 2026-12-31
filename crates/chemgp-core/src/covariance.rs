//! Covariance matrix assembly for GP with derivative observations.
//!
//! Ports `build_full_covariance` from `functions.jl`.

use crate::kernel::Kernel;
use crate::types::GPNoiseParams;
use faer::linalg::solvers::Llt;
use faer::{Mat, Side};
use rgsafemath_core::{spd_solve_refine, SpdFactor, StorageOrder};

/// Assemble the full N*(1+D) x N*(1+D) covariance matrix.
///
/// Block structure:
///   [ K_EE + noise_e*I    K_EG          ]
///   [ K_GE                K_GG + noise_g*I ]
pub fn build_full_covariance(
    kernel: &Kernel,
    x_data: &[f64],
    dim: usize,
    n: usize,
    noise: &GPNoiseParams,
    const_sigma2: f64,
) -> Mat<f64> {
    let GPNoiseParams {
        noise_e,
        noise_g,
        jitter,
    } = *noise;
    let total = n * (1 + dim);
    let mut k_mat = Mat::<f64>::zeros(total, total);

    for i in 0..n {
        let xi = &x_data[i * dim..(i + 1) * dim];

        // Diagonal blocks
        let b = kernel.kernel_blocks(xi, xi);

        // Energy index
        k_mat[(i, i)] = b.k_ee + const_sigma2 + noise_e + jitter;

        // Gradient indices
        let s_g = n + i * dim;
        for d in 0..dim {
            k_mat[(i, s_g + d)] = b.k_ef[d];
            k_mat[(s_g + d, i)] = b.k_fe[d];
        }
        for di in 0..dim {
            for dj in 0..dim {
                k_mat[(s_g + di, s_g + dj)] = b.k_ff[(di, dj)];
            }
            k_mat[(s_g + di, s_g + di)] += noise_g + jitter;
        }

        // Off-diagonal interactions
        for j in (i + 1)..n {
            let xj = &x_data[j * dim..(j + 1) * dim];
            let b = kernel.kernel_blocks(xi, xj);

            let j_s = n + j * dim;

            k_mat[(i, j)] = b.k_ee + const_sigma2;
            k_mat[(j, i)] = b.k_ee + const_sigma2;

            for d in 0..dim {
                k_mat[(i, j_s + d)] = b.k_ef[d];
                k_mat[(j_s + d, i)] = b.k_ef[d];
                k_mat[(s_g + d, j)] = b.k_fe[d];
                k_mat[(j, s_g + d)] = b.k_fe[d];
            }

            for di in 0..dim {
                for dj in 0..dim {
                    k_mat[(s_g + di, j_s + dj)] = b.k_ff[(di, dj)];
                    k_mat[(j_s + dj, s_g + di)] = b.k_ff[(di, dj)];
                }
            }
        }
    }

    // Truncate near-zero entries (matching MATLAB GPstuff: C(C<eps)=0)
    let eps = f64::EPSILON;
    for r in 0..total {
        for c in 0..total {
            if k_mat[(r, c)].abs() < eps {
                k_mat[(r, c)] = 0.0;
            }
        }
    }

    k_mat
}

/// Convert a symmetric `faer::Mat<f64>` into a row-major flat buffer.
pub fn mat_to_sym_row_major(k: &Mat<f64>) -> Vec<f64> {
    let n = k.nrows();
    debug_assert_eq!(n, k.ncols());
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = k[(i, i)];
        for j in (i + 1)..n {
            let v = 0.5 * (k[(i, j)] + k[(j, i)]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

/// Robust compensated Cholesky factorization with adaptive diagonal jitter.
///
/// Uses 106-bit compensated `SpdFactor` pivots to stay positive definite at
/// condition numbers up to `1e15`. Returns the factor together with the
/// shifted symmetric row-major matrix `K + shift * I`.
pub fn robust_spd_factor(k: &Mat<f64>, max_attempts: usize) -> Option<(SpdFactor, Vec<f64>)> {
    let n = k.nrows();
    if n != k.ncols() {
        return None;
    }
    let mut k_row = mat_to_sym_row_major(k);
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(k_row[i * n + i]);
    }
    let scale = max_diag.max(1.0);
    let attempts = max_attempts.max(1);
    let mut shifts = Vec::with_capacity(attempts);
    shifts.push(0.0);
    let mut jitter = scale * 1e-8;
    for _ in 1..attempts {
        shifts.push(jitter);
        jitter *= 10.0;
    }
    let factor = SpdFactor::factor_with_shifts(&k_row, n, StorageOrder::RowMajor, &shifts).ok()?;
    let shift = factor.shift();
    if shift != 0.0 {
        for i in 0..n {
            k_row[i * n + i] += shift;
        }
    }
    Some((factor, k_row))
}

/// Solve `(K + shift I) X = B` (row-major `n x nrhs`) using the compensated
/// Cholesky factor followed by exact-residual iterative refinement.
pub fn spd_factor_solve_refined(
    factor: &SpdFactor,
    a_row: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
) -> Vec<f64> {
    let mut x = b.to_vec();
    if factor.solve(&mut x, nrhs, StorageOrder::RowMajor).is_ok() {
        let _ = spd_solve_refine(a_row, b, &mut x, n, nrhs, 4, 1e-13);
    }
    x
}

/// Robust Cholesky with adaptive jitter.
/// Returns an Llt decomposition such that K ~ L * L^T.
pub fn robust_cholesky(k: &Mat<f64>, max_attempts: usize) -> Option<Llt<f64>> {
    // Try without jitter first
    if let Ok(llt) = k.llt(Side::Lower) {
        return Some(llt);
    }

    let n = k.nrows();
    let mut max_diag = 0.0f64;
    for i in 0..n {
        max_diag = max_diag.max(k[(i, i)]);
    }
    let scale = max_diag.max(1.0);
    let mut jitter = scale * 1e-8;

    for _ in 1..max_attempts {
        let mut jittered = k.clone();
        for i in 0..n {
            jittered[(i, i)] += jitter;
        }
        if let Ok(llt) = jittered.llt(Side::Lower) {
            return Some(llt);
        }
        jitter *= 10.0;
    }

    None
}
