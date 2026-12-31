//! MAP Negative Log-Likelihood + analytical gradient.
//!
//! Ports `nll_and_grad` from `functions.jl`.

use crate::covariance::{robust_spd_factor, spd_factor_solve_refined};
use crate::kernel::Kernel;
use faer::Mat;
use rgsafemath_core::{exp_certified, ln_certified, ln_gamma_certified, repro_dot};
use std::f64::consts::PI;

/// Training data and kernel template for NLL evaluation.
pub struct NllData<'a> {
    pub x_data: &'a [f64],
    pub dim: usize,
    pub n: usize,
    pub y: &'a [f64],
    pub template: &'a Kernel,
}

/// Noise parameters for the GP covariance.
pub struct NllNoise {
    pub noise_e: f64,
    pub noise_g: f64,
    pub jitter: f64,
    pub const_sigma2: f64,
}

/// MAP prior configuration.
pub struct NllPrior<'a> {
    pub w_prior: &'a [f64],
    pub prior_var: &'a [f64],
    pub prior_dof: f64,
    pub prior_s2: f64,
    pub prior_mu: f64,
}

/// Compute MAP NLL and gradient w.r.t. log-space hyperparameters.
///
/// w = [log(sigma2), log(theta_1), ..., log(theta_P)]
///
/// Uses `template` kernel to reconstruct the kernel with new hyperparameters.
/// Returns (nll, gradient). Returns (Inf, zeros) on Cholesky failure.
pub fn nll_and_grad(
    w: &[f64],
    data: &NllData,
    noise: &NllNoise,
    prior: &NllPrior,
) -> (f64, Vec<f64>) {
    let NllData {
        x_data,
        dim,
        n,
        y,
        template,
    } = data;
    let (dim, n) = (*dim, *n);
    let NllNoise {
        noise_e,
        noise_g,
        jitter,
        const_sigma2,
    } = *noise;
    let NllPrior {
        w_prior,
        prior_var,
        prior_dof,
        prior_s2,
        prior_mu,
    } = *prior;
    let sigma2 = exp_certified(w[0]);
    let inv_ls: Vec<f64> = w[1..].iter().map(|&v| exp_certified(v)).collect();
    let n_params = w.len();

    let kern = template.with_params(sigma2, inv_ls);

    let total_dim = n * (1 + dim);
    let mut k_mat = Mat::<f64>::zeros(total_dim, total_dim);
    let mut dk: Vec<Mat<f64>> = (0..n_params)
        .map(|_| Mat::<f64>::zeros(total_dim, total_dim))
        .collect();

    for i in 0..n {
        let xi = &x_data[i * dim..(i + 1) * dim];
        let s_gi = n + i * dim;

        // Diagonal
        let bg = kern.kernel_blocks_and_hypergrads(xi, xi);
        let b = &bg.blocks;

        k_mat[(i, i)] = b.k_ee + const_sigma2 + noise_e + jitter;
        for d in 0..dim {
            k_mat[(i, s_gi + d)] = b.k_ef[d];
            k_mat[(s_gi + d, i)] = b.k_fe[d];
        }
        for di in 0..dim {
            for dj in 0..dim {
                k_mat[(s_gi + di, s_gi + dj)] = b.k_ff[(di, dj)];
            }
            k_mat[(s_gi + di, s_gi + di)] += noise_g + jitter;
        }

        for (jp, dk_jp) in dk.iter_mut().enumerate().take(n_params) {
            let gb = &bg.grad_blocks[jp];
            dk_jp[(i, i)] += gb.k_ee;
            for d in 0..dim {
                dk_jp[(i, s_gi + d)] += gb.k_ef[d];
                dk_jp[(s_gi + d, i)] += gb.k_fe[d];
            }
            for di in 0..dim {
                for dj in 0..dim {
                    dk_jp[(s_gi + di, s_gi + dj)] += gb.k_ff[(di, dj)];
                }
            }
        }

        // Off-diagonal
        for j in (i + 1)..n {
            let xj = &x_data[j * dim..(j + 1) * dim];
            let s_gj = n + j * dim;

            let bg = kern.kernel_blocks_and_hypergrads(xi, xj);
            let b = &bg.blocks;

            k_mat[(i, j)] = b.k_ee + const_sigma2;
            k_mat[(j, i)] = b.k_ee + const_sigma2;

            for d in 0..dim {
                k_mat[(i, s_gj + d)] = b.k_ef[d];
                k_mat[(s_gj + d, i)] = b.k_ef[d];
                k_mat[(s_gi + d, j)] = b.k_fe[d];
                k_mat[(j, s_gi + d)] = b.k_fe[d];
            }

            for di in 0..dim {
                for dj in 0..dim {
                    k_mat[(s_gi + di, s_gj + dj)] = b.k_ff[(di, dj)];
                    k_mat[(s_gj + dj, s_gi + di)] = b.k_ff[(di, dj)];
                }
            }

            for (jp, dk_jp) in dk.iter_mut().enumerate().take(n_params) {
                let gb = &bg.grad_blocks[jp];
                dk_jp[(i, j)] += gb.k_ee;
                dk_jp[(j, i)] += gb.k_ee;
                for d in 0..dim {
                    dk_jp[(i, s_gj + d)] += gb.k_ef[d];
                    dk_jp[(s_gj + d, i)] += gb.k_ef[d];
                    dk_jp[(s_gi + d, j)] += gb.k_fe[d];
                    dk_jp[(j, s_gi + d)] += gb.k_fe[d];
                }
                for di in 0..dim {
                    for dj in 0..dim {
                        dk_jp[(s_gi + di, s_gj + dj)] += gb.k_ff[(di, dj)];
                        dk_jp[(s_gj + dj, s_gi + di)] += gb.k_ff[(di, dj)];
                    }
                }
            }
        }
    }

    // Truncate near-zero
    let eps = f64::EPSILON;
    for r in 0..total_dim {
        for c in 0..total_dim {
            if k_mat[(r, c)].abs() < eps {
                k_mat[(r, c)] = 0.0;
            }
        }
    }

    // Compensated Cholesky factorization + exact-residual iterative refinement
    let (spd, k_row) = match robust_spd_factor(&k_mat, 8) {
        Some(pair) => pair,
        None => return (f64::INFINITY, vec![0.0; n_params]),
    };

    let alpha = spd_factor_solve_refined(&spd, &k_row, y, total_dim, 1);

    // NLL = 0.5*y'*alpha + 0.5*logdet(K) + 0.5*n*log(2pi)
    let data_fit = 0.5 * repro_dot(y, &alpha);

    // logdet from compensated Cholesky factor: 2 * sum_i ln_certified(L_ii)
    let log_det = spd.log_det();

    let complexity = 0.5 * log_det;
    let constant = 0.5 * total_dim as f64 * ln_certified(2.0 * PI);
    let mut nll = data_fit + complexity + constant;

    // MAP prior contribution: sigma2 (w[0]) and length scales (w[1..])
    if prior_dof > 0.0 {
        // Student-t prior on sqrt(sigma2), matching C++ PriorSqrtt + SexpatCF Jacobian.
        // log p = StudentT(sqrt(sigma2); mu, s2, nu) - log(2*sqrt(sigma2)) + log(sigma2)
        let sqrt_s2 = sigma2.sqrt();
        let nu = prior_dof;
        let diff = sqrt_s2 - prior_mu;
        let lp = ln_gamma_certified((nu + 1.0) / 2.0)
            - ln_gamma_certified(nu / 2.0)
            - 0.5 * ln_certified(nu * PI * prior_s2)
            - (nu + 1.0) / 2.0 * ln_certified(1.0 + diff * diff / (nu * prior_s2))
            - ln_certified(2.0 * sqrt_s2)
            + w[0];
        nll -= lp;
    } else {
        // Gaussian prior on log(sigma2)
        nll += 0.5 * (w[0] - w_prior[0]).powi(2) / prior_var[0];
    }
    // Gaussian prior on length scale parameters (unchanged)
    for i in 1..n_params {
        nll += 0.5 * (w[i] - w_prior[i]).powi(2) / prior_var[i];
    }

    // magnSigma2 barrier: log-barrier penalty keeping sigma^2 bounded.
    // Matches gpr_optim C++ SCG barrier: max_log_magnSigma2 = log(2.0).
    // Barrier strength grows with dataset size to tighten as more data
    // constrains the model (initial_strength=1e-4, growth=1e-3 per point).
    let max_log_sigma2 = ln_certified(2.0_f64);
    let barrier_strength = (1e-4 + 1e-3 * n as f64).min(0.5);
    let gap = max_log_sigma2 - w[0];
    if gap <= 0.0 {
        return (f64::INFINITY, vec![0.0; n_params]);
    }
    nll -= barrier_strength * ln_certified(gap);

    // Gradient: W = K_inv - alpha*alpha', grad_j = 0.5 * tr(W * dK_j)
    let k_inv = match spd.inverse() {
        Ok(inv) => inv,
        Err(_) => return (f64::INFINITY, vec![0.0; n_params]),
    };

    // W = K_inv - alpha * alpha^T  (row-major flat)
    let mut w_flat = vec![0.0; total_dim * total_dim];
    for r in 0..total_dim {
        let row_off = r * total_dim;
        let ar = alpha[r];
        for c in 0..total_dim {
            w_flat[row_off + c] = k_inv[row_off + c] - ar * alpha[c];
        }
    }

    let mut grad = vec![0.0; n_params];
    for jp in 0..n_params {
        // tr(W * dK_j) = sum(W .* dK_j) element-wise via exact ReproAcc
        let mut acc = rgsafemath_core::ReproAcc::new();
        for r in 0..total_dim {
            let row_off = r * total_dim;
            for c in 0..total_dim {
                acc.add_prod(w_flat[row_off + c], dk[jp][(r, c)]);
            }
        }
        grad[jp] = 0.5 * acc.finalize();
        // MAP prior gradient for length scales (w[1..])
        if jp > 0 {
            grad[jp] += (w[jp] - w_prior[jp]) / prior_var[jp];
        }
    }

    // sigma2 prior gradient (w[0])
    if prior_dof > 0.0 {
        // Student-t gradient: d(-lp)/dw[0]
        let sqrt_s2 = sigma2.sqrt();
        let nu = prior_dof;
        let diff = sqrt_s2 - prior_mu;
        // d(sqrtt_log_prior)/d(sigma2)
        let dsqrtt =
            0.5 / sqrt_s2 * (-(nu + 1.0) * diff / (nu * prior_s2 + diff * diff)) - 0.5 / sigma2;
        // Chain: d/dw[0] = dsqrtt * sigma2 + 1.0 (Jacobian)
        let dlp_dw0 = dsqrtt * sigma2 + 1.0;
        grad[0] -= dlp_dw0;
    } else {
        grad[0] += (w[0] - w_prior[0]) / prior_var[0];
    }

    // magnSigma2 barrier gradient: d/dw[0] of -strength * ln(gap) = +strength / gap
    grad[0] += barrier_strength / gap;

    (nll, grad)
}
