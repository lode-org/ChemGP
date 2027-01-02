//! Adaptive-precision batched GP covariance solves and tiled RFF Gram assembly
//! backed by `rgweave`.
//!
//! During hyperparameter grid search or multi-restart SCG training, most
//! candidate `(signal_variance, inv_lengthscale)` covariance matrices are
//! well-conditioned and solve accurately in binary64, while a small subset of
//! long-lengthscale / low-noise candidates become near-singular. Batching the
//! candidates through `rgweave_rt::Executor` (`Op::Solve`) escalates only those
//! stiff candidates while keeping the rest at binary64 speed.

use rgweave_ir::{Batch, ErrorBudget, Op, PrecisionTier, Reduction, View};
use rgweave_plan::{plan_tiles, probe, Footprint, Receipt, Tiles};
use rgweave_rt::{reduce_dot, Config, Executor, Local};

use crate::covariance::{build_full_covariance, mat_to_sym_row_major};
use crate::error::GpError;
use crate::kernel::Kernel;
use crate::types::GPNoiseParams;

/// Default adaptive precision budget for GP derivative-covariance Cholesky solves.
#[must_use]
pub fn default_gp_solve_budget() -> ErrorBudget {
    ErrorBudget {
        min_tier: PrecisionTier::F64,
        ..ErrorBudget::relative(1e-8)
    }
}

/// Output of a batched adaptive GP hyperparameter covariance sweep.
#[derive(Clone, Debug)]
pub struct AdaptiveGpSolveBatch {
    /// Solved weight vectors `alpha_b = K_b^{-1} y` for each candidate kernel.
    pub alphas: Vec<Vec<f64>>,
    /// Exact data-fit quadratic forms `y^T alpha_b` computed via `rgweave_rt::reduce_dot`.
    pub data_fits: Vec<f64>,
    /// Full `rgweave` receipt recording per-candidate precision tiers and escalations.
    pub receipt: Receipt,
}

/// Assemble and solve derivative-GP covariance systems `K_b alpha_b = y` across
/// a batch of candidate [`Kernel`] hyperparameters with sparse per-candidate
/// precision escalation.
pub fn batched_covariance_solve_adaptive(
    kernels: &[Kernel],
    x_data: &[f64],
    dim: usize,
    n: usize,
    noise: &GPNoiseParams,
    const_sigma2: f64,
    y: &[f64],
    budget: &ErrorBudget,
) -> Result<AdaptiveGpSolveBatch, GpError> {
    if n == 0 || dim == 0 {
        return Err(GpError::EmptyTrainingData);
    }
    let m = n * (1 + dim);
    if x_data.len() != n * dim {
        return Err(GpError::DimensionMismatch {
            expected: n * dim,
            actual: x_data.len(),
        });
    }
    if y.len() != m {
        return Err(GpError::DimensionMismatch {
            expected: m,
            actual: y.len(),
        });
    }
    if kernels.is_empty() {
        return Ok(AdaptiveGpSolveBatch {
            alphas: Vec::new(),
            data_fits: Vec::new(),
            receipt: Receipt::default(),
        });
    }

    let b = kernels.len();
    let mut a_flat = Vec::with_capacity(b.saturating_mul(m).saturating_mul(m));
    let mut y_flat = Vec::with_capacity(b.saturating_mul(m));
    for kernel in kernels {
        let k_mat = build_full_covariance(kernel, x_data, dim, n, noise, const_sigma2);
        a_flat.extend_from_slice(&mat_to_sym_row_major(&k_mat));
        y_flat.extend_from_slice(y);
    }

    let exec = Executor::new(Config::default())
        .map_err(|e| GpError::PredictionFailed(format!("rgweave executor init: {e}")))?;
    let a_view = View::new(&a_flat, &[b, m, m])
        .map_err(|e| GpError::PredictionFailed(format!("rgweave A view: {e}")))?;
    let y_view = View::new(&y_flat, &[b, m])
        .map_err(|e| GpError::PredictionFailed(format!("rgweave y view: {e}")))?;
    let a_batch = Batch::dense(a_view)
        .map_err(|e| GpError::PredictionFailed(format!("rgweave A batch: {e}")))?;
    let y_batch = Batch::dense(y_view)
        .map_err(|e| GpError::PredictionFailed(format!("rgweave y batch: {e}")))?;

    let out = exec
        .run(Op::Solve, &[&a_batch, &y_batch], budget)
        .map_err(|_| GpError::CholeskyFailed { attempts: 1 })?;

    let mut alphas = Vec::with_capacity(b);
    let mut data_fits = Vec::with_capacity(b);
    for i in 0..b {
        let alpha = out.item(i).to_vec();
        let fit = reduce_dot(&Local, y, &alpha, Reduction::Exact, 1)
            .map_err(|e| GpError::PredictionFailed(format!("rgweave exact dot: {e}")))?;
        alphas.push(alpha);
        data_fits.push(fit);
    }

    Ok(AdaptiveGpSolveBatch {
        alphas,
        data_fits,
        receipt: out.receipt,
    })
}

/// Plan host-cache and memory-bounded tiles for Random Fourier Feature Gram
/// matrices (`n_obs` observations x `n_features` basis functions).
pub fn plan_rff_tiles(
    n_obs: usize,
    n_features: usize,
    memory_budget: Option<u64>,
) -> Result<Tiles, GpError> {
    let host = probe::host();
    let fixed = (n_features as u64)
        .saturating_mul(n_features as u64)
        .saturating_mul(8);
    let per_item = (n_features as u64).saturating_mul(8);
    plan_tiles(n_obs, Footprint { fixed, per_item }, &host, memory_budget)
        .map_err(|e| GpError::RffConstructionFailed(format!("rgweave plan_tiles: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::CartesianSE;

    #[test]
    fn batched_covariance_solve_handles_regular_and_stiff_candidates() {
        let dim = 3usize;
        let x_data = vec![
            0.0, 0.0, 0.0, //
            0.35, 0.10, -0.05, //
            0.70, -0.15, 0.20, //
            0.702, -0.148, 0.201, // close pair to stress long-lengthscale candidates
        ];
        let n = x_data.len() / dim;
        let m = n * (1 + dim);
        let y: Vec<f64> = (0..m).map(|i| ((i + 1) as f64) * 0.15 - 1.0).collect();
        let noise = GPNoiseParams {
            noise_e: 1e-6,
            noise_g: 1e-6,
            jitter: 1e-8,
        };
        let kernels = vec![
            Kernel::Cartesian(CartesianSE {
                signal_variance: 1.0,
                inv_lengthscale: 1.8,
            }),
            Kernel::Cartesian(CartesianSE {
                signal_variance: 1.5,
                inv_lengthscale: 1.4,
            }),
            Kernel::Cartesian(CartesianSE {
                signal_variance: 2.0,
                inv_lengthscale: 0.15, // stiff long lengthscale
            }),
            Kernel::Cartesian(CartesianSE {
                signal_variance: 1.0,
                inv_lengthscale: 2.2,
            }),
        ];

        let res = batched_covariance_solve_adaptive(
            &kernels,
            &x_data,
            dim,
            n,
            &noise,
            1.0,
            &y,
            &default_gp_solve_budget(),
        )
        .expect("adaptive GP solve");
        assert!(res.receipt.failed().is_empty());
        assert_eq!(res.alphas.len(), kernels.len());
        assert!(res.data_fits.iter().all(|v| v.is_finite()));
    }
}
