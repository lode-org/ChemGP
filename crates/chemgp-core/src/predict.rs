//! GP prediction: mean and variance.
//!
//! Ports `predict` and `predict_with_variance` from `functions.jl`.
//! Also provides `PredModel` enum for unified exact-GP / RFF prediction.

use crate::covariance::{build_full_covariance, robust_spd_factor, spd_factor_solve_refined};
use crate::error::{GpError, GpResult};
use crate::kernel::Kernel;
use crate::prior_mean::PriorMeanConfig;
use crate::rff::{build_rff, rff_predict, rff_predict_with_variance, RffConfig, RffModel};
use crate::types::{GPModel, TrainingData};
use faer::Mat;
use rgsafemath_core::{
    goal_cert_gp_posterior, ozaki2_gemm, repro_dot, GoalCertResult, OzakiMode, ReproAcc, SpdFactor,
    StorageOrder,
};

/// Cached exact GP model with pre-computed compensated Cholesky and alpha.
///
/// Avoids recomputing the O(n^3) Cholesky decomposition on every prediction,
/// and keeps the shifted training covariance and noise floor for Loewner
/// goal-certified posterior enclosures.
pub struct CachedGpModel {
    pub kernel: Kernel,
    pub x_data: Vec<f64>,
    pub dim: usize,
    pub n_train: usize,
    pub alpha: Mat<f64>,    // K^{-1} y, shape (train_len, 1)
    pub l_factor: Mat<f64>, // Lower Cholesky factor of K, shape (train_len, train_len)
    pub const_sigma2: f64,
    pub y_train: Vec<f64>,
    pub spd_factor: SpdFactor,
    pub k_train_row: Vec<f64>,
    pub noise_floor: Vec<f64>,
}

impl CachedGpModel {
    /// Build a cached GP model from a GPModel by pre-computing compensated Cholesky + refined alpha.
    pub fn try_from_gp(model: &GPModel) -> GpResult<Self> {
        let k_train = build_full_covariance(
            &model.kernel,
            &model.x_data,
            model.dim,
            model.n_train,
            &GPNoiseParams {
                noise_e: model.noise_var,
                noise_g: model.grad_noise_var,
                jitter: model.jitter,
            },
            model.const_sigma2,
        );
        let (spd_factor, k_train_row) =
            robust_spd_factor(&k_train, 8).ok_or(GpError::CholeskyFailed { attempts: 8 })?;
        let train_len = model.y.len();
        let alpha_vec = spd_factor_solve_refined(&spd_factor, &k_train_row, &model.y, train_len, 1);
        let alpha = Mat::from_fn(train_len, 1, |i, _| alpha_vec[i]);

        let l_flat = spd_factor.lower(StorageOrder::RowMajor);
        let mut l_factor = Mat::<f64>::zeros(train_len, train_len);
        for i in 0..train_len {
            let row_off = i * train_len;
            for j in 0..=i {
                l_factor[(i, j)] = l_flat[row_off + j];
            }
        }

        let mut max_diag = 0.0_f64;
        for i in 0..train_len {
            max_diag = max_diag.max(k_train_row[i * train_len + i]);
        }
        let roundoff_margin = 16.0 * (train_len as f64) * f64::EPSILON * max_diag.max(1.0);
        let shift = spd_factor.shift();
        let mut noise_floor = Vec::with_capacity(train_len);
        for i in 0..train_len {
            let base = if i < model.n_train {
                model.noise_var
            } else {
                model.grad_noise_var
            };
            let raw = base + model.jitter + shift;
            let safe = (raw - roundoff_margin).max(0.5 * raw);
            noise_floor.push(safe);
        }

        Ok(Self {
            kernel: model.kernel.clone(),
            x_data: model.x_data.clone(),
            dim: model.dim,
            n_train: model.n_train,
            alpha,
            l_factor,
            const_sigma2: model.const_sigma2,
            y_train: model.y.clone(),
            spd_factor,
            k_train_row,
            noise_floor,
        })
    }

    /// Build a cached GP model from a GPModel by pre-computing Cholesky + alpha.
    pub fn from_gp(model: &GPModel) -> Self {
        crate::error::require_ok(Self::try_from_gp(model), "Cholesky failed in CachedGpModel")
    }

    /// Compute Loewner goal-certified posterior mean and variance enclosures
    /// for `n_test` query points (interleaved layout `[E1, G1_1..G1_D, ...]`).
    pub fn predict_certified(&self, x_test: &[f64], n_test: usize) -> GpResult<GoalCertResult> {
        let d = self.dim;
        let dim_test_block = 1 + d;
        let n_out = n_test * dim_test_block;
        let train_len = self.y_train.len();
        if n_out == 0 || train_len == 0 {
            return Err(GpError::NoTrainingData);
        }

        let mut k_star_row = vec![0.0; n_out * train_len];
        let mut k_star_diag = vec![0.0; n_out];
        for i in 0..n_test {
            let xt = &x_test[i * d..(i + 1) * d];
            build_k_star_row_flat(self, xt, i * dim_test_block, train_len, &mut k_star_row);
            let b_self = self.kernel.kernel_blocks(xt, xt);
            let r_e = i * dim_test_block;
            k_star_diag[r_e] = b_self.k_ee + self.const_sigma2;
            for dd in 0..d {
                k_star_diag[r_e + 1 + dd] = b_self.k_ff[(dd, dd)];
            }
        }

        let m_rhs = 1 + n_out;
        let mut b_mat = vec![0.0; train_len * m_rhs];
        for r in 0..train_len {
            let row_off = r * m_rhs;
            b_mat[row_off] = self.y_train[r];
            for c in 0..n_out {
                b_mat[row_off + 1 + c] = k_star_row[c * train_len + r];
            }
        }

        let x_mat = spd_factor_solve_refined(
            &self.spd_factor,
            &self.k_train_row,
            &b_mat,
            train_len,
            m_rhs,
        );

        goal_cert_gp_posterior(
            &self.k_train_row,
            &b_mat,
            &x_mat,
            &self.noise_floor,
            &k_star_diag,
            train_len,
            m_rhs,
        )
        .map_err(|e| GpError::PredictionFailed(e.to_string()))
    }

    fn train_col(&self, i: usize) -> &[f64] {
        let start = i * self.dim;
        &self.x_data[start..start + self.dim]
    }
}

/// Prediction model: either cached exact GP or RFF approximation.
pub enum PredModel {
    Gp {
        model: CachedGpModel,
        prior_mean: PriorMeanConfig,
        reference_energy: f64,
    },
    Rff {
        model: RffModel,
        prior_mean: PriorMeanConfig,
        reference_energy: f64,
    },
}

impl PredModel {
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        match self {
            PredModel::Gp {
                model,
                prior_mean,
                reference_energy,
            } => {
                let mut pred = cached_predict(model, x, 1);
                apply_prior_to_prediction(&mut pred, x, prior_mean, *reference_energy);
                pred
            }
            PredModel::Rff {
                model,
                prior_mean,
                reference_energy,
            } => {
                let mut pred = rff_predict(model, x, 1);
                apply_prior_to_prediction(&mut pred, x, prior_mean, *reference_energy);
                pred
            }
        }
    }

    pub fn predict_with_variance(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        match self {
            PredModel::Gp {
                model,
                prior_mean,
                reference_energy,
            } => {
                let (mut mu, var) = cached_predict_with_variance(model, x, 1);
                apply_prior_to_prediction(&mut mu, x, prior_mean, *reference_energy);
                (mu, var)
            }
            PredModel::Rff {
                model,
                prior_mean,
                reference_energy,
            } => {
                let (mut mu, var) = rff_predict_with_variance(model, x, 1);
                apply_prior_to_prediction(&mut mu, x, prior_mean, *reference_energy);
                (mu, var)
            }
        }
    }

    /// Compute Loewner goal-certified posterior mean and variance enclosures
    /// at a single query point `x` (requires exact GP mode).
    pub fn predict_certified(&self, x: &[f64]) -> GpResult<GoalCertResult> {
        match self {
            PredModel::Gp {
                model,
                prior_mean,
                reference_energy,
            } => {
                let mut cert = model.predict_certified(x, 1)?;
                apply_prior_to_prediction(&mut cert.mean_center, x, prior_mean, *reference_energy);
                Ok(cert)
            }
            PredModel::Rff { .. } => Err(GpError::PredictionFailed(
                "goal-certified posterior requires exact GP model".to_string(),
            )),
        }
    }
}

/// Build a PredModel from trained kernel + full training data.
///
/// When `rff_features > 0`, builds an RFF approximation with the given
/// deterministic `seed` for reproducibility. Otherwise builds exact GP
/// with cached Cholesky for fast repeated predictions.
pub fn build_pred_model(
    kernel: &Kernel,
    td: &TrainingData,
    rff_features: usize,
    seed: u64,
    const_sigma2: f64,
) -> PredModel {
    build_pred_model_full(
        kernel,
        td,
        rff_features,
        seed,
        const_sigma2,
        &GPNoiseParams {
            noise_e: 1e-6,
            noise_g: 1e-4,
            jitter: 1e-6,
        },
    )
}

// Re-export for convenience (defined in types.rs).
pub use crate::types::GPNoiseParams;

/// Build a PredModel with explicit noise and jitter.
///
/// C++ gpr_optim defaults: noise_e=1e-7, noise_g=1e-5, jitter=0 for molecular systems.
pub fn build_pred_model_full(
    kernel: &Kernel,
    td: &TrainingData,
    rff_features: usize,
    seed: u64,
    const_sigma2: f64,
    noise: &GPNoiseParams,
) -> PredModel {
    let GPNoiseParams {
        noise_e,
        noise_g,
        jitter,
    } = *noise;
    let e_ref = td.energies[0];
    if rff_features > 0 {
        let mut y_rff: Vec<f64> = td.energies.iter().map(|e| e - e_ref).collect();
        y_rff.extend_from_slice(&td.gradients);
        let rff = build_rff(&RffConfig {
            kernel,
            x_train: &td.data,
            dim: td.dim,
            n: td.npoints(),
            y_train: &y_rff,
            d_rff: rff_features,
            noise_var: noise_e,
            grad_noise_var: noise_g,
            seed,
            const_sigma2,
        });
        PredModel::Rff {
            model: rff,
            prior_mean: PriorMeanConfig::Zero,
            reference_energy: e_ref,
        }
    } else {
        let mut y_gp: Vec<f64> = td.energies.iter().map(|e| e - e_ref).collect();
        y_gp.extend_from_slice(&td.gradients);
        let mut gp_model = crate::error::require_ok(
            GPModel::new(kernel.clone(), td, y_gp, noise_e, noise_g, jitter),
            "GPModel::new failed: invalid training data or kernel params",
        );
        gp_model.const_sigma2 = const_sigma2;
        let cached = CachedGpModel::from_gp(&gp_model);
        PredModel::Gp {
            model: cached,
            prior_mean: PriorMeanConfig::Zero,
            reference_energy: e_ref,
        }
    }
}

/// Build a PredModel with a configurable prior mean.
///
/// The prior is subtracted from energies and gradients before fitting, then
/// added back to predicted means during inference.
pub fn build_pred_model_with_prior(
    kernel: &Kernel,
    td: &TrainingData,
    rff_features: usize,
    seed: u64,
    const_sigma2: f64,
    prior_mean: &PriorMeanConfig,
) -> PredModel {
    build_pred_model_full_with_prior(
        kernel,
        td,
        rff_features,
        seed,
        const_sigma2,
        &GPNoiseParams {
            noise_e: 1e-6,
            noise_g: 1e-4,
            jitter: 1e-6,
        },
        prior_mean,
    )
}

/// Build a PredModel with explicit noise and a configurable prior mean.
pub fn build_pred_model_full_with_prior(
    kernel: &Kernel,
    td: &TrainingData,
    rff_features: usize,
    seed: u64,
    const_sigma2: f64,
    noise: &GPNoiseParams,
    prior_mean: &PriorMeanConfig,
) -> PredModel {
    let GPNoiseParams {
        noise_e,
        noise_g,
        jitter,
    } = *noise;
    let reference_energy = td.energies.first().copied().unwrap_or(0.0);
    let (residual_energies, residual_gradients) = prior_mean.residualize_training_data(td);

    if rff_features > 0 {
        let mut y_rff = residual_energies;
        y_rff.extend_from_slice(&residual_gradients);
        let rff = build_rff(&RffConfig {
            kernel,
            x_train: &td.data,
            dim: td.dim,
            n: td.npoints(),
            y_train: &y_rff,
            d_rff: rff_features,
            noise_var: noise_e,
            grad_noise_var: noise_g,
            seed,
            const_sigma2,
        });
        PredModel::Rff {
            model: rff,
            prior_mean: prior_mean.clone(),
            reference_energy,
        }
    } else {
        let mut y_gp = residual_energies;
        y_gp.extend_from_slice(&residual_gradients);
        let mut gp_model = crate::error::require_ok(
            GPModel::new(kernel.clone(), td, y_gp, noise_e, noise_g, jitter),
            "GPModel::new failed: invalid training data or kernel params",
        );
        gp_model.const_sigma2 = const_sigma2;
        let cached = CachedGpModel::from_gp(&gp_model);
        PredModel::Gp {
            model: cached,
            prior_mean: prior_mean.clone(),
            reference_energy,
        }
    }
}

fn apply_prior_to_prediction(
    pred: &mut [f64],
    x: &[f64],
    prior_mean: &PriorMeanConfig,
    reference_energy: f64,
) {
    let (prior_e, prior_g) = prior_mean.evaluate(x, reference_energy);
    if let Some(first) = pred.first_mut() {
        *first += prior_e;
    }
    for (i, prior_gi) in prior_g.iter().enumerate() {
        if let Some(v) = pred.get_mut(i + 1) {
            *v += prior_gi;
        }
    }
}

/// Build k_star row block for one test point into a flat row-major `(n_out x train_len)` buffer.
fn build_k_star_row_flat(
    model: &CachedGpModel,
    xt: &[f64],
    row_offset: usize,
    train_len: usize,
    k_star: &mut [f64],
) {
    let d = model.dim;
    let n_train = model.n_train;

    for j in 0..n_train {
        let xtrain = model.train_col(j);
        let b = model.kernel.kernel_blocks(xt, xtrain);

        let c_e = j;
        let c_g_start = n_train + j * d;

        k_star[row_offset * train_len + c_e] = b.k_ee + model.const_sigma2;
        for dd in 0..d {
            k_star[row_offset * train_len + c_g_start + dd] = b.k_ef[dd];
            k_star[(row_offset + 1 + dd) * train_len + c_e] = b.k_fe[dd];
        }
        for di in 0..d {
            let r_off = (row_offset + 1 + di) * train_len + c_g_start;
            for dj in 0..d {
                k_star[r_off + dj] = b.k_ff[(di, dj)];
            }
        }
    }
}

/// Multiply row-major `K_*` (`n_out x train_len`) by `alpha` (`train_len`) with
/// rank-invariant exact `repro_dot` or Ozaki-II GEMM on larger batches.
fn k_star_matvec(k_star_row: &[f64], alpha: &[f64], n_out: usize, train_len: usize) -> Vec<f64> {
    if n_out >= 8 && train_len >= 16 {
        ozaki2_gemm(k_star_row, alpha, n_out, train_len, 1, OzakiMode::Standard).value
    } else {
        let mut out = vec![0.0; n_out];
        for i in 0..n_out {
            out[i] = repro_dot(&k_star_row[i * train_len..(i + 1) * train_len], alpha);
        }
        out
    }
}

/// Fast GP prediction using cached alpha (no Cholesky recomputation).
fn cached_predict(model: &CachedGpModel, x_test: &[f64], n_test: usize) -> Vec<f64> {
    let d = model.dim;
    let dim_test_block = 1 + d;
    let n_out = n_test * dim_test_block;
    let train_len = model.alpha.nrows();
    let mut k_star_row = vec![0.0; n_out * train_len];

    for i in 0..n_test {
        let xt = &x_test[i * d..(i + 1) * d];
        build_k_star_row_flat(model, xt, i * dim_test_block, train_len, &mut k_star_row);
    }

    let alpha_slice: Vec<f64> = (0..train_len).map(|j| model.alpha[(j, 0)]).collect();
    k_star_matvec(&k_star_row, &alpha_slice, n_out, train_len)
}

/// Fast GP prediction with variance using cached compensated L factor and exact `ReproAcc`.
fn cached_predict_with_variance(
    model: &CachedGpModel,
    x_test: &[f64],
    n_test: usize,
) -> (Vec<f64>, Vec<f64>) {
    let d = model.dim;
    let dim_test_block = 1 + d;
    let n_out = n_test * dim_test_block;
    let train_len = model.alpha.nrows();
    let mut k_star_row = vec![0.0; n_out * train_len];

    for i in 0..n_test {
        let xt = &x_test[i * d..(i + 1) * d];
        build_k_star_row_flat(model, xt, i * dim_test_block, train_len, &mut k_star_row);
    }

    let alpha_slice: Vec<f64> = (0..train_len).map(|j| model.alpha[(j, 0)]).collect();
    let mu = k_star_matvec(&k_star_row, &alpha_slice, n_out, train_len);

    // Row-major K_* (n_out x train_len) is identically col-major K_*^T (train_len x n_out).
    let mut v_cm = k_star_row;
    let _ = model
        .spd_factor
        .forward(&mut v_cm, n_out, StorageOrder::ColMajor);

    let mut variance = vec![0.0; n_out];

    // Prior variance (includes constant kernel for energy)
    for i in 0..n_test {
        let xt = &x_test[i * d..(i + 1) * d];
        let b = model.kernel.kernel_blocks(xt, xt);
        let r_e = i * dim_test_block;
        variance[r_e] = b.k_ee + model.const_sigma2;
        for dd in 0..d {
            variance[r_e + 1 + dd] = b.k_ff[(dd, dd)];
        }
    }

    for idx in 0..n_out {
        let mut acc = ReproAcc::new();
        acc.add(variance[idx]);
        for &v in &v_cm[idx * train_len..(idx + 1) * train_len] {
            acc.add_prod(-v, v);
        }
        variance[idx] = acc.finalize().max(0.0);
    }

    (mu, variance)
}

#[cfg(test)]
mod tests {
    use super::{build_pred_model_with_prior, CachedGpModel};
    use crate::kernel::{CartesianSE, Kernel};
    use crate::prior_mean::PriorMeanConfig;
    use crate::types::{GPModel, TrainingData};

    #[test]
    fn constant_prior_model_predicts_training_energy_at_seen_point() {
        let kernel = Kernel::Cartesian(CartesianSE::new(1.0, 1.0));
        let mut td = TrainingData::new(1);
        td.add_point(&[0.0], 2.0, &[0.0]).unwrap();

        let model = build_pred_model_with_prior(
            &kernel,
            &td,
            0,
            42,
            0.0,
            &PriorMeanConfig::Constant { energy: 2.0 },
        );
        let pred = model.predict(&[0.0]);
        assert!((pred[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn reference_prior_matches_current_reference_energy_behavior() {
        let kernel = Kernel::Cartesian(CartesianSE::new(1.0, 1.0));
        let mut td = TrainingData::new(1);
        td.add_point(&[0.0], 3.0, &[0.0]).unwrap();

        let model =
            build_pred_model_with_prior(&kernel, &td, 0, 42, 0.0, &PriorMeanConfig::Reference);
        let pred = model.predict(&[0.0]);
        assert!((pred[0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn predict_certified_encloses_posterior_mean_and_variance() {
        let kernel = Kernel::Cartesian(CartesianSE::new(1.5, 0.8));
        let mut td = TrainingData::new(2);
        td.add_point(&[0.0, 0.0], 1.0, &[0.1, -0.2]).unwrap();
        td.add_point(&[0.5, -0.3], 1.4, &[0.4, 0.2]).unwrap();
        td.add_point(&[-0.4, 0.6], 0.8, &[-0.3, 0.5]).unwrap();

        let mut y = td.energies.clone();
        y.extend_from_slice(&td.gradients);
        let gp = GPModel::new(kernel, &td, y, 1e-5, 1e-4, 1e-6).unwrap();
        let cached = CachedGpModel::try_from_gp(&gp).unwrap();

        let query = [0.2, 0.1];
        let (mu, var) = super::cached_predict_with_variance(&cached, &query, 1);
        let cert = cached.predict_certified(&query, 1).unwrap();
        assert_eq!(cert.num_queries, 3);
        assert!(cert.max_mean_half_width() < 1e-9);
        assert!(cert.max_var_width() < 1e-9);
        for q in 0..3 {
            assert!((mu[q] - cert.mean_center[q]).abs() <= cert.mean_half_width[q] + 1e-12);
            assert!(var[q] >= cert.var_lo[q] - 1e-12);
            assert!(var[q] <= cert.var_hi[q] + 1e-12);
        }
    }
}

/// Compute GP posterior mean at test points (uncached, used by train/test code).
///
/// Returns predictions in interleaved layout: [E1, G1_1..G1_D, E2, ...].
pub fn predict(model: &GPModel, x_test: &[f64], n_test: usize) -> Vec<f64> {
    let cached = CachedGpModel::from_gp(model);
    cached_predict(&cached, x_test, n_test)
}

/// GP prediction with Bayesian variance (uncached, used by train/test code).
///
/// Returns (mean, variance) in interleaved layout.
pub fn predict_with_variance(
    model: &GPModel,
    x_test: &[f64],
    n_test: usize,
) -> (Vec<f64>, Vec<f64>) {
    let cached = CachedGpModel::from_gp(model);
    cached_predict_with_variance(&cached, x_test, n_test)
}
