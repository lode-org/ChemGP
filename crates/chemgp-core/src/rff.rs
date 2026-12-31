//! Random Fourier Features for GP kernels.
//!
//! Ports `rff.jl`. Approximates the GP with O(N*D*D_rff + D_rff^3) cost.

use crate::kernel::Kernel;
use faer::Mat;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rgsafemath_core::{
    blue_norm2, ozaki2_gemm, repro_dot, sincos_certified, spd_solve_refine, OzakiMode, ReproAcc,
    SpdFactor, StorageOrder,
};

/// How RFF features are computed from raw coordinates.
#[derive(Debug, Clone)]
pub enum FeatureMode {
    /// Inverse interatomic distances (molecular kernel).
    InverseDistances { frozen: Vec<f64> },
    /// Raw coordinates (Cartesian kernel, identity Jacobian).
    Cartesian,
}

/// RFF model for fast GP prediction.
pub struct RffModel {
    pub w: Mat<f64>, // (d_rff, d_feat)
    pub b: Vec<f64>, // (d_rff,)
    pub c: f64,      // sigma * sqrt(2/d_rff)
    pub feature_mode: FeatureMode,
    pub alpha: Vec<f64>,  // (d_eff,) where d_eff = d_rff + 1 (constant feature)
    pub a_chol: Mat<f64>, // Lower-triangular Cholesky factor of regularized Gram
    pub spd_factor: SpdFactor,
    pub dim: usize,        // Coordinate dimension D
    pub const_sigma2: f64, // Constant kernel variance
}

impl RffModel {
    /// Compute RFF features z(x) and Jacobian J_z = dz/dx.
    fn features(&self, x: &[f64]) -> (Vec<f64>, Mat<f64>) {
        let d = x.len();
        let d_rff = self.w.nrows();

        let (phi, j_phi) = match &self.feature_mode {
            FeatureMode::InverseDistances { frozen } => crate::kernel::invdist_jacobian(x, frozen),
            FeatureMode::Cartesian => {
                // Features = coordinates, Jacobian = identity
                let phi = x.to_vec();
                let d_feat = d;
                let mut j_phi = Mat::<f64>::zeros(d_feat, d);
                for i in 0..d_feat {
                    j_phi[(i, i)] = 1.0;
                }
                (phi, j_phi)
            }
        };

        let d_feat = phi.len();

        // u = W * phi + b (exact inner product)
        let mut u = vec![0.0; d_rff];
        for (i, u_i) in u.iter_mut().enumerate().take(d_rff) {
            let mut acc = ReproAcc::new();
            acc.add(self.b[i]);
            for (f, &phi_f) in phi.iter().enumerate().take(d_feat) {
                acc.add_prod(self.w[(i, f)], phi_f);
            }
            *u_i = acc.finalize();
        }

        // w_jphi = W * J_phi (d_rff x d)
        let mut w_jphi = Mat::<f64>::zeros(d_rff, d);
        for i in 0..d_rff {
            for j in 0..d {
                let mut acc = ReproAcc::new();
                for f in 0..d_feat {
                    acc.add_prod(self.w[(i, f)], j_phi[(f, j)]);
                }
                w_jphi[(i, j)] = acc.finalize();
            }
        }

        // Certified sincos for both z = c*cos(u) and J_z = -c*sin(u) .* (W * J_phi)
        // Append constant feature: z gets sqrt(const_sigma2), j_z gets zero row.
        let d_eff = d_rff + 1;
        let mut z = Vec::with_capacity(d_eff);
        let mut j_z = Mat::<f64>::zeros(d_eff, d);
        for i in 0..d_rff {
            let (sin_u, cos_u) = sincos_certified(u[i]);
            z.push(self.c * cos_u);
            for j in 0..d {
                j_z[(i, j)] = -self.c * sin_u * w_jphi[(i, j)];
            }
        }
        // Row d_rff (constant feature) is already zeros.

        z.push(self.const_sigma2.sqrt());

        (z, j_z)
    }
}

/// Configuration for building an RFF model.
pub struct RffConfig<'a> {
    pub kernel: &'a Kernel,
    pub x_train: &'a [f64],
    pub dim: usize,
    pub n: usize,
    pub y_train: &'a [f64],
    pub d_rff: usize,
    pub noise_var: f64,
    pub grad_noise_var: f64,
    pub seed: u64,
    pub const_sigma2: f64,
}

/// Build an RFF model from a trained kernel and all training data.
pub fn build_rff(cfg: &RffConfig) -> RffModel {
    let RffConfig {
        kernel,
        x_train,
        dim,
        n,
        y_train,
        d_rff,
        noise_var,
        grad_noise_var,
        seed,
        const_sigma2,
    } = cfg;
    let (dim, n, d_rff) = (*dim, *n, *d_rff);
    let (noise_var, grad_noise_var, const_sigma2) = (*noise_var, *grad_noise_var, *const_sigma2);
    let inv_ls = kernel.inv_lengthscales();
    let d_feat = kernel.n_features(dim);

    let feature_mode = match kernel {
        Kernel::MolInvDist(k) => FeatureMode::InverseDistances {
            frozen: k.frozen_coords.clone(),
        },
        Kernel::Cartesian(_) => FeatureMode::Cartesian,
    };

    let mut rng = StdRng::seed_from_u64(*seed);

    // Sample frequencies from N(0, 2*theta^2 * I)
    let feat_map = kernel.feature_params_map();
    let mut w = Mat::<f64>::zeros(d_rff, d_feat);
    if feat_map.is_empty() && inv_ls.len() == 1 {
        let scale = (2.0f64).sqrt() * inv_ls[0];
        for i in 0..d_rff {
            for f in 0..d_feat {
                w[(i, f)] = rng.sample::<f64, _>(StandardNormal) * scale;
            }
        }
    } else {
        for f in 0..d_feat {
            let idx = if feat_map.is_empty() { 0 } else { feat_map[f] };
            let scale = (2.0f64).sqrt() * inv_ls[idx];
            for i in 0..d_rff {
                w[(i, f)] = rng.sample::<f64, _>(StandardNormal) * scale;
            }
        }
    }

    let mut b = vec![0.0; d_rff];
    for b_i in b.iter_mut().take(d_rff) {
        *b_i = rng.random::<f64>() * 2.0 * std::f64::consts::PI;
    }

    let sigma = kernel.signal_variance().sqrt();
    let c = sigma * (2.0 / d_rff as f64).sqrt();

    // Build design matrix Z: [energy rows; gradient rows]
    // d_eff = d_rff + 1: extra column for constant kernel feature.
    let d_eff = d_rff + 1;
    let n_obs = n * (1 + dim);

    let dummy_spd = crate::error::require_ok(
        SpdFactor::factor(&[1.0], 1, StorageOrder::RowMajor),
        "dummy SPD init",
    );
    let model = RffModel {
        w: w.clone(),
        b: b.clone(),
        c,
        feature_mode: feature_mode.clone(),
        alpha: vec![0.0; d_eff],
        a_chol: Mat::<f64>::zeros(d_eff, d_eff),
        spd_factor: dummy_spd,
        dim,
        const_sigma2,
    };

    let mut z_row = vec![0.0; n_obs * d_eff];
    for i in 0..n {
        let xi = &x_train[i * dim..(i + 1) * dim];
        let (z, j_z) = model.features(xi);

        // Energy row i (d_eff features including constant)
        let e_off = i * d_eff;
        z_row[e_off..e_off + d_eff].copy_from_slice(&z[..d_eff]);

        // Gradient rows (constant feature derivative is zero)
        for dd in 0..dim {
            let g_off = (n + i * dim + dd) * d_eff;
            for f in 0..d_eff {
                z_row[g_off + f] = j_z[(f, dd)];
            }
        }
    }

    // Noise precision
    let mut prec = vec![0.0; n_obs];
    for p in prec.iter_mut().take(n) {
        *p = 1.0 / noise_var;
    }
    for p in prec.iter_mut().take(n_obs).skip(n) {
        *p = 1.0 / grad_noise_var;
    }

    // ztp = Z^T * diag(prec)  (row-major d_eff x n_obs)
    let mut ztp_row = vec![0.0; d_eff * n_obs];
    for i in 0..d_eff {
        let row_off = i * n_obs;
        for j in 0..n_obs {
            ztp_row[row_off + j] = z_row[j * d_eff + i] * prec[j];
        }
    }

    // A = Z^T diag(prec) Z + I  (d_eff x d_eff) via Ozaki-II GEMM
    let mut a_row = ozaki2_gemm(&ztp_row, &z_row, d_eff, n_obs, d_eff, OzakiMode::Standard).value;
    for i in 0..d_eff {
        a_row[i * d_eff + i] += 1.0;
        for j in (i + 1)..d_eff {
            let sym = 0.5 * (a_row[i * d_eff + j] + a_row[j * d_eff + i]);
            a_row[i * d_eff + j] = sym;
            a_row[j * d_eff + i] = sym;
        }
    }

    let spd_factor = crate::error::require_ok(
        SpdFactor::factor(&a_row, d_eff, StorageOrder::RowMajor),
        "RFF Cholesky failed",
    );
    let l_flat = spd_factor.lower(StorageOrder::RowMajor);
    let mut a_chol_l = Mat::<f64>::zeros(d_eff, d_eff);
    for i in 0..d_eff {
        let row_off = i * d_eff;
        for j in 0..=i {
            a_chol_l[(i, j)] = l_flat[row_off + j];
        }
    }

    // rhs = ztp * y  (d_eff,)
    let mut rhs = vec![0.0; d_eff];
    for i in 0..d_eff {
        rhs[i] = repro_dot(&ztp_row[i * n_obs..(i + 1) * n_obs], y_train);
    }

    let mut alpha = rhs.clone();
    crate::error::require_ok(
        spd_factor.solve(&mut alpha, 1, StorageOrder::RowMajor),
        "RFF SPD solve failed",
    );
    let _ = spd_solve_refine(&a_row, &rhs, &mut alpha, d_eff, 1, 4, 1e-13);

    RffModel {
        w,
        b,
        c,
        feature_mode,
        alpha,
        a_chol: a_chol_l,
        spd_factor,
        dim,
        const_sigma2,
    }
}

/// RFF prediction with interleaved output: [E1, G1_1..G1_D, E2, ...].
pub fn rff_predict(rff: &RffModel, x_test: &[f64], n_test: usize) -> Vec<f64> {
    let d = rff.dim;
    let dim_block = d + 1;
    let mut result = vec![0.0; n_test * dim_block];

    for i in 0..n_test {
        let xi = &x_test[i * d..(i + 1) * d];
        let (z, j_z) = rff.features(xi);

        let offset = i * dim_block;
        // Energy: z . alpha
        result[offset] = repro_dot(&z, &rff.alpha);
        // Gradient: J_z^T * alpha
        for dd in 0..d {
            let mut acc = ReproAcc::new();
            for f in 0..z.len() {
                acc.add_prod(j_z[(f, dd)], rff.alpha[f]);
            }
            result[offset + 1 + dd] = acc.finalize();
        }
    }

    result
}

/// RFF prediction with variance.
pub fn rff_predict_with_variance(
    rff: &RffModel,
    x_test: &[f64],
    n_test: usize,
) -> (Vec<f64>, Vec<f64>) {
    let d = rff.dim;
    let d_rff = rff.alpha.len();
    let dim_block = d + 1;
    let mut mu = vec![0.0; n_test * dim_block];
    let mut var = vec![0.0; n_test * dim_block];

    for i in 0..n_test {
        let xi = &x_test[i * d..(i + 1) * d];
        let (z, j_z) = rff.features(xi);

        let offset = i * dim_block;

        // Energy mean
        mu[offset] = repro_dot(&z, &rff.alpha);

        // Energy variance: v = L^{-1} z, var = ||v||_2^2 via Blue's norm
        let mut v = z.clone();
        let _ = rff.spd_factor.forward(&mut v, 1, StorageOrder::ColMajor);
        let vn = blue_norm2(&v);
        var[offset] = vn * vn;

        // Gradient mean and variance
        let mut v_d = vec![0.0; d_rff];
        for dd in 0..d {
            let mut acc = ReproAcc::new();
            for f in 0..d_rff {
                let jf = j_z[(f, dd)];
                acc.add_prod(jf, rff.alpha[f]);
                v_d[f] = jf;
            }
            mu[offset + 1 + dd] = acc.finalize();

            let _ = rff.spd_factor.forward(&mut v_d, 1, StorageOrder::ColMajor);
            let vdn = blue_norm2(&v_d);
            var[offset + 1 + dd] = vdn * vdn;
        }
    }

    (mu, var)
}
