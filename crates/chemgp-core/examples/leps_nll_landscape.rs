//! Visualize the NLL landscape on the LEPS surface.
//!
//! Tutorial T4 (Hyperparameter Training): evaluates the MAP-NLL on a grid
//! of (log_sigma2, log_theta) values to show the optimization landscape
//! that SCG navigates during hyperparameter training.
//!
//! Uses MolInvDistSE kernel with isotropic length scales (single theta).
//! Samples ten points along the reaction coordinate and five displaced
//! geometries near its midpoint, then sweeps a two-dimensional grid of
//! hyperparameter values. SCG-trained optimum is marked for reference.
//!
//! Outputs `leps_nll_landscape.jsonl` for contour plotting.

use chemgp_core::kernel::{Kernel, MolInvDistSE};
use chemgp_core::nll::{nll_and_grad, NllData, NllNoise, NllPrior};
use chemgp_core::potentials::{leps_energy_gradient, LEPS_PRODUCT, LEPS_REACTANT};
use chemgp_core::train::{train_model, training_prior};
use chemgp_core::types::{init_kernel, GPModel, TrainingData};

use std::io::Write;

fn main() {
    let oracle = |x: &[f64]| -> (f64, Vec<f64>) { leps_energy_gradient(x) };
    let dim = 9; // 3 atoms x 3D

    // Collect ten points along the reaction coordinate and five perturbations.
    let mut td = TrainingData::new(dim);
    let x0 = LEPS_REACTANT.to_vec();
    let x1 = LEPS_PRODUCT.to_vec();

    // Interpolate along the reaction path
    for i in 0..10 {
        let t = i as f64 / 9.0;
        let x: Vec<f64> = x0
            .iter()
            .zip(x1.iter())
            .map(|(a, b)| a + t * (b - a))
            .collect();
        let (e, g) = oracle(&x);
        let _ = td.add_point(&x, e, &g);
    }

    // Off-path perturbations near transition state region
    let x_mid: Vec<f64> = x0
        .iter()
        .zip(x1.iter())
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let perp_offsets: &[f64] = &[0.05, -0.05, 0.08, -0.08, 0.03];
    for (idx, &off) in perp_offsets.iter().enumerate() {
        let mut x = x_mid.clone();
        // Perturb different coordinates for diversity
        x[3 + (idx % 3)] += off;
        let (e, g) = oracle(&x);
        let _ = td.add_point(&x, e, &g);
    }

    let n = td.npoints();
    eprintln!("Training points: {}, dim: {}", n, dim);

    // Train GP with SCG to find MAP optimum
    let kernel = Kernel::MolInvDist(MolInvDistSE::isotropic(1.0, 1.0, vec![]));
    let kernel = init_kernel(&td, &kernel);
    let (w_prior, prior_var) = training_prior(&kernel);
    let (y, _y_mean, _y_std) = td.normalize();
    let mut gp = GPModel::new(kernel.clone(), &td, y, 0.001, 0.001, 1e-8)
        .expect("Failed to create GP model");
    train_model(&mut gp, 200, false);

    // Extract trained hyperparameters and convert to log-space for plotting
    let (sv, ils) = match &gp.kernel {
        Kernel::MolInvDist(k) => (k.signal_variance, k.inv_lengthscales[0]),
        Kernel::Cartesian(k) => (k.signal_variance, k.inv_lengthscale),
    };
    let opt_ls2 = rgsafemath_core::ln_certified(sv); // log(sigma^2)
    let opt_lt = rgsafemath_core::ln_certified(ils); // log(theta) (isotropic: all same)
    eprintln!(
        "SCG MAP optimum: log_sigma2 = {:.3}, log_theta = {:.3}",
        opt_ls2, opt_lt
    );

    // Evaluate the same posterior as the fit, with the starting kernel as template.
    let data = NllData {
        x_data: &gp.x_data,
        dim: gp.dim,
        n: gp.n_train,
        y: &gp.y,
        template: &kernel,
    };
    let noise = NllNoise {
        noise_e: gp.noise_var,
        noise_g: gp.grad_noise_var,
        jitter: gp.jitter,
        const_sigma2: gp.const_sigma2,
    };
    let prior = NllPrior {
        w_prior: &w_prior,
        prior_var: &prior_var,
        prior_dof: gp.prior_dof,
        prior_s2: gp.prior_s2,
        prior_mu: gp.prior_mu,
    };

    // Grid sweep centered on SCG optimum (+/- 3 in each direction)
    let n_grid = 50;
    let ls2_lo = (opt_ls2 - 3.0).max(-4.0);
    let ls2_hi = (opt_ls2 + 3.0).min(4.0);
    let lt_lo = (opt_lt - 3.0).max(-3.0);
    let lt_hi = (opt_lt + 3.0).min(5.0);

    let log_sigma2_range: Vec<f64> = (0..n_grid)
        .map(|i| ls2_lo + (ls2_hi - ls2_lo) * i as f64 / (n_grid - 1) as f64)
        .collect();
    let log_theta_range: Vec<f64> = (0..n_grid)
        .map(|i| lt_lo + (lt_hi - lt_lo) * i as f64 / (n_grid - 1) as f64)
        .collect();

    let outfile = "leps_nll_landscape.jsonl";
    let mut f = std::fs::File::create(outfile).expect("Failed to create output file");

    let mut n_finite = 0;
    let mut n_inf = 0;

    for &ls2 in &log_sigma2_range {
        for &lt in &log_theta_range {
            let (nll, grad) = nll_and_grad(&[ls2, lt], &data, &noise, &prior);
            if nll.is_finite() {
                let grad_norm: f64 = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
                writeln!(
                    f,
                    r#"{{"log_sigma2":{},"log_theta":{},"nll":{},"grad_norm":{}}}"#,
                    ls2, lt, nll, grad_norm
                )
                .expect("Failed to write to output file");
                n_finite += 1;
            } else {
                n_inf += 1;
            }
        }
    }

    // Write the fitted point separately, since it need not lie on a grid node.
    let (score, grad) = nll_and_grad(&[opt_ls2, opt_lt], &data, &noise, &prior);
    let grad_norm = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(score.is_finite() && grad_norm.is_finite());
    writeln!(
        f,
        r#"{{"type":"scg_optimum","log_sigma2":{},"log_theta":{},"fit_nll":{},"fit_grad_norm":{}}}"#,
        opt_ls2, opt_lt, score, grad_norm
    )
    .expect("Failed to write optimum");

    eprintln!(
        "NLL landscape: {} finite points, {} infeasible (Cholesky failure or barrier)",
        n_finite, n_inf
    );
    eprintln!(
        "Grid: log_sigma2 in [{:.1}, {:.1}], log_theta in [{:.1}, {:.1}]",
        log_sigma2_range[0],
        log_sigma2_range.last().unwrap(),
        log_theta_range[0],
        log_theta_range.last().unwrap()
    );
    eprintln!("Output: {}", outfile);
}
