//! Paired alternating A/B benchmark: uniform compensated Cholesky (`robust_spd_factor`
//! + `spd_solve_refine` on every candidate) vs `rgweave` sparse-escalation
//! `batched_covariance_solve_adaptive` across 48 derivative-GP hyperparameter candidates
//! (44 well-conditioned + 4 near-singular long-lengthscale candidates).

use std::hint::black_box;
use std::time::Instant;

use chemgp_core::covariance::{build_full_covariance, robust_spd_factor};
use chemgp_core::kernel::{CartesianSE, Kernel};
use chemgp_core::types::GPNoiseParams;
use chemgp_core::weave::{batched_covariance_solve_adaptive, default_gp_solve_budget};
use rgsafemath_core::{spd_solve_refine, StorageOrder};

fn build_problem() -> (Vec<f64>, Vec<f64>, Vec<Kernel>, GPNoiseParams, usize, usize) {
    let dim = 3usize;
    let n = 16usize;
    let mut x_data = Vec::with_capacity(n * dim);
    for i in 0..n {
        if i == n - 1 {
            // Very close duplicate of point n-2 to induce high condition number at long lengthscale
            let base = (n - 2) * dim;
            x_data.push(x_data[base] + 2e-3);
            x_data.push(x_data[base + 1] - 1e-3);
            x_data.push(x_data[base + 2] + 1.5e-3);
        } else {
            let f = i as f64;
            x_data.push(f * 0.42);
            x_data.push(((i * 5) % 11) as f64 * 0.18 - 0.9);
            x_data.push(((i * 3) % 7) as f64 * 0.22 - 0.6);
        }
    }
    let m = n * (1 + dim);
    let y: Vec<f64> = (0..m).map(|i| ((i % 13) as f64 - 6.0) * 0.25).collect();

    let mut kernels = Vec::with_capacity(48);
    for idx in 0..48usize {
        if matches!(idx, 7 | 19 | 31 | 43) {
            kernels.push(Kernel::Cartesian(CartesianSE {
                signal_variance: 2.5,
                inv_lengthscale: 0.08, // ill-conditioned candidate
            }));
        } else {
            kernels.push(Kernel::Cartesian(CartesianSE {
                signal_variance: 0.8 + (idx % 5) as f64 * 0.3,
                inv_lengthscale: 1.5 + (idx % 7) as f64 * 0.25,
            }));
        }
    }
    let noise = GPNoiseParams {
        noise_e: 1e-7,
        noise_g: 1e-7,
        jitter: 1e-9,
    };
    (x_data, y, kernels, noise, dim, n)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn main() {
    let (x_data, y, kernels, noise, dim, n) = build_problem();
    let m = n * (1 + dim);
    let budget = default_gp_solve_budget();

    let run_uniform_compensated = || {
        let t0 = Instant::now();
        let mut checksum = 0.0f64;
        for kernel in &kernels {
            let k_mat = build_full_covariance(kernel, &x_data, dim, n, &noise, 1.0);
            let (factor, k_row) = robust_spd_factor(&k_mat, 6).expect("robust_spd_factor");
            let mut x = vec![0.0; m];
            spd_solve_refine(&k_row, m, StorageOrder::RowMajor, &factor, &y, &mut x);
            checksum += x[0];
        }
        black_box(checksum);
        (t0.elapsed().as_secs_f64() * 1e3, checksum)
    };

    let run_weave_adaptive = || {
        let t0 = Instant::now();
        let res =
            batched_covariance_solve_adaptive(&kernels, &x_data, dim, n, &noise, 1.0, &y, &budget)
                .expect("adaptive solve");
        let checksum: f64 = res.alphas.iter().map(|a| a[0]).sum();
        black_box(checksum);
        (t0.elapsed().as_secs_f64() * 1e3, checksum, res.receipt)
    };

    // Warmup
    let (_, _) = run_uniform_compensated();
    let (_, _, receipt) = run_weave_adaptive();
    assert!(receipt.failed().is_empty());

    let pairs = 9usize;
    let mut comp_ms = Vec::with_capacity(pairs);
    let mut weave_ms = Vec::with_capacity(pairs);
    for p in 0..pairs {
        if p % 2 == 0 {
            comp_ms.push(run_uniform_compensated().0);
            weave_ms.push(run_weave_adaptive().0);
        } else {
            weave_ms.push(run_weave_adaptive().0);
            comp_ms.push(run_uniform_compensated().0);
        }
    }

    let med_comp = median(comp_ms);
    let med_weave = median(weave_ms);
    let speedup = med_comp / med_weave.max(1e-9);

    println!("=== ChemGP + rgweave Paired A/B Hyperparameter Covariance Solve Benchmark ===");
    println!(
        "candidates={} matrix_dim={} escalated={} rounds={}",
        kernels.len(),
        m,
        receipt.escalated(),
        receipt.rounds
    );
    println!(
        "uniform_compensated_ms={:.3} | rgweave_adaptive_ms={:.3} | speedup={:.2}x",
        med_comp, med_weave, speedup
    );
}
