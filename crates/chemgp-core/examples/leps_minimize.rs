//! GP minimize vs direct minimize on LEPS surface.
//!
//! Compare both energy traces and maximum atomic forces at the same tolerance.

use chemgp_core::benchmarking::minimization_evaluations;
use chemgp_core::benchmarking::{
    linear_prior, linear_prior_candidates, nearest_linear_prior, output_path, seed_training_data,
    BenchmarkVariant,
};
use chemgp_core::kernel::{Kernel, MolInvDistSE};
use chemgp_core::lbfgs::LbfgsHistory;
use chemgp_core::minimize::{gp_minimize, MinimizationConfig};
use chemgp_core::neb_path::max_atom_force;
use chemgp_core::potentials::{leps_energy_gradient, LEPS_REACTANT};

use std::io::Write;

fn max_atomic_force(gradient: &[f64]) -> f64 {
    max_atom_force(gradient, gradient.len() / 3, 3)
}

fn direct_minimize(initial: &[f64], tolerance: f64) -> (Vec<f64>, Vec<f64>) {
    let mut x = initial.to_vec();
    let mut energies = Vec::new();
    let mut forces = Vec::new();
    let mut history = LbfgsHistory::new(10);
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;

    for _ in 0..200 {
        let (energy, gradient) = leps_energy_gradient(&x);
        let force = max_atomic_force(&gradient);
        energies.push(energy);
        forces.push(force);
        if force < tolerance {
            break;
        }

        if let Some((point, grad)) = previous {
            let s = x.iter().zip(point).map(|(a, b)| a - b).collect();
            let y = gradient.iter().zip(grad).map(|(a, b)| a - b).collect();
            history.push_pair(s, y);
        }

        // The potential returns dE/dx. L-BFGS supplies the minus sign.
        let step = history.compute_direction(&gradient);
        previous = Some((x.clone(), gradient));
        let norm = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale = if norm > 0.1 { 0.1 / norm } else { 1.0 };
        for (coordinate, delta) in x.iter_mut().zip(step) {
            *coordinate += scale * delta;
        }
    }

    (energies, forces)
}

fn main() {
    let oracle = |x: &[f64]| -> (f64, Vec<f64>) { leps_energy_gradient(x) };
    let x_init = LEPS_REACTANT.to_vec();

    // GP minimize
    let kernel = Kernel::MolInvDist(MolInvDistSE::isotropic(1.0, 1.0, vec![]));
    let mut gp_cfg = MinimizationConfig {
        max_iter: 100,
        max_oracle_calls: 50,
        conv_tol: 0.01,
        verbose: false,
        ..MinimizationConfig::default()
    };

    let variant = BenchmarkVariant::from_env();
    let mut gp_training_data = None;
    let mut seeding = 0;
    if variant.uses_prior() {
        let (td_seed, observations) = seed_training_data(
            &oracle,
            &x_init,
            gp_cfg.n_initial_perturb,
            gp_cfg.perturb_scale,
            gp_cfg.seed,
        );
        seeding = observations.len();
        let best_obs = observations
            .iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .expect("No benchmark observations found");
        let worst_obs = observations
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .expect("No benchmark observations found");
        gp_cfg.prior_mean = match variant {
            BenchmarkVariant::Chemgp => gp_cfg.prior_mean.clone(),
            BenchmarkVariant::PhysicalPrior => linear_prior(
                &observations[0].0,
                observations[0].1,
                &observations[0].2,
                "initial",
            ),
            BenchmarkVariant::AdaptivePrior => {
                gp_cfg.adaptive_prior_candidates = linear_prior_candidates(&[
                    (
                        "initial",
                        observations[0].0.as_slice(),
                        observations[0].1,
                        observations[0].2.as_slice(),
                    ),
                    (
                        "best_sample",
                        best_obs.0.as_slice(),
                        best_obs.1,
                        best_obs.2.as_slice(),
                    ),
                ]);
                gp_cfg.prior_mean.clone()
            }
            BenchmarkVariant::RecycledLocalPes => nearest_linear_prior(&[
                (
                    "initial",
                    observations[0].0.as_slice(),
                    observations[0].1,
                    observations[0].2.as_slice(),
                ),
                (
                    "best_sample",
                    best_obs.0.as_slice(),
                    best_obs.1,
                    best_obs.2.as_slice(),
                ),
                (
                    "worst_sample",
                    worst_obs.0.as_slice(),
                    worst_obs.1,
                    worst_obs.2.as_slice(),
                ),
            ]),
        };
        gp_training_data = Some(td_seed);
    }

    let gp_label = variant.label();
    let gp_result = gp_minimize(&oracle, &x_init, &kernel, &gp_cfg, gp_training_data);

    // Re-evaluate forces at each GP trajectory point for plotting
    let mut gp_forces: Vec<f64> = Vec::new();
    for pt in &gp_result.trajectory {
        let (_, g) = oracle(pt);
        gp_forces.push(max_atomic_force(&g));
    }

    let (direct_energies, direct_forces) = direct_minimize(&x_init, gp_cfg.conv_tol);
    let direct_calls = direct_energies.len();

    let outfile = output_path("leps_minimize_comparison.jsonl");
    let mut f = std::fs::File::create(&outfile).expect("Failed to create output file");

    // GP trajectory
    for (i, (e, max_f)) in gp_result.energies.iter().zip(gp_forces.iter()).enumerate() {
        writeln!(
            f,
            r#"{{"method":"{}","step":{},"energy":{},"max_fatom":{},"oracle_calls":{}}}"#,
            gp_label, i, e, max_f, gp_result.trajectory_calls[i]
        )
        .expect("Failed to write to output file");
    }

    // Direct trajectory
    for (i, (e, max_f)) in direct_energies.iter().zip(direct_forces.iter()).enumerate() {
        writeln!(
            f,
            r#"{{"method":"classical","step":{},"energy":{},"max_fatom":{},"oracle_calls":{}}}"#,
            i,
            e,
            max_f,
            i + 1
        )
        .expect("Failed to write to output file");
    }

    // Summary
    writeln!(f, r#"{{"summary":true,"gp_method":"{}","gp_calls":{},"gp_evaluations":{},"gp_energy":{},"gp_converged":{},"direct_calls":{},"direct_energy":{},"conv_tol":{}}}"#,
        gp_label,
        gp_result.calls.budget_used(),
        minimization_evaluations(&gp_result, seeding, gp_forces.len()),
        gp_result.e_final, gp_result.converged,
        direct_calls, direct_energies.last().unwrap_or(&f64::NAN), gp_cfg.conv_tol)
        .expect("Failed to write to output file");

    eprintln!(
        "GP minimize: {} solver calls, final E = {:.6}, converged = {}",
        gp_result.oracle_calls, gp_result.e_final, gp_result.converged
    );
    eprintln!(
        "Direct minimize: {} oracle calls, final E = {:.6}",
        direct_calls,
        direct_energies.last().unwrap_or(&f64::NAN)
    );
    eprintln!("Output: {}", outfile);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_search_descends_from_the_reactant_and_meets_the_force_tolerance() {
        let (energies, forces) = direct_minimize(&LEPS_REACTANT, 0.01);
        assert_eq!(energies.len(), forces.len());
        assert!(energies[1] < energies[0]);
        assert!(energies.last().unwrap() < &energies[0]);
        assert!(*forces.last().unwrap() < 0.01);
    }

    #[test]
    fn atomic_force_is_a_vector_norm() {
        assert_eq!(max_atomic_force(&[3.0, 4.0, 0.0, 0.0, 0.0, 4.5]), 5.0);
    }
}
