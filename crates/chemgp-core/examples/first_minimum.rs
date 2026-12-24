//! A LEPS relaxation and a prediction at one of the sampled geometries.
//! Edit the Rust block in CHEATSHEET.org and tangle it with Org.

use chemgp_core::error::GpResult;
use chemgp_core::kernel::{Kernel, MolInvDistSE};
use chemgp_core::minimize::{gp_minimize, MinimizationConfig};
use chemgp_core::neb_path::max_atom_force;
use chemgp_core::potentials::{leps_energy_gradient, LEPS_REACTANT};
use chemgp_core::predict::predict_with_variance;
use chemgp_core::train::{prepare_training_targets, train_model};
use chemgp_core::types::{init_kernel, GPModel};

fn main() -> GpResult<()> {
    let kernel = Kernel::MolInvDist(MolInvDistSE::isotropic(1.0, 1.0, vec![]));
    let config = MinimizationConfig {
        max_iter: 100,
        max_oracle_calls: 50,
        conv_tol: 0.01,
        verbose: false,
        ..Default::default()
    };
    let result = gp_minimize(
        &leps_energy_gradient,
        &LEPS_REACTANT,
        &kernel,
        &config,
        None,
    );
    let force = max_atom_force(&result.g_final, LEPS_REACTANT.len() / 3, 3);
    println!(
        "{} E={:.6} max_force={force:.6}",
        result.stop_reason, result.e_final
    );
    assert!(result.converged && force < config.conv_tol);

    let samples = &result.final_training_data;
    assert!(samples.npoints() > 1);
    let (targets, reference) = prepare_training_targets(samples);
    let fitted = init_kernel(samples, &kernel);
    let mut model = GPModel::new(fitted, samples, targets, 1e-6, 1e-4, 1e-6)?;
    train_model(&mut model, 100, false);
    let (mean, variance) = predict_with_variance(&model, samples.col(0), 1);
    assert_eq!(mean.len(), 1 + LEPS_REACTANT.len());
    assert_eq!(variance.len(), mean.len());
    assert!(mean.iter().chain(&variance).all(|v| v.is_finite()));
    println!(
        "first energy={reference:.6} prediction={:.6}",
        reference + mean[0]
    );
    Ok(())
}
