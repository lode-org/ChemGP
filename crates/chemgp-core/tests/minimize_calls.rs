//! Count calls at the potential boundary, including rejected observations.
use chemgp_core::kernel::{CartesianSE, Kernel, MolInvDistSE};
use chemgp_core::minimize::{gp_minimize, MinimizationConfig};
use chemgp_core::potentials::{leps_energy_gradient, LEPS_REACTANT};
use chemgp_core::types::TrainingData;
use chemgp_core::StopReason;
use std::cell::Cell;
use std::rc::Rc;

#[test]
fn rejected_perturbations_use_the_budget() {
    let observed = Rc::new(Cell::new(0usize));
    let calls = Rc::clone(&observed);
    let potential = move |x: &[f64]| {
        calls.set(calls.get() + 1);
        let energy = if x == [0., 0.] { 0. } else { f64::INFINITY };
        (energy, vec![0., 0.])
    };
    let config = MinimizationConfig {
        max_oracle_calls: 3,
        n_initial_perturb: 5,
        max_iter: 0,
        verbose: false,
        ..Default::default()
    };
    let kernel = Kernel::Cartesian(CartesianSE::new(1., 1.));
    let result = gp_minimize(&potential, &[0., 0.], &kernel, &config, None);
    assert_eq!(result.final_training_data.npoints(), 1);
    assert_eq!(observed.get(), 4); // start, two failed trials, final check
    assert_eq!(result.oracle_calls, observed.get());
}

#[test]
fn supplied_observations_are_not_new_evaluations() {
    let mut data = TrainingData::new(2);
    data.add_point(&[0., 0.], 0., &[0., 0.]).unwrap();
    data.add_point(&[1., 0.], 1., &[2., 0.]).unwrap();
    let observed = Rc::new(Cell::new(0usize));
    let calls = Rc::clone(&observed);
    let potential = move |x: &[f64]| {
        calls.set(calls.get() + 1);
        (x[0].powi(2), vec![2. * x[0], 0.])
    };
    let config = MinimizationConfig {
        max_oracle_calls: 2,
        verbose: false,
        ..Default::default()
    };
    let kernel = Kernel::Cartesian(CartesianSE::new(1., 1.));
    let result = gp_minimize(&potential, &[1., 0.], &kernel, &config, Some(data));
    assert_eq!(result.stop_reason, StopReason::OracleCap);
    assert_eq!(observed.get(), 1); // only the check at the returned point
    assert_eq!(result.oracle_calls, observed.get());
    assert_eq!(result.e_final, 1.);
    assert_eq!(result.g_final, [2., 0.]);
}

#[test]
fn leps_counts_every_call_through_convergence() {
    let observed = Rc::new(Cell::new(0usize));
    let calls = Rc::clone(&observed);
    let potential = move |x: &[f64]| {
        calls.set(calls.get() + 1);
        leps_energy_gradient(x)
    };
    let config = MinimizationConfig {
        max_iter: 100,
        max_oracle_calls: 50,
        conv_tol: 0.01,
        verbose: false,
        ..Default::default()
    };
    let kernel = Kernel::MolInvDist(MolInvDistSE::isotropic(1., 1., vec![]));
    let result = gp_minimize(&potential, &LEPS_REACTANT, &kernel, &config, None);
    assert!(result.converged);
    assert_eq!(result.oracle_calls, observed.get());
}
