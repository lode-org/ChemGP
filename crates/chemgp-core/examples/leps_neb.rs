//! NEB vs GP-NEB AIE vs GP-NEB OIE on LEPS surface.
//!
//! Compare the maximum forces and convergence flags before the call counts.

use chemgp_core::benchmarking::{
    linear_prior, nearest_linear_prior, output_path, BenchmarkVariant,
};
use chemgp_core::kernel::{Kernel, MolInvDistSE};
use chemgp_core::neb::gp_neb_aie;
use chemgp_core::neb::neb_optimize;
use chemgp_core::neb_oie::gp_neb_oie;
use chemgp_core::neb_path::NEBConfig;
use chemgp_core::potentials::{leps_energy_gradient, LEPS_PRODUCT, LEPS_REACTANT};

use std::io::Write;

fn main() {
    let oracle = |x: &[f64]| -> (f64, Vec<f64>) { leps_energy_gradient(x) };
    let x_start = LEPS_REACTANT.to_vec();
    let x_end = LEPS_PRODUCT.to_vec();

    let kernel = Kernel::MolInvDist(MolInvDistSE::isotropic(1.0, 1.0, vec![]));
    let variant = BenchmarkVariant::from_env();
    let (e_start, g_start) = oracle(&x_start);
    let (e_end, g_end) = oracle(&x_end);
    let aie_label = format!("{}_aie", variant.label());
    let oie_label = format!("{}_oie", variant.label());
    let neb_prior = match variant {
        BenchmarkVariant::Chemgp => None,
        BenchmarkVariant::PhysicalPrior => {
            Some(linear_prior(&x_start, e_start, &g_start, "reactant"))
        }
        BenchmarkVariant::AdaptivePrior | BenchmarkVariant::RecycledLocalPes => {
            Some(nearest_linear_prior(&[
                ("reactant", x_start.as_slice(), e_start, g_start.as_slice()),
                ("product", x_end.as_slice(), e_end, g_end.as_slice()),
            ]))
        }
    };

    // Standard NEB
    let neb_cfg = NEBConfig {
        images: 7,
        max_iter: 120,
        conv_tol: 0.15,
        climbing_image: false,
        verbose: false,
        ..NEBConfig::default()
    };

    eprintln!("Running standard NEB...");
    let neb_result = neb_optimize(&oracle, &x_start, &x_end, &neb_cfg);
    eprintln!(
        "  NEB: {} calls, max|F| = {:.5}, converged = {}",
        neb_result.oracle_calls,
        neb_result.history.max_force.last().unwrap_or(&f64::NAN),
        neb_result.converged
    );

    // GP-NEB AIE (per-bead subset + RFF for fast inner relax)
    let mut aie_cfg = NEBConfig {
        images: 7,
        max_outer_iter: 12,
        max_iter: 40,
        conv_tol: 0.15,
        climbing_image: false,
        gp_train_iter: 50,
        max_gp_points: 25,
        rff_features: 200,
        verbose: false,
        ..NEBConfig::default()
    };
    if let Some(prior) = neb_prior.clone() {
        aie_cfg.prior_mean = prior;
    }

    eprintln!("Running GP-NEB AIE...");
    let aie_result = gp_neb_aie(&oracle, &x_start, &x_end, &kernel, &aie_cfg);
    eprintln!(
        "  AIE: {} calls, max|F| = {:.5}, converged = {}",
        aie_result.oracle_calls,
        aie_result.history.max_force.last().unwrap_or(&f64::NAN),
        aie_result.converged
    );

    // GP-NEB OIE (one oracle call per outer iteration + RFF)
    let mut oie_cfg = NEBConfig {
        images: 7,
        max_outer_iter: 20,
        max_iter: 40,
        conv_tol: 0.15,
        climbing_image: false,
        gp_train_iter: 50,
        max_gp_points: 25,
        rff_features: 400,
        verbose: false,
        ..NEBConfig::default()
    };
    if let Some(prior) = neb_prior {
        oie_cfg.prior_mean = prior;
    }

    eprintln!("Running GP-NEB OIE...");
    let oie_result = gp_neb_oie(&oracle, &x_start, &x_end, &kernel, &oie_cfg);
    eprintln!(
        "  OIE: {} calls, max|F| = {:.5}, converged = {}",
        oie_result.oracle_calls,
        oie_result.history.max_force.last().unwrap_or(&f64::NAN),
        oie_result.converged
    );

    // Write comparison data
    let outfile = output_path("leps_neb_comparison.jsonl");
    let mut f = std::fs::File::create(&outfile).expect("Failed to create output file");

    // NEB convergence history
    for (i, (&mf, &oc)) in neb_result
        .history
        .max_force
        .iter()
        .zip(neb_result.history.oracle_calls.iter())
        .enumerate()
    {
        writeln!(
            f,
            r#"{{"method":"classical","step":{},"max_force":{},"oracle_calls":{}}}"#,
            i, mf, oc
        )
        .expect("Failed to write to output file");
    }

    // AIE convergence history
    for (i, (&mf, &oc)) in aie_result
        .history
        .max_force
        .iter()
        .zip(aie_result.history.oracle_calls.iter())
        .enumerate()
    {
        writeln!(
            f,
            r#"{{"method":"{}","step":{},"max_force":{},"oracle_calls":{}}}"#,
            aie_label, i, mf, oc
        )
        .expect("Failed to write to output file");
    }

    // OIE convergence history
    for (i, (&mf, &oc)) in oie_result
        .history
        .max_force
        .iter()
        .zip(oie_result.history.oracle_calls.iter())
        .enumerate()
    {
        writeln!(
            f,
            r#"{{"method":"{}","step":{},"max_force":{},"oracle_calls":{}}}"#,
            oie_label, i, mf, oc
        )
        .expect("Failed to write to output file");
    }

    let summary = serde_json::json!({
        "summary": true,
        "variant": variant.label(),
        "conv_tol": neb_cfg.conv_tol,
        "neb_calls": neb_result.oracle_calls,
        "neb_converged": neb_result.converged,
        "aie_calls": aie_result.oracle_calls,
        "aie_converged": aie_result.converged,
        "oie_calls": oie_result.oracle_calls,
        "oie_converged": oie_result.converged,
        "path_method": oie_label,
    });
    writeln!(f, "{summary}").expect("Failed to write the band summary");

    // LEPS energy grid in (rAB, rBC) space for contour plot
    let nx = 100;
    let ny = 100;
    let rab_min = 0.4f64;
    let rab_max = 4.0;
    let rbc_min = 0.4f64;
    let rbc_max = 4.0;
    writeln!(f, r#"{{"type":"grid_meta","nx":{},"ny":{},"rab_min":{},"rab_max":{},"rbc_min":{},"rbc_max":{}}}"#,
        nx, ny, rab_min, rab_max, rbc_min, rbc_max).expect("Failed to write to output file");

    for iy in 0..ny {
        let rbc = rbc_min + (rbc_max - rbc_min) * iy as f64 / (ny - 1) as f64;
        for ix in 0..nx {
            let rab = rab_min + (rab_max - rab_min) * ix as f64 / (nx - 1) as f64;
            let coords = [0.0, 0.0, 0.0, rab, 0.0, 0.0, rab + rbc, 0.0, 0.0];
            let (e, _) = leps_energy_gradient(&coords);
            writeln!(
                f,
                r#"{{"type":"grid","ix":{},"iy":{},"rAB":{},"rBC":{},"energy":{}}}"#,
                ix, iy, rab, rbc, e
            )
            .expect("Failed to write to output file");
        }
    }

    // Keep the last OIE path for diagnosis even when it misses the tolerance.
    for (i, img) in oie_result.path.images.iter().enumerate() {
        let rab = img[3] - img[0]; // x_B - x_A
        let rbc = img[6] - img[3]; // x_C - x_B
        writeln!(
            f,
            r#"{{"type":"neb_path","image":{},"rAB":{},"rBC":{}}}"#,
            i, rab, rbc
        )
        .expect("Failed to write to output file");
    }

    // Only a converged band supplies a candidate for saddle refinement.
    if oie_result.converged {
        let images = &oie_result.path.images;
        let n = images.len();
        if n > 2 {
            let mut best_e = f64::NEG_INFINITY;
            let mut best_idx = 1;
            for (i, image) in images.iter().enumerate().take(n - 1).skip(1) {
                let (e, _) = leps_energy_gradient(image);
                if e > best_e {
                    best_e = e;
                    best_idx = i;
                }
            }
            let img = &images[best_idx];
            let rab = img[3] - img[0];
            let rbc = img[6] - img[3];
            writeln!(
                f,
                r#"{{"type":"saddle","rAB":{},"rBC":{},"energy":{}}}"#,
                rab, rbc, best_e
            )
            .expect("Failed to write to output file");
        }
    }

    // Endpoints
    let rab_start = x_start[3] - x_start[0];
    let rbc_start = x_start[6] - x_start[3];
    let rab_end = x_end[3] - x_end[0];
    let rbc_end = x_end[6] - x_end[3];
    writeln!(
        f,
        r#"{{"type":"endpoint","label":"reactant","rAB":{},"rBC":{}}}"#,
        rab_start, rbc_start
    )
    .expect("Failed to write to output file");
    writeln!(
        f,
        r#"{{"type":"endpoint","label":"product","rAB":{},"rBC":{}}}"#,
        rab_end, rbc_end
    )
    .expect("Failed to write to output file");

    eprintln!(
        "\nSummary: NEB={} calls, AIE={} calls, OIE={} calls",
        neb_result.oracle_calls, aie_result.oracle_calls, oie_result.oracle_calls
    );
    eprintln!("Output: {}", outfile);
}
