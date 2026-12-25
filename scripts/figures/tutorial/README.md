# Article figure inventory

For a first calculation see [Quickstart](../../../docs/orgmode/quickstart.org).
The [rendering guide](../README.md) describes the manual plots and the archived figures.
This page lists the files produced by the article workflow under `scripts/figures/tutorial/`.

## Trace a figure back to its input

For example, the profile in `system100_neb_profile.pdf` uses `system100_neb.h5`.
Look up the conversion in [the HDF5 converter](../../jsonl_to_h5.py) and compare the energy at each image with the reported band in `system100_neb_comparison.jsonl`.
Check the units and the reference energy before comparing methods.

- [The standalone configuration](figures_standalone.toml) selects the plots from analytic surfaces.
- [figures.toml](figures.toml) adds the molecular calculations.
- [landscape.toml](landscape.toml) selects the band coordinates and energy data for the landscape plot.
  The [Snakefile](../Snakefile) lists the saddle and comparison paths that it also needs.

## HDF5 file structure

The converter writes data to `output/{stem}.h5` using these groups:

| Group | Purpose | Converter function |
|----|----|----|
| `/table` | Tabular data (convergence curves, RFF metrics) | `h5_write_table()` |
| `/grids/{name}` | 2D matrices (PES energy, GP variance) | `h5_write_grid()` |
| `/paths/{name}` | Ordered point sequences (NEB paths) | `h5_write_path()` |
| `/points/{name}` | Unordered point sets (minima, training pts) | `h5_write_points()` |
| root attrs | Scalar metadata (convergence status, thresholds) | via `h5py` attrs |

Grid datasets store `x_range`, `y_range`, `x_length`, `y_length` as HDF5 attributes so plotters reconstruct the exact axis ranges.

## Example registry

### Standalone examples (12, no server)

| Example              | Output JSONL                                      |
|----------------------|---------------------------------------------------|
| `leps_minimize`      | `leps_minimize_comparison.jsonl`                  |
| `leps_dimer`         | `leps_dimer_comparison.jsonl`                     |
| `leps_neb`           | `leps_neb_comparison.jsonl`                       |
| `leps_rff_quality`   | `leps_rff_quality.jsonl`                          |
| `leps_fps`           | `leps_fps.jsonl`                                  |
| `leps_nll_landscape` | `leps_nll_landscape.jsonl`                        |
| `mb_minimize`        | `mb_minimize_comparison.jsonl`                    |
| `mb_dimer`           | `mb_dimer_comparison.jsonl`                       |
| `mb_neb`             | `mb_neb.jsonl`                                    |
| `mb_gp_quality`      | `mb_gp_quality.jsonl` (+ `mb_gp_scattered.jsonl`) |
| `mb_hyperparams`     | `mb_hyperparams.jsonl`                            |
| `mb_trust`           | `mb_trust.jsonl`                                  |

### RPC examples (4, server required)

| Example              | Features       | Output JSONL                       |
|----------------------|----------------|------------------------------------|
| `petmad_minimize`    | `rgpot`        | `petmad_minimize_comparison.jsonl` |
| `rpc_dimer`          | `io,rgpot`     | `rpc_dimer.jsonl`                  |
| `petmad_rff_quality` | `io,rgpot`     | `petmad_rff_quality.jsonl`         |
| `system100_neb`      | `io,rgpot,cli` | `system100_neb_comparison.jsonl`   |

## Figure inventory

### Standalone PDFs (12)

| PDF                               | Source HDF5          | Plot type   |
|-----------------------------------|----------------------|-------------|
| `leps_minimize_convergence.pdf`   | `leps_minimize.h5`   | convergence |
| `leps_neb.pdf`                    | `leps_neb.h5`        | surface     |
| `leps_aie_oie.pdf`                | `leps_aie_oie.h5`    | convergence |
| `leps_rff_quality.pdf`            | `leps_rff.h5`        | rff         |
| `leps_fps.pdf`                    | `leps_fps.h5`        | fps         |
| `leps_nll_landscape.pdf`          | `leps_nll.h5`        | nll         |
| `mb_neb.pdf`                      | `mb_neb.h5`          | surface     |
| `mb_gp_progression.pdf`           | `mb_gp.h5`           | quality     |
| `mb_gp_progression_scattered.pdf` | `mb_gp_scattered.h5` | quality     |
| `mb_hyperparams.pdf`              | `mb_hyperparams.h5`  | sensitivity |
| `mb_trust_region.pdf`             | `mb_trust.h5`        | trust       |
| `mb_variance.pdf`                 | `mb_variance.h5`     | variance    |

### RPC PDFs (5)

| PDF                               | Source HDF5                | Plot type   |
|-----------------------------------|----------------------------|-------------|
| `petmad_minimize_convergence.pdf` | `petmad_minimize.h5`       | convergence |
| `petmad_rff_quality.pdf`          | `petmad_rff.h5`            | rff         |
| `rpc_dimer_convergence.pdf`       | `rpc_dimer.h5`             | convergence |
| `system100_convergence.pdf`       | `system100_convergence.h5` | convergence |
| `system100_neb_profile.pdf`       | `system100_neb.h5`         | profile     |

### Landscape PDFs (1)

| PDF | Source | Plot type |
|----|----|----|
| `system100_neb_landscape.pdf` | `system100_neb_oie.dat` + `system100_neb_path_oie.con` | landscape |

## Add an article plot

1. Add an example under `crates/chemgp-core/examples/` and choose a distinct output file.
   Record the units and the stopping condition.
2. Add the conversion to `scripts/jsonl_to_h5.py`.
   Check the stored arrays against the input trace, including the order of images.
3. Register the input and output in the matching TOML files.
   Add the example and file names to the Snakefile rules.
4. Inspect the plan with Snakemake's `-n` option.
   Check the rendered plot and the underlying values together.
   Update the inventory above.

The figure list for the online manual lives in [manual.toml](../manual.toml).
A change to the article inventory alone leaves that list unchanged.
