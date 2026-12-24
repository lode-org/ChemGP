# ChemGP

ChemGP is a Rust library for finding minima, saddle points and paths between molecular structures. It fits a Gaussian process (GP) to energies and gradients. A trial step on that model can be cheaper than a call to the potential. The force from the potential tells you whether to stop.

[Manual](https://chemgp.rgoswami.me/) \| [First calculation](https://chemgp.rgoswami.me/quickstart.html) \| [Rust API](https://chemgp.rgoswami.me/rustdoc/chemgp_core/) \| [Test results](https://github.com/lode-org/ChemGP/actions/workflows/CI.yml)

## Run a two-dimensional example

From a source checkout with a current stable Rust toolchain, run

``` bash
cargo test --locked -p chemgp-core
cargo run --release --locked --example mb_minimize
tail -n 1 mb_minimize_comparison.jsonl
```

Both methods start at `(0.4, 0.2)` on the Muller-Brown surface. The last line reports `gp_converged`, the two energies and the number of potential evaluations each method used. A run can spend all 50 GP calls without meeting the gradient tolerance. The [worked example](https://chemgp.rgoswami.me/quickstart.html) shows how to recognize that outcome and how to read the individual steps.

## Choose an example

Each of these examples uses an analytic surface. No server or weights file is required.

| Goal | Example | What to check |
|----|----|----|
| Relax three atoms | `leps_minimize` | Final energy and largest atomic force |
| Locate a first-order saddle | `leps_dimer` | Force and sign of the curvature |
| Connect two minima | `leps_neb` | Largest force along the band |

``` bash
cargo run --release --locked --example leps_minimize
cargo run --release --locked --example leps_dimer
cargo run --release --locked --example leps_neb
```

Use `CartesianSE` for coordinates on the plane and `MolInvDistSE` for molecular inputs represented by inverse interatomic distances. The [kernel tutorial](https://chemgp.rgoswami.me/tutorials/molecular_kernels.html) explains which changes of coordinates leave the molecular prediction unchanged.

## Reproduce a comparison

See the [benchmark instructions](benchmarks/README.org) for the case definitions and the [figure workflow](scripts/figures/README.org) for plotting the traces. Keep the initial coordinates, force tolerance and call budget with the result. A comparison of call counts needs matching endpoints and converged runs. Report elapsed time separately, as fitting the model also takes time.

## Build the manual

Edit the Org files under [docs/orgmode](docs/orgmode/). From the workspace root on Linux x86-64, build the Rust API and the Sphinx manual.

``` bash
cargo doc --locked --no-deps -p chemgp-core --target-dir target/rust-api
pixi run -e docs docbld
```

Open `docs/build/index.html`. The build exports the Org sources with Emacs and includes the API under `docs/build/rustdoc/`.

Edit [README.org](README.org) to change this page. The export uses Pandoc to update the copies for Cargo and the figure archive.

``` bash
scripts/export-readmes.sh
scripts/export-readmes.sh --check
```

## Citation and license

Rohit Goswami, [A Tutorial Review of Bayesian Optimization with Gaussian Processes to Accelerate Stationary Point Searches](https://doi.org/10.1021/acsphyschemau.6c00038), *ACS Physical Chemistry Au* 6 (4), 633-664 (2026). See [CITATION.cff](CITATION.cff) for citation metadata.

The [Materials Cloud dataset](https://doi.org/10.24435/materialscloud:6e-xs) contains the figures and traces from the article. For the archive layout and attribution see the [archive guide](docs/readme_materialscloudarchive.org). ChemGP uses the [MIT license](LICENSE).
