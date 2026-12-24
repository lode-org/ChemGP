# Reproduce the manual plots

Run the commands below from the ChemGP workspace root. The manual uses six analytic examples and two archived molecular traces. It requires no potential server. Use a stable Rust toolchain, uv, Poppler's `pdftoppm` and ImageMagick 7 (`magick`). The renderer declares its Python dependencies.

## Generate the example traces

``` bash
cargo run --release --locked --example mb_gp_quality
cargo run --release --locked --example mb_minimize
cargo run --release --locked --example leps_minimize
cargo run --release --locked --example leps_dimer
cargo run --release --locked --example leps_neb
cargo run --release --locked --example leps_rff_quality
```

Keep the default file names. In particular, unset `CHEMGP_BENCH_OUTPUT` and `CHEMGP_BENCH_VARIANT` before running the examples. The commands write JSON Lines files to the workspace root. Each new run can replace an existing trace.

## Render and check the results

``` bash
uv run --no-project --python 3.12 python scripts/figures/check_archive.py
uv run --script scripts/figures/render.py
```

The first command checks the two traces and the server configuration against the published data. The second reads [manual.toml](manual.toml) and runs each plotter. It writes PDFs under `scripts/figures/tutorial/output/` and 13 PNGs under `docs/source/figures/`. The manual uses the PNGs. Once the PDFs exist, `pixi run -e docs cpfigs` repeats only the conversion.

- Check that the LEPS plot marks the reactant at (0.742, 3.0). The plot reads the grid and both endpoints from the band trace.
- Compare the maximum force with the tolerance stored in that run. On the LEPS example only the classical band reaches the threshold.
- The training panels show 3, 8, 15 and 30 observations with the same energy scale. Compare the contours with the analytic grid in `mb_gp_quality.jsonl`.
- The two molecular plots use `docs/source/data/`. A calculation in the workspace root leaves these archived inputs unchanged.

If a file is missing, look up the input in `manual.toml` and repeat the corresponding example. A missing grid point is an error. A missing stationary point in a band that did not converge can be expected.

# Inspect the published data

The [Materials Cloud archive](https://doi.org/10.24435/materialscloud:6e-xs) supplies the plots and raw data associated with the [article](https://doi.org/10.1021/acsphyschemau.6c00038). Use the [archive guide](../../docs/readme_materialscloudarchive.org) for the checksums, layout and figure numbers. Keep the extracted files separate from any new runs.

The archive and the manual use some of the same PDF names. The manual plots show the current solver outputs. For example, the minimization compares a direct L-BFGS search with a GP search using the same per-atom force test. To inspect a published value use the PDF and trace in the archive.

# Run the article workflow

The [figure inventory](tutorial/README.org) maps examples to the HDF5 inputs and PDFs in the Snakemake workflow. Use this workflow in a separate clean workspace to avoid mixing its outputs with the manual plots. The `dev` Pixi environment includes Snakemake, the converters and the plotting package. The first command below lists the planned analytic work. The second runs it.

``` bash
pixi run -e dev snakemake -n -s scripts/figures/Snakefile standalone_pngs
pixi run -e dev figures
```

The molecular runs need an eOn server with the potential specified in `config/eon_serve_petmad.ini`. Use the exported file from the verified archive at the path in `model_path`. Start the server from the root of the workspace in one terminal.

``` bash
pixi run -e rpc serve-petmad
```

Once it listens on port 12345, use another terminal in the workspace to run the molecular examples. Keep the same server running until the last call returns.

``` bash
pixi run -e rpc rpc-examples
pixi run -e rpc rpc-figures
```

These tasks use the new molecular traces. The manual renderer reads the archived pair explicitly. Use the [molecular tutorial](https://chemgp.rgoswami.me/tutorials/production_minimize.html) to check the input structure and the force criterion. Stop the server with Ctrl-C. Record the program versions, inputs and configuration with your results.

# Maintain the figures

Edit the Org guides and the TOML plot definitions. Run `scripts/export-readmes.sh` to refresh the Markdown copies used by the repository and data packaging. Keep the license and attribution with any redistributed data. The [code license](../../LICENSE) covers the software. The [data record](https://archive.materialscloud.org/records/vks5n-d9824) gives the terms for the published files.
