# Read the published data

The [Materials Cloud record](https://doi.org/10.24435/materialscloud:6e-xs) for Rohit Goswami's [tutorial review](https://doi.org/10.1021/acsphyschemau.6c00038) contains the example traces, plots and molecular inputs. To inspect a published number, use the archive dated 17 April 2026. To repeat a calculation with the current library, use the [figure instructions](../scripts/figures/README.org). Solver behavior and the figures generated from a new run can differ from the archive.

## Verify the inputs

Download `chemgp_tutorial_data.tar.xz` from the record. With Python 3.11 or newer, run the following command at the root of the ChemGP checkout, passing the path to the file.

``` bash
python scripts/figures/check_archive.py chemgp_tutorial_data.tar.xz
```

The check reads the compressed file without extracting it. It verifies the archive digest, counts 110 regular files and checks the five inputs listed in [archive.toml](archive.toml). The tar listing also has ten directories. Without a file argument the command checks the copies in the checkout alone.

Two files in the manual reproduce the original molecular data.

| File in the archive                | File under `docs/source/data/` |
|------------------------------------|--------------------------------|
| `petmad_minimize_comparison.jsonl` | `system100_minimize.jsonl`     |
| `system100_neb_comparison.jsonl`   | `system100_neb.jsonl`          |

The [relaxation](https://chemgp.rgoswami.me/tutorials/production_minimize.html) and [band](https://chemgp.rgoswami.me/tutorials/production_neb.html) chapters explain the stopping conditions. The archive also contains `config/eon_serve_petmad.ini`, an exported weights file and its checkpoint. The two weight files have different digests.

## Locate a plot

To inspect the published plots, extract the verified tarball into an empty directory beside the download. From the directory containing the tarball run

``` bash
mkdir chemgp-data
tar -xJf chemgp_tutorial_data.tar.xz -C chemgp-data
cd chemgp-data/scripts/figures/tutorial/output
ls *.pdf
```

This directory contains 18 PDFs and 18 HDF5 files. It also stores copies of the 17 JSON Lines files in the archive root. The original `.png` files are in `docs/source/_static/figures/` relative to that root. The coordinate files use the eOn `.con` format. The accompanying `.dat` files record the path through the images.

## Figure inventory

The table below lists each figure against its surface, including the remote procedure call (RPC) dimer surface and the London-Eyring-Polanyi-Sato (LEPS) surface.

| Figure | PDF                               | Surface    |
|--------|-----------------------------------|------------|
| 3      | `mb_gp_progression.pdf`           | MB 2D      |
| 4      | `mb_variance.pdf`                 | MB 2D      |
| 7      | `mb_hyperparams.pdf`              | MB 2D      |
| 9      | `rpc_dimer_convergence.pdf`       | C3H5 (RPC) |
| 11     | `mb_trust_region.pdf`             | MB 2D      |
| 12     | `mb_neb.pdf`                      | MB 2D      |
| 13     | `leps_neb.pdf`                    | LEPS 9D    |
| 14     | `leps_aie_oie.pdf`                | LEPS 9D    |
| 15     | `leps_minimize_convergence.pdf`   | LEPS 9D    |
| 18     | `leps_fps.pdf`                    | LEPS 9D    |
| 19     | `leps_rff_quality.pdf`            | LEPS 9D    |
| 20     | `petmad_minimize_convergence.pdf` | PET-MAD    |
| 21     | `system100_convergence.pdf`       | PET-MAD    |
| 22     | `system100_neb_profile.pdf`       | PET-MAD    |
| 23     | `system100_neb_landscape.pdf`     | PET-MAD    |
| S3     | `leps_nll_landscape.pdf`          | LEPS 9D    |

The additional PDFs are `mb_gp_progression_scattered.pdf` and `petmad_rff_quality.pdf`. For the derivations, see [proofs](../scripts/proofs/) and [symbolic checks](../scripts/sympy/) in the source repository.

## Citation and license

Cite both the [article](https://doi.org/10.1021/acsphyschemau.6c00038) and the [dataset](https://doi.org/10.24435/materialscloud:6e-xs) when reporting results from the archive. The [citation file](../CITATION.cff) records their titles and identifiers. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ChemGP source code uses the [Massachusetts Institute of Technology (MIT) license](../LICENSE).
