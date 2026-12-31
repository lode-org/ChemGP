# Changelog

All notable changes to chemgp-core are documented here.
This project uses [towncrier](https://towncrier.readthedocs.io/) for changelog management.

<!-- towncrier release notes start -->

## [0.2.0] - 2026-12-31

### Features

- Upgrade `chemgp-core` to `rgsafemath-core` 0.25.0 from crates.io with certified reductions, elementary functions, compensated Cholesky, and `OzakiMode::Accurate` for Gaussian-process kernels, L-BFGS, dimer, NEB, and RMSD.
- Add `clippy.toml` host-math lint guard banning uncertified floating-point elementary calls.

