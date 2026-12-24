#!/usr/bin/env python3
"""Plot System 100 runs from the examples or the two archived tutorial traces."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from _theme import CORAL, SKY, TEAL, plt

OUTDIR = Path("scripts/figures/tutorial/output")
ARCHIVE = Path("docs/source/data")


def read_run(path):
    """Separate the iteration history, final band and stopping criterion."""
    groups = defaultdict(list)
    paths = defaultdict(list)
    tolerance = None
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("summary"):
                if tolerance is not None:
                    raise ValueError(f"{path} contains multiple runs")
                tolerance = record["conv_tol"]
            elif record.get("type") == "path_energy":
                paths[record["method"]].append(record)
            elif "step" in record:
                groups[record["method"]].append(record)
    if not groups:
        raise ValueError(f"{path} contains no iterations")
    if tolerance is None or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(f"{path} needs a positive conv_tol in the run summary")
    return groups, paths, tolerance


def style(name, neb):
    """Match the recorded and current method labels to the same curves."""
    if name in {"direct_lbfgs", "direct_minimize", "classical", "neb"}:
        return ("NEB" if neb else "Direct L-BFGS", CORAL, "s")
    if name in {"gp_minimize", "chemgp"}:
        return ("GP minimization", TEAL, "o")
    if name in {"gp_neb_aie", "chemgp_aie"}:
        return ("GP-NEB AIE", TEAL, "o")
    if name in {"gp_neb_oie", "chemgp_oie"}:
        return ("GP-NEB OIE", SKY, "^")
    return (name, None, "D")


def draw_convergence(ax, groups, tolerance, *, neb):
    key = "ci_force" if neb else "max_fatom"
    for method, rows in groups.items():
        label, color, marker = style(method, neb)
        calls = [row["oracle_calls"] for row in rows]
        forces = [row[key] for row in rows]
        ax.semilogy(calls, forces, label=label, color=color, marker=marker, markersize=3)
    ax.axhline(tolerance, color="k", linewidth=0.8, linestyle="--",
               label=f"Threshold {tolerance:g} eV/" + r"$\mathrm{\AA}$")
    ax.set_xlabel("Oracle calls")
    ax.set_ylabel(("Climbing image force" if neb else "Max force per atom") + " (eV/$\\mathrm{\\AA}$)")
    ax.legend(frameon=False, fontsize=8)


def save(fig, name):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    target = OUTDIR / f"system100_{name}_convergence.pdf"
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    print(f"Wrote {target}")


def plot_petmad_minimize(path="petmad_minimize_comparison.jsonl"):
    groups, _, tolerance = read_run(path)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    draw_convergence(ax, groups, tolerance, neb=False)
    save(fig, "minimize")


def plot_system100_neb(path="system100_neb_comparison.jsonl"):
    groups, paths, tolerance = read_run(path)
    columns = 2 if paths else 1
    fig, axes = plt.subplots(1, columns, figsize=(5 * columns, 3.5), squeeze=False)
    draw_convergence(axes[0, 0], groups, tolerance, neb=True)
    if paths:
        ax = axes[0, 1]
        for method, rows in paths.items():
            label, color, marker = style(method, neb=True)
            rows.sort(key=lambda row: row["image"])
            images = [row["image"] for row in rows]
            energies = [row["energy"] - rows[0]["energy"] for row in rows]
            ax.plot(images, energies, label=label, color=color, marker=marker, markersize=4)
        ax.set_xlabel("Image index")
        ax.set_ylabel("Energy above the reactant (eV)")
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    save(fig, "neb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="use the tutorial data")
    parser.add_argument("--only", choices=("minimize", "neb"), help="draw one figure")
    args = parser.parse_args()
    if args.only != "neb":
        if args.archive:
            plot_petmad_minimize(ARCHIVE / "system100_minimize.jsonl")
        else:
            plot_petmad_minimize()
    if args.only != "minimize":
        if args.archive:
            plot_system100_neb(ARCHIVE / "system100_neb.jsonl")
        else:
            plot_system100_neb()
