#!/usr/bin/env python3
"""Plot potential energy surfaces for tutorial documentation.

Generates:
    mb_pes.pdf              Muller-Brown PES with stationary points
    leps_contour.pdf        LEPS 2D contour (r_AB vs r_BC)
    mb_minimize_convergence.pdf  MB minimization convergence (GP vs GD)

Usage:
    cargo run --locked --release --example mb_gp_quality
    cargo run --locked --release --example mb_minimize
    cargo run --locked --release --example leps_neb
    python scripts/plot_surfaces.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from _theme import CORAL, TEAL, YELLOW, plt
from plot_gp_quality import grid_to_arrays, load_data

OUTDIR = Path("scripts/figures/tutorial/output")

def plot_mb_pes():
    meta, minima, saddles, _, grids = load_data()
    X, Y, Z, _, _ = grid_to_arrays(grids[3], meta)

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 4.0))
    levels = np.linspace(-200, 50, 30)
    cs = ax.contourf(X, Y, Z, levels=levels, cmap="viridis", extend="both")
    ax.contour(X, Y, Z, levels=levels, colors="k", linewidths=0.3, alpha=0.4)
    fig.colorbar(cs, ax=ax, label="Energy", ticks=np.arange(-200, 51, 50), shrink=0.85)

    for i, point in enumerate(minima):
        mx, my = point["x"], point["y"]
        label = f"Min {chr(65 + i)}"
        ax.plot(mx, my, "*", color=YELLOW, markersize=12, markeredgecolor="k",
                markeredgewidth=0.5, zorder=5)
        ax.annotate(label, (mx, my), textcoords="offset points",
                    xytext=(7, 5), fontsize=9, color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1))

    for i, point in enumerate(saddles):
        sx, sy = point["x"], point["y"]
        label = f"S{i + 1}"
        ax.plot(sx, sy, "D", color=CORAL, markersize=7, markeredgecolor="k",
                markeredgewidth=0.5, zorder=5)
        ax.annotate(label, (sx, sy), textcoords="offset points",
                    xytext=(7, 5), fontsize=9, color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1))

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Muller-Brown Potential Energy Surface")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "mb_pes.pdf")
    plt.close(fig)
    print(f"Wrote {OUTDIR / 'mb_pes.pdf'}")


def leps_grid(path):
    """Read the exact surface and endpoint convention used by the band."""
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    meta = next(row for row in rows if row.get("type") == "grid_meta")
    points = [row for row in rows if row.get("type") == "grid"]
    shape = (meta["ny"], meta["nx"])
    arrays = np.full((3, *shape), np.nan)
    for point in points:
        iy, ix = point["iy"], point["ix"]
        if not (0 <= iy < shape[0] and 0 <= ix < shape[1]):
            raise ValueError("LEPS grid index out of range")
        arrays[:, iy, ix] = point["rAB"], point["rBC"], point["energy"]
    if len(points) != shape[0] * shape[1] or not np.isfinite(arrays).all():
        raise ValueError("Expected a complete LEPS grid with one energy per point")
    endpoints = {p["label"]: (p["rAB"], p["rBC"]) for p in rows if p.get("type") == "endpoint"}
    return arrays, endpoints


def plot_leps_contour():
    (R_AB, R_BC, Z), endpoints = leps_grid("leps_neb_comparison.jsonl")
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 4.5))
    levels = np.linspace(-5.0, -2.0, 30)
    cs = ax.contourf(R_AB, R_BC, Z, levels=levels, cmap="viridis",
                     extend="both")
    ax.contour(R_AB, R_BC, Z, levels=levels, colors="k", linewidths=0.3,
               alpha=0.4)
    fig.colorbar(cs, ax=ax, label="Energy (eV)", ticks=np.arange(-5, -1.9, 0.5), shrink=0.85)

    for label, offset in (("reactant", (12, 5)), ("product", (-20, 14))):
        point = endpoints[label]
        ax.plot(*point, "o", color="white", markeredgecolor="black", zorder=5)
        ax.annotate(label.capitalize(), point, textcoords="offset points",
                    xytext=offset, fontsize=10, color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))

    ax.set_xlabel(r"$r_{AB}$ ($\AA$)")
    ax.set_ylabel(r"$r_{BC}$ ($\AA$)")
    ax.set_title("LEPS Surface (Collinear H + H$_2$)")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "leps_contour.pdf")
    plt.close(fig)
    print(f"Wrote {OUTDIR / 'leps_contour.pdf'}")


def plot_mb_minimize():
    path = "mb_minimize_comparison.jsonl"
    if not Path(path).exists():
        print(f"No {path} found, skipping MB minimize plot", file=sys.stderr)
        return

    groups = defaultdict(list)
    with open(path) as f:
        for line in f:
            rec = json.loads(line.strip())
            if not rec.get("summary"):
                groups[rec["method"]].append(rec)

    palette = {"gp_minimize": TEAL, "direct_minimize": CORAL, "chemgp": TEAL, "classical": CORAL}
    labels = {
        "gp_minimize": "GP Minimize",
        "direct_minimize": "Gradient descent",
        "chemgp": "ChemGP",
        "classical": "Gradient descent",
    }
    order = {"direct_minimize": 0, "gp_minimize": 1, "classical": 0, "chemgp": 1}

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.2))
    for method in sorted(groups, key=lambda m: order.get(m, 0)):
        records = groups[method]
        calls = [r["oracle_calls"] for r in records]
        energies = [r["energy"] for r in records]
        ax.plot(
            calls, energies,
            label=labels.get(method, method),
            color=palette.get(method, "#333"),
            marker="o" if "gp" in method else None,
            markersize=4 if "gp" in method else 0,
            zorder=order.get(method, 0) + 2,
        )

    ax.set_xlabel("Reported oracle calls")
    ax.set_ylabel("Energy")
    ax.set_title("Muller-Brown Minimization")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "mb_minimize_convergence.pdf")
    plt.close(fig)
    print(f"Wrote {OUTDIR / 'mb_minimize_convergence.pdf'}")


if __name__ == "__main__":
    plot_mb_pes()
    plot_leps_contour()
    plot_mb_minimize()
