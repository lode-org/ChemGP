# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8,<4", "numpy>=1.26,<3"]
# ///
"""Render the manual figures from the example traces or existing PDFs."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "scripts/figures/tutorial/output"
DEST = ROOT / "docs/source/figures"


def rasterize(stem, output):
    """Keep labels sharp. Use indexed color for the dense contour plots."""
    source = PDF / f"{stem}.pdf"
    for dpi in (260, 235, 210, 185, 160):
        result = subprocess.run(
            ["pdftoppm", "-singlefile", "-png", "-r", str(dpi), source],
            check=True,
            stdout=subprocess.PIPE,
        )
        data = result.stdout
        if len(data) > 250_000:
            data = subprocess.run(
                ["magick", "-", "+dither", "-colors", "256", "-strip", "PNG8:-"],
                input=data,
                check=True,
                stdout=subprocess.PIPE,
            ).stdout
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Expected PNG data for {stem}")
        if len(data) <= 250_000:
            print(f"{stem}: {dpi} dpi, {len(data)} bytes")
            (output / f"{stem}.png").write_bytes(data)
            return
    raise ValueError(f"Review the dimensions of {stem}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--convert-only", action="store_true", help="reuse existing PDFs"
    )
    args = parser.parse_args()
    with Path(__file__).with_name("manual.toml").open("rb") as stream:
        plots = tomllib.load(stream)

    PDF.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PDF) as work:
        for name, spec in plots.items():
            if not args.convert_only:
                for source in spec["inputs"]:
                    if not (ROOT / source).is_file():
                        raise FileNotFoundError(
                            f"Missing {source}. See scripts/figures/README.org"
                        )
                subprocess.run(
                    [sys.executable, f"scripts/plot_{name}.py", *spec.get("args", [])],
                    cwd=ROOT,
                    check=True,
                )
            for stem in spec["outputs"]:
                rasterize(stem, Path(work))

        for image in Path(work).glob("*.png"):
            shutil.copyfile(image, DEST / image.name)


if __name__ == "__main__":
    main()
