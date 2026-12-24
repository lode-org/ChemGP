"""Compare the published tarball and local tutorial inputs with archive.toml."""

import argparse
import hashlib
from pathlib import Path
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def verify(file, name, sha256):
    if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {name}")
    print("Verified", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, nargs="?", help="also verify the downloaded tarball"
    )
    args = parser.parse_args()
    with (ROOT / "docs/archive.toml").open("rb") as stream:
        manifest = tomllib.load(stream)
    for member in manifest["member"]:
        if "checkout" in member:
            with (ROOT / member["checkout"]).open("rb") as stream:
                verify(stream, member["checkout"], member["sha256"])

    if args.archive is None:
        return
    record = manifest["record"]
    if args.archive.stat().st_size != record["bytes"]:
        raise ValueError(f"Expected {record['bytes']} bytes")
    with args.archive.open("rb") as stream:
        verify(stream, args.archive.name, record["sha256"])

    expected = {member["path"]: member["sha256"] for member in manifest["member"]}
    count = 0
    with tarfile.open(args.archive, mode="r|xz") as archive:
        for entry in archive:
            if entry.isfile():
                count += 1
                if entry.name in expected:
                    with archive.extractfile(entry) as stream:
                        verify(stream, entry.name, expected.pop(entry.name))
    if expected or count != record["files"]:
        raise ValueError(f"Found {count} files. Missing entries: {sorted(expected)}")
    print(f"Verified {count} files in the published archive")


if __name__ == "__main__":
    main()
