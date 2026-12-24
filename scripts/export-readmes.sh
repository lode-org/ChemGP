#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${1-}" in
    ""|--check) ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac
for source in README.org scripts/figures/README.org scripts/figures/tutorial/README.org docs/readme_materialscloudarchive.org; do
    target="${source%.org}.md"
    if [ "${1-}" = --check ]; then
        pandoc --sandbox --from org --to gfm --wrap=none "$source" | diff -u "$target" -
    else
        pandoc --sandbox --from org --to gfm --wrap=none "$source" -o "$target"
    fi
done
