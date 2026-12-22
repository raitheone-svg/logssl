#!/usr/bin/env bash
# Download + parse BGL (public). Zenodo is reachable from Codespaces.
# Find the current BGL link on https://github.com/logpai/loghub (BGL -> Zenodo),
# then run:  BGL_URL="<zenodo .zip or .tar.gz url>" bash scripts/get_bgl.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p data/bgl && cd data/bgl
if [ -z "${BGL_URL:-}" ]; then
  echo "Set BGL_URL to the BGL archive URL from LogHub/Zenodo, e.g.:"
  echo '  BGL_URL="https://zenodo.org/records/XXWWXX/files/BGL.zip" bash scripts/get_bgl.sh'
  exit 1
fi
echo "downloading BGL ..."; curl -fsSL "$BGL_URL" -o BGL_archive
( unzip -o BGL_archive 2>/dev/null || tar xf BGL_archive )
ls -la
echo "Now parse it: python ../../src/parse_bgl.py   (writes BGL.log_structured.csv)"
