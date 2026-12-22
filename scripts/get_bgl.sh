#!/usr/bin/env bash
# Download + parse BGL (public, from LogHub/Zenodo; reachable in Codespaces).
set -e
cd "$(dirname "$0")/.."
mkdir -p data/bgl && cd data/bgl
URL="${BGL_URL:-https://zenodo.org/records/8196385/files/BGL.zip?download=1}"
echo "downloading BGL (~709 MB) ..."
curl -fL "$URL" -o BGL.zip
echo "parsing to cache (ev, labels, timestamps) ..."
unzip -p BGL.zip BGL.log | python ../../src/parse_bgl.py --out bgl_cache
echo "done: data/bgl/bgl_cache.npz"
echo "Now run: python src/run_bgl_real.py --cache data/bgl/bgl_cache.npz --out results_bgl_full --time_budget 1000000"
