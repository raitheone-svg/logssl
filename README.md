# logssl — Self-Supervised Sequence–Timing Model for Operational Log Anomaly Detection

Self-supervised Transformer that learns session-level representations of templated
operational logs and detects anomalies without labels, evaluated honestly against
a strong count-based baseline on **HDFS** and **BGL**.

**Method (STE).** Template + count + time-aware Transformer pretrained with three
objectives — masked template modelling (MTM), inter-arrival time-bucket prediction
(ITP), and session contrastive learning (SCL). Sessions are scored label-free by
masked-template violation + one-class distance, optionally fused with a PCA
count-reconstruction signal (sequential + quantitative, after LogAnomaly).

## Real measured results (CPU runs; see `manuscript/`)
| Dataset | Count baseline (PCA) | STE sequence only | Fused (seq + counts) |
|---|---:|---:|---:|
| HDFS | 90.1 | 66.1 | **91.9** |
| BGL (ITP on) | **99.4** | 92.0 | 96.1 |

F1 (%). Honest headline: **template counts are a strong, under-reported baseline**;
the learned sequence/timing signal is complementary, and does not by itself beat
counts (on BGL the count baseline is best).

## Run in GitHub Codespaces
1. Open this repo in a Codespace (the devcontainer installs CPU PyTorch + deps).
2. HDFS: `bash scripts/get_hdfs.sh` then
   `cd src && python run2.py --out ../results_v2 --layers 3 --epochs 16`
3. BGL (timestamps + ITP): set `BGL_URL` from LogHub/Zenodo,
   `bash scripts/get_bgl.sh`, `python src/parse_bgl.py`, then
   `python src/run_bgl_real.py --csv data/bgl/BGL.log_structured.csv --epochs 30`

A GPU machine type (or local MPS) runs the full d=256 / 4-layer config faster;
the code auto-selects CUDA / MPS / CPU.

## Layout
- `src/` — data loaders, model, training/scoring, baselines (HDFS + BGL + DeepLog).
- `manuscript/` — Neurocomputing LaTeX source, PDF, reviewer responses.
- `scripts/` — dataset download helpers. `data/`, venvs and large `*.npy` are gitignored.
- `results_*/metrics.json` — measured metrics (large arrays are not committed).

## Reproduce the manuscript
`cd manuscript `cd manuscript && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript``cd manuscript && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript` pdflatex manuscript `cd manuscript && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript``cd manuscript && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript` pdflatex manuscript`  (embedded bibliography; no bibtex needed)
