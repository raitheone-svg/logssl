# logssl — How Strong Are Count Baselines for Log Anomaly Detection?

A shared-protocol **audit** of log anomaly detection. A self-supervised
sequence–timing Transformer (STE) is measured head-to-head against a PCA count
baseline, Isolation Forest, DeepLog and LogBERT under **one identical** parsing,
windowing and thresholding protocol on **HDFS** and the **full BlueGene/L (BGL)**
log, with threshold-free metrics, ablations, multi-seed significance tests, a
learning curve, a parser-robustness check and a chronological-split stress test.

**Headline finding.** Template counts are a strong, under-reported baseline. The
learned sequence/timing signal is *complementary* — a clear gain on HDFS, none on
BGL — and plain masked-template self-supervision (LogBERT) matches STE's full
machinery, so the contribution is the audit, not the architecture. Under a
**chronological split every method collapses to near-chance**, so random-split
benchmarks overstate all of them.

## Method (STE)
Template + count + time-aware Transformer pretrained on normal windows with three
objectives — masked template modelling (MTM), inter-arrival time-bucket prediction
(ITP), session contrastive learning (SCL). Windows are scored label-free by a
masked-template violation count + a one-class distance, optionally fused with a PCA
count-reconstruction signal. Reporting the three scores separately is what reveals
whether the learned signal adds anything over counts.

## Measured results (x86 CPU; 3-seed means, F1 as mean±std; F1/PR-AUC/ROC-AUC %)

### BGL (full log — 47,480 × 100-line windows, 10.1% anomalous)
| Method | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| **PCA counts** | **99.4 ± 0.1** | 99.6 | 99.8 |
| STE + counts (fused, val-*w*) | 97.4 ± 3.0 | 98.5 | 98.4 |
| DeepLog (LSTM) | 95.5 ± 0.1 | 98.8 | 99.2 |
| LogBERT (MLKP+VHM) | 95.0 ± 0.2 | 98.4 | 98.9 |
| STE sequence (viol+dist) | 93.0 ± 1.0 | 95.8 | 95.1 |
| Isolation Forest | 61.6 ± 0.0 | 45.3 | 25.2 |

### HDFS (block sessions)
| Method | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| **STE + counts (fused)** | **96.0 ± 0.6** | 96.5 | 99.4 |
| PCA counts | 90.3 ± 0.1 | 91.1 | 98.4 |
| STE sequence | 65.0 ± 0.8 | 53.3 | 90.5 |
| Isolation Forest | 9.7 ± 0.5 | 4.7 | 63.9 |

### Robustness checks (BGL)
- **Significance (6 seeds, paired *t*-tests).** PCA significantly beats DeepLog
  (*t*=95.7, *p*<10⁻⁸), STE-seq (*t*=14.2, *p*<10⁻⁴) and LogBERT (*t*=50.3,
  *p*<10⁻³). Fusion is **not** significantly above counts (*t*=1.6, *p*=0.18): its
  validation-selected weight collapses to *w*\*=0 on several seeds.
- **Parser (Drain).** Re-parsing the full BGL log with Drain (391 templates vs the
  regex parser's 724) leaves the ordering unchanged: PCA 98.3, STE-seq 94.3, fusion
  → counts (*w*\*=0, 98.3).
- **Chronological split.** Fit on the earliest 60% of windows (normal only), test
  on the last 40%: **both** PCA and STE fall to near-chance (F1 ≈ 20.7, ROC-AUC
  ≈ 47–48, PR-AUC ≈ base rate). The same windows/features give PCA F1 99.4 at random
  — isolating the optimism of random splitting.

## Reproduce (GitHub Codespaces / any x86 CPU)
Open the repo in a Codespace (the devcontainer installs CPU PyTorch + deps).

```bash
# ---- HDFS ----
bash scripts/get_hdfs.sh
python src/run2.py --out results_hdfs_s0 --layers 3 --epochs 16 --seed 0
#   canonical val-selected fusion + 3-seed aggregation: src/hdfs_v2.py, src/fuse_hdfs.py,
#   src/aggregate_hdfs.py (see manuscript/REPRODUCTION_NOTE.md for the exact protocol)

# ---- BGL (timestamps + ITP active) ----
bash scripts/get_bgl.sh                      # downloads + parses the full BGL.log
python src/run_bgl_v2.py  --cache data/bgl/bgl_cache.npz --out results_bgl_s0    --run_deeplog 1 --seed 0
python src/run_logbert.py --cache data/bgl/bgl_cache.npz --out results_logbert_s0 --seed 0
python src/run_chrono.py  --cache data/bgl/bgl_cache.npz --out results_chrono_s0  --seed 0   # chronological split
```
Multi-seed: loop `--seed 0 1 2 …`. Everything runs on CPU. Large arrays
(`*.npy/.npz/.pkl/.pt`) are gitignored; `results_*/metrics.json` hold the numbers.

## Layout
- `src/` — data loaders, model (`model.py`), training/scoring, baselines (PCA,
  Isolation Forest, DeepLog, LogBERT). Canonical runners: `run_bgl_v2.py` (BGL +
  DeepLog + ablations), `run2.py`/`hdfs_v2.py` (HDFS), `run_logbert.py` (LogBERT),
  `run_chrono.py` (chronological split).
- `manuscript/` — Neurocomputing LaTeX source, compiled PDF, reviewer responses,
  `REPRODUCTION_NOTE.md`.
- `scripts/` — dataset download helpers. `ablate/`, `results*/` hold measured
  `metrics.json`; `data/`, venvs and large arrays are gitignored.

## Reproduce the manuscript
`cd manuscript && pdflatex manuscript && pdflatex manuscript` (embedded
bibliography — no bibtex needed).

## Data & citation
Public LogHub datasets (HDFS, BGL; BGL is the full file, CC BY 4.0). Code, configs
and the parsed cache are archived on Zenodo:
<https://doi.org/10.5281/zenodo.25523550>. See `CITATION.cff`.
