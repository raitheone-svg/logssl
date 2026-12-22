# Log-anomaly experiments — real measured results (run on the MacBook)

Environment: linked-device Linux shell on the MacBook, **CPU only** (3 cores,
~4 GB RAM), PyTorch 2.2.2 (CPU). All datasets are public LogHub data
(non-licensed; HDFS and BGL). Every number below is measured, not a placeholder.

---

## HDFS (event-sequence split)

Public HDFS event-sequence split (non-licensed). Train 4,854 normal; Test
553,366 normal + 16,838 anomalous. Encoder: 3-layer template-aware Transformer
(~0.4M params, 16 epochs). Threshold on 30% val split, reported on 70% eval
split, full test.

| Method | P % | R % | F1 % |
|---|---:|---:|---:|
| IsolationForest (counts) | 5.0 | 73.4 | 9.3 |
| Ours — sequence only (violation + distance) | 84.7 | 54.2 | 66.1 |
| PCA / quantitative count signal | 97.9 | 83.5 | 90.1 |
| **Ours — sequence + quantitative (full)** | 95.9 | 88.3 | **91.9** |

Honest reading: HDFS anomalies are largely count-magnitude anomalies, so the
count/quantitative signal (PCA) is very strong (F1 90.1). The self-supervised
sequence model alone is recall-limited (F1 66.1). Fusing them gives F1 91.9,
modestly beating PCA via higher recall. No timestamps in this split, so the
timing (ITP) objective was not exercised here.

---

## BGL (full dataset, real) — NEW

Real full **BGL.log** from LogHub/Zenodo (4,747,963 lines, md5
`4452953c470f2d95fcb32d5f6e733f7a`, CC BY 4.0). Parsed by token-level digit
masking → 724 templates; line-level alert rate 7.34%. Non-overlapping 100-line
count-windows → **47,480 windows, 4,803 anomalous (10.1%)**. Self-supervised
training on 5,400 normal windows (**timing/ITP objective ON**, since BGL lines
carry timestamps); evaluated on a held-out test set of **6,000 normal + 4,803
anomalous** windows. Threshold picked on a val split, reported on the eval split.
Config actually run (CPU-bounded): template+time-aware Transformer, d=128, 2
layers, 4 heads, max_len 100, 8 epochs, batch 128, seed 0.

| Method | P % | R % | F1 % |
|---|---:|---:|---:|
| Ours — sequence only (violation + distance, ITP on) | 95.9 | 88.4 | 92.0 |
| Ours — sequence + quantitative (fused, w=0.4) | 97.5 | 94.9 | 96.1 |
| **PCA / quantitative count signal** | 98.9 | 99.9 | **99.4** |

Honest reading: with 100-line count-windows, **BGL is also count-dominated** — a
window that contains any alert line is almost perfectly separable by its
template-count vector, so PCA reaches F1 99.4. The sequence model (F1 92.0) and
the fusion (F1 96.1) do **not** beat PCA here. This is the opposite of the
earlier optimistic expectation that BGL would favor the sequential/ITP signal;
the measured result says the count signal is a very hard baseline on BGL too,
consistent with the HDFS finding.

Caveats / limits of this run (not excuses — context for interpretation):
- The sequence encoder was deliberately small and trained for only 8 epochs on
  5,400 windows because the shell is CPU-only (each epoch ≈ 1 min). The paper's
  intended config (d=256, 4 layers, ~30 epochs, larger training set) was not
  feasible here; the sequence-only number is therefore a lower bound.
- The window labeling ("anomalous if any alert line") plus bag-of-templates
  counts is inherently favorable to count baselines. A sliding-window or
  next-event-prediction setup (where order matters more) would test the
  sequence/ITP contribution more fairly.

Artifacts: `results_bgl_full/metrics.json` (full numbers + config),
`data/bgl/bgl_cache.npz` (parsed stream), `src/parse_bgl.py`,
`src/run_bgl_real.py` (checkpointed, resumable runner).

Reproduce (CPU; torch on local disk for fast import):
```
# parse
cd src && unzip -p ../data/bgl/BGL.zip BGL.log | python parse_bgl.py --out ../data/bgl/bgl_cache
# train + score + evaluate (resumable; re-run until phase=done)
python run_bgl_real.py --cache ../data/bgl/bgl_cache.npz --out ../results_bgl_full \
  --win 100 --step 100 --layers 2 --d_model 128 --target_epochs 8 --train_cap 6000 --eval_cap 6000
```

---

## Overall honest takeaway
Across both HDFS and BGL, the **template-count signal is a strong baseline** that
is hard to beat with a sequence model at these window definitions. On HDFS the
fused (sequence + count) system modestly beats PCA (91.9 vs 90.1); on BGL it does
not (96.1 vs 99.4). A fair test of the sequential/ITP contribution needs either a
GPU run with the full model config or an order-sensitive task setup — recommended
as the next step before making a multi-dataset claim.
