# Measured results — shared-protocol audit (HDFS + full BGL)

All numbers are **measured**, not placeholders. Headline tables are **three-seed
means on a single x86 CPU cloud environment** (GitHub Codespaces, 4 cores),
PyTorch 2.2.2 (CPU), public LogHub data (HDFS, BGL; non-licensed). One shared
parsing / windowing / threshold-and-fusion-weight selection procedure is used for
every method, so differences come from the signal, not the protocol. Thresholds
and the fusion weight *w* are selected on a validation split; all reported numbers
are on a disjoint test split (no test label enters selection).

---

## BGL (full BGL.log — the central result)

Full `BGL.log` from LogHub/Zenodo (4,747,963 lines, md5
`4452953c470f2d95fcb32d5f6e733f7a`, CC BY 4.0). Regex digit-masking → 724
templates; 7.34% alert lines. Non-overlapping 100-line count-windows → **47,480
windows, 4,803 anomalous (10.1%)**. Encoder trains on 5,000 normal windows (ITP on,
since BGL carries timestamps); evaluation on 6,000 normal + 4,803 anomalous, split
30/70 into val/test.

| Method | P | R | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Isolation Forest (counts) | 44.5 | 100.0 | 61.6 ± 0.0 | 45.3 | 25.2 |
| DeepLog (LSTM) | 97.7 | 93.4 | 95.5 ± 0.1 | 98.8 | 99.2 |
| LogBERT (MLKP+VHM) | 91.7 | 98.6 | 95.0 ± 0.2 | 98.4 | 98.9 |
| STE distance-only | 51.4 | 86.7 | 63.3 ± 1.4 | 49.0 | 56.4 |
| STE violation-only | 95.0 | 93.9 | 94.4 ± 0.2 | 98.2 | 98.8 |
| STE sequence (viol+dist) | 97.3 | 89.1 | 93.0 ± 1.0 | 95.8 | 95.1 |
| STE + counts (fused, val-*w*) | 98.5 | 96.4 | 97.4 ± 3.0 | 98.5 | 98.4 |
| **PCA counts** | 98.9 | 99.9 | **99.4 ± 0.1** | 99.6 | 99.8 |

Reading: a 100-line window containing any alert line is almost perfectly separable
by its template-count vector, so PCA reaches F1 99.4. The learned sequence model
(93.0), DeepLog (95.5), LogBERT (95.0) and the fused system (97.4) all **trail
counts**. The fused score is also high-variance (±3.0): the validation-selected
weight swings between seeds, collapsing to *w*\*=0 (pure counts) on several.

---

## HDFS (block sessions)

Grouped by block id (one block = one session). Train 4,855 normal; test 553,366
normal + 16,838 anomalous (2.95% base rate); 28 templates. No per-line timestamps,
so ITP is inactive.

| Method | P | R | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Isolation Forest (counts) | 5.2 | 72.3 | 9.7 ± 0.5 | 4.7 | 63.9 |
| STE sequence (viol+dist) | 90.0 | 50.9 | 65.0 ± 0.8 | 53.3 | 90.5 |
| PCA counts | 98.1 | 83.7 | 90.3 ± 0.1 | 91.1 | 98.4 |
| **STE + counts (fused)** | 96.1 | 96.0 | **96.0 ± 0.6** | 96.5 | 99.4 |

Reading: HDFS anomalies are largely count-magnitude anomalies, so PCA is strong
(90.3) and STE alone is recall-limited (65.0). **Here** fusing the sequence signal
with counts helps — consistently in the threshold-free metrics (ROC-AUC 99.4 vs
98.4, PR-AUC 96.5 vs 91.1) and a larger (hardware-sensitive) F1 margin
(96.0 vs 90.3), with a stable validation-selected *w*\*=0.1 every seed. So on HDFS,
unlike BGL, the learned signal adds genuine complementary value.

---

## Robustness / stress tests (BGL)

**Significance — 6 seeds, 95% CIs, paired *t*-tests.**
PCA 99.4±0.1 (CI [99.2, 99.5]) vs DeepLog 95.3±0.2, LogBERT 95.0±0.3, STE-seq
92.4±1.3. Paired tests on matched seeds: PCA ≫ DeepLog (*t*=95.7, *p*<10⁻⁸), ≫
STE-seq (*t*=14.2, *p*<10⁻⁴), ≫ LogBERT (*t*=50.3, *p*<10⁻³). PCA vs fused is **not
significant** (*t*=1.6, *p*=0.18) — fusion cannot reliably improve on counts.

**Parser robustness — Drain.** Re-parsed the full BGL log with Drain (independent
tree parser; 391 templates vs 724) and re-ran the shared protocol. Ordering
unchanged: PCA 98.3 (ROC 99.7) leads, STE-seq 94.3 (ROC 96.2) trails, fusion
collapses to counts (*w*\*=0, 98.3). The result is not a parser artefact.

**Chronological (temporal) split.** Fit PCA + STE on the earliest 60% of windows
(normal only); test on the last 40% (18,992 windows, 10.3% anomalous), time-ordered
val/test cut. **Both** collapse to near-chance (3-seed means):

| Method (chronological) | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| PCA counts | 20.7 | 9.6 | 47.9 |
| STE sequence | 20.8 | 9.3 | 46.0 |

ROC-AUC ≈ 48 is random; PR-AUC ≈ the 10% base rate. Threshold-free, so not a
calibration artefact — under concept drift neither detector separates late-period
normal windows from anomalies. Nothing changes but the split (same windows,
features): PCA F1 99.4 at random → 20.7 chronologically. **Random-split benchmarks
overstate every method.**

---

## Overall honest takeaway
Template counts are a very strong, under-reported baseline on both datasets (HDFS
F1 90.3, BGL 99.4). The learned sequence/timing representation is **complementary**
— a clear HDFS gain, none on BGL — and basic masked-template self-supervision
(LogBERT) matches STE's extra machinery, so the contribution is the audit, not the
architecture. Under temporally honest (chronological) evaluation all methods degrade
to near-chance, which is the strongest reason to report count baselines and a shared,
drift-aware protocol before claiming learned sequence models win.

### Reproduce
```bash
# BGL headline + DeepLog, per seed
python src/run_bgl_v2.py  --cache data/bgl/bgl_cache.npz --out results_bgl_s$S    --run_deeplog 1 --seed $S
# LogBERT, per seed
python src/run_logbert.py --cache data/bgl/bgl_cache.npz --out results_logbert_s$S --seed $S
# chronological split, per seed
python src/run_chrono.py  --cache data/bgl/bgl_cache.npz --out results_chrono_s$S  --seed $S
# HDFS: src/run2.py (--layers 3 --epochs 16) then src/hdfs_v2.py / fuse_hdfs.py / aggregate_hdfs.py
```
`results_*/metrics.json` carry the full per-run numbers and config; large arrays are
gitignored.
