# Reproduction / disclosure note for the reviewer response

Between review rounds we re-ran the FULL shared protocol across THREE seeds on a
single x86 cloud CPU environment (GitHub Codespaces, 4 cores), using the same
scripts (run2.py + hdfs_v2.py for HDFS; run_bgl_v2.py for BGL). All headline
tables (BGL, HDFS) and the component-ablation and variance studies now report
three-seed means on x86.

What changed vs the previous (single-run, aarch64) draft, and why:
- Components match across platforms: PCA ~90.3 (HDFS) / 99.4 (BGL); STE sequence
  ~65 (HDFS) / 93 (BGL); Isolation Forest collapse reproduced.
- The FUSED absolute F1 is CPU-architecture-sensitive: aarch64 gave HDFS 91.9 /
  BGL 93.2; x86 gives 96.0 / 97.4. This is floating-point nondeterminism in the
  small CPU-trained encoder, amplified by fusion. We now state the environment
  explicitly and added a "Reproducibility and platform sensitivity" paragraph.
- On BGL the fused F1 is additionally high-variance across seeds (+/-3.0) because
  the validation-selected fusion weight swings; we report this and conclude fusion
  does not reliably beat counts on BGL (counts 99.4 win).
- CONCLUSIONS ARE UNCHANGED: counts are a strong baseline; the learned signal is
  complementary (clear gain on HDFS, none on BGL); DeepLog behaves like STE.
- The training-objective ablation (w/o ITP / w/o SCL) and the learning curve
  remain the aarch64 fast-config measurements; their DIRECTION is platform-robust.
  Re-running those two studies on x86 is straightforward and left as a minor item.

## Additional revision-round experiments (x86 CPU; folded into the current draft)

These answer the latest reviewer concerns with new measurements, not reframing.
Runners: run_logbert.py, run_chrono.py and run_bgl_v2.py (`--run_deeplog 1`).

- LogBERT baseline (MLKP + VHM), shared cache/split: BGL F1 95.0 +/- 0.2
  (ROC-AUC 98.9) over 3 seeds. It trails counts and ties/beats the FULL STE
  sequence score (95.0 vs 93.0), so STE's count/time embeddings, ITP and SCL add
  nothing over plain masked-template self-supervision -- the contribution is the
  audit, not the architecture. Now a row in the BGL table.
- Statistical significance: 6 seeds on BGL with 95% CIs and paired t-tests. PCA
  99.4 +/-0.1 [99.2, 99.5]; DeepLog 95.3+/-0.2; LogBERT 95.0+/-0.3; STE-seq
  92.4+/-1.3. Paired tests confirm PCA significantly exceeds every learned
  detector (vs DeepLog t=95.7 p<1e-8; vs STE-seq t=14.2 p<1e-4; vs LogBERT
  t=50.3 p<1e-3); PCA vs fused is NOT significant (t=1.6, p=0.18 -- fusion
  collapses to w*=0). Added to the Variance subsection.
- Parser robustness (Drain): re-parsed the full BGL log with Drain (391 templates
  vs the regex parser's 724); 100% line coverage. Ordering unchanged: PCA 98.3
  (ROC 99.7) leads, STE-seq 94.3 trails, fusion -> counts (w*=0, 98.3). New
  "Parsing sensitivity" paragraph.
- Chronological (temporal) split: fit on the earliest 60% of windows (normal
  only), test on the last 40% (18,992 windows, 10.3% anomalous), time-ordered
  val/test cut. BOTH PCA and STE collapse to near-chance: F1 ~20.7, ROC-AUC
  ~47-48, PR-AUC ~base-rate (threshold-free, so not a calibration artefact). Same
  windows/features as the random split -> isolates split optimism; random-split
  benchmarks overstate every method. New Results subsection + table.

Author names/affiliations in the manuscript, .zenodo.json and CITATION.cff are
still placeholders and must be filled before submission / Zenodo publication.
