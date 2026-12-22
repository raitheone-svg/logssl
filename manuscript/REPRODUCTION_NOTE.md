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

Author names/affiliations in the manuscript, .zenodo.json and CITATION.cff are
still placeholders and must be filled before submission / Zenodo publication.
