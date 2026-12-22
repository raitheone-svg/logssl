# Response to Reviewers — Neurocomputing (Major Revision)

We thank the reviewer for a careful, constructive report. We have run substantial
new experiments (all on the same CPU-only setup, all measured) and revised the
manuscript throughout. Every number below is in the revised paper. A summary of
the new evidence: a DeepLog sequence baseline, threshold-free metrics (PR-AUC,
ROC-AUC) for all methods, component and objective ablations, 3-seed variance, a
learning curve, a diagnosis of the Isolation-Forest result, a clarified
no-leakage protocol, and full implementation details.

## Major comments

**3.1 Missing sequence-model baselines.** We added **DeepLog** under the identical
protocol (Table 1): P 98.6 / R 81.1 / **F1 89.0**, ROC-AUC 97.2. DeepLog, an
established sequence model, also trails the count baseline on BGL — i.e. the
modest sequence performance is *not* peculiar to STE's design. LogBERT is
BERT-scale and needs accelerator hardware outside our CPU budget; we say so
explicitly and leave it to future work rather than report an under-trained figure.

**3.2 Subsampling / under-training on BGL.** We added a **learning curve**
(Table 4): STE sequence F1 rises 79.1 → 88.5 → 92.1 as training windows grow
(1,000 → 2,500 → 5,400), while PCA stays ~99. So the gap narrows but does not close
as data grows; the count advantage is not merely an artifact of subsampling. We
also report 3-seed variance (below). A full-scale GPU run remains future work and
is flagged as such.

**3.3 Ablations.** Added (Table 3). *Component:* violation-only F1 93.8 / ROC 98.6
is the workhorse; the one-class distance is weak (65.9 / 64.7) and actually lowers
the combined sequence score. *Objective:* removing ITP (λ=0) or SCL (λ=0) does not
reduce the sequence score at this scale (88.5 → 89.0 / 90.0) — the auxiliary
objectives do not help here. *Fusion weight:* the w-sweep is flat and maximised
near w=0 (w*=0.1 at headline scale), i.e. fusion leans on counts.

**3.4 Metrics, granularity, thresholding.**
- *Threshold-free metrics:* PR-AUC and ROC-AUC are now reported for every method
  (Table 1; and in text for HDFS counts).
- *Leakage:* clarified in Section 4. The evaluation windows are split **once** into
  validation (30%) and a disjoint test (70%), shared by all methods. The threshold
  **and** the fusion weight w are chosen on validation; all reported numbers are on
  the test part. No test labels enter threshold/w selection.
- *Window size:* we acknowledge the "any-alert-line" 100-line window favors counts
  and now state this as a limitation; an order-sensitive / smaller-window study is
  identified as the key next step.

**3.5 Isolation Forest collapse.** Diagnosed (new Section 5.3), not a bug. On HDFS,
IForest ROC-AUC is 64.2 and **PR-AUC only 5.3** (≈ the 2.95% base rate); on BGL its
ROC-AUC is 25.4 (below chance). IForest isolates globally low-density points, but
"any-alert-line" anomaly windows are not low-density in count space (bulk normal
structure + a few distinctive templates), so the path-length heuristic cannot
separate them. PCA works because anomalies violate the low-rank correlation
structure of normal counts. We present IForest's weak numbers as informative.

**3.6 Implementation specifications.** Added Section 3.4 "Implementation details":
regex mask `\S*\d\S*` (→ 724 BGL templates), count buckets min(⌊log₂c⌋+1,8), time
buckets min(⌊log(1+Δt)⌋+1,15) into 16 buckets, d=128, 2 layers, 4 heads, max len
100, mask ratio 0.25, g=8, λ_itp=λ_scl=0.5, Adam lr 1e-3, batch 128, SCL
augmentation = per-token MASK at the masking ratio. HDFS split counts (4,855 /
553,366 / 16,838) are in Section 4. All configs are in the released repo.

## Questions for the authors

**Q1 (which anomalies STE misses that PCA catches).** On the BGL test split
(3,363 anomalous windows), PCA catches 3,360 and STE's sequence score catches
2,968; PCA catches 394 that STE misses, STE catches only 2 that PCA misses
(reported in Section 5.1). By construction these 394 are count-magnitude anomalies
(a rare/extra template) that an ordering-surprise model does not flag. A
template-level characterization of the 394 is noted as open.

**Q2 (w sensitivity and significance).** The fused HDFS gain is small and, on BGL,
the w-sweep is flat with the optimum near w=0. Across 3 seeds PCA F1 is 99.0±0.3
and STE sequence F1 is 88.1±1.2; the ~11-point gap dwarfs the seed std, so the
count advantage is statistically clear (Section 5.5).

**Q3 (Drain vs regex).** We did not substitute Drain; our regex masking yields 724
BGL templates. Whether Drain templating changes the picture is stated as an open
question (Section 6). (We did not want to claim a result we have not measured.)

## Minor / editorial

- Fixed equation/symbol rendering (λ_itp, λ_scl, d=128, w, subscripts) — the
  revised source uses proper LaTeX throughout and compiles cleanly.
- Fixed typos: "bucketised", "internally consistent", "conservative lower bounds",
  and section lead-in punctuation.
- Standardised table method labels and aligned numeric columns (Tables 1–4).
- Metadata/repository: author names, affiliations and the (anonymized) artifact
  link are placeholders for the camera-ready; the code, configs and parsed BGL
  cache are prepared for release.

## Remaining honest caveats
Two reviewer-requested items need accelerator hardware we did not use: a full-scale
GPU STE run on all 42,677 normal windows, and LogBERT under the protocol. The
learning curve and DeepLog baseline are offered as the strongest CPU-feasible
evidence that the conclusion (counts are a very strong baseline; sequence is
complementary) is robust.
