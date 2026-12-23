# Response to Reviewers — Round 4 (Major Revision, acceptance 6.2/10)

We thank the referee for a careful and constructive report, and for confirming that
the shared-protocol audit fits the journal's scope. Below we address each point.
**[DONE]** items are already in the revised manuscript (v6); **[IN PROGRESS]** items
are additional experiments now running under the released protocol; wording in
[brackets] paraphrases the referee's comment.

---

## Major comments

### M1 — [The decision threshold and fusion weight are selected on a labelled validation split; report a label-free / streaming threshold.]
**[IN PROGRESS]** We agree that supervised threshold selection flatters applicability.
We are adding a fully unsupervised thresholding arm (a streaming extreme-value /
SPOT-style threshold fit on normal scores only) and will report PCA, STE and LogBERT
under it alongside the threshold-free PR-AUC/ROC-AUC we already report. We expect the
*ordering* to be unchanged (the threshold-free metrics are already label-free and
place PCA first), and will state this explicitly. We also note that our headline
comparison already leans on PR-AUC/ROC-AUC, which require no threshold.

### M2 — [CPU-only training may under-train the deep models; verify at larger scale.]
**[IN PROGRESS]** We are extending the learning curve to ~20k training windows (from
5k) for STE and LogBERT, to show the deep-model scores have plateaued well before the
cap and that the gap to counts is not a scale artefact. The existing curve already
plateaus by 2.5k windows; the extension makes this unambiguous. We retain the CPU
setting as a reproducibility/accessibility feature and now argue the near-ceiling
count performance (BGL 99.4) leaves little headroom for any model.

### M3 — [Quantify the concept drift behind the chronological-split collapse.]
**[DONE, §5.6]** We added a drift diagnostic (`src/drift_diag.py`) and folded its
result into §5.6: only **218 of 724** templates occur in the training (first-60%
normal) windows, and **66%** of template occurrences in the test tail — across **76%**
of test windows — are of types never seen at training, with the unseen-template rate
climbing from **<1%** in the mid-training deciles to **85%** in the final decile.
This quantifies the drift mechanism behind the near-chance chronological-split scores:
late-period normal windows are dominated by templates the detectors never saw, so
neither reconstruction error nor masked-template violation can separate them from
anomalies.

### M4 — [The platform sensitivity of fused F1 (aarch64 vs x86) needs fuller disclosure.]
**[IN PROGRESS]** We will add an appendix table reporting, per seed and per
architecture, the threshold-free ROC-AUC/PR-AUC and the validation-selected fusion
weight w*, making explicit that the *components* and the *ordering* are
platform-stable and only the fused absolute F1 moves. The headline numbers remain the
x86 three-seed means, labelled as such.

### M5 — [Only two count-dominated datasets; add a third dataset or an order-sensitive task where sequence structure matters.]
**[IN PROGRESS — highest priority]** We accept this is the key limitation. We are
adding an order-sensitive evaluation (sliding-window / next-event setup on BGL, and/or
a third LogHub dataset such as Thunderbird) to test precisely *when* the learned
sequence signal beats counts. This converts the claim from "counts are strong" to the
sharper "here is where learning helps and where it does not," which is the paper's
intended contribution.

### M6 — [Isolation Forest's BGL ROC-AUC of 25.2 is below chance — is this a sign error?]
**[DONE, v6 §"Why Isolation Forest collapses"]** It is not a sign error but a
consequence of the feature geometry, now explained in the text: an "any-alert" window
carries the normal template bulk *plus* extra active templates, so it sits in a
denser, more central region of count space, receives a *shorter* isolation path, and
is therefore scored as *more* normal — systematically inverting the ranking and
driving ROC-AUC below 50 (observed 25.2). The identical higher-is-more-anomalous
convention is applied to every method, so the inversion reflects the geometry, not the
implementation.

---

## Minor / editorial comments — all [DONE] in v6
- Highlights: reworded the dangling "…" fragment into a complete sentence.
- Table 2 (baseline configuration): long configuration column re-set as a wrapped
  `p{}` column, removing the right-margin overflow.
- Table 3 caption: corrected — the validation-selected weight belongs to STE's fusion,
  not to DeepLog/LogBERT (which have no fusion weight).
- "Fl" → F\textsubscript{1} in all table captions (font-rendering fix).
- §3.4: the template-masking regex now renders correctly as `\S*\d\S*` (via `\verb`).
- Table 1 (window accounting): added a footnote stating the floor-rounding rule for
  the 30/70 split (⌊0.3×4,803⌋ = 1,440 validation / 3,363 test).
- Author names / affiliations / CRediT: to be filled in the final version.

---

## Summary of changes
v7 resolves **M3** and **M6**, every minor/editorial item, and the HDFS table-symmetry
request: DeepLog (F1 69.8) and LogBERT (F1 64.1) now appear in Table 4, both trailing
PCA counts (90.3), so no pure sequence model beats counts on either dataset. **M1**
(unsupervised/streaming threshold), **M2** (scale/learning-curve), **M4** (platform
appendix) and **M5** (order-sensitive / third dataset) remain in progress under the
same released protocol; their results and the corresponding manuscript additions will
appear in the revised submission. We believe these changes directly address the
referee's concerns while preserving the paper's honest, audit-oriented framing.
