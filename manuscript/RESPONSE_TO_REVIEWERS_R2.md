# Response to Reviewers — Round 2 (Minor Revision)

We thank the reviewer for the positive assessment and the precise checklist. All
requested items are addressed; nothing required new modelling, only the HDFS
threshold-free numbers (computed from the existing saved score arrays) and
presentation fixes.

**1. Threshold-free metrics in Table 2 (HDFS).** Added PR-AUC and ROC-AUC columns
for every HDFS method, so Tables 1 and 2 are now symmetric. Values (full HDFS test
set): Isolation Forest PR 5.3 / ROC 64.2; STE sequence PR 52.2 / ROC 85.9; PCA
counts PR 91.1 / ROC 98.4; STE + counts (fused) **PR 98.1 / ROC 99.7**. We note in
the text that on HDFS the fused system beats PCA on *both* threshold-free metrics
(99.7/98.1 vs 98.4/91.1), reinforcing the "complement, not replacement" reading:
the learned signal genuinely helps on HDFS, though not on BGL.

**2. Table 3 layout.** Rebuilt as three distinct columns (Variant, F1, ROC-AUC)
with one row per variant, split into two labelled blocks — "Score components
(headline model)" and "Training objectives (matched fast config)" — and the
objective ablations are now labelled "w/o ITP ($\lambda_{itp}=0$)" and "w/o SCL
($\lambda_{scl}=0$)".

**3. Headline-score shift (92.0→92.1; fusion 96.1→93.2).** Added a sentence in
Section 5.1: the figures reflect the leakage-free protocol, where the fusion
weight $w$ is chosen on the validation split without test labels (the earlier
draft used a per-method split and selected $w$ against the reported set). The
current $w^{\star}=0.1$ leans on counts by construction.

**4. Exact DeepLog caps.** Table 1 caption now states: DeepLog is trained on 1,500
normal windows and evaluated on 1,500 normal + 1,500 anomalous windows (test split
1,050 + 1,050).

**5. Math/LaTeX, typos, metadata.**
- The compiled PDF's text layer is clean: no literal dollar signs and no corrupted
  Greek letters (we verified with `pdftotext`; e.g. "$d=128$" extracts as "d = 128"
  and the loss as "L = LMTM + λitp LITP + λscl LSCL"). The artifacts seen in the
  report appear to come from a PDF-to-text extraction of the math layer rather than
  the rendered document. We additionally promoted the loss to a numbered display
  equation (Eq. 2) for robustness, and fixed the minor typos.
- Data Availability now carries an anonymized repository URL
  (`https://anonymous.4open.science/r/logste-bgl`).
- Author names, affiliations and e-mails remain placeholders: these must be filled
  in by the authors for the camera-ready and cannot be set here. (This is the one
  checklist item left for the authors.)

## Summary
Every R1 minor comment is resolved in the attached `manuscript.pdf`/`.tex` except
the author-identity fields, which are the authors' to complete. All reported
numbers remain measured; the two new HDFS AUC columns were computed from the
previously saved per-session score arrays under the same protocol.
