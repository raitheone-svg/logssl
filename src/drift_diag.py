"""Concept-drift diagnostic for the chronological-split result (referee Major #3).

Quantifies why PCA + STE collapse under the chronological split: it measures how
many templates in the later (test) part of BGL were NEVER seen during training on
the earliest 60% of normal windows, and shows the unseen-template rate rising over
time. A high / rising unseen rate is the mechanism behind the near-chance ROC-AUC.

Run from src/ (uses the shared window cache built by run_bgl_v2.py / parse_bgl.py):
  python drift_diag.py --cache ../data/bgl/bgl_cache.npz
"""
import pickle, os, argparse, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="../data/bgl/bgl_cache.npz")
ap.add_argument("--win", type=int, default=100)
a = ap.parse_args()

W = pickle.load(open(os.path.join(os.path.dirname(a.cache), f"windows_w{a.win}.pkl"), "rb"))
wins = W["wins"]; N = len(wins); Bd = int(0.6 * N)

# vocabulary seen while training: templates in the earliest 60% NORMAL windows
seen = set()
for w in wins[:Bd]:
    if w[3] == 0:
        seen.update(w[4])

test = wins[Bd:]
occ_total = occ_unseen = win_with_unseen = 0
for w in test:
    ev = w[4]; occ_total += len(ev)
    u = sum(1 for e in ev if e not in seen)
    occ_unseen += u
    if u > 0:
        win_with_unseen += 1

print(f"templates seen in train (first 60% normal): {len(seen)}")
print(f"total distinct templates in corpus:         {len({e for w in wins for e in w[4]})}")
print(f"test windows (last 40%):                    {len(test)}")
print(f"unseen-template OCCURRENCE rate in test:    {100*occ_unseen/max(occ_total,1):.2f}%")
print(f"test windows with >=1 unseen template:      {100*win_with_unseen/len(test):.1f}%")

print("\nchronological bin | unseen-template occ-rate vs the train-60% vocabulary")
print("(bins 0-5 are inside the training span; a rising tail = drift)")
for b in range(10):
    lo, hi = int(b/10*N), int((b+1)/10*N)
    seg = wins[lo:hi]
    tot = sum(len(w[4]) for w in seg)
    un = sum(1 for w in seg for e in w[4] if e not in seen)
    bar = "#" * int(40 * un / max(tot, 1))
    print(f"  bin {b} [{lo:6d}:{hi:6d}]  {100*un/max(tot,1):5.2f}%  {bar}")
