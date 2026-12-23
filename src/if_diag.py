"""Isolation-Forest sanity check (referee Major 5): empirically shows the sub-chance
BGL ROC-AUC (25.2) is the feature geometry, not a sign-inversion bug.

sklearn's IsolationForest.score_samples is monotone in the average isolation path
length: HIGHER = longer path = MORE normal. baselines.iforest_scores returns the
standard anomaly score -score_samples (higher = more anomalous). If anomalous windows
have HIGHER score_samples (longer paths) than normal windows, Isolation Forest is
rating alert windows as more normal -> the ranking is inverted by the data, with the
sign convention applied identically to both classes.

Run from src/:
  python if_diag.py --cache ../data/bgl/bgl_cache.npz
"""
import pickle, os, argparse, numpy as np
from sklearn.ensemble import IsolationForest
import baselines as B

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="../data/bgl/bgl_cache.npz")
ap.add_argument("--win", type=int, default=100)
ap.add_argument("--train_cap", type=int, default=5000)
ap.add_argument("--eval_cap", type=int, default=6000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

W = pickle.load(open(os.path.join(os.path.dirname(a.cache), f"windows_w{a.win}.pkl"), "rb"))
wins, ve = W["wins"], W["ve"]
normal = [w for w in wins if w[3] == 0]
anom   = [w for w in wins if w[3] == 1]
ntr = min(a.train_cap, int(0.6 * len(normal)))
train = normal[:ntr]; rest = normal[ntr:]
eval_norm = rest[:a.eval_cap]; eval_anom = anom[:a.eval_cap]
cm = lambda ws: B.count_matrix([w[4] for w in ws], ve)
Xtr, Xn, Xa = cm(train), cm(eval_norm), cm(eval_anom)

clf = IsolationForest(n_estimators=100, random_state=a.seed, n_jobs=-1).fit(Xtr)
sn = clf.score_samples(Xn)   # higher = longer path = MORE normal
sa = clf.score_samples(Xa)

# active-template counts, to show anomalous windows are denser (not sparse outliers)
act_n = (Xn > 0).sum(1); act_a = (Xa > 0).sum(1)

print(f"IsolationForest on BGL counts (train={len(train)} normal; "
      f"eval {len(eval_norm)} normal / {len(eval_anom)} anomalous)\n")
print(f"mean score_samples   normal = {sn.mean():+.4f}   anomalous = {sa.mean():+.4f}")
print("  (sklearn: HIGHER score_samples = longer isolation path = MORE normal)")
print(f"mean active templates/window   normal = {act_n.mean():.2f}   anomalous = {act_a.mean():.2f}")
print(f"fraction of anomalous windows scored more normal than the median normal: "
      f"{100*np.mean(sa > np.median(sn)):.1f}%\n")
if sa.mean() > sn.mean():
    print("=> Anomalous windows receive LONGER paths (rated more normal) than normal "
          "windows: the ranking is inverted by the geometry, with the identical "
          "higher-is-more-anomalous convention applied to both classes. "
          "The ROC-AUC < 50 is NOT a sign bug.")
else:
    print("=> Anomalous windows receive shorter paths (as a healthy detector would); "
          "re-examine the pipeline.")
