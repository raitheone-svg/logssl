"""Standalone DeepLog baseline on BGL under the SAME protocol (shared windows
cache, same seed-0 split, same val/test threshold selection + threshold-free
metrics). Kept separate from the Transformer eval so it fits the shell's time
limit."""
import os, sys, json, argparse, pickle
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import baselines as B

ap = argparse.ArgumentParser()
ap.add_argument("--windows_cache", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--train_cap", type=int, default=6000)
ap.add_argument("--eval_cap", type=int, default=6000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=5)
a = ap.parse_args()
import random
rng = random.Random(a.seed)

W = pickle.load(open(a.windows_cache, "rb"))
wins, V, ve = W["wins"], W["V"], W["ve"]
normal = [w for w in wins if w[3] == 0]
anom = [w for w in wins if w[3] == 1]
rng.shuffle(normal)
ntr = min(a.train_cap, int(0.6 * len(normal)))
train = normal[:ntr]
ncal = max(4, int(0.1 * len(train))); TRX = train[ncal:]
eval_norm = normal[ntr:][:a.eval_cap]
eval_anom = anom[:a.eval_cap]

dn, da = B.deeplog_scores([w[4] for w in TRX], [w[4] for w in eval_norm],
                          [w[4] for w in eval_anom], ve, window=10, topg=9,
                          epochs=a.epochs, device="cpu")


def prf(sn, sa, thr):
    tp = int((sa >= thr).sum()); fn = int((sa < thr).sum())
    fp = int((sn >= thr).sum()); tn = int((sn < thr).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


rg = np.random.default_rng(a.seed)
pn = rg.permutation(len(eval_norm)); pa = rg.permutation(len(eval_anom))
kn = int(0.3 * len(eval_norm)); ka = int(0.3 * len(eval_anom))
vn, tn_ = pn[:kn], pn[kn:]; va, ta = pa[:ka], pa[ka:]


def report(sn, sa):
    svn, stn = sn[vn], sn[tn_]; sva, sta = sa[va], sa[ta]
    cand = np.unique(np.concatenate([svn, sva]))
    if len(cand) > 2000:
        cand = np.quantile(cand, np.linspace(0, 1, 2000))
    bt = max(cand, key=lambda t: prf(svn, sva, t)[2])
    p, r, f = prf(stn, sta, bt)
    y = np.r_[np.zeros(len(stn)), np.ones(len(sta))]; s = np.r_[stn, sta]
    return dict(precision=round(p*100,1), recall=round(r*100,1), f1=round(f*100,1),
                prauc=round(float(average_precision_score(y, s))*100,1),
                rocauc=round(float(roc_auc_score(y, s))*100,1))


res = {"DeepLog (LSTM, next-event top-g)": report(dn, da)}
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "deeplog.json"), "w"), indent=2)
for k, v in res.items():
    print(f"{k:34s} P={v['precision']:5.1f} R={v['recall']:5.1f} F1={v['f1']:5.1f} "
          f"PRAUC={v['prauc']:5.1f} ROC={v['rocauc']:5.1f}")
