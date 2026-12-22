"""Aggregate HDFS seed runs into mean +/- std, with the fusion weight w AND the
decision threshold chosen on a validation split (never on the eval split).
Usage (from src/):
  python aggregate_hdfs.py --dirs ../results_cs_hdfs ../results_cs_hdfs_s1 ../results_cs_hdfs_s2 --seeds 0 1 2
"""
import argparse, random, numpy as np
import data as D, baselines as B
from sklearn.decomposition import PCA

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, required=True)
ap.add_argument("--data", default="../data/hdfs")
a = ap.parse_args()

def split(n, a_, seed, vf=0.3):
    rng = np.random.default_rng(seed); n = n.copy(); a_ = a_.copy()
    rng.shuffle(n); rng.shuffle(a_)
    nn, na = int(len(n) * vf), int(len(a_) * vf)
    return n[:nn], n[nn:], a_[:na], a_[na:]

def f1(n, a_, thr):
    tp = (a_ >= thr).sum(); fp = (n >= thr).sum(); fn = (a_ < thr).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r

def eval_valselect(n, a_, seed):
    vn, en, va, ea = split(n, a_, seed)
    cand = np.unique(np.concatenate([vn, va]))
    if len(cand) > 2000: cand = np.quantile(cand, np.linspace(0, 1, 2000))
    best = max(cand, key=lambda t: f1(vn, va, t)[0])
    vf = f1(vn, va, best)[0]; ef, ep, er = f1(en, ea, best)
    return vf, ef, ep, er

tr0 = D.read_sessions(f"{a.data}/hdfs_train")
te_n = D.read_sessions(f"{a.data}/hdfs_test_normal")
te_a = D.read_sessions(f"{a.data}/hdfs_test_abnormal")
ve = sorted({e for s in (tr0 + te_n + te_a) for e in s})
Xn_all, Xa_all = B.count_matrix(te_n, ve), B.count_matrix(te_a, ve)
gi = [2, 3, 4, 6, 8].index(6); z = lambda x, m, s: (x - m) / (s + 1e-6)
rows = {"PCA": [], "Sequence only": [], "Seq+quantitative": []}

for d, seed in zip(a.dirs, a.seeds):
    tr = tr0[:]; random.Random(seed).shuffle(tr)
    nval = max(1, int(0.2 * len(tr))); val_tr, train_tr = tr[:nval], tr[nval:]
    Xtr, Xc = B.count_matrix(train_tr, ve), B.count_matrix(val_tr, ve)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; f = lambda X: (X - mu) / sd
    pca = PCA(n_components=0.95, svd_solver="full").fit(f(Xtr))
    re = lambda X: ((f(X) - pca.inverse_transform(pca.transform(f(X)))) ** 2).sum(1)
    pc, pn, pa = re(Xc), re(Xn_all), re(Xa_all)
    L = lambda n: np.load(f"{d}/{n}")
    vc, vn, va = L("viol_cal.npy")[:, gi], L("viol_normal.npy")[:, gi], L("viol_abnormal.npy")[:, gi]
    dc, dn, da = L("dist_cal.npy"), L("dist_normal.npy"), L("dist_abnormal.npy")
    sc = z(vc, vc.mean(), vc.std()) + z(dc, dc.mean(), dc.std())
    sn = z(vn, vc.mean(), vc.std()) + z(dn, dc.mean(), dc.std())
    sa = z(va, vc.mean(), vc.std()) + z(da, dc.mean(), dc.std())
    rows["PCA"].append(eval_valselect(pn, pa, seed)[1] * 100)
    rows["Sequence only"].append(eval_valselect(sn, sa, seed)[1] * 100)
    # choose w on validation
    best = None
    for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        fn = w * z(sn, sc.mean(), sc.std()) + (1 - w) * z(pn, pc.mean(), pc.std())
        fa = w * z(sa, sc.mean(), sc.std()) + (1 - w) * z(pa, pc.mean(), pc.std())
        vf, ef, ep, er = eval_valselect(fn, fa, seed)
        if best is None or vf > best[0]: best = (vf, ef, w)
    rows["Seq+quantitative"].append(best[1] * 100)

print(f"HDFS, {len(a.seeds)} seeds {a.seeds} (val-selected w & threshold)")
print(f"{'method':20s}  F1 mean +/- std   per-seed")
for k, v in rows.items():
    v = np.array(v); print(f"{k:20s}  {v.mean():5.2f} +/- {v.std():4.2f}   {np.round(v,2).tolist()}")
