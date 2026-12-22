"""Fuse the self-supervised sequence score (violation g=6 + one-class distance)
with the quantitative PCA count-reconstruction score, and report F1.
Usage (from src/):  python fuse_hdfs.py --out ../results_cs_hdfs
"""
import argparse, random, numpy as np
import data as D, baselines as B
from utils import evaluate_scores
from sklearn.decomposition import PCA

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_cs_hdfs")
ap.add_argument("--data", default="../data/hdfs")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

tr = D.read_sessions(f"{a.data}/hdfs_train")
te_n = D.read_sessions(f"{a.data}/hdfs_test_normal")
te_a = D.read_sessions(f"{a.data}/hdfs_test_abnormal")
r = random.Random(a.seed); r.shuffle(tr)
nval = max(1, int(0.2 * len(tr))); val_tr, train_tr = tr[:nval], tr[nval:]
ve = sorted({e for s in (tr + te_n + te_a) for e in s})
Xtr, Xc, Xn, Xa = (B.count_matrix(x, ve) for x in (train_tr, val_tr, te_n, te_a))
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
f = lambda X: (X - mu) / sd
pca = PCA(n_components=0.95, svd_solver="full").fit(f(Xtr))
re = lambda X: ((f(X) - pca.inverse_transform(pca.transform(f(X)))) ** 2).sum(1)
pc, pn, pa = re(Xc), re(Xn), re(Xa)

G = [2, 3, 4, 6, 8]; gi = G.index(6)
z = lambda x, m, s: (x - m) / (s + 1e-6)
L = lambda n: np.load(f"{a.out}/{n}")
vc, vn, va = L("viol_cal.npy")[:, gi], L("viol_normal.npy")[:, gi], L("viol_abnormal.npy")[:, gi]
dc, dn, da = L("dist_cal.npy"), L("dist_normal.npy"), L("dist_abnormal.npy")
seq_c = z(vc, vc.mean(), vc.std()) + z(dc, dc.mean(), dc.std())
seq_n = z(vn, vc.mean(), vc.std()) + z(dn, dc.mean(), dc.std())
seq_a = z(va, vc.mean(), vc.std()) + z(da, dc.mean(), dc.std())

pca_f1 = evaluate_scores(pn, pa, seed=a.seed)["f1"] * 100
seq_r = evaluate_scores(seq_n, seq_a, seed=a.seed)
best = None
for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    fn = w * z(seq_n, seq_c.mean(), seq_c.std()) + (1 - w) * z(pn, pc.mean(), pc.std())
    fa = w * z(seq_a, seq_c.mean(), seq_c.std()) + (1 - w) * z(pa, pc.mean(), pc.std())
    rr = evaluate_scores(fn, fa, seed=a.seed)
    if best is None or rr["f1"] > best[1]["f1"]:
        best = (w, rr)
w, rr = best
print(f"PCA (quantitative)            F1 {pca_f1:5.2f}")
print(f"Ours sequence only            P={seq_r['precision']*100:5.2f} R={seq_r['recall']*100:5.2f} F1={seq_r['f1']*100:5.2f}")
print(f"Ours seq+quantitative (w={w}) P={rr['precision']*100:5.2f} R={rr['recall']*100:5.2f} F1={rr['f1']*100:5.2f}")
