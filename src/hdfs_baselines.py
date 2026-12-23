"""HDFS symmetry baselines (referee Minor item): DeepLog + LogBERT under the SAME
HDFS protocol as hdfs_v2.py (same vocab, same per-seed 30/70 test val/test split,
same report()), so the numbers drop straight into Table 4 next to PCA / STE / IForest.

Run from src/ after the HDFS data is in ../data/hdfs/ (hdfs_train, hdfs_test_normal,
hdfs_test_abnormal):

  python hdfs_baselines.py --seeds 0 1 2 --out ../results_hdfs_baselines.json
"""
import argparse, random, json, numpy as np, torch
import data as D, baselines as B, model as M
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/hdfs")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--out", default="../results_hdfs_baselines.json")
ap.add_argument("--max_len", type=int, default=100)
ap.add_argument("--epochs", type=int, default=8)   # LogBERT epochs
ap.add_argument("--topg", type=int, default=8)      # matches STE/BGL default
a = ap.parse_args()

PAD, MASK, CLS, NSPEC = 0, 1, 2, 3
tr0 = D.read_sessions(f"{a.data}/hdfs_train")
te_n = D.read_sessions(f"{a.data}/hdfs_test_normal")
te_a = D.read_sessions(f"{a.data}/hdfs_test_abnormal")
ve = sorted({e for s in (tr0 + te_n + te_a) for e in s})
ev2idx = {e: i + NSPEC for i, e in enumerate(ve)}   # reserve 0/1/2 for PAD/MASK/CLS
V = len(ve) + NSPEC

def prf(n, a_, thr):
    tp = (a_ >= thr).sum(); fp = (n >= thr).sum(); fn = (a_ < thr).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def report(sn, sa, seed):
    # identical split to hdfs_v2.py: per-seed default_rng permutation, 30% val / 70% test
    rg = np.random.default_rng(seed)
    pn = rg.permutation(len(te_n)); pa = rg.permutation(len(te_a))
    kn, ka = int(0.3 * len(te_n)), int(0.3 * len(te_a))
    vn, tn_ = pn[:kn], pn[kn:]; va, ta = pa[:ka], pa[ka:]
    svn, sva = sn[vn], sa[va]; stn, sta = sn[tn_], sa[ta]
    cand = np.unique(np.concatenate([svn, sva]))
    if len(cand) > 2000:
        cand = np.quantile(cand, np.linspace(0, 1, 2000))
    bt = max(cand, key=lambda t: prf(svn, sva, t)[2])
    p, r, f = prf(stn, sta, bt)
    y = np.r_[np.zeros(len(stn)), np.ones(len(sta))]; s = np.r_[stn, sta]
    return dict(p=p * 100, r=r * 100, f1=f * 100,
                prauc=average_precision_score(y, s) * 100,
                rocauc=roc_auc_score(y, s) * 100)

def logbert_scores(train_seqs, seed):
    """LogBERT-style: template+position Transformer, masked-template modelling (MLKP);
    session score = masked-template violations (same scoring STE/LogBERT use on BGL)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); rng = random.Random(seed)
    net = M.LogEncoder(V, a.max_len, d_model=128, nhead=4, nlayers=2, use_time=False)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    fwd = lambda tok, attn: net(tok, torch.zeros_like(tok), attn)

    def pad(seqs):
        L = a.max_len + 1; n = len(seqs)
        tok = np.zeros((n, L), np.int64); attn = np.zeros((n, L), bool)
        for i, s in enumerate(seqs):
            ids = [ev2idx[e] for e in s if e in ev2idx][:a.max_len]; m = len(ids)
            tok[i, 0] = CLS; tok[i, 1:1 + m] = ids; attn[i, 1 + m:] = True
        return tok, attn

    tr = [s for s in train_seqs if len(s) >= 2]
    net.train()
    for ep in range(a.epochs):
        rng.shuffle(tr); tot = 0.0; nb = 0
        for i in range(0, len(tr), 128):
            b = tr[i:i + 128]
            if len(b) < 4: continue
            tok, attn = pad(b); mt = tok.copy(); lb = np.full_like(tok, -100)
            for r in range(len(b)):
                vpos = [j for j in range(1, tok.shape[1]) if not attn[r, j]]
                k = max(1, int(0.25 * len(vpos))); rng.shuffle(vpos)
                for j in vpos[:k]: lb[r, j] = tok[r, j]; mt[r, j] = MASK
            h, _ = fwd(torch.from_numpy(mt), torch.from_numpy(attn))
            loss = torch.nn.functional.cross_entropy(
                net.mtm_logits(h).view(-1, V), torch.from_numpy(lb).view(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        print(f"  [logbert] epoch {ep+1}/{a.epochs} loss={tot/max(nb,1):.4f}", flush=True)

    @torch.no_grad()
    def score(seqs):
        net.eval(); out = np.zeros(len(seqs))
        for i in range(0, len(seqs), 128):
            b = seqs[i:i + 128]; tok, attn = pad(b); vc = np.zeros(len(b))
            for ps in range(2):
                mt = tok.copy(); lb = np.full_like(tok, -100)
                for r in range(len(b)):
                    vpos = [j for j in range(1, tok.shape[1]) if not attn[r, j]]; rng.shuffle(vpos)
                    for j in vpos[ps::2]: lb[r, j] = tok[r, j]; mt[r, j] = MASK
                logits = net.mtm_logits(fwd(torch.from_numpy(mt), torch.from_numpy(attn))[0])
                for r in range(len(b)):
                    pos = np.where(lb[r] != -100)[0]
                    if not len(pos): continue
                    lr = logits[r, pos]; tl = lb[r, pos]; tv = lr[np.arange(len(pos)), tl][:, None]
                    vc[r] += int(((lr > tv).sum(1).numpy() >= a.topg).sum())
            out[i:i + len(b)] = vc
        return out
    return score(te_n), score(te_a)

agg = {}
for seed in a.seeds:
    tr = tr0[:]; random.Random(seed).shuffle(tr)
    nval = max(1, int(0.2 * len(tr))); train_tr = tr[nval:]   # same 80% as hdfs_v2 PCA fit
    print(f"[seed {seed}] DeepLog ...", flush=True)
    dn, da = B.deeplog_scores(train_tr, te_n, te_a, ve, window=10, topg=9, epochs=5)
    print(f"[seed {seed}] LogBERT ...", flush=True)
    ln, la = logbert_scores(train_tr, seed)
    for name, sn, sa in [("DeepLog (LSTM)", np.asarray(dn), np.asarray(da)),
                         ("LogBERT (MLKP)", ln, la)]:
        m = report(sn, sa, seed); agg.setdefault(name, []).append(m)
        print(f"  seed {seed} {name:16s} P={m['p']:.1f} R={m['r']:.1f} F1={m['f1']:.1f} PR={m['prauc']:.1f} ROC={m['rocauc']:.1f}", flush=True)

print("\n== HDFS extra baselines (mean±std over seeds) ==")
res = {}
for k, v in agg.items():
    P = np.array([x['p'] for x in v]); R = np.array([x['r'] for x in v])
    f = np.array([x['f1'] for x in v]); pr = np.array([x['prauc'] for x in v]); ro = np.array([x['rocauc'] for x in v])
    res[k] = dict(p=round(float(P.mean()), 1), r=round(float(R.mean()), 1),
                  f1=round(float(f.mean()), 1), f1_std=round(float(f.std()), 1),
                  prauc=round(float(pr.mean()), 1), rocauc=round(float(ro.mean()), 1))
    print(f"{k:16s} P={P.mean():.1f} R={R.mean():.1f} F1={f.mean():.1f}±{f.std():.1f} PR={pr.mean():.1f} ROC={ro.mean():.1f}")
json.dump(res, open(a.out, "w"), indent=2); print("wrote", a.out)
