"""Chronological-split Table 7, all methods (referee M2a): under the strict
chronological BGL split (fit on earliest 60% normal, test on last 40%, time-ordered
val/test cut), score PCA counts, the masked-template sequence model (STE-seq /
LogBERT family), DeepLog, and the validation-weighted fused model. The drift
(Section 5.6) is a property of the data, so every method is expected to fall to the
same near-chance band.

Run from src/ (uses the shared window cache):
  for s in 0 1 2; do python run_chrono_full.py --cache ../data/bgl/bgl_cache.npz --out ../results_chrono_full_s$s --seed $s; done
"""
import os, json, random, argparse, pickle
import numpy as np, torch
from sklearn.metrics import average_precision_score, roc_auc_score
import model as M, baselines as B
MASK, CLS = 1, 2

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--win", type=int, default=100); ap.add_argument("--max_len", type=int, default=100)
ap.add_argument("--d_model", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=128); ap.add_argument("--mask_ratio", type=float, default=0.25)
ap.add_argument("--topg", type=int, default=8); ap.add_argument("--train_cap", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)

W = pickle.load(open(os.path.join(os.path.dirname(a.cache), f"windows_w{a.win}.pkl"), "rb"))
wins, V, ve = W["wins"], W["V"], W["ve"]
Bd = int(0.6 * len(wins))
train = [w for w in wins[:Bd] if w[3] == 0][:a.train_cap]
evalw = wins[Bd:]; en = [w for w in evalw if w[3] == 0]; ea = [w for w in evalw if w[3] == 1]

def pad(items):
    L = a.max_len + 1; n = len(items); tok = np.zeros((n, L), np.int64); attn = np.zeros((n, L), np.bool_)
    for i, (ids, cn, tb, lb, raw) in enumerate(items):
        m = min(len(ids), a.max_len); tok[i, 0] = CLS; tok[i, 1:1 + m] = ids[:m]; attn[i, 1 + m:] = True
    return tok, attn

net = M.LogEncoder(V, a.max_len, d_model=a.d_model, nhead=a.heads, nlayers=a.layers, use_time=False)
opt = torch.optim.Adam(net.parameters(), lr=1e-3); fwd = lambda tok, attn: net(tok, torch.zeros_like(tok), attn)
net.train()
for ep in range(a.epochs):
    rng.shuffle(train); tot = 0.0; nb = 0
    for i in range(0, len(train), a.batch):
        b = train[i:i + a.batch]
        if len(b) < 4: continue
        tok, attn = pad(b); mt = tok.copy(); lb = np.full_like(tok, -100)
        for r in range(len(b)):
            v = [j for j in range(1, tok.shape[1]) if not attn[r, j]]; k = max(1, int(a.mask_ratio * len(v))); rng.shuffle(v)
            for j in v[:k]: lb[r, j] = tok[r, j]; mt[r, j] = MASK
        h, _ = fwd(torch.from_numpy(mt), torch.from_numpy(attn))
        loss = torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1, V), torch.from_numpy(lb).view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
    print(f"epoch {ep+1}/{a.epochs} loss={tot/max(nb,1):.4f}", flush=True)

@torch.no_grad()
def seqscore(items):
    net.eval(); out = np.zeros(len(items))
    for i in range(0, len(items), 128):
        b = items[i:i + 128]; tok, attn = pad(b); vc = np.zeros(len(b))
        for ps in range(2):
            mt = tok.copy(); lb = np.full_like(tok, -100)
            for r in range(len(b)):
                v = [j for j in range(1, tok.shape[1]) if not attn[r, j]]; rng.shuffle(v)
                for j in v[ps::2]: lb[r, j] = tok[r, j]; mt[r, j] = MASK
            logits = net.mtm_logits(fwd(torch.from_numpy(mt), torch.from_numpy(attn))[0])
            for r in range(len(b)):
                pos = np.where(lb[r] != -100)[0]
                if not len(pos): continue
                lr = logits[r, pos]; tl = lb[r, pos]; tv = lr[np.arange(len(pos)), tl][:, None]
                vc[r] += int(((lr > tv).sum(1).numpy() >= a.topg).sum())
        out[i:i + len(b)] = vc
    return out

def prf(sn, sa, t):
    tp = (sa >= t).sum(); fp = (sn >= t).sum(); fn = (sa < t).sum()
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def split(sn, sa):
    kn, ka = int(0.3 * len(sn)), int(0.3 * len(sa))
    return sn[:kn], sa[:ka], sn[kn:], sa[ka:]

def metrics(stn, sta, bt):
    p, r, f = prf(stn, sta, bt)
    y = np.r_[np.zeros(len(stn)), np.ones(len(sta))]; s = np.r_[stn, sta]
    return dict(f1=round(f * 100, 1), prauc=round(average_precision_score(y, s) * 100, 1),
                rocauc=round(roc_auc_score(y, s) * 100, 1))

def rep(sn, sa):
    sn, sa = np.asarray(sn, float), np.asarray(sa, float)
    svn, sva, stn, sta = split(sn, sa)
    cand = np.unique(np.concatenate([svn, sva]))
    if len(cand) > 2000: cand = np.quantile(cand, np.linspace(0, 1, 2000))
    bt = max(cand, key=lambda t: prf(svn, sva, t)[2])
    return metrics(stn, sta, bt)

def fused_rep(sn, sa, pn, pa):
    sn, sa, pn, pa = (np.asarray(x, float) for x in (sn, sa, pn, pa))
    kn, ka = int(0.3 * len(sn)), int(0.3 * len(sa))
    z = lambda x, ref: (x - ref.mean()) / (ref.std() + 1e-6)   # normalise by VAL-NORMAL stats
    best = None
    for w in np.linspace(0, 1, 11):
        fn = (1 - w) * z(sn, sn[:kn]) + w * z(pn, pn[:kn])
        fa = (1 - w) * z(sa, sn[:kn]) + w * z(pa, pn[:kn])
        fvn, fva, ftn, fta = fn[:kn], fa[:ka], fn[kn:], fa[ka:]
        cand = np.unique(np.concatenate([fvn, fva]))
        if len(cand) > 2000: cand = np.quantile(cand, np.linspace(0, 1, 2000))
        bt = max(cand, key=lambda t: prf(fvn, fva, t)[2])
        vf = prf(fvn, fva, bt)[2]
        if best is None or vf > best[0]:
            best = (vf, w, bt, ftn, fta)
    _, w, bt, ftn, fta = best
    m = metrics(ftn, fta, bt); m["w"] = round(float(w), 2); return m

raw = lambda ws: [w[4] for w in ws]
cm = lambda ws: B.count_matrix(raw(ws), ve)

sn, sa = seqscore(en), seqscore(ea)
pcn, pca_ = B.pca_scores(cm(train), cm(en), cm(ea))
dn, da = B.deeplog_scores(raw(train), raw(en), raw(ea), ve, window=10, topg=9, epochs=5)

res = {
    "PCA counts (temporal)":            rep(pcn, pca_),
    "Sequence/LogBERT (temporal)":      rep(sn, sa),
    "DeepLog (temporal)":               rep(np.asarray(dn), np.asarray(da)),
    "Fused PCA+seq (temporal, val-w)":  fused_rep(sn, sa, pcn, pca_),
}
json.dump({"meta": {"split": "chronological 60/40", "seed": a.seed}, "results": res},
          open(f"{a.out}/metrics.json", "w"), indent=2)
print("\n== CHRONOLOGICAL split, all methods ==")
for k, v in res.items():
    extra = f"  (w*={v['w']})" if "w" in v else ""
    print(f"{k:34s} F1={v['f1']:5.1f} PR={v['prauc']:5.1f} ROC={v['rocauc']:5.1f}{extra}")
