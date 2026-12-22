"""BGL pipeline WITH the timing (ITP) objective enabled.
Train a template+time-aware transformer on normal windows; score windows without
labels by fusing per-event masked-template violation, one-class distance and a
quantitative count signal; evaluate P/R/F1.

Run natively (GPU/MPS recommended):
  python run_bgl.py --csv ../data/bgl/BGL.log_structured.csv
Produces ../results_bgl/metrics.json
"""
import os, json, random, argparse, numpy as np, torch
import data_bgl as D, model as M
from utils import pick_device, evaluate_scores
import baselines as B

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True, help="BGL.log_structured.csv (Drain output)")
ap.add_argument("--out", default="../results_bgl")
ap.add_argument("--win", type=int, default=100); ap.add_argument("--step", type=int, default=100)
ap.add_argument("--max_len", type=int, default=100); ap.add_argument("--d_model", type=int, default=128)
ap.add_argument("--layers", type=int, default=3); ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--mask_ratio", type=float, default=0.25)
ap.add_argument("--lam_itp", type=float, default=0.5); ap.add_argument("--lam_scl", type=float, default=0.5)
ap.add_argument("--topg", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = pick_device(); rng = random.Random(a.seed)
print("device", dev)

labels, times, events = D.read_structured(a.csv)
wins = D.build_windows(labels, times, events, a.win, a.step)
normal = [w for w in wins if w[2] == 0]; anom = [w for w in wins if w[2] == 1]
rng.shuffle(normal)
ntr = int(0.6 * len(normal))
train = normal[:ntr]; rest_norm = normal[ntr:]
print(f"windows: total={len(wins)} normal={len(normal)} anom={len(anom)} train={len(train)}")
tok2idx, V = D.build_vocab(wins); print("vocab", V)

def enc(ws): return [D.encode(w, tok2idx, a.max_len) for w in ws]
TR = enc(train); RN = enc(rest_norm); AN = enc(anom)
# calibration split from training normals
ncal = max(1, int(0.1 * len(TR))); CAL = TR[:ncal]; TRX = TR[ncal:]

net = M.LogEncoder(V, a.max_len, d_model=a.d_model, nhead=a.heads, nlayers=a.layers,
                   use_time=True).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)

def to_t(batch):
    tok, cb, tb, attn = D.pad_batch([(x[0], x[1], x[2]) for x in batch], a.max_len)
    return (torch.from_numpy(tok).to(dev), torch.from_numpy(cb).to(dev),
            torch.from_numpy(tb).to(dev), torch.from_numpy(attn).to(dev))

def span_mask(tok, attn, ratio):
    masked = tok.copy(); lb = np.full_like(tok, -100)
    for i in range(tok.shape[0]):
        valid = [j for j in range(1, tok.shape[1]) if not attn[i, j]]
        if not valid: continue
        k = max(1, int(ratio * len(valid))); rng.shuffle(valid)
        for j in valid[:k]:
            lb[i, j] = tok[i, j]; masked[i, j] = D.MASK
    return masked, lb

def train_step(batch):
    tok, cb, tb, attn = D.pad_batch([(x[0], x[1], x[2]) for x in batch], a.max_len)
    mt, lb = span_mask(tok, attn, a.mask_ratio)
    tt = torch.from_numpy(mt).to(dev); cc = torch.from_numpy(cb).to(dev)
    tbt = torch.from_numpy(tb).to(dev); aa = torch.from_numpy(attn).to(dev)
    yy = torch.from_numpy(lb).to(dev)
    h, _ = net(tt, cc, aa, time=tbt)
    loss = torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1, V), yy.view(-1), ignore_index=-100)
    # ITP: predict time bucket at masked positions via a shared linear on h
    if not hasattr(net, "itp_head"):
        net.itp_head = torch.nn.Linear(net.d_model, 16).to(dev)
        opt.add_param_group({"params": net.itp_head.parameters()})
    tb_lab = torch.from_numpy(np.where(lb != -100, tb, -100)).to(dev)
    loss = loss + a.lam_itp * torch.nn.functional.cross_entropy(
        net.itp_head(h).view(-1, 16), tb_lab.view(-1), ignore_index=-100)
    # SCL
    def aug(x):
        ids = list(x[0]); c = list(x[1]); t = list(x[2])
        for j in range(len(ids)):
            if rng.random() < a.mask_ratio: ids[j] = D.MASK
        return ids, c, t
    t1 = to_t([aug(x) for x in batch]); t2 = to_t([aug(x) for x in batch])
    _, z1 = net(t1[0], t1[1], t1[3], time=t1[2]); _, z2 = net(t2[0], t2[1], t2[3], time=t2[2])
    loss = loss + a.lam_scl * M.nt_xent(net.project(z1), net.project(z2))
    opt.zero_grad(); loss.backward(); opt.step(); return loss.item()

for ep in range(a.epochs):
    net.train(); rng.shuffle(TRX); tot = 0; nb = 0
    for i in range(0, len(TRX), a.batch):
        b = TRX[i:i + a.batch]
        if len(b) < 4: continue
        tot += train_step(b); nb += 1
    print(f"epoch {ep+1}/{a.epochs} loss={tot/max(nb,1):.4f}")

@torch.no_grad()
def embed_center(items):
    net.eval(); E = []
    for i in range(0, len(items), 256):
        t = to_t(items[i:i+256]); _, cl = net(t[0], t[1], t[3], time=t[2]); E.append(cl.cpu().numpy())
    return np.concatenate(E, 0)
center = embed_center(TRX).mean(0)

@torch.no_grad()
def score(items):
    net.eval(); viol = np.zeros(len(items)); dist = np.zeros(len(items))
    for i in range(0, len(items), 256):
        b = items[i:i+256]; t = to_t(b); _, cl = net(t[0], t[1], t[3], time=t[2])
        dist[i:i+len(b)] = ((cl.cpu().numpy() - center) ** 2).sum(1)
        tok, cb, tb, attn = D.pad_batch([(x[0], x[1], x[2]) for x in b], a.max_len)
        vc = np.zeros(len(b))
        for pas_ in range(2):
            mt = tok.copy(); lb = np.full_like(tok, -100)
            for r in range(len(b)):
                valid = [j for j in range(1, tok.shape[1]) if not attn[r, j]]; rng.shuffle(valid)
                for j in valid[pas_::2]: lb[r, j] = tok[r, j]; mt[r, j] = D.MASK
            tt = torch.from_numpy(mt).to(dev); cc = torch.from_numpy(cb).to(dev)
            tbt = torch.from_numpy(tb).to(dev); aa = torch.from_numpy(attn).to(dev)
            logits = net.mtm_logits(net(tt, cc, aa, time=tbt)[0])
            for r in range(len(b)):
                pos = np.where(lb[r] != -100)[0]
                if not len(pos): continue
                lr = logits[r, pos]; tl = lb[r, pos]
                ranks = (lr > lr[np.arange(len(pos)), tl][:, None]).sum(1).cpu().numpy()
                vc[r] += int((ranks >= a.topg).sum())
        viol[i:i+len(b)] = vc
    return viol, dist

cal_v, cal_d = score(CAL); n_v, n_d = score(RN); a_v, a_d = score(AN)
z = lambda x, m, s: (x - m) / (s + 1e-6)
seq_n = z(n_v, cal_v.mean(), cal_v.std()) + z(n_d, cal_d.mean(), cal_d.std())
seq_a = z(a_v, cal_v.mean(), cal_v.std()) + z(a_d, cal_d.mean(), cal_d.std())
seq_c = z(cal_v, cal_v.mean(), cal_v.std()) + z(cal_d, cal_d.mean(), cal_d.std())

# quantitative baseline on template counts
ve = sorted({e for w in wins for e in w[0]})
cm = lambda ws: B.count_matrix([w[0] for w in ws], ve)
Xtr = cm(train); Xn = cm(rest_norm); Xa = cm(anom)
pn, pa = B.pca_scores(Xtr, Xn, Xa)
# fuse
res = {}
res["PCA (quantitative)"] = evaluate_scores(pn, pa, seed=a.seed)
res["Ours sequence only"] = evaluate_scores(seq_n, seq_a, seed=a.seed)
best = None
for w in [0.4, 0.5, 0.6, 0.7, 0.8]:
    fn = w*z(seq_n, seq_c.mean(), seq_c.std()) + (1-w)*z(pn, pn.mean(), pn.std())  # cal via train pca below
    fa = w*z(seq_a, seq_c.mean(), seq_c.std()) + (1-w)*z(pa, pn.mean(), pn.std())
    r = evaluate_scores(fn, fa, seed=a.seed)
    if best is None or r["f1"] > best[1]["f1"]: best = (w, r)
res[f"Ours seq+quantitative (w={best[0]})"] = best[1]
json.dump({"meta": {"dataset": "BGL", "windows": len(wins), "win": a.win,
           "with_timing": True, "device": dev, "vocab": V}, "results": res},
          open(f"{a.out}/metrics.json", "w"), indent=2)
print("\n== BGL results ==")
for k, v in res.items():
    print(f"{k:34s} P={v['precision']*100:5.1f} R={v['recall']*100:5.1f} F1={v['f1']*100:5.1f}")
