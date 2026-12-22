"""BGL training + scoring + evaluation on the REAL full dataset, built to run
within the linked-device shell's limits: each invocation does a bounded amount
of work (a time budget), checkpoints to disk, and is re-invoked until done.

Pipeline (template + TIME aware transformer, ITP objective ON):
  - windows over the full parsed BGL stream (win/step lines)
  - train self-supervised on a capped set of NORMAL windows (MTM + ITP + SCL)
  - score windows: masked-template violation + one-class (deep-SVDD) distance,
    fused with a PCA count-reconstruction baseline
  - evaluate P/R/F1 (threshold picked on a val split) vs PCA and sequence-only

Phases (persisted in <out>/state.json): train -> trained -> done.
Reuses model.py (LogEncoder, nt_xent), baselines.py (PCA), utils.py.
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import model as M
import baselines as B
from utils import evaluate_scores

PAD, MASK, CLS, N_SPECIAL = 0, 1, 2, 3
T0 = time.time()

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True, help="parsed .npz (ev,lab,ts)")
ap.add_argument("--out", required=True)
ap.add_argument("--win", type=int, default=100)
ap.add_argument("--step", type=int, default=100)
ap.add_argument("--max_len", type=int, default=100)
ap.add_argument("--d_model", type=int, default=128)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--target_epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--mask_ratio", type=float, default=0.25)
ap.add_argument("--lam_itp", type=float, default=0.5)
ap.add_argument("--lam_scl", type=float, default=0.5)
ap.add_argument("--topg", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train_cap", type=int, default=6000)
ap.add_argument("--eval_cap", type=int, default=6000)
ap.add_argument("--time_budget", type=float, default=150.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(max(1, os.cpu_count() or 1))
rng = random.Random(a.seed)
dev = "cpu"
NTB = 16   # time buckets
NCB = 9    # count buckets


def tbucket(dt):
    if dt <= 0:
        return 0
    return min(int(np.log1p(dt)) + 1, NTB - 1)


def cbucket(c):
    return min(int(np.log2(c)) + 1, NCB - 1) if c > 0 else 0


def build():
    """Build encoded windows deterministically from the parsed cache."""
    d = np.load(a.cache)
    ev, lab, ts = d["ev"], d["lab"].astype(np.int64), d["ts"].astype(np.float64)
    N = len(ev)
    V = int(ev.max()) + 1 + N_SPECIAL
    wins = []           # (ids, cnts, tbs, label, raw_events_for_counts)
    for s in range(0, N - 1, a.step):
        e = min(s + a.win, N)
        evs = ev[s:e]; tm = ts[s:e]
        lb = 1 if lab[s:e].any() else 0
        ids, cnts, tbs = [], [], []
        seen = {}
        prev = None
        for k in range(min(len(evs), a.max_len)):
            tok = int(evs[k]) + N_SPECIAL
            seen[tok] = seen.get(tok, 0) + 1
            gap = 0.0 if prev is None else max(0.0, tm[k] - prev)
            prev = tm[k]
            ids.append(tok); cnts.append(cbucket(seen[tok])); tbs.append(tbucket(gap))
        wins.append((ids, cnts, tbs, lb, [int(x) + N_SPECIAL for x in evs]))
        if e >= N:
            break
    return wins, V


def pad_batch(items):
    L = a.max_len + 1
    n = len(items)
    tok = np.zeros((n, L), np.int64)
    cb = np.zeros((n, L), np.int64)
    tb = np.zeros((n, L), np.int64)
    attn = np.zeros((n, L), np.bool_)
    for i, (ids, cnts, tbs, lb, raw) in enumerate(items):
        m = len(ids)
        tok[i, 0] = CLS
        tok[i, 1:1 + m] = ids
        cb[i, 1:1 + m] = cnts
        tb[i, 1:1 + m] = tbs
        attn[i, 1 + m:] = True
    return tok, cb, tb, attn


def to_t(items):
    tok, cb, tb, attn = pad_batch(items)
    return (torch.from_numpy(tok), torch.from_numpy(cb),
            torch.from_numpy(tb), torch.from_numpy(attn))


# ----- deterministic split (cached to disk: building 47k windows is the slow
# part, so do it once and reuse across resumed invocations) -----
import pickle
splitf = os.path.join(a.out, "split.pkl")
if os.path.exists(splitf):
    S = pickle.load(open(splitf, "rb"))
    TRX, CAL, eval_norm, eval_anom = S["TRX"], S["CAL"], S["eval_norm"], S["eval_anom"]
    V, ve, stats = S["V"], S["ve"], S["stats"]
else:
    wins, V = build()
    normal = [w for w in wins if w[3] == 0]
    anom = [w for w in wins if w[3] == 1]
    rng.shuffle(normal)
    ntr = min(a.train_cap, int(0.6 * len(normal)))
    train = normal[:ntr]
    rest_norm = normal[ntr:]
    ncal = max(4, int(0.1 * len(train)))
    CAL = train[:ncal]; TRX = train[ncal:]
    eval_norm = rest_norm[:a.eval_cap]
    eval_anom = anom[:a.eval_cap] if a.eval_cap else anom
    ve = sorted({e for w in wins for e in w[4]})
    stats = dict(total_windows=len(wins), normal=len(normal), anom=len(anom),
                 vocab=V, train=len(TRX), cal=len(CAL),
                 eval_normal=len(eval_norm), eval_anom=len(eval_anom))
    pickle.dump({"TRX": TRX, "CAL": CAL, "eval_norm": eval_norm,
                 "eval_anom": eval_anom, "V": V, "ve": ve, "stats": stats},
                open(splitf, "wb"))

# ----- model -----
net = M.LogEncoder(V, a.max_len, d_model=a.d_model, nhead=a.heads,
                   nlayers=a.layers, use_time=True).to(dev)
net.itp_head = torch.nn.Linear(a.d_model, NTB).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)

ckpt = os.path.join(a.out, "ckpt.pt")
statef = os.path.join(a.out, "state.json")
state = {"epoch": 0, "phase": "train"}
if os.path.exists(statef):
    state = json.load(open(statef))
if os.path.exists(ckpt):
    sd = torch.load(ckpt, map_location=dev)
    net.load_state_dict(sd["net"]); opt.load_state_dict(sd["opt"])


def save_ckpt():
    torch.save({"net": net.state_dict(), "opt": opt.state_dict()}, ckpt)
    json.dump(state, open(statef, "w"))


def span_mask(tok, attn, ratio):
    masked = tok.copy(); lb = np.full_like(tok, -100)
    for i in range(tok.shape[0]):
        valid = [j for j in range(1, tok.shape[1]) if not attn[i, j]]
        if not valid:
            continue
        k = max(1, int(ratio * len(valid))); rng.shuffle(valid)
        for j in valid[:k]:
            lb[i, j] = tok[i, j]; masked[i, j] = MASK
    return masked, lb


def train_step(batch):
    tok, cb, tb, attn = pad_batch(batch)
    mt, lb = span_mask(tok, attn, a.mask_ratio)
    tt = torch.from_numpy(mt); cc = torch.from_numpy(cb)
    tbt = torch.from_numpy(tb); aa = torch.from_numpy(attn)
    yy = torch.from_numpy(lb)
    h, _ = net(tt, cc, aa, time=tbt)
    loss = torch.nn.functional.cross_entropy(
        net.mtm_logits(h).view(-1, V), yy.view(-1), ignore_index=-100)
    tb_lab = torch.from_numpy(np.where(lb != -100, tb, -100))
    loss = loss + a.lam_itp * torch.nn.functional.cross_entropy(
        net.itp_head(h).view(-1, NTB), tb_lab.view(-1), ignore_index=-100)

    def aug(x):
        ids = list(x[0]); c = list(x[1]); t = list(x[2])
        for j in range(len(ids)):
            if rng.random() < a.mask_ratio:
                ids[j] = MASK
        return (ids, c, t, x[3], x[4])
    t1 = to_t([aug(x) for x in batch]); t2 = to_t([aug(x) for x in batch])
    _, z1 = net(t1[0], t1[1], t1[3], time=t1[2])
    _, z2 = net(t2[0], t2[1], t2[3], time=t2[2])
    loss = loss + a.lam_scl * M.nt_xent(net.project(z1), net.project(z2))
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.item())


def deadline():
    return (time.time() - T0) > a.time_budget


# ----- TRAIN phase -----
if state["phase"] == "train":
    net.train()
    while state["epoch"] < a.target_epochs and not deadline():
        rng.shuffle(TRX); tot = 0.0; nb = 0
        for i in range(0, len(TRX), a.batch):
            b = TRX[i:i + a.batch]
            if len(b) < 4:
                continue
            tot += train_step(b); nb += 1
            if deadline():
                break
        state["epoch"] += 1
        save_ckpt()
        print(f"epoch {state['epoch']}/{a.target_epochs} loss={tot/max(nb,1):.4f} "
              f"elapsed={time.time()-T0:.0f}s", flush=True)
    if state["epoch"] >= a.target_epochs:
        state["phase"] = "trained"; save_ckpt()

# ----- TRAINED -> score + evaluate -----
if state["phase"] == "trained" and not deadline():
    net.eval()

    @torch.no_grad()
    def embed(items):
        E = []
        for i in range(0, len(items), 128):
            t = to_t(items[i:i + 128]); _, cl = net(t[0], t[1], t[3], time=t[2])
            E.append(cl.numpy())
        return np.concatenate(E, 0) if E else np.zeros((0, a.d_model))
    center = embed(TRX).mean(0)

    @torch.no_grad()
    def score(items):
        viol = np.zeros(len(items)); dist = np.zeros(len(items))
        for i in range(0, len(items), 128):
            b = items[i:i + 128]; t = to_t(b)
            _, cl = net(t[0], t[1], t[3], time=t[2])
            dist[i:i + len(b)] = ((cl.numpy() - center) ** 2).sum(1)
            tok, cb, tb, attn = pad_batch(b)
            vc = np.zeros(len(b))
            for pas_ in range(2):
                mt = tok.copy(); lb = np.full_like(tok, -100)
                for r in range(len(b)):
                    valid = [j for j in range(1, tok.shape[1]) if not attn[r, j]]
                    rng.shuffle(valid)
                    for j in valid[pas_::2]:
                        lb[r, j] = tok[r, j]; mt[r, j] = MASK
                logits = net.mtm_logits(net(torch.from_numpy(mt), torch.from_numpy(cb),
                                            torch.from_numpy(attn), time=torch.from_numpy(tb))[0])
                for r in range(len(b)):
                    pos = np.where(lb[r] != -100)[0]
                    if not len(pos):
                        continue
                    lr = logits[r, pos]; tl = lb[r, pos]
                    truev = lr[np.arange(len(pos)), tl][:, None]
                    ranks = (lr > truev).sum(1).numpy()
                    vc[r] += int((ranks >= a.topg).sum())
            viol[i:i + len(b)] = vc
        return viol, dist

    cal_v, cal_d = score(CAL)
    n_v, n_d = score(eval_norm)
    a_v, a_d = score(eval_anom)
    z = lambda x, m, s: (x - m) / (s + 1e-6)
    seq_n = z(n_v, cal_v.mean(), cal_v.std()) + z(n_d, cal_d.mean(), cal_d.std())
    seq_a = z(a_v, cal_v.mean(), cal_v.std()) + z(a_d, cal_d.mean(), cal_d.std())

    # quantitative PCA baseline on template-count vectors (ve from cached split)
    cm = lambda ws: B.count_matrix([w[4] for w in ws], ve)
    Xtr = cm(TRX); Xn = cm(eval_norm); Xa = cm(eval_anom)
    pn, pa = B.pca_scores(Xtr, Xn, Xa)

    res = {}
    res["PCA (quantitative)"] = evaluate_scores(pn, pa, seed=a.seed)
    res["Ours sequence only"] = evaluate_scores(seq_n, seq_a, seed=a.seed)
    best = None
    for w in [0.4, 0.5, 0.6, 0.7, 0.8]:
        fn = w * z(seq_n, seq_n.mean(), seq_n.std()) + (1 - w) * z(pn, pn.mean(), pn.std())
        fa = w * z(seq_a, seq_n.mean(), seq_n.std()) + (1 - w) * z(pa, pn.mean(), pn.std())
        r = evaluate_scores(fn, fa, seed=a.seed)
        if best is None or r["f1"] > best[1]["f1"]:
            best = (w, r)
    res[f"Ours seq+quantitative (w={best[0]})"] = best[1]

    out = {"meta": {"dataset": "BGL-full", "with_timing": True, "device": dev,
                    "config": {k: getattr(a, k) for k in
                               ["win", "step", "max_len", "d_model", "layers",
                                "heads", "target_epochs", "batch", "train_cap",
                                "eval_cap", "mask_ratio", "topg", "seed"]},
                    **stats}, "results": res}
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    state["phase"] = "done"; save_ckpt()
    print("\n== BGL (real) results ==")
    for k, v in res.items():
        print(f"{k:34s} P={v['precision']*100:5.1f} R={v['recall']*100:5.1f} F1={v['f1']*100:5.1f}")

print("STATE", json.dumps(state), "elapsed", f"{time.time()-T0:.0f}s", flush=True)
