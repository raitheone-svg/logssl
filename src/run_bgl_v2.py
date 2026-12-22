"""BGL runner v2 — revision experiments for the peer review.

Adds, on top of run_bgl_real.py:
  * a SHARED encoded-windows cache (data/bgl/windows_w{win}.pkl) built once and
    reused by every config (seeds, ablations, scaling) -> only training costs time
  * ONE val/test split over the evaluation windows, shared across ALL methods and
    used for threshold AND fusion-weight selection (no test-set leakage): threshold
    and w are picked on val, every number is reported on the disjoint test split
  * threshold-free metrics PR-AUC and ROC-AUC for every method
  * baselines: PCA (counts), Isolation Forest (counts), DeepLog (LSTM, optional)
  * component breakdown: violation-only vs one-class-distance-only vs fused sequence
  * fusion-weight sweep w in {0..1}
  * false-negative overlap: anomalies STE misses that PCA catches (and vice versa)

Ablations are driven by existing flags: --lam_itp 0 (ITP off), --lam_scl 0 (SCL off).
Phases persisted in <out>/state.json: train -> trained -> done. Checkpointed so it
resumes within the device shell's ~180s/call limit.
"""
import os, sys, json, time, random, argparse, pickle
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
import model as M
import baselines as B

PAD, MASK, CLS, N_SPECIAL = 0, 1, 2, 3
NTB, NCB = 16, 9
T0 = time.time()

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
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
ap.add_argument("--train_cap", type=int, default=5000)
ap.add_argument("--eval_cap", type=int, default=6000)
ap.add_argument("--time_budget", type=float, default=150.0)
ap.add_argument("--run_deeplog", type=int, default=0)
ap.add_argument("--windows_cache", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(max(1, os.cpu_count() or 1))
rng = random.Random(a.seed)
dev = "cpu"


def tbucket(dt):
    return 0 if dt <= 0 else min(int(np.log1p(dt)) + 1, NTB - 1)


def cbucket(c):
    return min(int(np.log2(c)) + 1, NCB - 1) if c > 0 else 0


def build_windows():
    d = np.load(a.cache)
    ev, lab, ts = d["ev"], d["lab"].astype(np.int64), d["ts"].astype(np.float64)
    N = len(ev); V = int(ev.max()) + 1 + N_SPECIAL
    wins = []
    for s in range(0, N - 1, a.step):
        e = min(s + a.win, N)
        evs = ev[s:e]; tm = ts[s:e]
        lb = 1 if lab[s:e].any() else 0
        ids, cnts, tbs = [], [], []; seen = {}; prev = None
        for k in range(min(len(evs), a.max_len)):
            tok = int(evs[k]) + N_SPECIAL
            seen[tok] = seen.get(tok, 0) + 1
            gap = 0.0 if prev is None else max(0.0, tm[k] - prev); prev = tm[k]
            ids.append(tok); cnts.append(cbucket(seen[tok])); tbs.append(tbucket(gap))
        wins.append((ids, cnts, tbs, lb, [int(x) + N_SPECIAL for x in evs]))
        if e >= N:
            break
    return wins, V


# ---- shared windows cache (build once, reuse across configs) ----
wc = a.windows_cache or os.path.join(os.path.dirname(a.cache), f"windows_w{a.win}.pkl")
if os.path.exists(wc):
    W = pickle.load(open(wc, "rb")); wins, V, ve = W["wins"], W["V"], W["ve"]
else:
    wins, V = build_windows()
    ve = sorted({e for w in wins for e in w[4]})
    pickle.dump({"wins": wins, "V": V, "ve": ve}, open(wc, "wb"))

normal = [w for w in wins if w[3] == 0]
anom = [w for w in wins if w[3] == 1]
rng.shuffle(normal)
ntr = min(a.train_cap, int(0.6 * len(normal)))
train = normal[:ntr]; rest_norm = normal[ntr:]
ncal = max(4, int(0.1 * len(train))); CAL = train[:ncal]; TRX = train[ncal:]
eval_norm = rest_norm[:a.eval_cap]
eval_anom = anom[:a.eval_cap] if a.eval_cap else anom
stats = dict(total_windows=len(wins), normal=len(normal), anom=len(anom), vocab=V,
             train=len(TRX), cal=len(CAL), eval_normal=len(eval_norm),
             eval_anom=len(eval_anom))


def pad_batch(items):
    L = a.max_len + 1; n = len(items)
    tok = np.zeros((n, L), np.int64); cb = np.zeros((n, L), np.int64)
    tb = np.zeros((n, L), np.int64); attn = np.zeros((n, L), np.bool_)
    for i, (ids, cnts, tbs, lb, raw) in enumerate(items):
        m = len(ids); tok[i, 0] = CLS; tok[i, 1:1 + m] = ids
        cb[i, 1:1 + m] = cnts; tb[i, 1:1 + m] = tbs; attn[i, 1 + m:] = True
    return tok, cb, tb, attn


def to_t(items):
    tok, cb, tb, attn = pad_batch(items)
    return (torch.from_numpy(tok), torch.from_numpy(cb), torch.from_numpy(tb),
            torch.from_numpy(attn))


net = M.LogEncoder(V, a.max_len, d_model=a.d_model, nhead=a.heads,
                   nlayers=a.layers, use_time=True).to(dev)
net.itp_head = torch.nn.Linear(a.d_model, NTB).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
ckpt = os.path.join(a.out, "ckpt.pt"); statef = os.path.join(a.out, "state.json")
state = {"epoch": 0, "phase": "train"}
if os.path.exists(statef):
    state = json.load(open(statef))
if os.path.exists(ckpt):
    sd = torch.load(ckpt, map_location=dev)
    net.load_state_dict(sd["net"]); opt.load_state_dict(sd["opt"])


def save_ckpt():
    torch.save({"net": net.state_dict(), "opt": opt.state_dict()}, ckpt)
    json.dump(state, open(statef, "w"))


def train_step(batch):
    tok, cb, tb, attn = pad_batch(batch)
    masked = tok.copy(); lb = np.full_like(tok, -100)
    for i in range(tok.shape[0]):
        valid = [j for j in range(1, tok.shape[1]) if not attn[i, j]]
        if not valid:
            continue
        k = max(1, int(a.mask_ratio * len(valid))); rng.shuffle(valid)
        for j in valid[:k]:
            lb[i, j] = tok[i, j]; masked[i, j] = MASK
    tt = torch.from_numpy(masked); cc = torch.from_numpy(cb)
    tbt = torch.from_numpy(tb); aa = torch.from_numpy(attn); yy = torch.from_numpy(lb)
    h, _ = net(tt, cc, aa, time=tbt)
    loss = torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1, V),
                                             yy.view(-1), ignore_index=-100)
    if a.lam_itp > 0:
        tb_lab = torch.from_numpy(np.where(lb != -100, tb, -100))
        loss = loss + a.lam_itp * torch.nn.functional.cross_entropy(
            net.itp_head(h).view(-1, NTB), tb_lab.view(-1), ignore_index=-100)
    if a.lam_scl > 0:
        def aug(x):
            ids = list(x[0])
            for j in range(len(ids)):
                if rng.random() < a.mask_ratio:
                    ids[j] = MASK
            return (ids, x[1], x[2], x[3], x[4])
        t1 = to_t([aug(x) for x in batch]); t2 = to_t([aug(x) for x in batch])
        _, z1 = net(t1[0], t1[1], t1[3], time=t1[2])
        _, z2 = net(t2[0], t2[1], t2[3], time=t2[2])
        loss = loss + a.lam_scl * M.nt_xent(net.project(z1), net.project(z2))
    opt.zero_grad(); loss.backward(); opt.step(); return float(loss.item())


def deadline():
    return (time.time() - T0) > a.time_budget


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
        state["epoch"] += 1; save_ckpt()
        print(f"epoch {state['epoch']}/{a.target_epochs} loss={tot/max(nb,1):.4f} "
              f"elapsed={time.time()-T0:.0f}s", flush=True)
    if state["epoch"] >= a.target_epochs:
        state["phase"] = "trained"; save_ckpt()


# ---------------- scoring + evaluation ----------------
def prf(sn, sa, thr):
    tp = int((sa >= thr).sum()); fn = int((sa < thr).sum())
    fp = int((sn >= thr).sum()); tn = int((sn < thr).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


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
            b = items[i:i + 128]; t = to_t(b); _, cl = net(t[0], t[1], t[3], time=t[2])
            dist[i:i + len(b)] = ((cl.numpy() - center) ** 2).sum(1)
            tok, cb, tb, attn = pad_batch(b); vc = np.zeros(len(b))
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
                    vc[r] += int(((lr > truev).sum(1).numpy() >= a.topg).sum())
            viol[i:i + len(b)] = vc
        return viol, dist

    cal_v, cal_d = score(CAL); n_v, n_d = score(eval_norm); a_v, a_d = score(eval_anom)
    zc = lambda x, m, s: (x - m) / (s + 1e-6)
    seq_n = zc(n_v, cal_v.mean(), cal_v.std()) + zc(n_d, cal_d.mean(), cal_d.std())
    seq_a = zc(a_v, cal_v.mean(), cal_v.std()) + zc(a_d, cal_d.mean(), cal_d.std())

    # counts baselines
    cm = lambda ws: B.count_matrix([w[4] for w in ws], ve)
    Xtr, Xn, Xa = cm(TRX), cm(eval_norm), cm(eval_anom)
    pca_n, pca_a = B.pca_scores(Xtr, Xn, Xa)
    if_n, if_a = B.iforest_scores(Xtr, Xn, Xa, seed=a.seed)

    # ONE shared val/test split over the eval windows (used for ALL methods)
    rg = np.random.default_rng(a.seed)
    pn = rg.permutation(len(eval_norm)); pa = rg.permutation(len(eval_anom))
    kn = int(0.3 * len(eval_norm)); ka = int(0.3 * len(eval_anom))
    vn, tn_ = pn[:kn], pn[kn:]; va, ta = pa[:ka], pa[ka:]

    def report(sn, sa):
        svn, stn = sn[vn], sn[tn_]; sva, sta = sa[va], sa[ta]
        cand = np.unique(np.concatenate([svn, sva]))
        if len(cand) > 2000:
            cand = np.quantile(cand, np.linspace(0, 1, 2000))
        best_thr, best = cand[0], -1
        for thr in cand:
            f = prf(svn, sva, thr)[2]
            if f > best:
                best, best_thr = f, thr
        p, r, f = prf(stn, sta, best_thr)
        y = np.r_[np.zeros(len(stn)), np.ones(len(sta))]; s = np.r_[stn, sta]
        return dict(precision=round(p*100,1), recall=round(r*100,1), f1=round(f*100,1),
                    prauc=round(float(average_precision_score(y, s))*100,1),
                    rocauc=round(float(roc_auc_score(y, s))*100,1),
                    n_test_normal=len(stn), n_test_anom=len(sta))

    def report_val_f1(sn, sa, thr=None):
        # helper returning val F1 for a given threshold grid (for w-selection)
        svn, sva = sn[vn], sa[va]
        cand = np.unique(np.concatenate([svn, sva]))
        if len(cand) > 2000:
            cand = np.quantile(cand, np.linspace(0, 1, 2000))
        return max(prf(svn, sva, t)[2] for t in cand)

    res = {}
    res["PCA (counts)"] = report(pca_n, pca_a)
    res["IsolationForest (counts)"] = report(if_n, if_a)
    res["STE violation-only"] = report(zc(n_v, cal_v.mean(), cal_v.std()),
                                        zc(a_v, cal_v.mean(), cal_v.std()))
    res["STE distance-only"] = report(zc(n_d, cal_d.mean(), cal_d.std()),
                                       zc(a_d, cal_d.mean(), cal_d.std()))
    res["STE sequence (viol+dist)"] = report(seq_n, seq_a)

    # fusion-weight sweep; pick w by VAL f1 of fused score, report chosen w on test
    zseq_n = zc(seq_n, seq_n.mean(), seq_n.std()); zseq_a = zc(seq_a, seq_n.mean(), seq_n.std())
    zp_n = zc(pca_n, pca_n.mean(), pca_n.std()); zp_a = zc(pca_a, pca_n.mean(), pca_n.std())
    wsweep = []
    best_w, best_vf = 0.0, -1
    for w in np.round(np.linspace(0, 1, 11), 2):
        fn_ = w*zseq_n + (1-w)*zp_n; fa_ = w*zseq_a + (1-w)*zp_a
        vf = report_val_f1(fn_, fa_)
        tf = report(fn_, fa_)["f1"]
        wsweep.append({"w": float(w), "val_f1": round(vf*100,1), "test_f1": tf})
        if vf > best_vf:
            best_vf, best_w = vf, float(w)
    fn_b = best_w*zseq_n + (1-best_w)*zp_n; fa_b = best_w*zseq_a + (1-best_w)*zp_a
    res[f"STE+counts fused (w={best_w}, val-selected)"] = report(fn_b, fa_b)

    # DeepLog baseline (optional; trains its own LSTM)
    if a.run_deeplog:
        dn, da = B.deeplog_scores([w[4] for w in TRX], [w[4] for w in eval_norm],
                                  [w[4] for w in eval_anom], ve, epochs=5, device=dev)
        res["DeepLog (LSTM)"] = report(dn, da)

    # FN overlap: anomalies PCA catches but STE(seq) misses, on the test split
    def flags(sn, sa):
        svn, sva = sn[vn], sa[va]; stn, sta = sn[tn_], sa[ta]
        cand = np.unique(np.concatenate([svn, sva]))
        if len(cand) > 2000:
            cand = np.quantile(cand, np.linspace(0, 1, 2000))
        bt = max(cand, key=lambda t: prf(svn, sva, t)[2])
        return (sta >= bt)
    pca_catch = flags(pca_n, pca_a); seq_catch = flags(seq_n, seq_a)
    overlap = {"test_anom": int(len(ta)),
               "pca_caught": int(pca_catch.sum()), "seq_caught": int(seq_catch.sum()),
               "pca_caught_seq_missed": int((pca_catch & ~seq_catch).sum()),
               "seq_caught_pca_missed": int((seq_catch & ~pca_catch).sum())}

    out = {"meta": {"dataset": "BGL-full", "with_timing": a.lam_itp > 0, "device": dev,
                    "config": {k: getattr(a, k) for k in
                               ["win","step","max_len","d_model","layers","heads",
                                "target_epochs","batch","lr","mask_ratio","lam_itp",
                                "lam_scl","topg","train_cap","eval_cap","seed"]},
                    **stats},
           "results": res, "w_sweep": wsweep, "fn_overlap": overlap}
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    state["phase"] = "done"; save_ckpt()
    print("\n== results (test split; P/R/F1/PR-AUC/ROC-AUC) ==")
    for k, v in res.items():
        print(f"{k:38s} P={v['precision']:5.1f} R={v['recall']:5.1f} "
              f"F1={v['f1']:5.1f} PRAUC={v['prauc']:5.1f} ROC={v['rocauc']:5.1f}")
    print("w*=", best_w, "fn_overlap=", overlap)

print("STATE", json.dumps(state), "elapsed", f"{time.time()-T0:.0f}s", flush=True)
