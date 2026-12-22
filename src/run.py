"""Resumable, time-budgeted HDFS pipeline (survives the 180s/command limit).
Each invocation advances the pipeline and checkpoints; call repeatedly until
results/run.done appears. Phases: train -> score cal/normal/abnormal ->
core metrics (Ours, PCA, IsolationForest) -> DeepLog (optional append).
Device-agnostic (CUDA/MPS/CPU).
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import data as D
import model as M
from utils import pick_device, evaluate_scores
import baselines as B

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/hdfs")
ap.add_argument("--out", default="../results")
ap.add_argument("--max_len", type=int, default=50)
ap.add_argument("--d_model", type=int, default=128)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--mask_ratio", type=float, default=0.2)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--lam_scl", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--budget", type=float, default=150.0)   # seconds per invocation
ap.add_argument("--chunk", type=int, default=20000)
args = ap.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev = pick_device()
torch.set_num_threads(3)

def budget_left(): return args.budget - (time.time() - T0)
def stop_if_low(margin=20):
    if budget_left() < margin:
        log("budget reached; checkpointing and exiting (more work remains)")
        sys.exit(0)

STATE = os.path.join(OUT, "state.json")
CKPT = os.path.join(OUT, "ckpt.pt")
def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"phase": "train", "epochs_done": 0}
def save_state(s): json.dump(s, open(STATE, "w"), indent=2)

# ---------- data (always loaded) ----------
tr = D.read_sessions(os.path.join(args.data, "hdfs_train"))
te_n = D.read_sessions(os.path.join(args.data, "hdfs_test_normal"))
te_a = D.read_sessions(os.path.join(args.data, "hdfs_test_abnormal"))
tok2idx, V = D.build_vocab(tr, te_n, te_a)
rng = random.Random(args.seed); rng.shuffle(tr)
nval = max(1, int(0.2 * len(tr)))
val_tr, train_tr = tr[:nval], tr[nval:]

def enc_all(sessions):
    o = [D.encode(s, tok2idx, args.max_len) for s in sessions]
    return [x[0] for x in o], [x[1] for x in o]

def make_tensors(ids_b, cnt_b):
    tok, cb, attn = D.pad_batch(ids_b, cnt_b, args.max_len)
    return (torch.from_numpy(tok).to(dev), torch.from_numpy(cb).to(dev),
            torch.from_numpy(attn).to(dev))

net = M.LogEncoder(V, args.max_len, d_model=args.d_model, nhead=args.heads,
                   nlayers=args.layers).to(dev)
st = load_state()
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=dev)
    net.load_state_dict(ck["model"]); log("loaded ckpt, epochs_done", st.get("epochs_done"))

def mtm_loss(ids_b, cnt_b):
    tok, cb, attn = D.pad_batch(ids_b, cnt_b, args.max_len)
    mtok, labels = D.span_mask(tok, attn, args.mask_ratio, rng=rng)
    tt = torch.from_numpy(mtok).to(dev); cc = torch.from_numpy(cb).to(dev)
    aa = torch.from_numpy(attn).to(dev); yy = torch.from_numpy(labels).to(dev)
    h, _ = net(tt, cc, aa)
    return torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1, V),
                                             yy.view(-1), ignore_index=-100)

def scl_loss(ids_b, cnt_b):
    v1 = [D.augment(s, c, args.mask_ratio, rng=rng) for s, c in zip(ids_b, cnt_b)]
    v2 = [D.augment(s, c, args.mask_ratio, rng=rng) for s, c in zip(ids_b, cnt_b)]
    t1, c1, a1 = make_tensors([x[0] for x in v1], [x[1] for x in v1])
    t2, c2, a2 = make_tensors([x[0] for x in v2], [x[1] for x in v2])
    _, cls1 = net(t1, c1, a1); _, cls2 = net(t2, c2, a2)
    return M.nt_xent(net.project(cls1), net.project(cls2))

# ---------- PHASE: train ----------
if st["phase"] == "train":
    tr_ids, tr_cnt = enc_all(train_tr)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    order = list(range(len(tr_ids)))
    while st["epochs_done"] < args.epochs:
        stop_if_low(margin=40)
        net.train(); rng.shuffle(order); ep_loss = 0.0; nb = 0
        for i in range(0, len(order), args.batch):
            idx = order[i:i+args.batch]
            ib = [tr_ids[k] for k in idx]; cbb = [tr_cnt[k] for k in idx]
            if len(ib) < 4: continue
            opt.zero_grad()
            loss = mtm_loss(ib, cbb) + args.lam_scl * scl_loss(ib, cbb)
            loss.backward(); opt.step(); ep_loss += loss.item(); nb += 1
        st["epochs_done"] += 1
        torch.save({"model": net.state_dict()}, CKPT)
        save_state(st)
        log(f"epoch {st['epochs_done']}/{args.epochs} loss={ep_loss/max(nb,1):.4f}")
    # finished training -> center
    ci, cc = enc_all(train_tr)
    net.eval(); embs = []
    with torch.no_grad():
        for i in range(0, len(ci), 256):
            t, c, a = make_tensors(ci[i:i+256], cc[i:i+256]); _, cl = net(t, c, a)
            embs.append(cl.cpu().numpy())
    center = np.concatenate(embs, 0).mean(0)
    np.save(os.path.join(OUT, "center.npy"), center)
    st["phase"] = "score"; st["splits"] = {"cal": 0, "normal": 0, "abnormal": 0}
    save_state(st); log("training complete; center saved")

center = np.load(os.path.join(OUT, "center.npy"))

@torch.no_grad()
def score_chunk(sessions, s_mtm, s_dist, start, n):
    net.eval()
    sub = sessions[start:start+n]
    ids_list, cnt_list = enc_all(sub)
    bs = 256
    for i in range(0, len(ids_list), bs):
        ib = ids_list[i:i+bs]; cb = cnt_list[i:i+bs]
        t, c, a = make_tensors(ib, cb); _, cls = net(t, c, a)
        d = ((cls.cpu().numpy() - center) ** 2).sum(1)
        tok, cbk, attn = D.pad_batch(ib, cb, args.max_len)
        mtok, labels = D.span_mask(tok, attn, 0.2, rng=rng)
        tt = torch.from_numpy(mtok).to(dev); ccc = torch.from_numpy(cbk).to(dev)
        aa = torch.from_numpy(attn).to(dev)
        h, _ = net(tt, ccc, aa)
        logp = torch.log_softmax(net.mtm_logits(h), -1).cpu().numpy()
        for r in range(len(ib)):
            pos = np.where(labels[r] != -100)[0]
            s_mtm[start+i+r] = float((-logp[r, pos, labels[r][pos]]).mean()) if len(pos) else 0.0
        s_dist[start+i:start+i+len(ib)] = d

def open_mm(name, total):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return np.load(p, mmap_mode="r+")
    return np.lib.format.open_memmap(p, mode="w+", dtype=np.float64, shape=(total,))

# ---------- PHASE: score ----------
if st["phase"] == "score":
    splits = [("cal", val_tr), ("normal", te_n), ("abnormal", te_a)]
    for name, sess in splits:
        total = len(sess)
        mm_m = open_mm(f"s_mtm_{name}.npy", total)
        mm_d = open_mm(f"s_dist_{name}.npy", total)
        while st["splits"][name] < total:
            stop_if_low(margin=15)
            start = st["splits"][name]
            n = min(args.chunk, total - start)
            score_chunk(sess, mm_m, mm_d, start, n)
            mm_m.flush(); mm_d.flush()
            st["splits"][name] = start + n; save_state(st)
            log(f"scored {name}: {st['splits'][name]}/{total}")
    st["phase"] = "metrics"; save_state(st); log("all scoring complete")

# ---------- PHASE: core metrics ----------
def load_np(name): return np.load(os.path.join(OUT, name))
if st["phase"] == "metrics":
    cal_m, cal_d = load_np("s_mtm_cal.npy"), load_np("s_dist_cal.npy")
    m_m, sd_m = cal_m.mean(), cal_m.std()+1e-6
    m_d, sd_d = cal_d.mean(), cal_d.std()+1e-6
    n_m, n_d = load_np("s_mtm_normal.npy"), load_np("s_dist_normal.npy")
    a_m, a_d = load_np("s_mtm_abnormal.npy"), load_np("s_dist_abnormal.npy")
    fuse = lambda sm, sd: args.alpha*((sm-m_m)/sd_m)+(1-args.alpha)*((sd-m_d)/sd_d)
    res = {}
    res["Ours (MTM+SCL+dist)"] = evaluate_scores(fuse(n_m, n_d), fuse(a_m, a_d), seed=args.seed)
    res["Ours (MTM only)"] = evaluate_scores(n_m, a_m, seed=args.seed)
    res["Ours (dist only)"] = evaluate_scores(n_d, a_d, seed=args.seed)
    log("Ours F1:", round(res["Ours (MTM+SCL+dist)"]["f1"]*100, 2))
    ve = sorted({e for s in (tr+te_n+te_a) for e in s})
    Xtr = B.count_matrix(train_tr, ve); Xn = B.count_matrix(te_n, ve); Xa = B.count_matrix(te_a, ve)
    pn, pa = B.pca_scores(Xtr, Xn, Xa); res["PCA"] = evaluate_scores(pn, pa, seed=args.seed)
    fn_, fa = B.iforest_scores(Xtr, Xn, Xa, seed=args.seed); res["IsolationForest"] = evaluate_scores(fn_, fa, seed=args.seed)
    meta = dict(dataset="HDFS (logdeep preprocessed, public, non-licensed)", vocab=V,
                n_train=len(tr), n_test_normal=len(te_n), n_test_abnormal=len(te_a),
                device=dev, params_k=round(sum(p.numel() for p in net.parameters())/1e3,1),
                epochs=args.epochs, max_len=args.max_len, d_model=args.d_model,
                eval_protocol="threshold chosen on 30% val split (normal+abnormal), reported on 70% eval split; full test set",
                note="Timing/ITP objective disabled (this public split has no timestamps). LogAnomaly/LogBERT not run (need official code).")
    json.dump({"meta": meta, "results": res}, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write(f"{'method':24s} {'P%':>7} {'R%':>7} {'F1%':>7}\n")
        for k, v in res.items():
            fh.write(f"{k:24s} {v['precision']*100:7.2f} {v['recall']*100:7.2f} {v['f1']*100:7.2f}\n")
    st["phase"] = "deeplog"; save_state(st)
    print(open(os.path.join(OUT, "summary.txt")).read()); log("core metrics written")

# ---------- PHASE: DeepLog (optional append) ----------
if st["phase"] == "deeplog":
    stop_if_low(margin=120)   # only start if plenty of budget
    log("running DeepLog baseline ...")
    ve = sorted({e for s in (tr+te_n+te_a) for e in s})
    dn, da = B.deeplog_scores(train_tr, te_n, te_a, ve, device=dev, log=log)
    obj = json.load(open(os.path.join(OUT, "metrics.json")))
    obj["results"]["DeepLog"] = evaluate_scores(dn, da, seed=args.seed)
    json.dump(obj, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write(f"{'method':24s} {'P%':>7} {'R%':>7} {'F1%':>7}\n")
        for k, v in obj["results"].items():
            fh.write(f"{k:24s} {v['precision']*100:7.2f} {v['recall']*100:7.2f} {v['f1']*100:7.2f}\n")
    st["phase"] = "done"; save_state(st)
    print(open(os.path.join(OUT, "summary.txt")).read())

if st["phase"] == "done":
    open(os.path.join(OUT, "run.done"), "w").write("DONE\n")
    log("PIPELINE DONE")
