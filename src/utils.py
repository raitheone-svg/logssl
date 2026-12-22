"""Shared helpers: device pick and the threshold/metric protocol."""
import numpy as np


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prf_at_threshold(scores_norm, scores_anom, thr):
    tp = int((scores_anom >= thr).sum())
    fn = int((scores_anom < thr).sum())
    fp = int((scores_norm >= thr).sum())
    tn = int((scores_norm < thr).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def evaluate_scores(scores_norm, scores_anom, seed=0, val_frac=0.3):
    """Split normal/abnormal into a threshold-selection (val) part and an eval
    part. Choose the threshold that maximizes F1 on val, report on eval.
    Higher score = more anomalous for every method."""
    rng = np.random.default_rng(seed)
    sn = np.asarray(scores_norm, dtype=np.float64)
    sa = np.asarray(scores_anom, dtype=np.float64)
    rng.shuffle(sn); rng.shuffle(sa)
    nnv, nav = int(len(sn) * val_frac), int(len(sa) * val_frac)
    val_n, eval_n = sn[:nnv], sn[nnv:]
    val_a, eval_a = sa[:nav], sa[nav:]
    cand = np.unique(np.concatenate([val_n, val_a]))
    if len(cand) > 2000:
        cand = np.quantile(cand, np.linspace(0, 1, 2000))
    best_thr, best_f1 = cand[0], -1.0
    for thr in cand:
        f1 = prf_at_threshold(val_n, val_a, thr)["f1"]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    res = prf_at_threshold(eval_n, eval_a, best_thr)
    res["threshold"] = float(best_thr)
    res["n_eval_normal"] = int(len(eval_n))
    res["n_eval_anom"] = int(len(eval_a))
    return res
