"""BGL data loader WITH timestamps (enables the ITP timing objective).
Reads the Drain-structured CSV produced from the raw BGL.log, builds fixed
count-windows with labels, and returns template-id sequences, within-window
counts, and inter-arrival time buckets.

Expected columns in BGL.log_structured.csv (LogHub Drain output):
  Label, Timestamp, Date, Node, Time, NodeRepeat, Type, Component, Level,
  Content, EventId, EventTemplate
A line is anomalous when Label != '-'.
"""
import csv, numpy as np

PAD, MASK, CLS, N_SPECIAL = 0, 1, 2, 3


def read_structured(csv_path, max_rows=None):
    labels, times, events = [], [], []
    with open(csv_path, newline="") as fh:
        r = csv.DictReader(fh)
        for i, row in enumerate(r):
            if max_rows and i >= max_rows:
                break
            labels.append(0 if row.get("Label", "-") == "-" else 1)
            try:
                times.append(float(row.get("Timestamp", "0")))
            except ValueError:
                times.append(0.0)
            events.append(row["EventId"])
    return labels, times, events


def build_windows(labels, times, events, size=100, step=100):
    """Non-overlapping (step=size) or sliding count-windows. Window is anomalous
    if it contains >=1 anomalous line."""
    wins = []
    N = len(events)
    for s in range(0, N - 1, step):
        e = min(s + size, N)
        ev = events[s:e]
        tm = times[s:e]
        lab = 1 if any(labels[s:e]) else 0
        gaps = [0.0] + [max(0.0, tm[k] - tm[k - 1]) for k in range(1, len(tm))]
        wins.append((ev, gaps, lab))
        if e >= N:
            break
    return wins


def build_vocab(*wins_lists):
    ev = set()
    for wl in wins_lists:
        for evs, _, _ in wl:
            ev.update(evs)
    tok2idx = {e: i + N_SPECIAL for i, e in enumerate(sorted(ev))}
    return tok2idx, len(tok2idx) + N_SPECIAL


def time_bucket(dt, B=16):
    if dt <= 0:
        return 0
    return min(int(np.log1p(dt)) + 1, B - 1)


def encode(win, tok2idx, max_len, B=16):
    evs, gaps, lab = win
    ids, cnt, tb = [], [], []
    seen = {}
    for e, g in zip(evs[:max_len], gaps[:max_len]):
        j = tok2idx.get(e)
        if j is None:
            continue
        seen[j] = seen.get(j, 0) + 1
        ids.append(j); cnt.append(seen[j]); tb.append(time_bucket(g, B))
    return ids, cnt, tb, lab


def count_bucket(c):
    return min(int(np.log2(c)) + 1, 8) if c > 0 else 0


def pad_batch(batch, max_len):
    """batch: list of (ids, cnt, tb). Returns tok, cntbucket, timebucket, attn."""
    Bn = len(batch); L = max_len + 1
    tok = np.full((Bn, L), PAD, np.int64)
    cb = np.zeros((Bn, L), np.int64)
    tbk = np.zeros((Bn, L), np.int64)
    attn = np.zeros((Bn, L), np.bool_)
    for i, (ids, cnt, tb) in enumerate(batch):
        n = len(ids)
        tok[i, 0] = CLS
        tok[i, 1:1 + n] = ids
        cb[i, 1:1 + n] = [count_bucket(x) for x in cnt]
        tbk[i, 1:1 + n] = tb
        attn[i, 1 + n:] = True
    return tok, cb, tbk, attn
