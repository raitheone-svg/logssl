"""HDFS log-sequence data: vocab, dataset, masking and contrastive augmentations.

Each raw line is one session = space-separated event-template ids, e.g.
    "5 5 5 22 11 9 11 9 26 26 26 23 23 23 21 21 21"
We reserve indices 0=PAD, 1=MASK, 2=CLS and map event ids to >=3.
Timestamps are not present in this public preprocessed split, so the
inter-arrival-time objective (ITP) is disabled here; the code path exists for
raw/BGL logs that carry timestamps.
"""
import random
import numpy as np

PAD, MASK, CLS = 0, 1, 2
N_SPECIAL = 3


def read_sessions(path):
    sessions = []
    with open(path) as fh:
        for line in fh:
            toks = line.split()
            if not toks:
                continue
            sessions.append([int(t) for t in toks])
    return sessions


def build_vocab(*session_lists):
    events = set()
    for sl in session_lists:
        for s in sl:
            events.update(s)
    id2tok = sorted(events)
    tok2idx = {e: i + N_SPECIAL for i, e in enumerate(id2tok)}
    vocab_size = len(id2tok) + N_SPECIAL
    return tok2idx, vocab_size


def encode(session, tok2idx, max_len):
    ids = [tok2idx[e] for e in session if e in tok2idx]
    ids = ids[:max_len]                       # truncate long blocks
    # cumulative within-session count of each template (quantitative feature)
    seen, counts = {}, []
    for e in ids:
        seen[e] = seen.get(e, 0) + 1
        counts.append(seen[e])
    return ids, counts


def count_bucket(c):
    # log2 bucket of a within-session occurrence count (0..~8)
    return min(int(np.log2(c)) + 1, 8) if c > 0 else 0


def pad_batch(seqs, counts, max_len):
    """Prepend CLS, pad to max_len+1. Returns tokens, count-buckets, mask."""
    B = len(seqs)
    L = max_len + 1
    tok = np.full((B, L), PAD, dtype=np.int64)
    cb = np.zeros((B, L), dtype=np.int64)
    attn = np.zeros((B, L), dtype=np.bool_)       # True where PAD (key_padding_mask)
    for i, (s, c) in enumerate(zip(seqs, counts)):
        n = len(s)
        tok[i, 0] = CLS
        tok[i, 1:1 + n] = s
        cb[i, 1:1 + n] = [count_bucket(x) for x in c]
        attn[i, 1 + n:] = True
    return tok, cb, attn


def span_mask(tok, attn, mask_ratio=0.2, mean_span=3.0, rng=None):
    """Geometric-span masking over non-special, non-PAD positions (MTM)."""
    rng = rng or random
    B, L = tok.shape
    masked = tok.copy()
    labels = np.full((B, L), -100, dtype=np.int64)   # -100 = ignore in CE
    p = 1.0 / mean_span
    for i in range(B):
        valid = [j for j in range(1, L) if not attn[i, j]]
        if not valid:
            continue
        target = max(1, int(round(mask_ratio * len(valid))))
        chosen, pos = set(), set(valid)
        guard = 0
        while len(chosen) < target and guard < 100:
            guard += 1
            start = rng.choice(valid)
            span = 1
            while rng.random() > p and span < 8:
                span += 1
            for j in range(start, min(start + span, L)):
                if j in pos:
                    chosen.add(j)
            if len(chosen) >= target:
                break
        for j in chosen:
            labels[i, j] = tok[i, j]
            masked[i, j] = MASK
    return masked, labels


def augment(seq, cnt, mask_ratio=0.2, reorder_win=3, rng=None):
    """Log-realistic augmentation for a contrastive view: random template
    masking, local reordering within a small window, and count jitter."""
    rng = rng or random
    s = list(seq)
    c = list(cnt)
    # local reorder
    for start in range(0, len(s) - 1, reorder_win):
        end = min(start + reorder_win, len(s))
        idx = list(range(start, end))
        rng.shuffle(idx)
        s[start:end] = [s[k] for k in idx]
        c[start:end] = [c[k] for k in idx]
    # random masking -> MASK token
    for j in range(len(s)):
        if rng.random() < mask_ratio:
            s[j] = MASK
    # count jitter (+-1)
    c = [max(1, x + rng.choice((-1, 0, 1))) for x in c]
    return s, c
