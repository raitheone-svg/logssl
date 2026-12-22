"""Classical and deep baselines on HDFS event-count / sequence features."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


def count_matrix(sessions, vocab_events):
    """Bag-of-templates count vector per session."""
    idx = {e: i for i, e in enumerate(vocab_events)}
    X = np.zeros((len(sessions), len(vocab_events)), dtype=np.float32)
    for r, s in enumerate(sessions):
        for e in s:
            j = idx.get(e)
            if j is not None:
                X[r, j] += 1.0
    return X


def pca_scores(Xtr, Xn, Xa, n_components=0.95):
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    f = lambda X: (X - mu) / sd
    pca = PCA(n_components=n_components, svd_solver="full").fit(f(Xtr))
    def recon_err(X):
        Z = pca.transform(f(X)); R = pca.inverse_transform(Z)
        return ((f(X) - R) ** 2).sum(1)
    return recon_err(Xn), recon_err(Xa)


def iforest_scores(Xtr, Xn, Xa, seed=0):
    clf = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1).fit(Xtr)
    # higher = more anomalous
    return -clf.score_samples(Xn), -clf.score_samples(Xa)


def deeplog_scores(train_seqs, norm_seqs, anom_seqs, vocab_events,
                   window=10, topg=9, epochs=5, device="cpu", log=print):
    """Minimal DeepLog: an LSTM next-event predictor trained on normal data;
    a session's anomaly score is its count of windows whose true next event is
    outside the model's top-g predictions."""
    import torch, torch.nn as nn
    ev2idx = {e: i for i, e in enumerate(vocab_events)}
    V = len(vocab_events)

    def windows(seqs):
        xs, ys, owner = [], [], []
        for si, s in enumerate(seqs):
            s = [ev2idx[e] for e in s if e in ev2idx]
            if len(s) < 2:
                owner.append(si); continue
            pad = [0] * window + s
            for t in range(len(s)):
                xs.append(pad[t:t + window]); ys.append(s[t]); owner.append(si)
        return (np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64),
                np.array(owner, dtype=np.int64))

    class DL(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V + 1, 32)
            self.lstm = nn.LSTM(32, 64, batch_first=True)
            self.fc = nn.Linear(64, V)
        def forward(self, x):
            h, _ = self.lstm(self.emb(x)); return self.fc(h[:, -1])

    net = DL().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xtr, Ytr, _ = windows(train_seqs)
    log(f"  [deeplog] train windows={len(Xtr)}")
    for ep in range(epochs):
        perm = np.random.permutation(len(Xtr)); tot = 0.0
        for i in range(0, len(Xtr), 1024):
            b = perm[i:i + 1024]
            xb = torch.from_numpy(Xtr[b]).to(device)
            yb = torch.from_numpy(Ytr[b]).to(device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(xb), yb)
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        log(f"  [deeplog] epoch {ep+1}/{epochs} loss={tot/len(Xtr):.4f}")

    @torch.no_grad()
    def score(seqs):
        X, Y, owner = windows(seqs)
        viol = np.zeros(len(seqs), dtype=np.float64)
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(X[i:i + 4096]).to(device)
            logits = net(xb)
            topk = logits.topk(topg, dim=1).indices.cpu().numpy()
            yb = Y[i:i + 4096]; ob = owner[i:i + 4096]
            bad = (topk != yb[:, None]).all(1)
            for o, isbad in zip(ob, bad):
                if isbad:
                    viol[o] += 1.0
        return viol
    return score(norm_seqs), score(anom_seqs)
