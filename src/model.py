"""Template-aware transformer encoder with MTM, (optional) ITP and a
projection head for session contrastive learning."""
import torch
import torch.nn as nn


class LogEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, d_model=128, nhead=4, nlayers=2,
                 dim_ff=256, dropout=0.1, n_count_buckets=9, n_time_buckets=16,
                 use_time=False, proj_dim=64):
        super().__init__()
        self.use_time = use_time
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len + 1, d_model)
        self.cnt_emb = nn.Embedding(n_count_buckets, d_model)
        if use_time:
            self.time_emb = nn.Embedding(n_time_buckets, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.mtm_head = nn.Linear(d_model, vocab_size)       # masked template modelling
        self.proj = nn.Sequential(                           # contrastive projection
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, proj_dim))
        self.d_model = d_model

    def encode(self, tok, cnt, key_padding_mask, time=None):
        B, L = tok.shape
        pos = torch.arange(L, device=tok.device).unsqueeze(0).expand(B, L)
        h = self.tok_emb(tok) + self.pos_emb(pos) + self.cnt_emb(cnt)
        if self.use_time and time is not None:
            h = h + self.time_emb(time)
        h = self.drop(h)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        return h                                             # (B, L, d)

    def forward(self, tok, cnt, key_padding_mask, time=None):
        h = self.encode(tok, cnt, key_padding_mask, time)
        cls = h[:, 0]                                        # session embedding
        return h, cls

    def mtm_logits(self, h):
        return self.mtm_head(h)

    def project(self, cls):
        z = self.proj(cls)
        return nn.functional.normalize(z, dim=-1)


def nt_xent(z1, z2, temperature=0.1):
    """Normalized temperature-scaled cross entropy (InfoNCE) for a batch of
    paired views z1, z2 (both L2-normalized, shape (B, d))."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                           # (2B, d)
    sim = z @ z.t() / temperature                            # (2B, 2B)
    sim.fill_diagonal_(float("-inf"))
    targets = torch.arange(B, device=z.device)
    targets = torch.cat([targets + B, targets], dim=0)       # positive index
    return nn.functional.cross_entropy(sim, targets)
