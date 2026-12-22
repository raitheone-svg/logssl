"""Fast single-pass BGL parser -> compact .npz cache.

Reads raw BGL log lines from stdin (so it can be fed by `unzip -p BGL.zip BGL.log`
without ever storing the 708 MB file), extracts per-line:
  - Label   : 0 if the line starts with '-' (non-alert), else 1 (alert)
  - Timestamp (epoch seconds, int)
  - EventId : a template id from regex masking of the message content
Templates are formed by masking IPs, core.N ids, long hex tokens and integers
with <*> (the standard preprocessing used for log anomaly detection; the model
only needs a stable event-id token per line).

Output: <out>.npz  with arrays ev (int32), lab (uint8), ts (int64)
        <out>.meta.json, <out>.templates.txt
"""
import sys, re, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--max_lines", type=int, default=0, help="0 = all")
a = ap.parse_args()

# Template = content with every whitespace token that contains a digit masked
# to <*> (collapses BGL node/location codes like R23-M0-N4-C:J05-U11, memory
# addresses, counters, timestamps). Yields a compact template vocabulary.
MASK = re.compile(r"\S*\d\S*")

tmpl2id = {}
ev = []
lab = []
ts = []
n = 0
for line in sys.stdin:
    if not line.strip():
        continue
    parts = line.rstrip("\n").split(None, 9)
    if len(parts) < 2:
        continue
    label = parts[0]
    try:
        tstamp = int(parts[1])
    except ValueError:
        tstamp = 0
    content = parts[9] if len(parts) >= 10 else (parts[-1] if len(parts) > 2 else "")
    t = MASK.sub("<*>", content)
    tid = tmpl2id.get(t)
    if tid is None:
        tid = len(tmpl2id)
        tmpl2id[t] = tid
    ev.append(tid)
    lab.append(0 if label == "-" else 1)
    ts.append(tstamp)
    n += 1
    if a.max_lines and n >= a.max_lines:
        break

ev = np.asarray(ev, dtype=np.int32)
lab = np.asarray(lab, dtype=np.uint8)
ts = np.asarray(ts, dtype=np.int64)
np.savez_compressed(a.out, ev=ev, lab=lab, ts=ts)

templates = [None] * len(tmpl2id)
for t, i in tmpl2id.items():
    templates[i] = t
with open(a.out + ".templates.txt", "w") as fh:
    for t in templates:
        fh.write((t or "") + "\n")
meta = {
    "n_lines": int(n),
    "n_templates": int(len(tmpl2id)),
    "anom_lines": int(lab.sum()),
    "anom_rate_lines": float(lab.mean()) if n else 0.0,
}
json.dump(meta, open(a.out + ".meta.json", "w"), indent=2)
sys.stderr.write(
    "parsed %d lines | %d templates | line anom rate %.4f\n"
    % (n, len(tmpl2id), (lab.mean() if n else 0.0))
)
