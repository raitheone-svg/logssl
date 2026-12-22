# Running the BGL experiments (full log, with the timing / ITP objective)

BGL raw logs carry timestamps, so this is where STE's inter-arrival-time objective
(ITP) is exercised. The experiments run on **CPU** (no GPU needed); a GitHub
Codespace or any x86/arm machine works. Zenodo is reachable natively on the Mac and
in Codespaces (it is blocked from the linked-device Cowork workspace, so parse/run
there instead).

## 1. Get BGL (public, non-licensed)
`bash scripts/get_bgl.sh` downloads `BGL.zip` from the LogHub Zenodo record and
unpacks `BGL.log` into `data/bgl/`. (Manual: github.com/logpai/loghub → BGL → Zenodo.)

## 2. Parse into the shared cache
The headline runs use regex digit-masking (724 templates), cached once:
```bash
cd src && unzip -p ../data/bgl/BGL.zip BGL.log | python parse_bgl.py --out ../data/bgl/bgl_cache
```
This writes `data/bgl/bgl_cache.npz` (template ids, counts, time buckets, labels)
and the shared `data/bgl/windows_w100.pkl` window cache used by every runner.

### Optional: Drain parse (parser-robustness check, C7)
```python
from logparser.Drain import LogParser
fmt = '<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>'
LogParser(log_format=fmt, indir='data/bgl/', outdir='data/bgl/drain/',
          depth=4, st=0.5,
          rex=[r'core\.\d+', r'(0x)?[0-9a-fA-F]{8,}', r'\d+\.\d+\.\d+\.\d+', r'\d+']
         ).parse('BGL.log')
```
Yields 391 templates (vs 724). Build a Drain cache and re-run `run_bgl_v2.py`
against it to confirm the ordering is parser-independent. (Content-less `… FATAL`
lines are skipped by Drain; coverage stays ~100% and the collapse to a count-led
ordering is unchanged.)

## 3. Train + evaluate (shared protocol, ITP active)
```bash
# headline: STE (viol+dist) + fused + PCA + Isolation Forest + DeepLog, val-selected w
python src/run_bgl_v2.py  --cache data/bgl/bgl_cache.npz --out results_bgl_s0 --run_deeplog 1 --seed 0
# LogBERT baseline (MLKP + VHM), same cache/split
python src/run_logbert.py --cache data/bgl/bgl_cache.npz --out results_logbert_s0 --seed 0
# chronological (temporal) split stress test
python src/run_chrono.py  --cache data/bgl/bgl_cache.npz --out results_chrono_s0 --seed 0
```
Loop `--seed 0 1 2 …` for multi-seed means / significance. Each writes
`metrics.json` (PCA, Isolation Forest, STE components, fused, DeepLog / LogBERT /
chronological, as applicable) plus the val-selected threshold and *w*. The encoder
is built with `use_time=True`, so the time-bucket objective and time embedding are
active on BGL.

## Notes
- **Windowing:** non-overlapping 100-line count windows; a window is anomalous if
  any line is an alert (`Label != '-'`). Tune `--win` for other setups.
- **What we actually measure (not the old expectation):** with this count-window
  setup BGL is *count-dominated* — PCA on template counts reaches F1 99.4 and the
  learned sequence/timing signal does **not** beat it (STE 93.0, DeepLog 95.5,
  LogBERT 95.0, fused 97.4 and high-variance). The earlier hypothesis that BGL's
  sequential/temporal structure would favor the learned model is **not borne out**
  under this protocol; report what you measure.
- **Where sequence/timing could still help:** order-sensitive windows
  (sliding / next-event) and finer-than-"any-alert-line" labels — left as future
  work. A chronological split (`run_chrono.py`) drops *every* method to near-chance,
  so temporally honest evaluation is the priority.
