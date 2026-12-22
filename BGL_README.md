# Running the BGL experiment natively (with the timing / ITP objective)

BGL raw logs carry timestamps, so this is where the method's inter-arrival time
objective (ITP) is actually exercised. Run this natively on the Mac in VS Code
(Zenodo is reachable there; it is blocked from the Cowork workspace). Apple-Silicon
gets GPU acceleration automatically (the code uses `mps`).

## 1. Get BGL (public, non-licensed)
Download `BGL.tar.gz` from the LogHub collection (github.com/logpai/loghub ->
BGL links to Zenodo). Unpack `BGL.log` into `data/bgl/`.

## 2. Parse with Drain (adds EventId per line)
```python
from logparser.Drain import LogParser
fmt = '<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>'
LogParser(log_format=fmt, indir='data/bgl/', outdir='data/bgl/',
          depth=4, st=0.5,
          rex=[r'core\.\d+', r'(0x)?[0-9a-fA-F]{8,}', r'\d+\.\d+\.\d+\.\d+', r'\d+']
         ).parse('BGL.log')
```
This writes `data/bgl/BGL.log_structured.csv` (keeps Label + Timestamp + EventId).

## 3. Train + evaluate (ITP enabled, GPU/MPS if present)
```bash
source .venv/bin/activate        # torch (with MPS), numpy<2, scikit-learn
cd src
python run_bgl.py --csv ../data/bgl/BGL.log_structured.csv --epochs 30
```
Outputs `results_bgl/metrics.json` with PCA, sequence-only, and fused
(seq + quantitative) P/R/F1. The model is built with `use_time=True`, so the
time-bucket objective and time embedding are active.

## Notes
- Default windowing: non-overlapping 100-line count windows; a window is anomalous
  if any line is an alert (Label != '-'). Tune `--win/--step` to match your target
  setup (e.g. 20-step sliding, or switch to time windows).
- Expectation: unlike HDFS (count-dominated), BGL has strong sequential and
  temporal structure, so the learned representation and the ITP objective should
  contribute more here relative to the count baseline. Report whatever you measure.
- For Thunderbird, use the same script on `Thunderbird.log_structured.csv`
  (use the first ~10-20M lines while developing; it is very large).
