set -e
cd "$HOME/mnt/logssl"
# Recreate a clean venv on the Mac-mounted disk (ample space); python from system 3.10
rm -rf .venv_run 2>/dev/null || true
python3 -m venv .venv_run
. .venv_run/bin/activate
python -m pip install --upgrade pip wheel setuptools
# numpy<2 for torch/sklearn compat, matching the HDFS run environment
pip install "numpy<2" scikit-learn pandas tqdm regex
# Drain log parser (LogPAI). Install both candidate packages; we detect which works.
pip install logparser3 || true
pip install drain3 || true
# PyTorch CPU (aarch64 linux wheel from PyPI)
pip install torch --index-url https://pypi.org/simple
python - <<'PY'
import torch, numpy, sklearn, pandas
print("OK torch", torch.__version__, "numpy", numpy.__version__, "sklearn", sklearn.__version__)
try:
    from logparser.Drain import LogParser; print("logparser.Drain OK")
except Exception as e:
    print("logparser.Drain MISSING:", e)
try:
    import drain3; print("drain3 OK", drain3.__version__ if hasattr(drain3,'__version__') else '')
except Exception as e:
    print("drain3 MISSING:", e)
PY
echo "SETUP_DONE"
