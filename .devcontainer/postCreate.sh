#!/usr/bin/env bash
set -e
python -m pip install --upgrade pip
# CPU-only torch (works on x86_64 Codespaces without pulling CUDA)
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
echo "Environment ready. Next: bash scripts/get_hdfs.sh  then  cd src && python run2.py --out ../results_v2 --layers 3 --epochs 16"
