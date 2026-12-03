#!/usr/bin/env bash
# One-time setup on a rented GPU machine (run from the repo root):
#   bash scripts/setup.sh            # creates .venv, installs requirements, runs the CPU tests
# If the machine image already has a CUDA build of PyTorch, use it instead: SKIP_TORCH=1 bash scripts/setup.sh
set -euo pipefail
python3 -m venv .venv ${SKIP_TORCH:+--system-site-packages}
source .venv/bin/activate
pip install --upgrade pip
[ -n "${SKIP_TORCH:-}" ] || pip install torch
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -m pytest -q tests
