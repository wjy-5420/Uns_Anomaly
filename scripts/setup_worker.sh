#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Linux x86-64 required' >&2; exit 2; }
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ first.' >&2; exit 2; }
# No sudo, model download, dataset modification or firewall changes.
uv sync --locked --python 3.12 --extra distributed --extra anomalyany
.venv/bin/python - <<'PY2'
import sys
import torch, torchvision, diffusers, transformers, fastapi, uvicorn
assert sys.version_info[:2] == (3,12)
assert torch.version.cuda is None and torch.version.hip is None
assert torch.__version__.split('+')[0] == '2.5.1'
assert torchvision.__version__.split('+')[0] == '0.20.1'
assert diffusers.__version__ == '0.30.3'
assert transformers.__version__ == '4.44.2'
print('DEPENDENCIES_PASS; run configure and diagnose next')
PY2
