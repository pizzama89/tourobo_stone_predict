#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$repo_root/.venv/bin/python" ]]; then
  echo "Missing .venv. Run ./scripts/bootstrap_ubuntu.sh first." >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
source "$repo_root/.venv/bin/activate"
export PYTHONPATH="$repo_root/src/torobo_block_perception:${PYTHONPATH:-}"
python -m compileall -q \
  "$repo_root/src/torobo_block_perception/torobo_block_perception"
python -m pytest -q "$repo_root/src/torobo_block_perception/test"
