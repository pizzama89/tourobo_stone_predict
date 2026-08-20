#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$repo_root/.venv/bin/colcon" ]]; then
  echo "Missing .venv. Run ./scripts/bootstrap_ubuntu.sh first." >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
source "$repo_root/.venv/bin/activate"
colcon build \
  --base-paths "$repo_root/src" \
  --packages-select torobo_block_perception \
  --symlink-install
