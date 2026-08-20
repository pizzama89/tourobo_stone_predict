#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sim_workspace="${TOROBO_SIM_WS:-$(cd "$repo_root/.." && pwd)/torobo_sim}"
model_path="${MODEL_PATH:-$repo_root/src/torobo_block_perception/models/yolo26s_blocks_seg_cpu_416.torchscript.pt}"
if [[ ! -f "$sim_workspace/install/setup.bash" ]]; then
  echo "torobo_sim underlay not found: $sim_workspace/install/setup.bash" >&2
  echo "Set TOROBO_SIM_WS to the matching torobo_sim workspace." >&2
  exit 1
fi
if [[ ! -f "$repo_root/install/setup.bash" ]]; then
  echo "Project is not built. Run ./scripts/build.sh first." >&2
  exit 1
fi
if [[ ! -f "$model_path" ]]; then
  echo "Model missing. Run ./scripts/import_model.sh first." >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
source "$repo_root/.venv/bin/activate"
source "$sim_workspace/install/setup.bash"
source "$repo_root/install/setup.bash"
exec ros2 launch torobo_block_perception torobo_sim_teleop.launch.py \
  model_path:="$model_path" "$@"
