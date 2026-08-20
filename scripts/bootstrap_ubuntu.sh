#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
with_sim=false
if [[ "${1:-}" == "--with-sim" ]]; then
  with_sim=true
elif [[ $# -gt 0 ]]; then
  echo "usage: $0 [--with-sim]" >&2
  exit 2
fi

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "ROS 2 Humble is required at /opt/ros/humble." >&2
  echo "Install ROS 2 Humble first, then rerun this script." >&2
  exit 1
fi

apt_packages=(
  python3-venv python3-numpy python3-opencv python3-scipy
  ros-humble-cv-bridge ros-humble-rqt-image-view ros-humble-tf2-ros
  ros-humble-realsense2-camera
)
if [[ "$with_sim" == true ]]; then
  apt_packages+=(
    ros-humble-ros-gz-sim ros-humble-ros-gz-bridge
    ros-humble-ros-gz-interfaces ros-humble-nav2-collision-monitor
    ros-humble-nav2-lifecycle-manager ros-humble-joy
    ros-humble-twist-mux ros-humble-robot-state-publisher ros-humble-xacro
  )
fi

sudo apt-get update
sudo apt-get install -y "${apt_packages[@]}"

python3 -m venv --system-site-packages "$repo_root/.venv"
"$repo_root/.venv/bin/python" -m pip install --upgrade pip wheel
"$repo_root/.venv/bin/python" -m pip install \
  -r "$repo_root/requirements.txt"
"$repo_root/.venv/bin/python" -m pip install \
  -r "$repo_root/requirements-dev.txt"

echo "Bootstrap complete. Next:"
echo "  ./scripts/import_model.sh /path/to/yolo26s_blocks_seg_cpu_416.torchscript.pt"
echo "  ./scripts/build.sh"
