#!/usr/bin/env bash
# Set up a native Ubuntu 24.04 computer for this repository: ROS 2 Jazzy, PyTorch (CUDA 12.8
# wheels), the workspace build (OHM + semantic_mapping), the GOOSE weights, then the checks.
#
#   bash setup_ubuntu2404_jazzy.sh [--bag-from DIR] [--with-rviz] [--allow-upgrades]
#                                  [--skip-torch] [--no-gpu-check]
#
# What it does NOT do: change, install or remove NVIDIA drivers; touch display / GDM settings;
# run apt upgrade / full-upgrade or any other system update; touch the kernel.
#
# Installing new packages can still upgrade packages that are already installed (apt pulls
# newer dependency versions), for example Mesa graphics or Qt libraries on a computer with
# many pending updates. So every apt install is simulated first: if it would upgrade or remove
# any installed package, the script stops and writes the list to ~/apt_would_change.txt.
# Show that list to whoever manages the computer; --allow-upgrades continues anyway.
#
# The default installs ROS 2 Jazzy ros-base (no RViz, no GUI libraries); everything here runs
# without RViz (rviz:=false). --with-rviz adds RViz 2. The script stops if nvidia-smi fails
# (--no-gpu-check continues on CPU only).
#
# Every step can be run again: finished steps are skipped.
set -euo pipefail

REPO_URL=https://github.com/Abhishekpakki01/Traversability-of-POLARIS-through-Forests.git
REPO=${REPO:-$HOME/Traversability-of-POLARIS-through-Forests}
WEIGHTS_URL=https://goose-dataset.de/models/ppliteseg_class_512.pth
WEIGHTS_SHA=6dd412c0c99115e359896c4cab43a8e6bce9e09b843e7fa885fe597b0a6121cd
BAG_DIR=$HOME/thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2
BAG_FROM=""
SKIP_TORCH=0
GPU_CHECK=1
WITH_RVIZ=0
ALLOW_UPGRADES=0
SUDO=${SUDO-sudo}
while [ $# -gt 0 ]; do
  case "$1" in
    --bag-from) BAG_FROM=$2; shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    --no-gpu-check) GPU_CHECK=0; shift ;;
    --with-rviz) WITH_RVIZ=1; shift ;;
    --allow-upgrades) ALLOW_UPGRADES=1; shift ;;
    *) echo "Unknown option $1"; exit 2 ;;
  esac
done
step() { printf '\n=== %s\n' "$*"; }

# apt-get install of the packages that are missing, but first simulate it and stop if it would upgrade or remove an installed
# package. In the simulation, "Inst pkg [old] (new ...)" is an upgrade, "Inst pkg (new ...)" a new
# package and "Remv pkg" a removal.
safe_install() {
  local sim changes pkg missing=()
  # Only packages that are not installed yet: "apt-get install" given an installed package
  # upgrades it (and what it depends on) to the newest version.
  for pkg in "$@"; do
    if dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q "install ok installed"; then
      continue
    fi
    missing+=("$pkg")
  done
  if [ ${#missing[@]} -eq 0 ]; then
    echo "All $# packages already installed; nothing to install."
    return 0
  fi
  echo "Not installed yet (${#missing[@]} of $#): ${missing[*]}"
  set -- "${missing[@]}"
  sim=$(apt-get install -s -y --no-install-recommends "$@")
  changes=$(printf '%s\n' "$sim" | awk '/^Inst / && $3 ~ /^\[/ {v=$4; gsub(/[()]/, "", v); print "upgrade " $2 " " $3 " -> " v} /^Remv / {print "remove  " $2}')
  if [ -n "$changes" ]; then
    printf '%s\n' "$changes" > "$HOME/apt_would_change.txt"
    echo "Installing these $# packages would change $(printf '%s\n' "$changes" | wc -l) installed packages:"
    printf '%s\n' "$changes" | head -40
    if [ "$ALLOW_UPGRADES" != 1 ]; then
      echo "Stopped without changing anything. Full list: $HOME/apt_would_change.txt"
      echo "Ask the computer's administrator; rerun with --allow-upgrades only if they agree."
      exit 3
    fi
  fi
  $SUDO apt-get install -y --no-install-recommends "$@"
}

step "0. This computer"
. /etc/os-release
echo "$PRETTY_NAME, kernel $(uname -r)"
if [ "${VERSION_ID}" != "24.04" ]; then
  echo "This script is for Ubuntu 24.04 (ROS 2 Jazzy). Found ${VERSION_ID}; stopping."; exit 1
fi
if [ "$GPU_CHECK" = 1 ]; then
  if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
    echo "nvidia-smi fails: the NVIDIA driver is not working. This script does not change drivers."
    echo "Fix the driver first (ask the administrator), or rerun with --no-gpu-check for CPU only."
    exit 1
  fi
fi

step "1. ROS 2 Jazzy apt source (no system upgrade)"
if [ ! -f /etc/apt/sources.list.d/ros2.sources ] && [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  $SUDO apt-get update
  safe_install curl ca-certificates
  if ! grep -rqs "universe" /etc/apt/sources.list /etc/apt/sources.list.d/; then
    echo "The 'universe' component is not enabled; enable it (software-properties) and rerun."; exit 1
  fi
  ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
    | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${UBUNTU_CODENAME}_all.deb"
  $SUDO dpkg -i /tmp/ros2-apt-source.deb
else
  echo "ROS 2 apt source already present"
fi

step "2. Packages: ROS 2 Jazzy and build/runtime dependencies (install only, checked first)"
$SUDO apt-get update
RVIZ=""
[ "$WITH_RVIZ" = 1 ] && RVIZ=ros-jazzy-rviz2
safe_install $RVIZ \
  ros-jazzy-ros-base ros-dev-tools python3-rosdep ros-jazzy-tf2-ros ros-jazzy-launch-ros \
  ros-jazzy-visualization-msgs ros-jazzy-nav-msgs ros-jazzy-geometry-msgs \
  ros-jazzy-cv-bridge ros-jazzy-rosbag2-storage-default-plugins ros-jazzy-rosbag2-py \
  ros-jazzy-tf2-ros-py ros-jazzy-sensor-msgs-py ros-jazzy-message-filters \
  python3-pip python3-pytest python3-scipy python3-opencv python3-matplotlib python3-yaml \
  libglew-dev libglfw3-dev libglm-dev ocl-icd-opencl-dev libeigen3-dev zlib1g-dev git
[ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || $SUDO rosdep init
rosdep update

step "3. PyTorch for the system Python (user site, CUDA 12.8 wheels)"
if [ "$SKIP_TORCH" = 1 ]; then
  echo "skipped (--skip-torch)"
elif /usr/bin/python3 -c "import torch" 2>/dev/null; then
  /usr/bin/python3 -c "import torch; print('already installed:', torch.__version__)"
else
  /usr/bin/python3 -m pip install --user --break-system-packages torch \
    --index-url https://download.pytorch.org/whl/cu128
fi
/usr/bin/python3 -c "import numpy; assert int(numpy.__version__.split('.')[0]) < 2, 'NumPy 2 breaks ROS 2 Jazzy cv_bridge'; print('numpy', numpy.__version__)"

step "4. Repository and build"
if [ ! -d "$REPO/.git" ]; then
  git clone "$REPO_URL" "$REPO"
else
  git -C "$REPO" pull --ff-only
fi
if [ ! -e "$HOME/semantic_map_ws" ]; then
  ln -s "$REPO" "$HOME/semantic_map_ws"    # older launch files and the weights path use this name
fi
cd "$REPO"
set +u; source /opt/ros/jazzy/setup.bash; set -u
# Report (do not install) anything still missing; step 2 installed the known dependencies.
rosdep check --from-paths src --ignore-src || echo "rosdep reports missing keys (see above); nothing was installed"
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_TEST=OFF

step "5. GOOSE weights"
W=$HOME/semantic_map_ws/models/goose/ppliteseg_class_512.pth
mkdir -p "$(dirname "$W")"
if [ ! -f "$W" ]; then
  curl -L -o "$W" "$WEIGHTS_URL"
fi
echo "$WEIGHTS_SHA  $W" | sha256sum -c -

step "6. TartanDrive bag"
if [ -n "$BAG_FROM" ] && [ ! -f "$BAG_DIR/metadata.yaml" ]; then
  mkdir -p "$(dirname "$BAG_DIR")"
  cp -r "$BAG_FROM" "$BAG_DIR"
fi
if [ -f "$BAG_DIR/metadata.yaml" ]; then
  ls -la "$BAG_DIR"
else
  echo "Bag not found at $BAG_DIR. Copy it from the old laptop and rerun with --bag-from <folder>."
fi

step "7. Checks and tests"
set +u; source "$REPO/install/setup.bash"; set -u
cd "$REPO/src/semantic_mapping"
python3 tools/check_machine.py --out "$HOME/machine_check.json" || true
PYTHONPATH=$PWD:${PYTHONPATH:-} python3 -m pytest -q -p no:cacheprovider test

cat <<EOF

Done. G-VOM on the GPU with the bag (if you installed RViz: on Wayland it may need
QT_QPA_PLATFORM=xcb):

  source /opt/ros/jazzy/setup.bash && source $REPO/install/setup.bash
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  ros2 launch semantic_mapping gvom_tartan.launch.py device:=cuda rviz:=false save_dir:=\$HOME/thesis_runs/gvom_gpu_rate1
EOF
