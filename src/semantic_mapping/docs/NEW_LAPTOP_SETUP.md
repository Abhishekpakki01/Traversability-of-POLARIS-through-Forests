# Setting up a new computer

These steps set up a computer so it can run the G-VOM node, the camera node and the
tests. There are two supported setups:

| | Ubuntu 24.04 (new laptop) | Ubuntu 22.04 (first laptop, WSL2) |
|---|---|---|
| ROS 2 release | **Jazzy** | Humble |
| Python | 3.12 | 3.10 |
| Tested | build, all tests and a G-VOM bag run, in a `ros:jazzy` container (18 Dec 2026) | everything, since Oct 2026 |

The same code runs on both. Two small build fixes were needed for Ubuntu 24.04:

- `package.xml` now declares that `semantic_mapping` depends on `ohm`, so colcon builds
  OHM first.
- Eight OHM source files now include `<utility>`, which GCC 13 no longer pulls in
  through other headers.

Below, `<distro>` means `jazzy` on Ubuntu 24.04 and `humble` on Ubuntu 22.04.

The code and small files come from GitHub. The model weights and the TartanDrive bag
do not, because they are too large or not ours to publish. Steps 5 and 6 cover them.

## Quick way: the setup script (native Ubuntu 24.04)

`tools/setup_ubuntu2404_jazzy.sh` does steps 2 to 8 below in one go. Copy the bag folder
`down_meadows_moving_ros2` from the old laptop (USB stick), then:

```bash
curl -LO https://raw.githubusercontent.com/Abhishekpakki01/Traversability-of-POLARIS-through-Forests/main/src/semantic_mapping/tools/setup_ubuntu2404_jazzy.sh
bash setup_ubuntu2404_jazzy.sh --bag-from /media/$USER/<usb>/down_meadows_moving_ros2
```

It asks for the sudo password. It never installs or changes drivers, never runs
`apt upgrade`, and installs ROS 2 without RViz unless `--with-rviz` is given.

Installing new packages can still upgrade packages that are already installed, when a
new package needs a newer version of them. On a computer with many pending updates this
could touch graphics libraries. The script therefore simulates every install first. If
anything already installed would be upgraded or removed, it stops before changing
anything and writes the list to `~/apt_would_change.txt`. Show that list to the
administrator; only with their agreement rerun with `--allow-upgrades`.

Exit codes: 0 done, 1 wrong Ubuntu version or `nvidia-smi` fails, 3 stopped by the
upgrade check. Running it again skips the finished steps.

## 0. Internet

`apt` errors such as `Temporary failure resolving 'fi.archive.ubuntu.com'` mean that the
computer cannot reach the internet or look up names (DNS). They are not driver errors.

```bash
ping -c 3 8.8.8.8                  # network
ping -c 3 fi.archive.ubuntu.com    # name lookup
```

If the first works and the second does not, reconnect or change the network. A managed
lab computer may need a proxy setting from its administrator.

## 1. NVIDIA driver

Check only; do not install or change a driver on a managed computer.

```bash
cat /etc/os-release | head -2   # Ubuntu version (lsb_release may not be installed)
nvidia-smi                      # GPU name and driver version; need 570 or newer
```

If `nvidia-smi` fails, ask the computer's administrator. On the new laptop (Quadro
T2000, driver 580.196.07) a driver change on 18 Dec 2026 broke the desktop until the
administrator fixed it, so its driver, display (GDM/Wayland) settings and pending system
updates are left alone.

The CUDA Toolkit is not needed, because PyTorch brings its own CUDA.

**Windows with WSL2:** install the NVIDIA driver for Windows from nvidia.com. Do not
install an NVIDIA driver inside Ubuntu. Then, in PowerShell as administrator, run
`wsl --install -d Ubuntu-22.04` and restart. `nvidia-smi` inside Ubuntu should then
show the GPU.

## 2. ROS 2

Follow the official guide for your release. The `ros2-apt-source` package sets up the
apt source:

- Jazzy: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html
- Humble: https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html

The official guide says to run `sudo apt upgrade` first. Skip that on a managed computer
(ask the administrator), and before each `apt install` below run the same command with
`-s` added (simulate). Lines starting with `Inst <package> [<old version>]` are upgrades of
installed packages; if there are any, ask before going on. `ros-$D-ros-base` instead of
`ros-$D-desktop` avoids RViz and its graphics libraries.

Then install the extra packages:

```bash
D=jazzy        # or humble
sudo apt update
sudo apt install -y ros-$D-desktop ros-dev-tools python3-rosdep \
  ros-$D-cv-bridge ros-$D-rosbag2-storage-default-plugins \
  python3-pip python3-pytest python3-scipy python3-opencv python3-matplotlib python3-yaml \
  libglew-dev libglfw3-dev libglm-dev ocl-icd-opencl-dev libeigen3-dev zlib1g-dev git
sudo rosdep init || true
rosdep update
```

## 3. PyTorch with GPU support

ROS 2 uses the system Python, so install PyTorch for that Python:

```bash
# Ubuntu 24.04: pip refuses to touch the system Python unless told to
/usr/bin/python3 -m pip install --user --break-system-packages torch --index-url https://download.pytorch.org/whl/cu128
# Ubuntu 22.04
/usr/bin/python3 -m pip install --user torch --index-url https://download.pytorch.org/whl/cu128

/usr/bin/python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The CUDA 12.8 build supports GPUs from about 2018 on: Turing (Quadro T-series,
RTX 20), Ampere, Ada and Blackwell. It does not support the GTX 1050 of the first
laptop.

`--user` puts PyTorch in `~/.local`, not in the system folders. Keep NumPy below 2,
because ROS 2 needs NumPy 1; Ubuntu's own NumPy is 1.26 on 24.04. Do not
`pip install opencv-python`, because it can pull in NumPy 2.

## 4. Code

```bash
cd ~
git clone https://github.com/Abhishekpakki01/Traversability-of-POLARIS-through-Forests.git
ln -s ~/Traversability-of-POLARIS-through-Forests ~/semantic_map_ws   # older launch files use this path
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/$D/setup.bash
rosdep install --from-paths src --ignore-src -y -r
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_TEST=OFF
source install/setup.bash
```

This builds both packages: `ohm` (the occupancy mapper) and `semantic_mapping`. OHM is
built with OpenCL on and CUDA off, as on the first laptop, and takes several minutes. A
few `-Wmaybe-uninitialized` warnings in `ohm_occupancy_pose_node.cpp` are expected.

## 5. GOOSE segmentation weights (98 MB)

Copy `~/semantic_map_ws/models/goose/ppliteseg_class_512.pth` from the old laptop, or
download it from the GOOSE authors:

```bash
cd ~/semantic_map_ws/models/goose
wget https://goose-dataset.de/models/ppliteseg_class_512.pth
sha256sum ppliteseg_class_512.pth
# must be 6dd412c0c99115e359896c4cab43a8e6bce9e09b843e7fa885fe597b0a6121cd
```

## 6. TartanDrive bag (760 MB)

Copy the whole folder from the old laptop with a USB drive. On the old laptop (WSL2),
Windows drives are under `/mnt/` (a USB drive at `D:` is `/mnt/d`). On native Ubuntu a
USB drive appears under `/media/$USER/`.

```bash
# old laptop
cp -r ~/thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2 /mnt/d/
# new laptop
mkdir -p ~/thesis_data/tartan_drive_2_sample
cp -r /media/$USER/<drive>/down_meadows_moving_ros2 ~/thesis_data/tartan_drive_2_sample/
```

The folder must hold `metadata.yaml` and `down_meadows_moving_ros2.db3`. Jazzy reads this
sqlite3 bag made with Humble. How the excerpt was made is in `data_provenance/` and
`docs/SECOND_TERRAIN_TARTAN.md`.

## 7. Check the computer

```bash
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/$D/setup.bash && source install/setup.bash
cd src/semantic_mapping
python3 tools/check_machine.py --out ~/machine_check.json
```

Every line should say OK. The checks are:

- ROS 2 and the Python packages are installed.
- PyTorch runs a real calculation on the GPU. Being "available" is not enough: on the
  GTX 1050 PyTorch reports the GPU as available, but every calculation fails.
- The weights have the right checksum.
- The bag is in place.

The script then times G-VOM on a synthetic scan on the CPU and on the GPU. Real bag scans
are larger and slower: on the first laptop the CPU took about 0.3 s for the synthetic
scan, but 1–3 s per scan of the bag. The real speed comes from the bag run in step 8.

## 8. Tests and the G-VOM run

```bash
cd ~/Traversability-of-POLARIS-through-Forests/src/semantic_mapping
PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test      # 103 passed, 1 skipped (18 Dec 2026)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch semantic_mapping gvom_tartan.launch.py device:=cuda rviz:=false \
  save_dir:=$HOME/thesis_runs/gvom_gpu_rate1
```

Leave out `rviz:=false` if RViz is installed. On a Wayland desktop RViz may need
`QT_QPA_PLATFORM=xcb` in front of the command.

`timing.jsonl` in the save folder has the time of every scan and every map. See
`docs/GVOM_ROS2.md`.

On Jazzy, `ROS_LOCALHOST_ONLY=1` from the older guides still works but prints a
deprecation warning. The Jazzy setting is `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`.

## Private files that are not on GitHub

The thesis notes, the AI-use log, the local LaTeX copy and Claude Code's memory exist only
on the old laptop. Copy them by hand if you want them on the new one:
`~/thesis_ai_records/`, `~/THESIS_HANDOFF_*.md`, `~/thesis_latex/` and
`~/.claude/projects/<project>/memory/`. Never copy login tokens, such as `~/.codex/auth.json`.
