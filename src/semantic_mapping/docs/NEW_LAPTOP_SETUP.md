# Setting up a new computer

These steps set up a new computer so it can run the G-VOM node, the camera node and the
tests. They assume Windows with WSL2 and Ubuntu 22.04, as on the first laptop. On a
native Ubuntu 22.04 install, skip step 1 and do step 1b (the NVIDIA Linux driver) instead.

The code and small files come from GitHub. The model weights and the TartanDrive bag
do not, because they are too large or not ours to publish. Steps 5 and 6 cover them.

## 1. WSL2 and the GPU driver (Windows side)

1. Install or update the NVIDIA driver for Windows from nvidia.com. Do **not** install
   an NVIDIA driver inside Ubuntu: WSL2 uses the Windows one.
2. In PowerShell as administrator: `wsl --install -d Ubuntu-22.04`, then restart.
3. Optional, if the laptop has 16 GB or more: create `%UserProfile%\.wslconfig` with
   ```
   [wsl2]
   memory=12GB
   ```
   and run `wsl --shutdown` once.
4. In Ubuntu, `nvidia-smi` should print the GPU name.

## 1b. Native Ubuntu instead: Ubuntu version and NVIDIA driver

ROS 2 Humble needs **Ubuntu 22.04**. Check the version first:

```bash
lsb_release -ds                 # should say Ubuntu 22.04.x LTS
lspci | grep -i nvidia          # is there an NVIDIA GPU?
nvidia-smi                      # works only if a driver is already installed
```

On Ubuntu 24.04 the ROS 2 release is Jazzy, not Humble. The code was only tested on
Humble, so Jazzy would need extra testing.

Install the driver that Ubuntu recommends:

```bash
sudo apt update
ubuntu-drivers devices          # lists the GPU and marks one driver "recommended"
sudo ubuntu-drivers install     # installs the recommended driver
sudo reboot
nvidia-smi                      # GPU name and driver version; need 570 or newer for step 3
```

If the recommended driver is older than 570, install a newer one by name, for example
`sudo apt install nvidia-driver-570`, and reboot. If Secure Boot is on, the installer asks
for a password. After the reboot a blue "MOK management" screen appears: choose
*Enroll MOK*, then *Continue*, enter that password and reboot. If this step is skipped,
the driver does not load and `nvidia-smi` fails. The CUDA Toolkit is not needed, because
PyTorch brings its own CUDA.

## 2. ROS 2 Humble

Follow https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html
(the `ros2-apt-source` package sets up the apt source), then:

```bash
sudo apt update
sudo apt install -y ros-humble-desktop ros-dev-tools python3-rosdep \
  ros-humble-cv-bridge ros-humble-rosbag2-storage-default-plugins \
  python3-pip python3-pytest python3-scipy python3-opencv python3-matplotlib python3-yaml \
  libglew-dev libglfw3-dev libglm-dev ocl-icd-opencl-dev libeigen3-dev zlib1g-dev git
sudo rosdep init || true
rosdep update
```

## 3. PyTorch with GPU support

ROS 2 Humble uses the system Python, so install PyTorch for that Python:

```bash
/usr/bin/python3 -m pip install --user torch --index-url https://download.pytorch.org/whl/cu128
/usr/bin/python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The CUDA 12.8 build supports GPUs from about 2018 on (RTX 20, 30, 40 and 50 series).
It does not support the GTX 1050 of the first laptop. Keep NumPy below 2; ROS 2 Humble
needs NumPy 1. Do not `pip install opencv-python`, because it can pull in NumPy 2.

## 4. Code

```bash
cd ~
git clone https://github.com/Abhishekpakki01/Traversability-of-POLARIS-through-Forests.git
ln -s ~/Traversability-of-POLARIS-through-Forests ~/semantic_map_ws   # older launch files use this path
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -y -r
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_TEST=OFF
source install/setup.bash
```

This builds both packages: `ohm` (the occupancy mapper) and `semantic_mapping`. On the
first laptop, OHM was built the same way (OpenCL on, CUDA off). The OHM build takes
several minutes.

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

Copy the whole folder from the old laptop, for example through a USB drive. In WSL,
Windows drives are under `/mnt/` (a USB drive at `D:` is `/mnt/d`).

```bash
# old laptop
cp -r ~/thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2 /mnt/d/
# new laptop
mkdir -p ~/thesis_data/tartan_drive_2_sample
cp -r /mnt/d/down_meadows_moving_ros2 ~/thesis_data/tartan_drive_2_sample/
```

The folder must hold `metadata.yaml` and `down_meadows_moving_ros2.db3`. How the excerpt
was made is in `data_provenance/` and `docs/SECOND_TERRAIN_TARTAN.md`.

## 7. Check the computer

```bash
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/humble/setup.bash && source install/setup.bash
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

For reference, the first laptop (GTX 1050, 8 threads, 11.6 GB for WSL) failed three
checks: the GPU architecture, the GPU kernel test and G-VOM on the GPU.

## 8. Tests and the G-VOM run

```bash
cd ~/Traversability-of-POLARIS-through-Forests/src/semantic_mapping
PYTHONPATH=$PWD:$PYTHONPATH python3 -m pytest -q test
ros2 launch semantic_mapping gvom_tartan.launch.py device:=cuda save_dir:=$HOME/gvom_run_gpu
```

`timing.jsonl` in the save folder has the time of every scan and every map. See
`docs/GVOM_ROS2.md`.

## Private files that are not on GitHub

The thesis notes, the AI-use log, the local LaTeX copy and Claude Code's memory exist only
on the old laptop. Copy them by hand if you want them on the new one:
`~/thesis_ai_records/`, `~/THESIS_HANDOFF_*.md`, `~/thesis_latex/` and
`~/.claude/projects/<project>/memory/`. Never copy login tokens, such as `~/.codex/auth.json`.
