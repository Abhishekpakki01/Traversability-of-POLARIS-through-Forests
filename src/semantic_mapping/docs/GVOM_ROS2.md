# LiDAR-only G-VOM-style mapping in ROS 2 (17 December 2026)

Task from the supervisors after the presentation: implement a LiDAR-only method like G-VOM
(Overbye and Saripalli, "G-VOM: A GPU Accelerated Voxel Off-Road Mapping System", IEEE IV 2022,
arXiv 2109.13176) in ROS 2, and compare it with the camera + LiDAR semantic mapping method
(in the style of Maturana et al. 2017, "Real-time Semantic Mapping for Autonomous Off-Road
Navigation").

## What was built

| File | What it is |
|---|---|
| `semantic_mapping/gvom.py` | The method, in PyTorch: runs on a GPU if PyTorch can use it, otherwise on the CPU |
| `semantic_mapping/gvom_node.py`, `scripts/gvom_node.py` | ROS 2 node (rclpy) |
| `config/gvom_tartan.yaml` | Parameters: the G-VOM authors' defaults plus two TartanDrive values |
| `launch/gvom_tartan.launch.py` | Plays the TartanDrive recording into the node, optionally with RViz |
| `config/gvom.rviz` | RViz layout: height map coloured by state, LiDAR scan |
| `test/test_gvom.py` | 8 tests on simulated LiDAR scans with known answers |

Written from the paper's method description. The default values are the ones in the authors'
ROS 1 launch file (github.com/unmannedlab/G-VOM, GPL-3.0); no code was copied from that repository.

### The method, step by step

Per scan:
1. Points are moved into the odometry frame (`sensor_init`) with the pose from TF at the scan's
   time stamp. Points within 1 m and returns from the vehicle body (crop box) are dropped.
2. Each point adds a **hit** to its 0.4 m voxel. Each voxel its ray passes through on the way
   from the sensor adds a **miss**. Each voxel keeps its lowest return height.
3. The scan's voxels go into a buffer of the last 4 scans.

Per map update (timer, up to 10 Hz), on a 256 × 256 × 64 voxel map (102 m × 102 m × 26 m)
centred on the newest scan:
1. **Height map:** lowest return in the lowest occupied voxel of each column. Columns within
   4 m of the vehicle with no return get the vehicle's ground height (1.9 m below the LiDAR).
2. **Positive obstacles:** voxels 0.5–2.0 m above the height map with more than 10 hits.
   Their **density** = hits / (hits + misses). Density above 50 % is a **hard** obstacle
   (solid); 50 % or below is a **soft** obstacle (rays pass through: vegetation).
3. **Slope and roughness:** least-squares plane through the 3 × 3 cells around each cell.
   Slope ≥ 0.3 rad (17°) is a hard obstacle. Roughness is the mean squared residual.
4. **Negative obstacles:** cells with no height but seen as free space. The nearest known
   heights in four cone-shaped directions (up to 15 cells, 6 m) are compared; a difference
   above 0.5 m marks a hole or drop.

Published (all in `sensor_init`): `/gvom/traversability` (OccupancyGrid: −1 unobserved,
0 traversable, 50 soft, 100 hard or negative), `/gvom/hard_obstacles`, `/gvom/soft_obstacles`,
`/gvom/negative_obstacles`, `/gvom/ground_certainty`, `/gvom/slope`, `/gvom/roughness` and
`/gvom/height_map` (PointCloud2 coloured by state). With `save_dir:=…` every map is saved
(`maps/<stamp>.npz`) and every scan and map update is timed (`timing.jsonl`).

Small differences from the authors' code, on purpose: slope is the plane's tilt angle,
roughness is the plain mean squared residual (the paper's definition), and all four search
directions are always used for negative obstacles.

## Commands

```bash
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/humble/setup.bash && source ~/semantic_map_ws/install/setup.bash
colcon build --packages-select semantic_mapping --symlink-install && source install/setup.bash
ros2 launch semantic_mapping gvom_tartan.launch.py                     # with RViz
ros2 launch semantic_mapping gvom_tartan.launch.py rviz:=false rate:=0.05 save_dir:=$HOME/thesis_runs/gvom
```

Tests (no ROS needed):

```bash
cd src/semantic_mapping
PYTHONPATH=$PWD /usr/bin/python3 -m pytest -q test/test_gvom.py
```

## First observations (thesis laptop, CPU only)

- The GTX 1050 cannot be used: the installed PyTorch has no kernels for it, so the node falls
  back to the CPU automatically (`device: auto`).
- Speed on the CPU (4 threads): about 1–3 s per scan and 1–2 s per map update at full range.
  **Correction (18 Dec 2026):** this includes a threading problem in the ROS node; see the
  correction in `GVOM_VS_CONE_ROS2.md`.
  At real playback speed the node handled 4 of the 320 scans. The paper reports 9–12 Hz on an
  RTX 4000 laptop GPU. Real-time numbers must be measured on the new laptop; for map comparisons
  the recording can be played slowly (`rate:=0.05`) so every scan is processed.
- On the meadow, most hard obstacles come from the slope limit (8,478 of 8,486 hard cells
  in one map), not from dense voxels. Heights are the lowest return in each 0.4 m cell, and the
  32-beam LiDAR leaves gaps between rings, so 3 × 3 slope fits are noisy at range.
- Large areas behind rises on the downhill meadow are negative obstacles (unseen ground with
  known heights more than 0.5 m apart around it).
- Very few soft obstacles: a voxel needs more than 10 hits in the last 4 scans to count, which
  sparse grass rarely reaches at 0.4 m.

These are first impressions from single maps, with the authors' parameters, before any
comparison. The vehicle values (robot height 2 m, 0.5 m obstacle step, 17° slope) are G-VOM's,
not POLARIS specifications.
