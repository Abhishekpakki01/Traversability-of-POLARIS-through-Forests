# G-VOM (LiDAR only) against the camera-cone method (LiDAR + camera), both live in ROS 2

This compares the two mapping methods while they run as ROS 2 nodes on the same
TartanDrive recording:

| | G-VOM style (`gvom_node.py`) | Camera cone (`cone_semantic_node.py`) |
|---|---|---|
| Sensors | LiDAR | LiDAR (OHM occupancy map) + camera |
| Idea | Overbye & Saripalli 2021 | Maturana et al. 2017 type: camera classes in a LiDAR map |
| Map | rolling 0.4 m voxel grid of the last 4 scans → height map, slope, roughness, hard / soft / negative obstacles | OHM 0.2 m occupied voxels for the whole drive; each visible voxel takes the camera class of its pixel; evidence over images |
| Traversability | G-VOM's own: hard obstacle (dense or steep), soft obstacle (see-through), negative obstacle (unseen drop) | `terrain_analysis.py`: ground, slope, roughness, obstacle height; vegetation relaxes, trunk/obstacle rigid, water caution |
| Settings | the G-VOM authors' defaults (`config/gvom_tartan.yaml`) | the offline cone run of 16 Nov: 0.2 m, 20 m, 512 px short side, hood mask; `config/traversability_v2.yaml` |

Neither set of vehicle limits is a POLARIS specification.

## The live cone node

`semantic_mapping/cone_semantic_node.py` does the same processing as the offline cone run
(`tools/build_offline_demo.py --fusion cone`), but live:

- it subscribes to the OHM map from `ohm_occupancy_pose_node`, the camera image and the camera
  pose (TF);
- for each image it uses the newest OHM map that is at most 1 s older than the image
  (`max_map_age_seconds`). The age is logged, because the live OHM mapper falls behind and
  skips scans on a slow computer;
- images that arrive while the model is busy wait. The newest usable image is processed next
  and the older ones are skipped and counted (`skipped_older`);
- the model runs on the GPU if PyTorch can use one (`device:=auto`), else on the CPU.

The offline run processed every image. The live node processes only as many as the computer
can, so its map has fewer camera observations on a slow computer.

## Running it

Both methods in one playback (needs a fast computer):

```bash
ros2 launch semantic_mapping compare_tartan.launch.py rate:=1.0 save_dir:=~/thesis_runs/compare_rt
```

One method at a time, on the same playback speed. This is fairer on a slow computer, because
the two methods do not compete for the CPU:

```bash
R=~/thesis_runs/compare_005
ros2 launch semantic_mapping compare_tartan.launch.py rviz:=false gvom:=false rate:=0.05 save_dir:=$R
ros2 launch semantic_mapping compare_tartan.launch.py rviz:=false cone:=false rate:=0.05 save_dir:=$R
```

Stop each with Ctrl+C after the recording has finished (32 s of recording take 32/rate
seconds). Then:

```bash
cd ~/Traversability-of-POLARIS-through-Forests/src/semantic_mapping
python3 tools/compare_gvom_cone.py --run $R --rate 0.05 --output $R/comparison
```

## What the comparison reports

- **Speed:** time per LiDAR scan (G-VOM) and per camera image (cone: model, reading the map,
  cone visibility, fusion), and how many of the 320 scans or images each method handled.
- **Maps:** both final maps on one 0.2 m grid (`maps.png`): the area each one covers, the share
  of traversable, caution and non-traversable cells, and an agreement matrix where both have a
  state. G-VOM's map is rolling, so its whole-drive map takes the newest view of each cell.
- **Driven path** (`driven_path.png`): the vehicle drove every recorded pose, so a
  non-traversable cell under the vehicle footprint (0.6 m radius) is a false alarm. Two checks:
  - *final map*: the maps at the end of the drive (hindsight);
  - *predictive*: for each pose, the newest map made at least 2 s before the vehicle got
    there, which is what a planner would have seen ahead. This is the fairer check, because
    G-VOM fills the cells under the vehicle itself.

States are put on a common scale: G-VOM traversable → traversable, soft obstacle → caution,
hard or negative obstacle → non-traversable.

## Limits

- TartanDrive has no labelled 3D data. The comparison is between the two maps and against the
  driven path; it says nothing about missed obstacles.
- The vehicle limits are placeholders, and G-VOM uses the authors' default thresholds.
- Speeds depend on the computer. The first laptop has no usable GPU, so both methods ran on
  its CPU.
