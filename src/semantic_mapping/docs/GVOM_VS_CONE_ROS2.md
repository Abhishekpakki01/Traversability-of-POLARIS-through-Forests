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

## First results (18 Dec 2026, first laptop, CPU only, playback 0.05×)

> **Correction (18 Dec 2026, evening): do not use the speed numbers below.** They measure a
> threading problem in the two ROS nodes as well as the methods. The same code, called
> directly on messages of this recording on the same computer (4 threads, no ROS executor),
> is much faster:
>
> | Median | In the ROS node | Called directly |
> |---|---|---|
> | G-VOM, one scan (43 scans) | 1505 ms | 405 ms |
> | G-VOM, one map update | 1218 ms | 261 ms |
> | Camera model, one image (12 images) | 2765 ms | 572 ms |
>
> The map and driven-path results are also provisional. The method is unchanged, but the
> slow nodes used only about a third of the scans and images, so these results must be
> repeated once the nodes are fixed.

Each method ran alone on the same recording at 0.05× speed:
`artifacts/gvom_vs_cone_2026_12_18/` (report.json, maps.png, driven_path.png).

**Speed** (first laptop: Intel Core i5-8300H, 4 PyTorch threads, no GPU):

| | G-VOM | Cone |
|---|---|---|
| Inputs handled | 107 of 320 scans | 97 of 320 images |
| Time per input, median (95th percentile) | 1.5 s (6.2 s) per scan, plus 1.3 s per map | 4.8 s (11.3 s) per image: model 2.8 s, reading the OHM map 1.3 s |
| From input to published map, median | — | 7.1 s; the OHM map used was 0.7 s older than the image |

Both are far from the 10 Hz of the sensors on this CPU. The G-VOM paper reports 10 Hz on a
laptop GPU. The live OHM node also only keeps up with about one scan in two at this speed.

**Driven path, 2 s ahead** (265 poses; the share of poses whose footprint the map called ...):

| | traversable | caution / soft | non-traversable |
|---|---|---|---|
| G-VOM | 52.1 % | 2.3 % | 45.7 % (hard 35.1 %, negative 10.6 %) |
| Cone (LiDAR + camera) | 6.4 % | 69.4 % | 24.2 % |
| OHM geometry only (no camera) | 6.4 % | 69.4 % | 24.2 % |

**Why** (from the saved maps):

- G-VOM's hard obstacles come almost all from its slope limit (17°). In tall grass the lowest
  return of a 0.4 m cell is sometimes the ground and sometimes the grass top, so neighbouring
  cells differ by up to about 0.9 m, and the 3 × 3 plane fit gives slopes of 20–60°.
- G-VOM's negative obstacles cover 80 % of its map area. As in the paper, an unseen cell is a
  negative obstacle when the nearest seen heights around it (up to 6 m away) differ by more
  than 0.5 m. On a sloping meadow with tall grass that is true for most unseen cells.
- The cone map's *caution* also comes from slope, not from grass: in its caution cells the
  median slope is 12.9° and the median obstacle height 0. The terrain analysis uses a
  cloth-simulation ground on 0.2 m cells and calls 10–20° *caution* (half of the 20° limit),
  so the meadow's slope of about 13° is mostly caution. Both methods are therefore driven by
  slope, but G-VOM's heights are noisier and its limit (17°) is a hard stop.
- The camera changed 473 of 77 000 cells (0.6 %) and none of the driven-path poses. The live
  node classified 14 700 voxels; the offline run, which used every image, classified 30 200.
- Where both maps have a state (3 050 m²), they agree on 21 % of the cells.

These are comparisons between the maps and against the driven path, with G-VOM's default
thresholds and placeholder vehicle limits; they are not accuracy measurements.
