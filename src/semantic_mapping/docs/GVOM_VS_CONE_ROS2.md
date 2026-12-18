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
- Speeds depend on the computer.

## Results (18 Dec 2026, after the threading fix)

Computer: Dell laptop, NVIDIA Quadro T2000 (4 GB), PyTorch 2.11 (CUDA 12.8), ROS 2 Jazzy. Files:
`artifacts/gvom_vs_cone_threadfix_2026_12_18/` (G-VOM and cone alone) and
`artifacts/gvom_vs_cone_reliable_2026_12_18/` (reliable scan delivery, both together). These results replace the first ones
(`artifacts/gvom_vs_cone_2026_12_18/`), which were made with a threading problem in both nodes.

### The threading problem and the fix

Both nodes used rclpy's `MultiThreadedExecutor`. While one callback ran, it kept waking up for
messages and timers that were ready but not allowed to start (about 128,000 times in one run), and
this blocked the working thread, because only one Python thread runs at a time. At normal playback
speed G-VOM then handled 1-2 of 320 scans and the cone node 2 of 320 images, even on the GPU.
Now TF has its own thread (`semantic_mapping/tf_thread.py`) and everything else runs in a
`SingleThreadedExecutor`; the cone node keeps its separate model thread. The methods did not change.

Check: `tools/check_gvom_node_replay.py` and `tools/check_cone_node_replay.py` take the scans or
images that a node processed, call the method directly without a node, and compare the maps.
All 783 G-VOM maps (3 GPU and 3 CPU runs) and all 288 cone maps (3 GPU, 1 CPU) were identical.

### Speed: G-VOM alone, normal playback speed

`gvom_tartan.launch.py`, three runs each. Times are median / 95th percentile in ms.

| Run | Scans of 320 | Maps | process_ms | total_ms | Map calculation | Map with publishing and saving |
|---|---|---|---|---|---|---|
| GPU 1 | 285 | 198 | 37.7 / 50.1 | 40.9 / 118.4 | 22.9 / 26.3 | 50.9 / 58.4 |
| GPU 2 | 268 | 185 | 37.5 / 52.6 | 42.0 / 118.9 | 22.9 / 26.3 | 52.0 / 59.0 |
| GPU 3 | 260 | 177 | 38.0 / 53.4 | 43.8 / 124.8 | 23.0 / 26.3 | 51.6 / 58.4 |
| CPU 1 | 75 | 72 | 221.9 / 270.5 | 228.9 / 327.4 | 157.7 / 188.4 | 186.9 / 221.8 |
| CPU 2 | 76 | 71 | 216.8 / 263.2 | 228.8 / 312.2 | 157.6 / 182.7 | 186.9 / 216.3 |
| CPU 3 | 82 | 80 | 203.3 / 249.5 | 212.8 / 268.7 | 144.7 / 184.4 | 172.5 / 219.9 |

`process_ms` is the G-VOM calculation; `total_ms` adds waiting for the pose and reading the message.

### Why the GPU still missed some scans

This analysis is of the runs above, with best-effort scan delivery.

A scan plus a map calculation takes about 61 ms, less than the 100 ms between scans, but 31-57
scans were still missed and 3-4 had no pose. The measured reasons, largest first:

1. **Scans lost in delivery.** The playback sends scans (about 0.8 MB each) as *best effort*, so
   lost ones are not sent again. A listener that does nothing received only 294-303 of 320. With
   *reliable* delivery and a queue it received all 320, and G-VOM then handled 304-305 in all six
   test runs, with 11-13 missed.
2. **Waiting for the pose.** A pose at the scan's time needs the next recorded pose, which often
   arrives later: 41-44 % of scans waited, usually about 60 ms (7.3-7.5 s of the 32 s). The node
   cannot do other work while it waits.
3. **Saving and publishing.** Saving a map takes about 22 ms and publishing 6 ms, so a map costs about
   51 ms, not 23. With saving switched off, the number of scans did not improve, so this is not the
   main reason.
4. **Uneven recording.** 8 scans are stored less than 5 ms after the one before. The node
   keeps only the newest waiting scan, so most of these are dropped.

On the CPU the reason is simply the calculation: about 370 ms per scan and map.

### Reliable scan delivery

The launch files now send the recorded scans as *reliable* (`reliable:=true`, the default), and the
G-VOM and OHM nodes ask for it (parameter `reliable_scans`, off by default because many sensor
drivers only offer best effort). `reliable:=false` gives the earlier behaviour. G-VOM alone, GPU,
normal speed, median / 95th percentile in ms:

| Run | Scans of 320 | Maps | process_ms | total_ms | Map calculation | Map with publishing and saving |
|---|---|---|---|---|---|---|
| 1 | 304 | 200 | 37.5 / 45.2 | 40.8 / 117.4 | 22.9 / 26.3 | 51.4 / 58.6 |
| 2 | 304 | 190 | 38.0 / 48.3 | 41.6 / 113.6 | 22.7 / 26.1 | 51.6 / 58.0 |
| 3 | 306 | 211 | 37.5 / 48.8 | 41.1 / 118.3 | 22.8 / 26.1 | 51.1 / 58.2 |

All 601 maps of these runs are identical to direct calls.

### Speed: both methods together on the GPU

`compare_tartan.launch.py` with reliable scans: G-VOM, the OHM mapper, the camera model and the cone
method at once.

| | Normal speed (3 runs) | 0.1x speed (1 run) |
|---|---|---|
| G-VOM scans of 320 | 296, 295, 293 | 312 |
| G-VOM per scan / per map calculation and publishing, median | 37-38 ms / 30-31 ms | 43 ms / 31 ms |
| OHM maps received by the cone node | 296, 299, 297 | 310 |
| Cone images of 320 | 76, 79, 78 | 294 |
| Cone per image, median (95th percentile) | 294-298 ms (674-727 ms) | 375 ms (728 ms) |
| - camera model | 46-49 ms | 50 ms |
| - reading the OHM map message | 165-171 ms | 222 ms |
| Cone, from image to published map, median | 461-475 ms | 587 ms |

The cone method runs at about 2.4 images per second. Its largest cost is not the camera model but
converting the OHM map message into Python objects.

### Maps and driven path

From the 0.1x run, which used the most scans and images. The normal-speed range is in brackets.

Driven path, 2 s ahead (284 poses; share of poses whose footprint the map called ...):

| | traversable | caution / soft | non-traversable |
|---|---|---|---|
| G-VOM | 53.2 % (51.3-52.5) | 2.8 % (3.2-3.3) | 44.0 % (44.2-45.5) |
| Cone (LiDAR + camera) | 6.0 % (3.2-5.0) | 72.5 % (75.2-75.6) | 21.5 % (19.6-21.3) |
| OHM geometry only (no camera) | 6.0 % (3.2-5.0) | 71.8 % (75.2-75.6) | 22.2 % (19.6-21.3) |

G-VOM's non-traversable share is 25.4 % hard and 18.7 % negative obstacles.

**Why** (recomputed from these maps):

- **G-VOM hard obstacles** come almost all from the slope limit: 99.8 % of the hard cells have
  a slope of at least 0.3 rad (17 degrees), and only 0.9 % are dense voxels.
- **G-VOM negative obstacles** cover 82 % of its map area: unseen cells where the nearest seen heights
  around them differ by more than 0.5 m, which is common on a sloping meadow.
- **Cone caution** also comes mostly from slope. The real slope of the driven path, from the odometry and
  not from a map, has a median of 11.7 degrees and is at least 10 degrees on 57 % of the path, and the
  terrain analysis calls 10-20 degrees *caution*. See "Real slope of the driven path" below. (An earlier
  version gave the median slope inside the caution cells here. That was circular, because caution is
  itself defined by slope.)
- **The camera** changed 823 of 84,268 cells (1.0 %): 652 from non-traversable to caution, 170 from
  traversable to caution and 1 from caution to non-traversable. Looking 2 s ahead it changed 2 of the 284
  poses, and none in the normal-speed runs. On the final map it moved about 5 % of the poses from
  traversable to caution. 28,730 voxels had a camera class (offline run: 30,200), against
  12,100-12,400 at normal speed.
- Where both maps have a state (3,371 m2) they agree on 23 % of the cells.

The results are close to those with best-effort delivery and to the first ones, so missing scans
had little effect on the maps and path results.

These are comparisons between the maps and against the driven path, with G-VOM's default
thresholds and placeholder vehicle limits; they are not accuracy measurements.

## Second section: overgrown track with bushes and some trees (18 Dec 2026)

### How it was chosen

This is 76-119 s of the same source recording as the meadow (`down_meadows_0.bag`, 44-76 s), which the
vehicle drove directly after it. It was chosen from five preview images, **before any results were seen**.
The criterion was trees clearly close to the track in at least three of the five images. **Only one image
(97.5 s) clearly met it**; 77 and 108 s were borderline, 87 s is an open clearing and 118 s shows mostly
tall bushes. The section was then used anyway, as an *overgrown track with bushes and some trees*. The
images are in `preview_images.jpg`.

Nothing was tuned: the saved settings of both nodes are identical to those of the meadow runs. Topics,
message types, image size and mounting positions are the same too. The recorded poses have no jumps (three
gaps over 150 ms, the longest 0.5 s). The vehicle reverses for about 10 m between 101 and 109 s.

Files: `artifacts/gvom_vs_cone_overgrown_track_2026_12_18`; meadow:
`artifacts/gvom_vs_cone_reliable_2026_12_18`.

### Both sections side by side

Reliable scan delivery, GPU. Maps and path from the one 0.1x run; speed from three runs at normal speed.

| | Meadow | Overgrown track |
|---|---|---|
| **Recording** | | |
| Length / driven path | 32 s / 103 m | 43 s / 118 m |
| LiDAR scans / images | 320 / 320 | 429 / 430 |
| Real path slope over 5 m: median / maximum | 11.7 / 15.5 deg | 3.3 / 6.8 deg |
| Share of the path at 10 degrees or more | 57 % | 0 % |
| **Driven path, 2 s ahead** (poses) | 284 | 396 |
| G-VOM: traversable / soft / non-traversable | 53.2 / 2.8 / 44.0 % | 73.2 / 0.5 / 25.5 % |
| - of which hard / negative obstacle | 25.4 / 18.7 % | 8.3 / 17.2 % |
| Cone: traversable / caution / non-traversable | 6.0 / 72.5 / 21.5 % | 27.0 / 71.7 / 1.3 % |
| OHM geometry only (no camera) | 6.0 / 71.8 / 22.2 % | 27.8 / 70.5 / 1.8 % |
| **Final maps** | | |
| Area with a state in both maps | 3,371 m2 | 3,306 m2 |
| Agreement between the maps | 22.9 % | 53.5 % |
| Agreement expected by chance (Cohen's kappa) | 22.5 % (0.01) | 51.1 % (0.05) |
| **Effect of the camera** | | |
| Cells changed | 823 of 84,268 (1.0 %) | 1,392 of 82,647 (1.7 %) |
| - non-traversable to caution | 652 | 1,367 |
| - traversable to caution / caution to non-traversable | 170 / 1 | 17 / 8 |
| Path poses changed, 2 s ahead | 2 of 284 (0.7 %) | 5 of 396 (1.3 %) |
| - at normal speed, three runs | 0, 0, 0 | 0, 3, 3 |
| Voxels with a camera class | 28,730 | 36,561 |
| - vegetation / ground / water / obstacle / trunk | 21,833 / 6,572 / 276 / 43 / 6 | 32,183 / 4,263 / 33 / 82 / 0 |
| **Speed, three runs at 1.0x** | | |
| G-VOM scans used | 296, 295, 293 of 320 (92 %) | 412, 412, 414 of 429 (96 %) |
| G-VOM per scan / per map, median | 37-38 / 30-31 ms | 31 / 26-27 ms |
| Cone images used | 76, 79, 78 of 320 (24 %) | 54, 58, 58 of 430 (13 %) |
| Cone per image, median | 294-298 ms | 565-649 ms |
| - camera model / reading the OHM map | 46-49 / 165-171 ms | 46-48 / 382-459 ms |
| Cone, from image to published map, median | 461-475 ms | 816-913 ms |

In the 0.1x run on the track, G-VOM used 418 of 429 scans and the cone node 356 of 430 images. In the
G-VOM path row, 0.8 % of the poses (three) had no map state, so that row does not add up to 100 %.

### Same-map check

All 1,349 G-VOM maps of the four comparison runs (319, 306, 317 and 407) are identical to direct calls.
The check of the cone method needs every map saved, so it used an extra run at normal speed without G-VOM:
all 54 maps (1,043,294 voxels) have identical labels, observation counts and confidences.

### Real slope of the driven path

`tools/driven_path_slope.py` calculates this from `/lidar_odometry` only: for every pose, the height change
over the next 5 m of path. It is the slope along the driving direction, without the side slope. On the
track, 51 of 412 positions around the reversal are left out: there, 5 m of path ends close to where it
began, so the slope means nothing (with them, the maximum would wrongly be 12.5 degrees).

**The two methods use different slope limits**, so the same slope gets different states:

| | caution from | non-traversable from |
|---|---|---|
| G-VOM | no slope caution | 17.2 degrees (0.3 rad, *hard obstacle*) |
| Cone / OHM terrain analysis | 10 degrees | 20 degrees |

### What the slope explains, and what it does not

The table above uses the worst cell under the vehicle. The shares below count every cell under the
vehicle, 2 s ahead (`tools/explain_driven_path.py`).

| | Meadow | Overgrown track |
|---|---|---|
| Cone cells: traversable / caution / non-traversable | 37.9 / 59.9 / 2.2 % | 82.3 / 17.6 / 0.1 % |
| Caution cells decided by slope / roughness / obstacle height | 69 / 1 / 30 % | 6 / 21 / 73 % |
| G-VOM cells: traversable / soft / hard / negative | 84.7 / 0.3 / 10.1 / 4.9 % | 91.3 / 0.1 / 3.6 / 5.1 % |
| G-VOM 3 x 3 cell slope: median / 95th percentile | 9.1 / 21.4 deg | 2.3 / 14.3 deg |

- **Cone caution in the meadow is mostly real slope.** More than half of the path is inside the 10-20
  degree caution range. Where the real slope is at least 10 degrees, 90 % of the poses are caution;
  below 10 degrees, 52 %.
- **Cone caution on the track is not slope.** The path never reaches 10 degrees, yet 72 % of the poses are
  still caution, nearly as many as in the meadow. Here it comes from obstacle height (0.15-0.30 m above
  the estimated ground, which is about one 0.2 m voxel, or taller vegetation relaxed by the camera) and
  from roughness. Only 18 % of the cells are caution, but one such cell is enough to make a pose caution.
  The similar pose shares (72.5 and 71.7 %) therefore have different causes.
- **G-VOM hard obstacles follow the slope, but the path itself is never steep enough.** They fall from
  25.4 to 8.3 % of the poses on the flatter track. In the meadow, 65 % of the poses on slopes of at least
  10 degrees are non-traversable (hard or negative), against 19 % below. But the real path slope is at most
  15.5 degrees, under the 17.2 degree limit, so no hard cell on the path is explained by the path slope
  alone. The limit is applied to small plane fits (3 x 3 cells), which vary more than the slope over 5 m:
  on an 11.7 degree hillside only about 5 degrees more is needed. This can be local unevenness, side slope,
  vegetation or noise; these data do not separate them.
- **G-VOM negative obstacles hardly change** (18.7 and 17.2 % of the poses), so the path slope does not
  explain them.

### What can be said about the two sections

- **The higher agreement on the track is not better agreement.** Both maps call most cells beside the track
  non-traversable (49 % of the cells in both maps, against 20 % in the meadow), so they agree more often by
  chance. Compared with chance, the maps are almost unrelated in both sections.
- **The camera had a small effect in both sections.** It was somewhat larger on the track, nearly always
  relaxing non-traversable vegetation to caution. Whether that was right is not known. No voxel on the track
  was labelled as a trunk, although some trees are visible.
- **The cone method is slower on the track** because its OHM map is larger (median 202,000 occupied voxels
  against 71,000 in the 0.1x runs) and reading that message takes most of the time. It handles about 1.3
  images per second, against 2.4 in the meadow.

**Limits:** two sections of one drive, one vehicle and one day, with no labelled ground truth. G-VOM uses
its default thresholds and the vehicle limits are placeholders. Driving over a place shows that this
vehicle could pass there; the land beside the path has no such check. The table shows how the methods
differ, not which one is more accurate, and nothing here is about driving in dense woodland.
