# Traversability with LiDAR only vs LiDAR + camera (17 December 2026)

After the presentation on 17 December the question is: how does traversability from LiDAR
alone compare with traversability from LiDAR and camera together, and does combining them
give a better final method? The LiDAR-only side follows the idea of G-VOM (Overbye and
Saripalli 2021, arXiv 2109.13176): voxels that LiDAR rays pass through are vegetation, which
the vehicle can push through, rather than solid obstacles. The original G-VOM code (ROS 1, CUDA)
is not used; the same idea is already in `semantic_mapping/lidar_features.py`.

## Four versions of the same map

Every version uses the same voxels (final frame of `artifacts/offline_camera_cone_2026_11_16`,
182,996 voxels, 0.2 m), the same ground, slope, roughness and obstacle height
(`terrain_analysis.analyze`) and the same settings (`config/traversability_v2.yaml`).
Only the class information changes:

| Version | Class information |
|---|---|
| LiDAR: geometry only | none; anything 0.3–2 m above the ground is an obstacle |
| LiDAR: geometry + soft obstacles | voxels LiDAR rays pass through (low or tall vegetation in `lidar_classes`) are vegetation |
| LiDAR geometry + camera classes | confirmed camera classes (cone method): vegetation below 1 m is relaxed, trunk/obstacle block, water costs 0.6 |
| LiDAR + camera + soft obstacles | both; camera trunk/obstacle/water labels are never treated as vegetation |

The soft-obstacle flags come from replaying the recording's scans
(`/velodyne_1/velodyne_points`) with the run's poses and vehicle filter, counting for each voxel
how many rays end in it and how many pass through it.

## Commands

```bash
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/humble/setup.bash && source install/setup.bash
cd src/semantic_mapping
# /usr/bin/python3 has torch; ~/thesis_env does not.
PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 tools/compare_traversability.py \
  --run ../../artifacts/offline_camera_cone_2026_11_16 \
  --output ../../artifacts/traversability_comparison_2026_12_17
```

About 10 minutes on this PC (mostly the scan replay). `--soft <lidar_soft.npz>` reuses saved
soft-obstacle flags. The output folder has `report.json`, `traversability_versions.png`
(the four maps), `driven_path.png`, `camera_effect.png`, `lidar_soft.npz` and
`traversability.npz`.

## Results on the TartanDrive meadow excerpt

85,271 observed ground columns, 318 poses on the driven path. 30,244 voxels have a confirmed
camera class; 57,570 voxels are LiDAR-permeable.

| Version | Observed cells: traversable / caution / non-traversable | Driven path non-traversable |
|---|---|---|
| LiDAR: geometry only | 16.3% / 59.1% / 24.5% | 14.2% |
| LiDAR: geometry + soft obstacles | 16.3% / 66.2% / 17.3% | 1.6% |
| LiDAR geometry + camera classes | 16.1% / 60.1% / 23.7% | 13.2% |
| LiDAR + camera + soft obstacles | 16.1% / 66.6% / 17.2% | 3.1% |

"Driven path non-traversable" is the share of poses where the worst cell under a 0.6 m
footprint is non-traversable. The vehicle did drive there, so these are false alarms (2.8% of
poses have no mapped cell under them in every version).

How to read it:

- **Soft obstacles do most of the work here.** They change 7.2% of observed cells, all from
  non-traversable to caution, and cut path false alarms from 14.2% to 1.6%.
- **Camera classes on their own change 1.0% of cells** (700 more permissive, 169 stricter).
  The camera confirms a class for only 30k voxels; most tall grass is not confirmed, so it stays
  an obstacle.
- **Adding the camera to the soft-obstacle map changes 0.4% of cells** (166 more permissive,
  191 stricter). On the driven path it makes 20 poses stricter and 1 more permissive. Six poses
  (222–225, 231, 232) become non-traversable because the camera labels a voxel there as water:
  a water label removes the soft-obstacle relaxation, so the grass under it counts as an
  obstacle again (checked: those cells are relaxed in the soft-only map and not in the
  camera + soft map). In the camera segmentation shortly before (frame 00205) the "water" patch
  is pale, flattened grass, so these look like wrong water labels (camera water is known to be
  unreliable, see `WATER_DETECTION.md`). The traversable → caution changes on poses 235–252 are
  also water (hazard cost 0.6 on flat cells); the one pose that improves (277) is camera
  vegetation relaxing a cell the LiDAR left blocked.
- **Where camera and LiDAR classes meet** (above-ground voxels): of the camera's vegetation
  voxels, LiDAR calls 70% low or tall vegetation, 6% solid and 23% unknown (too few rays). Only
  7 trunk and 29 obstacle voxels are confirmed by the camera; the meadow has almost no trees.

## Does a camera calibration error change the traversability map?

`tools/calibration_sensitivity.py` replays the run's camera fusion with 17 deliberate calibration
changes (tilt, pan, roll, shifts, focal length, principal point, raw K, the published mounting)
and now also saves the final classes of every change (`variant_labels.npz`). The dataset replay
matches the saved run (0.99999 of voxels), and the classification table is identical to the
20 November run. `tools/traversability_sensitivity.py` then builds the LiDAR + camera
traversability map for every change and compares it with the dataset calibration.

```bash
PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 tools/calibration_sensitivity.py \
  --run ../../artifacts/offline_camera_cone_2026_11_16 --threads 5 \
  --output ../../artifacts/calibration_sensitivity_2026_12_17          # about 19 minutes
PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 tools/traversability_sensitivity.py \
  --run ../../artifacts/offline_camera_cone_2026_11_16 \
  --variants ../../artifacts/calibration_sensitivity_2026_12_17/variant_labels.npz \
  --soft ../../artifacts/traversability_comparison_2026_12_17/lidar_soft.npz \
  --output ../../artifacts/traversability_sensitivity_2026_12_17      # about 10 seconds
```

Without `--soft` the same comparison is in `artifacts/traversability_sensitivity_no_soft_2026_12_17`.

| | LiDAR + camera + soft obstacles | LiDAR + camera (no soft obstacles) |
|---|---|---|
| Observed cells whose state changes | 0.08–0.17% | 0.14–0.28% |
| Largest change | tilt +2° and raw K (0.17%) | raw K (0.28%), pan +2° and focal ×0.95 (0.27%) |
| Cells that become / stop being non-traversable | 17–61 / 15–53 (of 85,271) | 40–120 / 29–116 |
| Driven path non-traversable | 3.1% for every change | 13.2% for every change |
| Driven-path poses that change state | at most 1 (published mounting) | at most 1 (published mounting) |

How to read it: changes that move the projection by up to about 20 px median (33 px at the 95th
percentile; 2° tilt or pan, 5% focal length, 10 cm) change fewer than
0.3% of traversability cells, and the changes go both ways. The camera confirms classes only
after 2 views at 0.6 confidence, and only a small share of cells depend on a camera class, so
calibration errors of this size barely move the traversability map on this run. This is
sensitivity on one meadow drive, not a measured calibration accuracy.

## What this does and does not show

- It compares maps with each other and with the driven path. It is not accuracy: TartanDrive
  has no labelled 3D data, and the driven path only gives positive (drivable) examples.
- The vehicle limits are placeholders, not POLARIS specifications
  (`vehicle_parameters_verified: false`).
- The soft-obstacle thresholds were set a priori, not tuned on this run.
- One open-meadow recording; forest performance is untested.

## Tests

```bash
PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 -m pytest -q \
  test/test_compare_traversability.py test/test_traversability_sensitivity.py
```

On synthetic scenes with known answers: LiDAR-only blocks a bush and a block, the camera relaxes
only the bush, soft obstacles relax only the bush, the change counts have the right direction,
and losing the vegetation class blocks the bush and the driven path.
