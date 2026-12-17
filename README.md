# Traversability of POLARIS through Forests

This is my thesis project on using LiDAR and camera data to build a 3D voxel map
of off-road terrain. The aim is to use the map to study traversability for the
POLARIS vehicle in forest environments.

## Current focus (from 16 November 2026)

After the supervisor meeting on 16 November the scope is camera classes on TartanDrive, fused
into the LiDAR voxel map through the camera's view. The camera is the classifier:

1. LiDAR scans, placed with the dataset's poses, build the occupied voxels (OHM, 0.2 m).
2. Every voxel inside the camera's view (to 20 m) is projected into the image: extrinsics
   (world → camera) then intrinsics (u = fx·x/z + cx, v = fy·y/z + cy). A coarse depth image of
   the voxels hides voxels behind others.
3. Each visible voxel takes the class probabilities of its pixel (pretrained GOOSE PP-LiteSeg);
   a class is confirmed after 2 views at 0.6 confidence.
4. RViz shows the classified voxels the camera sees now in full colour, so the map takes the
   shape of the camera's cone, and a fainter trail of earlier classes. No LiDAR-only voxels.

```bash
source src/semantic_mapping/tools/ros_env.sh
src/semantic_mapping/tools/quick_run.sh 10            # first 10 scans from the raw recording, then RViz
src/semantic_mapping/tools/view_camera_classes.sh     # the saved full drive
```

Projection methods compared on the full drive (`tools/compare_fusion_methods.py`,
`artifacts/fusion_comparison_2026_11_18/report.json`): of the voxels the camera sees, 61% are
classified with voxel projection and 45% when only voxels hit by a LiDAR point of the same scan
are labelled (`--fusion lidar-points`); at 15–20 m, 59% and 35%. Where both classify, 99.6% get
the same class. The voxels only the LiDAR-point method classifies are mostly inside vegetation,
where the camera cannot see them. This measures coverage and consistency, not accuracy:
TartanDrive has no labelled 3D ground truth.

From 17 December the question is LiDAR-only traversability (with G-VOM-style soft obstacles:
voxels LiDAR rays pass through are vegetation) compared with LiDAR + camera, and their
combination. Tools: `tools/compare_traversability.py` and `tools/traversability_sensitivity.py`;
results and commands in
[LiDAR only vs LiDAR + camera traversability](src/semantic_mapping/docs/LIDAR_VS_CAMERA_TRAVERSABILITY.md).
The LiDAR-only method in the style of G-VOM also runs as a ROS 2 node (`gvom_node.py`,
`ros2 launch semantic_mapping gvom_tartan.launch.py`): see
[G-VOM-style mapping in ROS 2](src/semantic_mapping/docs/GVOM_ROS2.md).

The terrain, LiDAR-only class and water layers below are from the earlier scope and are now
secondary.

## What runs so far

- ROS 2 reads recorded LiDAR scans and vehicle poses, and OHM accumulates them
  into a 3D voxel map in a fixed frame. An offline mode processes every frame
  in order, and rebuilding gives identical results.
- Returns from the recording vehicle's own body (about 5% of all TartanDrive points,
  and 20% of those within 10 m) are filtered out in the offline pipeline. The live mapper has the same
  filter as an option, `vehicle_box`, which is off by default.
- Camera labels are fused into the voxels. The camera input keeps the image
  aspect ratio and masks the vehicle hood.
- A terrain layer gives ground height, slope, roughness, obstacle height and
  traversability classes.
- LiDAR-only features (how see-through a voxel is and its shape) help separate
  vegetation from solid obstacles.
- A water layer projects camera water pixels onto the mapped ground.
- RViz shows all of this, and `src/semantic_mapping/tools/view_demo.sh` replays
  it from a single terminal.

The mapping tests use RELLIS-3D and a short moving TartanDrive 2.0 recording.
Camera labels come from public pretrained PP-LiteSeg-B weights provided by the
GOOSE project. I have not trained a new segmentation model.

## Results so far

The first four rows come from one TartanDrive excerpt (a meadow, 318 mapped scans,
about 100 m). The last two use human labels in RELLIS-3D.

| Check | Result |
|---|---|
| Map poses against independent GPS/INS | 0.06–0.18 m RMSE, map vertical within 0.35° |
| Ground thickness in the accumulated map | 2.8 cm (1.9 cm in a single scan) |
| Driven path wrongly marked non-traversable | 1.6% with camera + LiDAR |
| LiDAR vegetation agreement with camera labels | 80–84% |
| RELLIS-3D camera test split, 1,672 images | pixel accuracy 0.81, mean IoU 0.33 |
| RELLIS-3D LiDAR-only voxels, 1.25 million | 55% agree with human labels |

The driven-path figure only tests positive examples, and GPS/INS agreement is a
comparison between two systems, not ground truth.

## What is still unfinished

- The vehicle limits are placeholders, not POLARIS values.
- On RELLIS-3D, the camera model reaches mean IoU 0.33 (vegetation 0.82, water 0.09,
  obstacle 0.04), and LiDAR-only classes agree with human labels on 55% of voxels.
  Many tree voxels get no class because few points reach them. Filling them from
  their neighbours raises held-out agreement from 61% to 76% (trees 40% to 60%).
- Camera–LiDAR alignment on TartanDrive has not been measured. Automatic checks
  were inconclusive, and one failed its control test on RELLIS-3D.
- Camera water detection is unreliable, for example on dark wet soil.
- The recording has almost no trees, so forest performance is untested.

## Running it

The existing working workspace is `~/semantic_map_ws`. This Git checkout is
separate, at `~/Traversability-of-POLARIS-through-Forests`; changes in one folder
do not automatically change the other.

To replay the newest demo:

```bash
cd ~/Traversability-of-POLARIS-through-Forests
src/semantic_mapping/tools/view_demo.sh explore
```

This needs the locally built results in `artifacts/`; large replay files are not
in Git. The full terminal commands are in:

- [Project guide: commands, work done and code changes](docs/PROJECT_GUIDE.md)
- [New recorded-transform calibration check](src/semantic_mapping/docs/TARTAN_CALIBRATION_CHECK.md)
- [Offline demo](src/semantic_mapping/docs/OFFLINE_DEMO.md) and [terrain analysis and validation checks](src/semantic_mapping/docs/TERRAIN_AND_VALIDATION.md)
- [LiDAR-only features: permeability, shape and the labelled RELLIS scan](src/semantic_mapping/docs/LIDAR_FEATURES.md)
- [Water on the map: camera water projected onto LiDAR ground](src/semantic_mapping/docs/WATER_DETECTION.md)
- [Accuracy v2: aspect-correct camera input, hood mask, 0.2 m / 20 m map, cloth ground, LiDAR-aware traversability](src/semantic_mapping/docs/ACCURACY_V2.md)
- [How do we know the map is right? GPS comparison, map sharpness, open checks](src/semantic_mapping/docs/MAPPING_ACCURACY.md)
- [Pictures and videos from RViz, with the camera beside the map](src/semantic_mapping/docs/RVIZ_MEDIA.md)
- [RELLIS-3D evaluation against human labels](src/semantic_mapping/docs/RELLIS_EVALUATION.md)

- [RELLIS run guide](src/semantic_mapping/docs/RUN_IT_YOURSELF.md)
- [TartanDrive run guide](src/semantic_mapping/docs/SECOND_TERRAIN_TARTAN.md)
- [Commands reference](THESIS_TERMINAL_COMMANDS_2026-10-29.txt)

To build edits from this checkout on the existing PC:

```bash
cd ~/Traversability-of-POLARIS-through-Forests
source /opt/ros/humble/setup.bash
source ~/semantic_map_ws/install/setup.bash
colcon build --packages-select semantic_mapping --symlink-install
source install/setup.bash
```

The original workspace supplies the already-built OHM dependency and the model
weights. A fresh machine also needs ROS 2 Humble, dependencies, model weights
and the recordings; this repository is not a complete environment installer.

## Where the files are

- `src/semantic_mapping/`: mapping code, camera processing, launch files, RViz
  settings, tests and backups.
- `src/ohm/`: the OHM source used by the project, with its original license.
- `artifacts/`: saved reports, images and voxel/pose outputs.
- `models/goose/` and `data_provenance/`: model, calibration and recording sources.
- `legacy/original_upload/`: the ten files from the earlier GitHub upload,
  preserved without changing their contents.

The [project guide](docs/PROJECT_GUIDE.md) explains the code and remaining
tasks. [The GitHub guide](docs/GITHUB_WORKFLOW.md) explains how to edit, build,
commit and upload later changes.

Raw recordings, model weights and build files are kept outside normal Git
tracking. The [release downloads](https://github.com/Abhishekpakki01/Traversability-of-POLARIS-through-Forests/releases/tag/handoff-2026-10-29)
contain the demonstration video.

## Sources

The project uses [OHM](https://github.com/csiro-robotics/ohm),
[RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D),
[TartanDrive 2.0](https://github.com/castacks/tartan_drive_2.0), and pretrained
weights from [GOOSE](https://github.com/FraunhoferIOSB/goose_dataset).
The segmentation architecture adapter is based on SuperGradients. The original
licenses and [third-party notices](src/semantic_mapping/THIRD_PARTY_NOTICES.md)
are included with the source.
