#!/usr/bin/env python3
"""Traversability from LiDAR only against traversability from LiDAR + camera.

Reads a finished offline run (build_offline_demo.py) without changing it and
builds four traversability maps from the same final voxel map, using the same
terrain settings (terrain_analysis.analyze: ground, slope, roughness, obstacle
height, in the spirit of G-VOM, Overbye & Saripalli 2021):

  lidar_geometry      geometry only
  lidar_soft          geometry + LiDAR soft obstacles: voxels the LiDAR sees
                      through (permeable vegetation, lidar_features) relax an
                      obstacle like G-VOM's soft obstacles. LiDAR only.
  lidar_camera        geometry + confirmed camera classes (trunk/obstacle =
                      rigid, water = hazard, vegetation relaxes obstacles)
  lidar_camera_soft   geometry + camera classes + LiDAR soft obstacles

For each map it reports the state shares of the observed cells and the worst
state under the recorded driven path (the vehicle drove there, so a
non-traversable cell on it is a false alarm). For pairs of maps it reports how
many cells changed state and in which direction, and which rule caused it.

The LiDAR soft-obstacle flags need one pass over the sensor bag (ray
pass-throughs); they are saved as lidar_soft.npz and can be reused with
--soft. --labels replaces the run's final camera classes (same voxels), e.g.
with the classes from a calibration change.

TartanDrive has no labelled 3D data: this compares the maps with each other
and with the driven path, not with ground truth. Vehicle limits come from the
config and are placeholders until replaced with POLARIS values.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_mapping.semantic_fusion import CLASS_NAMES  # noqa: E402
from semantic_mapping.terrain_analysis import STATES, analyze, path_states, settings_for_run  # noqa: E402

VERSIONS = ('lidar_geometry', 'lidar_soft', 'lidar_camera', 'lidar_camera_soft')
TITLES = {'lidar_geometry': 'LiDAR: geometry only',
          'lidar_soft': 'LiDAR: geometry + soft obstacles',
          'lidar_camera': 'LiDAR geometry + camera classes',
          'lidar_camera_soft': 'LiDAR + camera + soft obstacles'}
STATE_COLORS = ['#fcfcfb', '#c3c2b7', '#0ca30c', '#fab219', '#d03b3b']
STATE_LABELS = ['unobserved', 'occupied, no ground reference', 'traversable', 'caution', 'non-traversable']
MUTED = '#898781'
TRAVERSABLE, CAUTION, BLOCKED = (STATES.index(s) for s in ('traversable', 'caution', 'non_traversable'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shares(states, mask=None):
    states = states if mask is None else states[mask]
    return {name: float(np.mean(states == i)) if states.size else 0. for i, name in enumerate(STATES)}


def lidar_soft_flags(run_dir, run, frames, centres, labels, terrain_settings):
    """Accumulate LiDAR pass-throughs over the run's scans; permeable vegetation per final voxel."""
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points
    from build_offline_demo import Recording
    from semantic_mapping.camera_projection import transform_points
    from semantic_mapping.lidar_features import LIDAR_CLASSES, VoxelStatistics, lidar_classes
    from semantic_mapping.recorded_calibration import recorded_geometry

    by_stamp = {f['lidar_stamp_ns']: f for f in frames}
    cell, max_range = run['resolution_m'], run['maximum_range_m']
    box = None if run.get('vehicle_box_m') is None else np.array(run['vehicle_box_m'])
    _, _, vehicle_lidar = recorded_geometry(yaml.safe_load((run_dir/'calibration.yaml').read_text()))
    recording = Recording(Path(run['bag']))
    stats, done = VoxelStatistics(cell), 0
    for cloud in recording.messages('/velodyne_1/velodyne_points', PointCloud2):
        stamp = cloud.header.stamp.sec*10**9+cloud.header.stamp.nanosec
        frame = by_stamp.get(stamp)
        if frame is None:  # scans the run excluded (no pose) stay excluded
            continue
        raw = read_points(cloud, field_names=('x', 'y', 'z', 'intensity'))
        points = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(np.float64)
        intensity = raw['intensity'].astype(np.float64)
        if box is not None:
            in_vehicle = transform_points(points, vehicle_lidar)
            inside = ((in_vehicle >= box[0]) & (in_vehicle <= box[1])).all(axis=1)
            points, intensity = points[~inside], intensity[~inside]
        ranges = np.linalg.norm(points, axis=1)
        valid = np.isfinite(points).all(axis=1) & (ranges > .1) & (ranges <= max_range)
        with np.load(run_dir/'frames'/frame['frame']/'voxels.npz') as saved:
            world_lidar = saved['world_vehicle'] @ vehicle_lidar
        world = transform_points(points[valid], world_lidar)
        stats.add_points(world, intensity[valid])
        stats.add_rays(world_lidar[:3, 3], world)
        done += 1
        if done % 50 == 0:
            print(f'LiDAR pass-throughs: {done}/{len(frames)} scans', flush=True)
    recording.db.close()
    if done != len(frames):
        raise ValueError(f'Processed {done} of {len(frames)} saved scans')
    features = stats.features(centres)
    height = analyze(centres, labels, terrain_settings).voxel_height_m
    classes = lidar_classes(features, height, cell)
    permeable = np.isin(classes, [LIDAR_CLASSES.index('low_vegetation'), LIDAR_CLASSES.index('tall_vegetation')])
    return permeable, classes, features['permeability']


def change_summary(before, after, observed):
    """Cells whose state differs between two maps, split by direction."""
    b, a = before[observed], after[observed]
    rank = {TRAVERSABLE: 0, CAUTION: 1, BLOCKED: 2}
    known = np.isin(b, list(rank)) & np.isin(a, list(rank))
    rb = np.vectorize(rank.get, otypes=[float])(np.where(known, b, TRAVERSABLE))
    ra = np.vectorize(rank.get, otypes=[float])(np.where(known, a, TRAVERSABLE))
    matrix = {STATES[i]: {STATES[j]: int(np.sum((b == i) & (a == j))) for j in rank} for i in rank}
    return dict(cells=int(observed.sum()), changed=int(np.sum(b != a)),
                changed_fraction=float(np.mean(b != a)),
                more_permissive=int(np.sum(known & (ra < rb))), stricter=int(np.sum(known & (ra > rb))),
                transitions=matrix)


def plot_states(maps, extent, positions, verified, path):
    fig, axes = plt.subplots(1, len(maps), figsize=(5.2*len(maps), 6.4), constrained_layout=True)
    cmap = ListedColormap(STATE_COLORS)
    for ax, (name, state) in zip(axes, maps.items()):
        ax.imshow(state.T, origin='lower', extent=extent, cmap=cmap, vmin=-.5, vmax=len(STATES)-.5,
                  interpolation='nearest')
        ax.plot(positions[:, 0], positions[:, 1], color='black', lw=1.2)
        ax.set_title(TITLES[name], fontsize=11, loc='left')
        ax.set_xlabel('x (m)', color=MUTED)
        ax.set_ylabel('y (m)', color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_aspect('equal')
    fig.legend([Patch(facecolor=c, edgecolor='#c3c2b7') for c in STATE_COLORS], STATE_LABELS,
               loc='lower center', ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.05))
    note = ('Vehicle limits are placeholders, not POLARIS specifications. ' if not verified else '') + \
        'Black line: recorded driven path.'
    fig.suptitle(note, fontsize=9, color=MUTED, x=.01, ha='left')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_difference(before, after, observed, extent, positions, title, path):
    """Green: the second map allows more; red: it is stricter; grey: same state."""
    rank = np.full(len(STATES), np.nan)
    rank[[TRAVERSABLE, CAUTION, BLOCKED]] = [0, 1, 2]
    delta = rank[after]-rank[before]
    image = np.full(before.shape, np.nan)
    image[observed & (delta == 0)] = 1
    image[observed & (delta < 0)] = 2
    image[observed & (delta > 0)] = 3
    fig, ax = plt.subplots(figsize=(6.4, 6.8), constrained_layout=True)
    colors = ['#e4e3dc', '#1f9e4a', '#d03b3b']
    ax.imshow(image.T, origin='lower', extent=extent, cmap=ListedColormap(colors), vmin=.5, vmax=3.5,
              interpolation='nearest')
    ax.plot(positions[:, 0], positions[:, 1], color='black', lw=1.2)
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlabel('x (m)', color=MUTED)
    ax.set_ylabel('y (m)', color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_aspect('equal')
    fig.legend([Patch(facecolor=c) for c in colors], ['same state', 'more permissive', 'stricter'],
               loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.04))
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_path(path_shares, path):
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    order = ['traversable', 'caution', 'non_traversable', 'unobserved']
    colors = [STATE_COLORS[STATES.index(s)] for s in order]
    names = list(path_shares)
    left = np.zeros(len(names))
    for state, color in zip(order, colors):
        values = np.array([100*path_shares[n][state] for n in names])
        ax.barh(range(len(names)), values, left=left, color=color, edgecolor='#c3c2b7', label=state.replace('_', '-'))
        for i, v in enumerate(values):
            if v >= 6:
                ax.text(left[i]+v/2, i, f'{v:.1f}', ha='center', va='center', fontsize=8)
        left += values
    ax.set_yticks(range(len(names)), [TITLES[n] for n in names], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Poses on the driven path (%), worst state under the vehicle footprint', color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='lower center', bbox_to_anchor=(.4, -.42))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='offline_demo run folder')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=package/'config/traversability_v2.yaml')
    parser.add_argument('--soft', type=Path, help='lidar_soft.npz from an earlier comparison (skips the bag pass)')
    parser.add_argument('--labels', type=Path, help='npz with "labels" for the same voxels (replaces the camera classes)')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new folder to preserve previous results')

    run = json.loads((args.run/'report.json').read_text())
    frames = [json.loads(line) for line in (args.run/'frames.jsonl').read_text().splitlines()]
    config = yaml.safe_load(args.config.read_text())
    settings = settings_for_run(config, run['resolution_m'])
    footprint = float(config['vehicle']['footprint_radius_m'])
    verified = bool(config.get('vehicle_parameters_verified', False))
    with np.load(args.run/'frames'/frames[-1]['frame']/'voxels.npz') as final:
        centres, labels, trajectory = final['centres'].astype(np.float64), final['labels'], final['trajectory']
    labels_source = 'run'
    if args.labels:
        with np.load(args.labels) as given:
            if 'centres' in given and not np.array_equal(given['centres'], centres):
                parser.error('--labels belongs to a different voxel map')
            labels = given['labels']
        if len(labels) != len(centres):
            parser.error('--labels needs one label per voxel of the run')
        labels_source = str(args.labels.resolve())

    args.output.mkdir(parents=True)
    if args.soft:
        with np.load(args.soft) as saved:
            if not np.array_equal(saved['centres'], centres):
                parser.error('--soft belongs to a different voxel map')
            permeable, lidar_class = saved['permeable'], saved['lidar_class']
        soft_source = str(args.soft.resolve())
    else:
        permeable, lidar_class, permeability = lidar_soft_flags(args.run, run, frames, centres, labels, settings)
        np.savez_compressed(args.output/'lidar_soft.npz', centres=centres, permeable=permeable,
                            lidar_class=lidar_class, permeability=permeability)
        soft_source = 'computed'

    unknown = np.zeros_like(labels)
    terrains = {'lidar_geometry': analyze(centres, unknown, settings),
                'lidar_soft': analyze(centres, unknown, settings, compliant=permeable),
                'lidar_camera': analyze(centres, labels, settings),
                'lidar_camera_soft': analyze(centres, labels, settings, compliant=permeable)}
    states = {'lidar_geometry': terrains['lidar_geometry'].geometric_state}
    states.update({k: terrains[k].combined_state for k in VERSIONS[1:]})
    reference = terrains['lidar_geometry']
    observed = reference.observed
    on_path = {k: path_states(terrains[k], trajectory, footprint, combined=(k != 'lidar_geometry'))
               for k in VERSIONS}

    versions = {}
    for k in VERSIONS:
        t = terrains[k]
        versions[k] = dict(
            state_share_of_observed=shares(states[k], observed),
            driven_path_worst_state=shares(on_path[k]),
            relaxed_columns=int(t.compliant.sum()) if k != 'lidar_geometry' else 0,
            rigid_columns=int(t.rigid.sum()) if k in ('lidar_camera', 'lidar_camera_soft') else 0,
            hazard_columns=int(t.hazard.sum()) if k in ('lidar_camera', 'lidar_camera_soft') else 0)
    pairs = {f'{a}->{b}': change_summary(states[a], states[b], observed)
             for a, b in [('lidar_geometry', 'lidar_soft'), ('lidar_geometry', 'lidar_camera'),
                          ('lidar_soft', 'lidar_camera'), ('lidar_soft', 'lidar_camera_soft')]}

    # Camera classes against LiDAR-only classes for the voxels above ground.
    above = ~(reference.voxel_height_m <= .5*settings.cell_m)
    from semantic_mapping.lidar_features import LIDAR_CLASSES
    agreement = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = above & (labels == i)
        if mask.any():
            c = np.bincount(lidar_class[mask], minlength=len(LIDAR_CLASSES))
            agreement[name] = dict(voxels=int(mask.sum()),
                                   lidar_class_share={n: float(c[j]/mask.sum()) for j, n in enumerate(LIDAR_CLASSES)})

    np.savez_compressed(args.output/'traversability.npz', origin=reference.origin, cell_m=settings.cell_m,
                        observed=observed, **{f'state_{k}': v for k, v in states.items()},
                        **{f'path_{k}': v for k, v in on_path.items()})
    extent = reference.extent()
    plot_states({k: states[k] for k in VERSIONS}, extent, trajectory, verified, args.output/'traversability_versions.png')
    plot_difference(states['lidar_soft'], states['lidar_camera'], observed, extent, trajectory,
                    'Adding the camera (vs LiDAR with soft obstacles)', args.output/'camera_effect.png')
    plot_path({k: versions[k]['driven_path_worst_state'] for k in VERSIONS}, args.output/'driven_path.png')

    report = dict(run=str(args.run.resolve()), config=str(args.config.resolve()), config_sha256=sha(args.config),
                  vehicle_parameters_verified=verified, footprint_radius_m=footprint,
                  cell_m=settings.cell_m, ground_method=settings.ground_method,
                  voxels=int(len(centres)), observed_columns=int(observed.sum()), driven_path_poses=int(len(trajectory)),
                  camera_labels=labels_source, lidar_soft_obstacles=soft_source,
                  confirmed_camera_labels=int(np.sum(labels > 0)), lidar_permeable_voxels=int(permeable.sum()),
                  versions=versions, changes=pairs, camera_class_vs_lidar_class_above_ground=agreement,
                  note='Comparison between maps and with the driven path (false alarms), not accuracy: '
                       'TartanDrive has no labelled 3D data. Soft obstacles follow the G-VOM idea '
                       '(LiDAR rays passing through vegetation) with a-priori thresholds.')
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: {'observed': {s: round(100*v, 1) for s, v in versions[k]['state_share_of_observed'].items()
                                       if s in ('traversable', 'caution', 'non_traversable')},
                          'driven_path': {s: round(100*v, 1) for s, v in versions[k]['driven_path_worst_state'].items()
                                          if s in ('traversable', 'caution', 'non_traversable')}}
                      for k in VERSIONS}, indent=1))


if __name__ == '__main__':
    main()
