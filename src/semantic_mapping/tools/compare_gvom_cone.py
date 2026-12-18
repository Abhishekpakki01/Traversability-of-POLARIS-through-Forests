#!/usr/bin/env python3
"""Compare the two live ROS 2 mappers run on the same playback (launch/compare_tartan.launch.py).

  G-VOM     LiDAR only (gvom_node): hits and pass-throughs per voxel give a height map,
            slope, roughness and hard / soft / negative obstacles (Overbye & Saripalli 2021).
  Cone      camera + LiDAR (cone_semantic_node): camera classes on the visible OHM voxels,
            then the terrain analysis of terrain_analysis.py (ground, slope, roughness,
            obstacle height, with the camera classes: vegetation relaxes, trunk/obstacle
            rigid, water hazard), in the spirit of Maturana et al. 2017.

Reads RUN/gvom and RUN/cone (written by the nodes with save_dir) and the bag's recorded poses.
Reports:

  speed     per-scan / per-image processing times, how many inputs each mapper handled;
  maps      the final maps on one 0.2 m grid: coverage, state shares, agreement matrix;
  path      the recorded driven path, scored two ways:
            hindsight   the final maps (G-VOM: newest view of each cell over the run),
            predictive  for each pose, the newest map made at least --lookahead seconds
                        before the vehicle was there: what the planner would have seen ahead.
            The vehicle drove every pose, so "non-traversable" on the path is a false alarm.

States are put on a common scale: G-VOM traversable -> traversable, soft obstacle -> caution,
hard or negative obstacle -> non-traversable. TartanDrive has no labelled 3D data: this compares
the maps with each other and with the driven path, not with ground truth. Vehicle limits of the
terrain analysis are placeholders (config/traversability_v2.yaml), and G-VOM uses its paper's
defaults: neither is a POLARIS specification.
"""
import argparse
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
from semantic_mapping.gvom import STATES as GVOM_STATES  # noqa: E402
from semantic_mapping.terrain_analysis import STATES, analyze, settings_for_run  # noqa: E402

COMMON = ('unobserved', 'traversable', 'caution', 'non_traversable')
# G-VOM state -> common state index
GVOM_TO_COMMON = np.array([0, 1, 2, 3, 3])   # unobserved, traversable, soft, hard, negative
# terrain_analysis state -> common: unobserved, unknown (no ground reference) -> unobserved
TERRAIN_TO_COMMON = np.array([0, 0, 1, 2, 3])
COLORS = ['#fcfcfb', '#0ca30c', '#fab219', '#d03b3b']
MUTED = '#898781'
assert GVOM_STATES == ('unobserved', 'traversable', 'soft_obstacle', 'hard_obstacle', 'negative_obstacle')
assert STATES == ('unobserved', 'unknown', 'traversable', 'caution', 'non_traversable')


def stats(values):
    v = np.asarray(values, dtype=float)
    if not v.size:
        return dict(n=0)
    return dict(n=int(v.size), median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                mean=float(v.mean()), max=float(v.max()))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recorded_poses(bag):
    from nav_msgs.msg import Odometry
    from build_offline_demo import Recording
    recording = Recording(bag)
    stamps, xy = [], []
    for odom in recording.messages('/lidar_odometry', Odometry):
        stamps.append(odom.header.stamp.sec*10**9+odom.header.stamp.nanosec)
        xy.append((odom.pose.pose.position.x, odom.pose.pose.position.y))
    scans = recording.count('/velodyne_1/velodyne_points')
    images = recording.count('/multisense/left/image_rect_color')
    recording.db.close()
    return np.array(stamps, dtype=np.int64), np.array(xy), scans, images


class Grid:
    """A 2D grid in the map frame: cell (i, j) covers [origin + (i, j)] * cell."""

    def __init__(self, origin, shape, cell):
        self.origin, self.shape, self.cell = np.asarray(origin, dtype=np.int64), tuple(shape), cell

    def index(self, xy):
        i = np.floor(np.asarray(xy)/self.cell).astype(np.int64)-self.origin
        ok = ((i >= 0) & (i < self.shape)).all(axis=-1)
        return i, ok

    def centres(self):
        i, j = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing='ij')
        return (np.stack([i, j], -1)+self.origin+.5)*self.cell

    def extent(self):
        low, high = self.origin*self.cell, (self.origin+self.shape)*self.cell
        return [low[0], high[0], low[1], high[1]]


def gvom_lookup(gmap, xy, raw=False):
    """Common state (or with raw=True the G-VOM state) of a G-VOM map at world positions xy
    (unobserved outside the map)."""
    res, origin = float(gmap['resolution']), gmap['origin']
    i = np.floor((xy-origin[:2])/res).astype(np.int64)
    state = gmap['state']
    ok = ((i >= 0) & (i < state.shape)).all(axis=-1)
    out = np.zeros(xy.shape[:-1], dtype=np.int64)
    values = state[i[ok][:, 0], i[ok][:, 1]]
    out[ok] = values if raw else GVOM_TO_COMMON[values]
    return out


def gvom_shares(states):
    states = np.asarray(states)
    return {name: float(np.mean(states == i)) if states.size else 0. for i, name in enumerate(GVOM_STATES)}


def cone_terrain(npz, settings):
    """Terrain analysis of one saved cone map: OHM voxels with the camera classes."""
    res = float(npz['resolution'])
    occupied = npz['occupied_keys'].astype(np.int64)
    labels = np.zeros(len(occupied), dtype=np.uint8)
    if len(npz['keys']):
        # Match camera-evidence voxels to the occupied voxels by their integer keys.
        lo = np.minimum(occupied.min(0), npz['keys'].min(0))
        span = np.maximum(occupied.max(0), npz['keys'].max(0))-lo+1
        code = lambda k: ((k[:, 0]-lo[0])*span[1]+(k[:, 1]-lo[1]))*span[2]+(k[:, 2]-lo[2])
        order = np.argsort(code(occupied))
        sorted_codes = code(occupied)[order]
        where = np.searchsorted(sorted_codes, code(npz['keys'].astype(np.int64)))
        found = (where < len(sorted_codes)) & (sorted_codes[np.minimum(where, len(sorted_codes)-1)] == code(npz['keys'].astype(np.int64)))
        labels[order[where[found]]] = npz['labels'][found]
    centres = (occupied+.5)*res
    return analyze(centres, labels, settings), int((labels > 0).sum())


def terrain_lookup(terrain, xy, combined=True):
    state = terrain.combined_state if combined else terrain.geometric_state
    i = np.floor(xy/terrain.settings.cell_m).astype(np.int64)-terrain.origin
    ok = ((i >= 0) & (i < state.shape)).all(axis=-1)
    out = np.zeros(xy.shape[:-1], dtype=np.int64)
    out[ok] = TERRAIN_TO_COMMON[state[i[ok][:, 0], i[ok][:, 1]]]
    return out


def footprint_offsets(radius, cell):
    r = int(np.ceil(radius/cell))
    o = np.stack(np.meshgrid(np.arange(-r, r+1), np.arange(-r, r+1), indexing='ij'), -1).reshape(-1, 2)*cell
    return o[np.hypot(*o.T) <= radius+1e-9]


def worst_on_path(lookup, positions, offsets):
    """Worst common state under each pose's footprint (unobserved only if nothing is observed)."""
    points = positions[:, None, :]+offsets[None]
    return lookup(points).max(axis=1)


def shares(states):
    states = np.asarray(states)
    return {name: float(np.mean(states == i)) if states.size else 0. for i, name in enumerate(COMMON)}


def predictive(stamps, positions, offsets, maps, lookahead_ns, lookup):
    """Per pose: the newest map made at least lookahead before the pose; None if there is none."""
    out = np.full(len(stamps), -1)
    map_stamps = np.array([s for s, _ in maps], dtype=np.int64)
    for k, (stamp, xy) in enumerate(zip(stamps, positions)):
        usable = np.flatnonzero(map_stamps <= stamp-lookahead_ns)
        if len(usable):
            m = maps[usable[-1]][1]
            out[k] = worst_on_path(lambda p: lookup(m, p), xy[None], offsets)[0]
    return out


def plot_maps(panels, extent, path_xy, title, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6*len(panels), 6.2), constrained_layout=True)
    for ax, (name, image) in zip(np.atleast_1d(axes), panels.items()):
        ax.imshow(image.T, origin='lower', extent=extent, cmap=ListedColormap(COLORS), vmin=-.5, vmax=3.5,
                  interpolation='nearest')
        ax.plot(path_xy[:, 0], path_xy[:, 1], color='black', lw=1.2)
        ax.set_title(name, fontsize=11, loc='left')
        ax.set_xlabel('x (m)', color=MUTED)
        ax.set_ylabel('y (m)', color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_aspect('equal')
    fig.legend([Patch(facecolor=c, edgecolor='#c3c2b7') for c in COLORS],
               ['unobserved', 'traversable', 'caution / soft obstacle', 'non-traversable'],
               loc='upper center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.01))
    fig.suptitle(title, fontsize=9, color=MUTED, x=.01, ha='left')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_path(rows, path):
    fig, ax = plt.subplots(figsize=(8.5, .55*len(rows)+1.4), constrained_layout=True)
    names = list(rows)
    left = np.zeros(len(names))
    for i, (state, color) in enumerate(zip(COMMON, COLORS)):
        values = np.array([100*rows[n][state] for n in names])
        ax.barh(range(len(names)), values, left=left, color=color, edgecolor='#c3c2b7',
                label=state.replace('_', '-'))
        for k, v in enumerate(values):
            if v >= 6:
                ax.text(left[k]+v/2, k, f'{v:.1f}', ha='center', va='center', fontsize=8)
        left += values
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Poses on the driven path (%), worst state under the vehicle footprint', color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(.45, -.25))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='save_dir of compare_tartan.launch.py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bag', type=Path, default=Path.home()/'thesis_data/tartan_drive_2_sample/down_meadows_moving_ros2')
    parser.add_argument('--config', type=Path, default=package/'config/traversability_v2.yaml')
    parser.add_argument('--rate', type=float, required=True, help='playback rate the run used (for wall-time rates)')
    parser.add_argument('--lookahead', type=float, default=2.0, help='seconds ahead for the predictive path check')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new folder to preserve previous results')
    gdir, cdir = args.run/'gvom', args.run/'cone'
    config = yaml.safe_load(args.config.read_text())
    footprint = float(config['vehicle']['footprint_radius_m'])
    stamps, path_xy, bag_scans, bag_images = recorded_poses(args.bag)
    duration_s = (stamps[-1]-stamps[0])/1e9

    # ---- speed -------------------------------------------------------------------------
    gtiming = read_jsonl(gdir/'timing.jsonl')
    ctiming = read_jsonl(cdir/'frames.jsonl')
    gcounts = json.loads((gdir/'counts.json').read_text())
    ccounts = json.loads((cdir/'counts.json').read_text())
    gscan = [r for r in gtiming if r['kind'] == 'scan']
    gmap = [r for r in gtiming if r['kind'] == 'map']
    wall_s = duration_s/args.rate
    speed = dict(
        playback_rate=args.rate, recording_seconds=duration_s, wall_seconds_estimate=wall_s,
        gvom=dict(device=json.loads((gdir/'settings.json').read_text()).get('device'),
                  bag_scans=bag_scans, scans_processed=gcounts['scans'], scans_without_pose=gcounts['no_pose'],
                  scan_fraction=gcounts['scans']/bag_scans, maps=gcounts['maps'],
                  scan_ms=stats([r['process_ms'] for r in gscan]),
                  map_ms=stats([r['combine_ms']+r['publish_ms'] for r in gmap])),
        cone=dict(device=json.loads((cdir/'settings.json').read_text()).get('device_used'),
                  bag_images=bag_images, images_processed=ccounts['processed'],
                  image_fraction=ccounts['processed']/bag_images, counts=ccounts,
                  ohm_maps_received=ccounts['maps_received'],
                  inference_ms=stats([r['infer_ms'] for r in ctiming]),
                  map_read_ms=stats([r['map_ms'] for r in ctiming]),
                  cone_ms=stats([r['cone_ms'] for r in ctiming]),
                  fuse_ms=stats([r['fuse_ms'] for r in ctiming]),
                  per_image_ms=stats([r['infer_ms']+r['map_ms']+r['cone_ms']+r['fuse_ms']+r['publish_ms']
                                      for r in ctiming]),
                  latency_ms=stats([r['latency_ms'] for r in ctiming]),
                  map_age_ms=stats([r['map_age_ms'] for r in ctiming if 'map_age_ms' in r])))

    # ---- maps --------------------------------------------------------------------------
    settings = settings_for_run(config, 0.2)
    gfiles = sorted((gdir/'maps').glob('*.npz'), key=lambda p: int(p.stem))
    cfiles = sorted((cdir/'maps').glob('*.npz'), key=lambda p: int(p.stem))
    if not gfiles or not cfiles:
        parser.error('Both RUN/gvom/maps and RUN/cone/maps need saved maps')
    gmaps = []
    for f in gfiles:
        with np.load(f) as z:
            gmaps.append((int(f.stem), dict(origin=z['origin'], resolution=float(z['resolution']), state=z['state'])))
    cmaps, camera_labelled = [], []
    for f in cfiles:
        with np.load(f) as z:
            if 'occupied_keys' not in z:
                parser.error(f'{f} has no occupied_keys (saved by an older cone node)')
            terrain, labelled = cone_terrain(z, settings)
        cmaps.append((int(f.stem), terrain))
        camera_labelled.append(labelled)
    final_cone = cmaps[-1][1]
    # One grid covering both: the final cone terrain extended by every G-VOM map.
    low = [final_cone.origin*0.2]
    high = [(final_cone.origin+final_cone.observed.shape)*0.2]
    for _, g in gmaps:
        low.append(g['origin'][:2])
        high.append(g['origin'][:2]+np.array(g['state'].shape)*g['resolution'])
    lo = np.floor(np.min(low, axis=0)/0.2).astype(np.int64)
    hi = np.ceil(np.max(high, axis=0)/0.2).astype(np.int64)
    grid = Grid(lo, hi-lo, 0.2)
    xy = grid.centres()
    gvom_raw = np.zeros(grid.shape, dtype=np.int64)             # newest G-VOM state of each cell
    for _, g in gmaps:
        s = gvom_lookup(g, xy, raw=True)
        gvom_raw[s > 0] = s[s > 0]
    gvom_composite = GVOM_TO_COMMON[gvom_raw]
    cone_final = terrain_lookup(final_cone, xy)
    lidar_final = terrain_lookup(final_cone, xy, combined=False)
    both = (gvom_composite > 0) & (cone_final > 0)
    confusion = {COMMON[a]: {COMMON[b]: int(np.sum(both & (gvom_composite == a) & (cone_final == b)))
                             for b in range(1, 4)} for a in range(1, 4)}
    agree = float(np.mean(gvom_composite[both] == cone_final[both])) if both.any() else 0.
    cell_area = 0.2*0.2
    maps_report = dict(
        grid_cell_m=0.2, gvom_maps=len(gmaps), cone_maps=len(cmaps),
        area_m2=dict(gvom=float((gvom_composite > 0).sum()*cell_area), cone=float((cone_final > 0).sum()*cell_area),
                     both=float(both.sum()*cell_area)),
        gvom_state_share=gvom_shares(gvom_raw[gvom_raw > 0]),
        gvom_state_share_where_cone_observed=gvom_shares(gvom_raw[(gvom_raw > 0) & (cone_final > 0)]),
        state_share=dict(gvom=shares(gvom_composite[gvom_composite > 0]),
                         cone=shares(cone_final[cone_final > 0]),
                         ohm_geometry_only=shares(lidar_final[lidar_final > 0])),
        both_observed=dict(cells=int(both.sum()), agreement=agree,
                           rows_gvom_columns_cone=confusion),
        camera_labelled_voxels_final=camera_labelled[-1])

    # ---- driven path -------------------------------------------------------------------
    offsets = footprint_offsets(footprint, 0.2)

    def composite_lookup(p):
        index, ok = grid.index(p)
        out = np.zeros(p.shape[:-1], dtype=np.int64)
        out[ok] = gvom_composite[index[ok][:, 0], index[ok][:, 1]]
        return out
    path = dict(
        hindsight={'G-VOM (newest view)': shares(worst_on_path(composite_lookup, path_xy, offsets)),
                   'Cone (LiDAR + camera)': shares(worst_on_path(lambda p: terrain_lookup(final_cone, p), path_xy, offsets)),
                   'OHM geometry only': shares(worst_on_path(lambda p: terrain_lookup(final_cone, p, False), path_xy, offsets))})
    look = int(args.lookahead*1e9)
    pg = predictive(stamps, path_xy, offsets, gmaps, look, gvom_lookup)
    pg_raw = predictive(stamps, path_xy, offsets, gmaps, look, lambda g, p: gvom_lookup(g, p, raw=True))
    pc = predictive(stamps, path_xy, offsets, cmaps, look, terrain_lookup)
    pl = predictive(stamps, path_xy, offsets, cmaps, look, lambda t, p: terrain_lookup(t, p, False))
    scored = (pg >= 0) & (pc >= 0)
    path['predictive'] = {'G-VOM': shares(pg[scored]), 'Cone (LiDAR + camera)': shares(pc[scored]),
                          'OHM geometry only': shares(pl[scored])}
    path['predictive_gvom_states'] = gvom_shares(pg_raw[scored])
    path['predictive_poses_scored'] = int(scored.sum())
    path['poses'] = int(len(stamps))
    path['lookahead_s'] = args.lookahead
    path['footprint_radius_m'] = footprint

    # ---- output ------------------------------------------------------------------------
    args.output.mkdir(parents=True)
    plot_maps({'G-VOM, LiDAR only (newest view)': gvom_composite, 'Cone, LiDAR + camera': cone_final,
               'OHM geometry only (no camera)': lidar_final}, grid.extent(), path_xy,
              'Final maps on a 0.2 m grid. Black line: recorded driven path. Vehicle limits and G-VOM '
              'thresholds are not POLARIS values.', args.output/'maps.png')
    rows = {f'{k} (final map)': v for k, v in path['hindsight'].items()}
    rows.update({f'{k} ({args.lookahead:g} s ahead)': v for k, v in path['predictive'].items()})
    plot_path(rows, args.output/'driven_path.png')
    np.savez_compressed(args.output/'common_grid.npz', origin=grid.origin, cell_m=0.2, gvom=gvom_composite,
                        gvom_raw=gvom_raw, cone=cone_final, ohm_geometry=lidar_final, path_xy=path_xy, path_stamps=stamps,
                        predictive_gvom=pg, predictive_cone=pc, predictive_ohm=pl)
    report = dict(run=str(args.run.resolve()), bag=str(args.bag.resolve()), config=str(args.config.resolve()),
                  vehicle_parameters_verified=bool(config.get('vehicle_parameters_verified', False)),
                  state_mapping=dict(gvom='traversable->traversable, soft->caution, hard/negative->non_traversable',
                                     terrain='unknown (no ground reference)->unobserved'),
                  speed=speed, maps=maps_report, driven_path=path,
                  note='Comparison between maps and with the driven path (false alarms), not accuracy.')
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    pct = lambda d: {k: round(100*v, 1) for k, v in d.items()}
    print(json.dumps(dict(
        gvom=dict(scans=f"{gcounts['scans']}/{bag_scans}", scan_ms=round(speed['gvom']['scan_ms'].get('median', 0)),
                  map_ms=round(speed['gvom']['map_ms'].get('median', 0))),
        cone=dict(images=f"{ccounts['processed']}/{bag_images}",
                  per_image_ms=round(speed['cone']['per_image_ms'].get('median', 0)),
                  inference_ms=round(speed['cone']['inference_ms'].get('median', 0))),
        agreement_both_observed=round(100*agree, 1),
        hindsight={k: pct(v) for k, v in path['hindsight'].items()},
        predictive={k: pct(v) for k, v in path['predictive'].items()}), indent=1))


if __name__ == '__main__':
    main()
