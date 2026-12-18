#!/usr/bin/env python3
"""Which limit decides the map cells under the vehicle, 2 s ahead, next to the real path slope.

    python3 tools/explain_driven_path.py --run RUN --bag BAG [--out report.json]

RUN is a save_dir of compare_tartan.launch.py. For every recorded pose this takes the newest map made
at least --lookahead seconds earlier and collects all cells under the vehicle footprint (each cell
counts, unlike the driven-path table, which uses the worst cell of each footprint).

  cone    state shares; for caution cells, which term is largest relative to its limit: slope
          (20 deg), roughness (0.20 m) or obstacle height (0.30 m); caution starts at half a limit.
          Obstacle height also covers taller vegetation that the camera relaxed to caution.
  G-VOM   state shares and the slope of its 3 x 3 cell plane fits (hard from 0.3 rad = 17.2 deg).
  slope   driven_path_slope.py: from the odometry, not from any map.
  poses   the worst-cell result of compare_gvom_cone.py (RUN/comparison), split at a real slope of 10 deg.
  maps    agreement of the two final maps, next to the agreement expected by chance from how often each
          map uses each state (Cohen's kappa: 0 = no better than chance, 1 = identical).
"""
import argparse
import json
from pathlib import Path

from nav_msgs.msg import Odometry
import numpy as np
import yaml

from build_offline_demo import Recording
from compare_gvom_cone import cone_terrain, footprint_offsets
from driven_path_slope import path_slopes
from semantic_mapping.terrain_analysis import settings_for_run


def percent(mask):
    return float(100*np.mean(mask)) if len(mask) else None


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--bag', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=package/'config/traversability_v2.yaml')
    parser.add_argument('--lookahead', type=float, default=2.)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    recording = Recording(args.bag)
    odometry = [(o.header.stamp.sec*10**9+o.header.stamp.nanosec, o.pose.pose.position)
                for o in recording.messages('/lidar_odometry', Odometry)]
    recording.db.close()
    stamps = [s for s, _ in odometry]
    xyz = np.array([(p.x, p.y, p.z) for _, p in odometry])
    by_pose, _ = path_slopes(xyz, 5.)
    real = by_pose[np.isfinite(by_pose)]
    cone_files = sorted((args.run/'cone/maps').glob('*.npz'))
    gvom_files = sorted((args.run/'gvom/maps').glob('*.npz'))
    with np.load(cone_files[0]) as first:
        settings = settings_for_run(config, float(first['resolution']))
    offsets = footprint_offsets(float(config['vehicle']['footprint_radius_m']), settings.cell_m)
    cone_stamps, gvom_stamps = (np.array([int(f.stem) for f in files]) for files in (cone_files, gvom_files))
    ahead = int(args.lookahead*1e9)
    cone_states, cone_slopes, deciding, gvom_states, gvom_slopes = [], [], [], [], []
    last, terrain, gmap = None, None, None
    for stamp, position in zip(stamps, xyz[:, :2]):
        usable = np.flatnonzero(cone_stamps <= stamp-ahead)
        if len(usable):
            if last != usable[-1]:
                last = usable[-1]
                with np.load(cone_files[last]) as z:
                    terrain, _ = cone_terrain(z, settings)
            i = np.floor((position+offsets)/settings.cell_m).astype(int)-terrain.origin
            i = tuple(i[((i >= 0) & (i < terrain.observed.shape)).all(1)].T)
            state = terrain.combined_state[i]
            terms = np.nan_to_num(np.stack([terrain.slope_deg[i]/settings.max_slope_deg,
                                            terrain.roughness_m[i]/settings.max_roughness_m,
                                            terrain.obstacle_height_m[i]/settings.ground_clearance_m]))
            cone_states.append(state[state >= 2])
            cone_slopes.append(terrain.slope_deg[i][state >= 2])
            deciding.append(terms[:, state == 3].argmax(0))
        usable = np.flatnonzero(gvom_stamps <= stamp-ahead)
        if len(usable):
            with np.load(gvom_files[usable[-1]]) as z:
                gmap = {k: z[k] for k in ('origin', 'resolution', 'state', 'slope')}
            i = np.unique(np.floor((position+offsets-gmap['origin'][:2])/float(gmap['resolution'])).astype(int), axis=0)
            i = tuple(i[((i >= 0) & (i < gmap['state'].shape)).all(1)].T)
            gvom_states.append(gmap['state'][i])
            gvom_slopes.append(np.degrees(gmap['slope'][i]))
    cone_states, cone_slopes, deciding, gvom_states, gvom_slopes = map(
        np.concatenate, (cone_states, cone_slopes, deciding, gvom_states, gvom_slopes))
    gvom_states, gvom_slopes = gvom_states[gvom_states > 0], gvom_slopes[np.isfinite(gvom_slopes)]
    cone_slopes = cone_slopes[np.isfinite(cone_slopes)]
    with np.load(args.run/'comparison/common_grid.npz') as z:
        ahead_states = {m: z['predictive_'+m][:len(by_pose)] for m in ('gvom', 'cone')}
        g, c = z['gvom'], z['cone']
    poses = {}
    for name, chosen in (('real_slope_below_10', by_pose < 10), ('real_slope_at_least_10', by_pose >= 10)):
        poses[name] = {}
        for m, state in ahead_states.items():
            state = state[chosen & (state >= 0)]
            poses[name][m] = dict(poses=len(state), **{f'{n}_percent': percent(state == k) for k, n in
                                                       enumerate(('unobserved', 'traversable', 'caution', 'non_traversable'))})
    g, c = g[(g > 0) & (c > 0)], c[(g > 0) & (c > 0)]
    agree = np.mean(g == c)
    chance = sum(np.mean(g == k)*np.mean(c == k) for k in (1, 2, 3))
    maps = dict(cells=len(g), agreement_percent=float(100*agree), chance_percent=float(100*chance),
                kappa=float((agree-chance)/(1-chance)), both_non_traversable_percent=percent((g == 3) & (c == 3)))
    report = dict(
        run=args.run.name, bag=args.bag.name, lookahead_s=args.lookahead,
        real_path_slope_5m_deg=dict(median=float(np.median(real)), max=float(real.max()),
                                    percent_at_least_10=percent(real >= 10)),
        poses_by_real_slope=poses, final_maps=maps,
        cone=dict(cells=len(cone_states),
                  percent={n: percent(cone_states == k) for n, k in
                           (('traversable', 2), ('caution', 3), ('non_traversable', 4))},
                  caution_decided_by_percent={n: percent(deciding == k) for k, n in
                                              enumerate(('slope', 'roughness', 'obstacle_height'))},
                  cell_slope_deg=dict(median=float(np.median(cone_slopes)), p95=float(np.percentile(cone_slopes, 95)))),
        gvom=dict(cells=len(gvom_states),
                  percent={n: percent(gvom_states == k) for k, n in
                           ((1, 'traversable'), (2, 'soft'), (3, 'hard'), (4, 'negative'))},
                  cell_slope_deg=dict(median=float(np.median(gvom_slopes)), p95=float(np.percentile(gvom_slopes, 95)),
                                      percent_at_least_17_2=percent(gvom_slopes >= np.degrees(.3)))))
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
