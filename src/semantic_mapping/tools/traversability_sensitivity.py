#!/usr/bin/env python3
"""How much do camera calibration errors change the LiDAR + camera traversability map?

Reads the final camera classes of every calibration change (variant_labels.npz
from calibration_sensitivity.py) for the voxels of one finished run, builds the
LiDAR + camera traversability map for each (terrain_analysis.analyze, same
settings as compare_traversability.py) and compares it with the map from the
dataset's own calibration ("dataset"):
  - share of observed cells whose state changes, and in which direction;
  - cells that become non-traversable or stop being non-traversable;
  - worst state under the recorded driven path (false alarms).
With --soft (lidar_soft.npz from compare_traversability.py) the LiDAR soft
obstacles are added to every map as well.

The LiDAR geometry is the same in every map; only the camera classes change.
Sensitivity on TartanDrive, not accuracy (no labelled 3D data).
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_traversability import change_summary, shares, sha  # noqa: E402
from semantic_mapping.terrain_analysis import STATES, analyze, path_states, settings_for_run  # noqa: E402

BLOCKED = STATES.index('non_traversable')
GROUP_COLORS = {'extrinsic rotation': '#2a78d6', 'extrinsic translation': '#eb6b34',
                'intrinsic': '#1baa7d', 'extrinsic, other source': '#e6a10a'}
MUTED = '#898781'


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='the run the calibration changes were replayed on')
    parser.add_argument('--variants', type=Path, required=True, help='variant_labels.npz from calibration_sensitivity.py')
    parser.add_argument('--sensitivity-report', type=Path, help='report.json next to variant_labels.npz (for groups)')
    parser.add_argument('--soft', type=Path, help='lidar_soft.npz from compare_traversability.py')
    parser.add_argument('--config', type=Path, default=package/'config/traversability_v2.yaml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new folder')

    run = json.loads((args.run/'report.json').read_text())
    frames = [json.loads(line) for line in (args.run/'frames.jsonl').read_text().splitlines()]
    config = yaml.safe_load(args.config.read_text())
    settings = settings_for_run(config, run['resolution_m'])
    footprint = float(config['vehicle']['footprint_radius_m'])
    with np.load(args.run/'frames'/frames[-1]['frame']/'voxels.npz') as final:
        centres, trajectory = final['centres'].astype(np.float64), final['trajectory']
    with np.load(args.variants) as saved:
        if not np.allclose(saved['centres'], centres):
            parser.error('--variants belongs to a different voxel map')
        names, all_labels = [str(n) for n in saved['names']], saved['labels']
    if names[0] != 'dataset':
        parser.error('The first variant must be "dataset"')
    compliant = None
    if args.soft:
        with np.load(args.soft) as soft:
            if not np.array_equal(soft['centres'], centres):
                parser.error('--soft belongs to a different voxel map')
            compliant = soft['permeable']
    report_path = args.sensitivity_report or args.variants.parent/'report.json'
    groups = {}
    if report_path.exists():
        groups = {v['name']: v['changed'] for v in json.loads(report_path.read_text())['variants']}

    maps = [analyze(centres, labels, settings, compliant=compliant) for labels in all_labels]
    base = maps[0]
    observed = base.observed
    base_path = path_states(base, trajectory, footprint)
    rows = []
    for name, labels, terrain in zip(names, all_labels, maps):
        state = terrain.combined_state
        on_path = path_states(terrain, trajectory, footprint)
        entry = dict(name=name, changed=groups.get(name, 'none' if name == 'dataset' else 'unknown'),
                     classified_voxels=int((labels > 0).sum()),
                     state_share_of_observed=shares(state, observed),
                     driven_path_worst_state=shares(on_path),
                     rigid_columns=int(terrain.rigid.sum()), hazard_columns=int(terrain.hazard.sum()),
                     relaxed_columns=int(terrain.compliant.sum()))
        if name != 'dataset':
            summary = change_summary(base.combined_state, state, observed)
            entry.update(
                cells_changed_fraction=summary['changed_fraction'],
                cells_more_permissive=summary['more_permissive'], cells_stricter=summary['stricter'],
                became_non_traversable=int(np.sum(observed & (base.combined_state != BLOCKED) & (state == BLOCKED))),
                stopped_being_non_traversable=int(np.sum(observed & (base.combined_state == BLOCKED) & (state != BLOCKED))),
                driven_path_poses_changed=int(np.sum(on_path != base_path)))
        rows.append(entry)

    args.output.mkdir(parents=True)
    report = dict(run=str(args.run.resolve()), variants_file=str(args.variants.resolve()),
                  config=str(args.config.resolve()), config_sha256=sha(args.config),
                  vehicle_parameters_verified=bool(config.get('vehicle_parameters_verified', False)),
                  lidar_soft_obstacles=str(args.soft.resolve()) if args.soft else None,
                  observed_columns=int(observed.sum()), driven_path_poses=int(len(trajectory)),
                  note='Only the camera classes differ between the maps; the LiDAR geometry is the same. '
                       'Sensitivity, not accuracy (TartanDrive has no labelled 3D data).',
                  variants=rows)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')

    lines = ['| Change | Cells changed | Became non-traversable | Stopped being non-traversable | '
             'Driven path non-traversable |', '|---|---|---|---|---|']
    for r in rows:
        lines.append('| {} | {} | {} | {} | {:.1%} |'.format(
            r['name'], '—' if r['name'] == 'dataset' else f"{r['cells_changed_fraction']:.2%}",
            r.get('became_non_traversable', '—'), r.get('stopped_being_non_traversable', '—'),
            r['driven_path_worst_state']['non_traversable']))
    (args.output/'results.md').write_text('\n'.join(lines)+'\n')

    changed = rows[1:]
    fig, ax = plt.subplots(figsize=(8, 6.4), constrained_layout=True)
    values = [100*r['cells_changed_fraction'] for r in changed]
    colors = [GROUP_COLORS.get(r['changed'], '#898781') for r in changed]
    ax.barh(range(len(changed)), values, color=colors)
    for i, v in enumerate(values):
        ax.text(v, i, f' {v:.2f}', va='center', fontsize=8, color='#43524A')
    ax.set_yticks(range(len(changed)), [r['name'] for r in changed], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Observed cells whose traversability state changes (%)', color=MUTED)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    used = [g for g in GROUP_COLORS if any(r['changed'] == g for r in changed)]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g]) for g in used], used, frameon=False,
              fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.09), ncol=len(used) or 1)
    fig.savefig(args.output/'traversability_change.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
