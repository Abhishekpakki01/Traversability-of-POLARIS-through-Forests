"""Check traversability_sensitivity.py end to end on a tiny synthetic run with a known answer."""

import json
from pathlib import Path
import sys

import numpy as np

from semantic_mapping.semantic_fusion import CLASS_NAMES, voxel_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import traversability_sensitivity  # noqa: E402

CELL = .2
LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}


def centres(points):
    keys = np.unique(voxel_keys(points, CELL), axis=0)
    return (keys+.5)*CELL


def fake_run(folder):
    """Flat ground with a 0.6 m bush at (0, 0); the vehicle drives straight through it."""
    x, y = np.meshgrid(np.arange(-4, 4, CELL/2), np.arange(-4, 4, CELL/2))
    floor = centres(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]))
    bx, by, bz = np.meshgrid(np.arange(-.3, .3, .05), np.arange(-.3, .3, .05), np.arange(CELL, .8, .05))
    bush = centres(np.column_stack([bx.ravel(), by.ravel(), bz.ravel()]))
    points = np.vstack([floor, bush])
    trajectory = np.array([[-3., 0, 0], [-1.5, 0, 0], [0, 0, 0], [1.5, 0, 0], [3, 0, 0]])
    (folder/'frames'/'00001').mkdir(parents=True)
    np.savez(folder/'frames'/'00001'/'voxels.npz', centres=points, trajectory=trajectory)
    (folder/'frames.jsonl').write_text(json.dumps({'frame': '00001'})+'\n')
    (folder/'report.json').write_text(json.dumps({'resolution_m': CELL}))
    is_bush = np.arange(len(points)) >= len(floor)
    return points, is_bush


def test_losing_the_vegetation_class_blocks_the_bush_and_the_driven_path(tmp_path, monkeypatch):
    run = tmp_path/'run'
    points, is_bush = fake_run(run)
    dataset = np.where(is_bush, LABEL['vegetation'], LABEL['ground']).astype(np.uint8)
    shifted = np.where(is_bush, LABEL['unknown'], LABEL['ground']).astype(np.uint8)   # camera missed the bush
    np.savez(tmp_path/'variant_labels.npz', centres=points, names=np.array(['dataset', 'same', 'shifted']),
             labels=np.stack([dataset, dataset, shifted]))
    out = tmp_path/'out'
    monkeypatch.setattr(sys, 'argv', ['traversability_sensitivity.py', '--run', str(run),
                                      '--variants', str(tmp_path/'variant_labels.npz'), '--output', str(out)])
    traversability_sensitivity.main()

    rows = {r['name']: r for r in json.loads((out/'report.json').read_text())['variants']}
    assert rows['same']['cells_changed_fraction'] == 0
    assert rows['same']['driven_path_poses_changed'] == 0
    shifted_row = rows['shifted']
    assert shifted_row['became_non_traversable'] > 0          # bush cells: caution -> non-traversable
    assert shifted_row['stopped_being_non_traversable'] == 0
    assert shifted_row['cells_more_permissive'] == 0
    assert shifted_row['driven_path_poses_changed'] >= 1      # the pose on the bush
    assert rows['dataset']['driven_path_worst_state']['non_traversable'] == 0
    assert shifted_row['driven_path_worst_state']['non_traversable'] > 0
    assert (out/'results.md').exists() and (out/'traversability_change.png').exists()
