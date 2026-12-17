"""Check the LiDAR-only vs LiDAR+camera comparison on a synthetic scene with known answers."""

from pathlib import Path
import sys

import numpy as np

from semantic_mapping.semantic_fusion import CLASS_NAMES, voxel_keys
from semantic_mapping.terrain_analysis import STATES, TerrainSettings, analyze

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from compare_traversability import change_summary  # noqa: E402

CELL = .35
LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}


def centres(points):
    keys = np.unique(voxel_keys(points, CELL), axis=0)
    return (keys+.5)*CELL


def scene():
    """Flat ground with a 0.6 m bush at (0, 0) and a 0.6 m solid block at (3, 0)."""
    x, y = np.meshgrid(np.arange(-6, 6, CELL/2), np.arange(-6, 6, CELL/2))
    floor = centres(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]))
    parts, labels = [floor], [np.full(len(floor), LABEL['ground'])]
    for cx, label in [(0., 'vegetation'), (3., 'obstacle')]:
        bx, by, bz = np.meshgrid(np.arange(-.3, .3, .1)+cx, np.arange(-.3, .3, .1), np.arange(CELL, .9, .1))
        box = centres(np.column_stack([bx.ravel(), by.ravel(), bz.ravel()]))
        parts.append(box)
        labels.append(np.full(len(box), LABEL[label]))
    return np.vstack(parts), np.concatenate(labels)


def state(terrain, xy, combined=True):
    index = terrain.footprint(np.asarray(xy, dtype=float), .01)
    return STATES[(terrain.combined_state if combined else terrain.geometric_state)[index][0]]


def test_lidar_only_blocks_both_and_camera_relaxes_only_the_bush():
    points, labels = scene()
    s = TerrainSettings(cell_m=CELL)
    lidar = analyze(points, np.zeros_like(labels), s)
    camera = analyze(points, labels, s)
    assert state(lidar, (0, 0), combined=False) == 'non_traversable'
    assert state(lidar, (3, 0), combined=False) == 'non_traversable'
    assert state(camera, (0, 0)) == 'caution'           # vegetation cost 0.6
    assert state(camera, (3, 0)) == 'non_traversable'   # rigid obstacle stays blocked


def test_lidar_soft_obstacles_relax_permeable_voxels_without_camera():
    points, labels = scene()
    s = TerrainSettings(cell_m=CELL)
    bush = np.hypot(points[:, 0], points[:, 1]) < .5
    soft = analyze(points, np.zeros_like(labels), s, compliant=bush & (points[:, 2] > CELL))
    assert state(soft, (0, 0)) == 'caution'
    assert state(soft, (3, 0)) == 'non_traversable'


def test_change_summary_counts_direction():
    t, c, b = (STATES.index(n) for n in ('traversable', 'caution', 'non_traversable'))
    before = np.array([[b, b, t, c]])
    after = np.array([[c, b, b, c]])
    summary = change_summary(before, after, np.ones_like(before, dtype=bool))
    assert summary['changed'] == 2
    assert summary['more_permissive'] == 1 and summary['stricter'] == 1
    assert summary['transitions']['non_traversable']['caution'] == 1
