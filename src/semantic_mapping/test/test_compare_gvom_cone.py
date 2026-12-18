"""Pieces of tools/compare_gvom_cone.py on small hand-made maps."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from compare_gvom_cone import (cone_terrain, footprint_offsets, gvom_lookup, predictive,  # noqa: E402
                               worst_on_path)
from semantic_mapping.semantic_fusion import CLASS_NAMES  # noqa: E402
from semantic_mapping.terrain_analysis import TerrainSettings  # noqa: E402


def gmap(state, origin=(0., 0.), res=.4):
    return dict(origin=np.array([*origin, -2.]), resolution=res, state=np.asarray(state))


def test_gvom_lookup_maps_states_and_outside_is_unobserved():
    g = gmap([[0, 1], [2, 3]] + [[4, 4]], origin=(10., 20.))        # 3 x 2 cells
    xy = np.array([[10.1, 20.1], [10.1, 20.5], [10.5, 20.1], [10.5, 20.5], [10.9, 20.1], [9.9, 20.1], [11.3, 20.1]])
    # unobserved, traversable, soft->caution, hard->non-trav, negative->non-trav, outside x2
    assert gvom_lookup(g, xy).tolist() == [0, 1, 2, 3, 3, 0, 0]


def test_worst_on_path_takes_the_worst_cell_under_the_footprint():
    g = gmap(np.ones((10, 10), dtype=int))
    g['state'][5, 5] = 3                                      # one hard cell at about (2.2, 2.2)
    offsets = footprint_offsets(.6, .2)
    lookup = lambda p: gvom_lookup(g, p)
    worst = worst_on_path(lookup, np.array([[2.2, 2.2], [2.2, 2.7], [0.6, 0.6]]), offsets)
    assert worst.tolist() == [3, 3, 1]


def test_predictive_uses_the_newest_map_made_before_the_lookahead():
    early = gmap(np.full((10, 10), 3))     # everything blocked
    late = gmap(np.ones((10, 10), dtype=int))
    maps = [(1_000, early), (5_000, late)]
    stamps = np.array([500, 2_500, 9_000])
    xy = np.full((3, 2), 2.)
    out = predictive(stamps, xy, footprint_offsets(.2, .2), maps, 1_000, gvom_lookup)
    assert out.tolist() == [-1, 3, 1]      # no map yet; early map; late map


def test_cone_terrain_puts_camera_labels_on_the_right_voxels():
    res = .2
    ground = np.array([(i, j, 0) for i in range(-10, 11) for j in range(-10, 11)])
    trunk = np.array([(3, 3, k) for k in range(1, 12)])        # a 2.2 m column
    occupied = np.vstack([ground, trunk]).astype(np.int32)
    labelled = trunk[:5]                                       # camera saw part of the column
    npz = dict(resolution=res, occupied_keys=occupied, keys=labelled.astype(np.int64),
               labels=np.full(len(labelled), CLASS_NAMES.index('trunk'), dtype=np.uint8))
    terrain, count = cone_terrain(npz, TerrainSettings(cell_m=res))
    assert count == 5
    column = tuple(np.array([3, 3])-terrain.origin)
    assert terrain.rigid[column]                               # the trunk label reached the column
    assert terrain.rigid.sum() == 1
