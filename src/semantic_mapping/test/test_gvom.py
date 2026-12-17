"""G-VOM-style mapping on simulated LiDAR scans of scenes with known answers."""

import math

import numpy as np
import pytest

from semantic_mapping.gvom import STATES, Gvom, GvomSettings, pick_device

SENSOR = np.array([0., 0., 1.])


def settings(**kw):
    base = dict(xy_size=96, z_size=24, ground_to_lidar_height=1., robot_radius=1.5)
    base.update(kw)
    return GvomSettings(**base)


def rays(az_step=.5, el=(-30, 6, 1.)):
    az = np.radians(np.arange(-180, 180, az_step))
    elev = np.radians(np.arange(*el))
    a, e = np.meshgrid(az, elev)
    return np.column_stack([np.cos(e.ravel())*np.cos(a.ravel()), np.cos(e.ravel())*np.sin(a.ravel()),
                            np.sin(e.ravel())])


def slab(d, lo, hi):
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (lo-SENSOR)/d, (hi-SENSOR)/d
    tin = np.nanmax(np.minimum(t1, t2), axis=1)
    tout = np.nanmin(np.maximum(t1, t2), axis=1)
    return tin, tout, (tout >= tin) & (tout > 0)


def scan(grade=0., box=None, bush=None, cliff_x=None, rng=None, max_range=30., el=(-30, 6, 1.)):
    """Ray-cast one 360 degree scan. Ground is the plane z = grade * x, or z = 0 with a 1.5 m drop at cliff_x."""
    rng = rng or np.random.default_rng(0)
    d = rays(el=el)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = SENSOR[2]/(grade*d[:, 0]-d[:, 2])                  # crossing of z = grade * x
        t = np.where(t > 0, t, np.inf)
        if cliff_x is not None:
            low = (SENSOR[2]+1.5)/-d[:, 2]
            low = np.where(low > 0, low, np.inf)
            t = np.where(SENSOR[0]+d[:, 0]*t < cliff_x, t, low)   # past the edge: the lower ground
    if box is not None:
        tin, _, hit = slab(d, *box)
        t = np.where(hit & (tin < t), tin, t)
    if bush is not None:
        (lo, hi), q = bush
        tin, tout, hit = slab(d, lo, hi)
        k = rng.geometric(q, len(d))*.1  # metres into the bush before a leaf is hit
        th = np.maximum(tin, 0)+k
        leaf = hit & (th < tout) & (th < t)
        t = np.where(leaf, th, t)
    ok = t < max_range
    return SENSOR+d[ok]*t[ok, None]


def cell(maps, x, y):
    i = int(math.floor((x-maps.origin[0])/maps.resolution))
    j = int(math.floor((y-maps.origin[1])/maps.resolution))
    return i, j


def build(points_list, **kw):
    g = Gvom(settings(**kw), device='cpu')
    for points in points_list:
        g.process_pointcloud(points, SENSOR)
    return g.combine_maps()


def test_rays_count_hits_and_pass_throughs():
    g = Gvom(settings(min_distance=.5), device='cpu')
    g.process_pointcloud(np.array([[5.1, .1, 1.1]]), SENSOR)
    m = g.combine_maps()
    v = m.voxels
    assert len(v['hits']) == 1 and v['hits'][0] == 1
    scan = g.buffer[-1]
    assert int(scan.hits.sum()) == 1
    # Voxels from 1.2 m (beyond the sensor voxel row) to the end voxel are pass-throughs, each once.
    misses = int((scan.total-scan.hits).sum())
    assert 11 <= misses <= 13


def test_flat_ground_is_traversable_and_at_the_right_height():
    m = build([scan()]*4)
    near = [cell(m, x, y) for x in np.arange(-8, 8, .4) for y in np.arange(-8, 8, .4) if 2 < math.hypot(x, y) < 8]
    states = [STATES[m.state[c]] for c in near]
    assert set(states) <= {'traversable', 'unobserved'}     # gaps between the simulated rings
    assert states.count('traversable') > .6*len(states)
    near = [c for c in near if m.observed[c]]
    heights = np.array([m.height[c] for c in near])
    assert np.all(np.abs(heights) < .05)
    slopes = np.array([m.slope[c] for c in near])
    assert np.nanmax(slopes) < .05


def test_solid_box_is_hard_and_see_through_bush_is_soft():
    box = (np.array([3.6, -3.4, 0.]), np.array([4.4, -2.6, 1.4]))
    bush = ((np.array([3.4, 2.4, 0.]), np.array([4.6, 3.6, 1.2])), .05)   # about 1 in 5 rays stops per voxel
    m = build([scan(box=box, bush=bush, rng=np.random.default_rng(i)) for i in range(4)])
    box_states = {STATES[m.state[cell(m, x, y)]] for x in (3.8, 4.2) for y in (-3.2, -2.8)}
    assert 'hard_obstacle' in box_states
    bush_cells = [cell(m, x, y) for x in np.arange(3.5, 4.6, .4) for y in np.arange(2.5, 3.6, .4)]
    bush_states = [STATES[m.state[c]] for c in bush_cells]
    assert bush_states.count('soft_obstacle') > bush_states.count('hard_obstacle')
    assert np.nanmedian([m.obstacle_density[c] for c in bush_cells]) <= .5
    assert np.nanmin([m.obstacle_density[c] for c in [cell(m, 3.8, -3.0), cell(m, 4.2, -3.0)]
                      if np.isfinite(m.obstacle_density[c])]) > .5


def test_cliff_shadow_becomes_negative_obstacle_but_flat_ground_does_not():
    m = build([scan(cliff_x=6.)]*4)
    assert not m.negative[[cell(m, x, 0.)[0] for x in (2., 4.)], cell(m, 0., 0.)[1]].any()
    # Unseen cells with the upper edge and the lower ground both within the 6 m search.
    band = [m.negative[cell(m, x, y)] for x in np.arange(9.2, 11.6, .4) for y in (-1., 0., 1.)]
    assert np.mean(band) > .5
    # The lower ground beyond the shadow is seen again and is not a negative obstacle.
    far = [STATES[m.state[cell(m, x, 0.)]] for x in np.arange(15.2, 19., .4)]
    assert 'traversable' in far and 'negative_obstacle' not in far


@pytest.mark.parametrize('grade,steep', [(.1, False), (.45, True)])
def test_slope_threshold(grade, steep):
    m = build([scan(grade=grade, el=(-30, 30, 1.))]*2)
    c = cell(m, 5., 0.)
    # Heights are the lowest return in each 0.4 m cell, not the height at the cell centre, so on a
    # steep plane the fitted slope is noisier than the plane itself.
    assert m.slope[c] == pytest.approx(math.atan(grade), abs=.08)
    assert (STATES[m.state[c]] == 'hard_obstacle') == steep


def test_buffer_forgets_old_scans():
    box = (np.array([3.6, -.4, 0.]), np.array([4.4, .4, 1.4]))
    g = Gvom(settings(buffer_size=2), device='cpu')
    for _ in range(2):
        g.process_pointcloud(scan(box=box), SENSOR)
    m = g.combine_maps()
    assert STATES[m.state[cell(m, 3.8, 0.)]] == 'hard_obstacle'      # the face the LiDAR sees
    for _ in range(2):
        g.process_pointcloud(scan(), SENSOR)
    m = g.combine_maps()
    assert STATES[m.state[cell(m, 3.8, 0.)]] == 'traversable'


def test_pick_device_returns_a_working_device():
    import torch
    dev = pick_device('auto')
    assert float((torch.ones(4, device=dev)).sum()) == 4.
