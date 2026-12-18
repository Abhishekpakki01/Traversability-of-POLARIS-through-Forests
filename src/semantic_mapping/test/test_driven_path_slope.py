"""Slope of the driven path on paths with a known slope."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from driven_path_slope import path_slopes  # noqa: E402


def test_known_slopes():
    x = np.arange(0., 40., .33)
    for degrees in (0., 12., -12.):
        xyz = np.column_stack([x, 0*x, x*np.tan(np.radians(degrees))])
        slope, length = path_slopes(xyz, 5.)
        assert np.allclose(slope, abs(degrees), atol=1e-6)
        assert np.isclose(length, x[-1]/np.cos(np.radians(degrees)))
        assert len(slope) < len(xyz)          # no value where less than 5 m of path is left


def test_reversal_is_left_out():
    out = np.arange(0., 20., .33)
    x = np.concatenate([out, out[::-1]])                  # drive out, then back on a 5 degree slope
    slope, _ = path_slopes(np.column_stack([x, 0*x, x*np.tan(np.radians(5.))]), 5.)
    assert np.isnan(slope).any()
    assert np.allclose(slope[np.isfinite(slope)], 5., atol=1e-6)
