"""
real.py: the vectorised authalic latitude conversions agree with dggrid4py's, which grids.py uses cell by cell.
"""

import numpy as np
from dggrid4py import authalic_to_geodetic, geodetic_to_authalic

from grid_vs_vector import real


def test_latitude_conversions_match_dggrid4py():
    lat = np.linspace(57.0, 60.5, 501)
    assert np.abs(real.authalic_to_geodetic(lat) - [authalic_to_geodetic(x) for x in lat]).max() < 1e-10
    assert np.abs(real.geodetic_to_authalic(lat) - [geodetic_to_authalic(x) for x in lat]).max() < 1e-10
    assert np.abs(real.authalic_to_geodetic(real.geodetic_to_authalic(lat)) - lat).max() < 1e-10
