"""
Brief §13.1: the stage 0 grids (cell counts and areas, C in the central cell of both grids, a clean hex footprint).
"""

import math

import numpy as np
import shapely
from shapely.geometry import Point

from grid_vs_vector import config, grids


def test_grids():
    C = None
    for N in config.EXTENTS:
        g = grids.load(N)
        C = C or g.centre
        assert g.centre == C, 'C differs between extents'
        assert len(g.square_grid) == len(g.hex_grid) == len(g.hex_grid_3301) == N * N
        assert np.allclose(g.square_grid.area, config.CELL_SIZE ** 2, rtol=1e-9, atol=0)
        assert (g.hex_grid['z7string'] == g.hex_grid_3301['z7string']).all()
        assert g.hex_grid.crs.to_epsg() == 4326 and g.hex_grid_3301.crs == g.square_grid.crs

        central = g.square_grid[(g.square_grid['row'] == N // 2) & (g.square_grid['col'] == N // 2)].geometry.iloc[0]
        assert central.centroid.distance(Point(C)) < 1e-6
        assert g.hex_grid_3301.geometry.iloc[0].contains(Point(C))
        assert all(len(geom.exterior.coords) == 7 for geom in g.hex_grid.geometry)

        hex_areas = g.hex_grid_3301.area.to_numpy()
        assert np.allclose(hex_areas, config.CELL_SIZE ** 2 * config.AREAL_SCALE, rtol=2e-4)

        footprint = g.hex_footprint
        assert footprint.geom_type == 'Polygon' and footprint.is_valid and len(footprint.interiors) == 0
        assert abs(footprint.area / (N * N * config.CELL_SIZE ** 2 * config.AREAL_SCALE) - 1) < 1e-3
        assert abs(g.square_footprint.area / (N * N * config.CELL_SIZE ** 2) - 1) < 1e-9
        # the hex cells are chosen by Chebyshev distance from the square footprint's centre, so both footprints cover the same square
        assert footprint.hausdorff_distance(g.square_footprint) < 2 * config.CELL_SIZE
        assert g.hex_footprint.symmetric_difference(g.square_footprint).area < 4 * N * config.CELL_SIZE ** 2

        vertices = np.vstack([shapely.get_coordinates(g.square_footprint), shapely.get_coordinates(footprint)])
        assert math.isclose(g.r_max, np.hypot(*(vertices - C).T).max())
