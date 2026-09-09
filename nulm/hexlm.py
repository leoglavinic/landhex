"""
Work-in-progress module for calculation of common landscape metrics on IGEO7.
"""

import numpy as np
import pyproj

from hexulm import _dggs_neighbours

_GEOD = pyproj.Geod(ellps='WGS84')

def edge_density(gdf, class_column='class', count_boundary=False, z7string='z7string'):
    """Calculate the Edge Density (ED) of an IGEO7 landscape, in metres of edge per hectare of landscape.

    Edge is the boundary shared by two adjacent cells of differing classes. Adjacency is taken from the DGGS index rather than from the geometries, because DGGRID's cell polygons do not tile cleanly: some truly adjacent cells are separated by a sliver of a gap and others overlap slightly, so intersecting the polygons both misses real edges and turns others into spurious slivers. Each shared side is instead measured as the mean of the two cells' own mean side length (their geodesic perimeter divided by their number of sides), which is immune to those artefacts; the per-side error this introduces is unbiased and cancels out over a landscape. Lengths and areas are computed geodesically on the WGS84 ellipsoid, so no projection distortion enters the result. Cells whose class is NaN count as background: their edges are excluded, but their area still counts towards the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        count_boundary (bool): Whether the sides that face out of the landscape count as edge. Default: False
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: ED, which is 0 when the landscape holds no edge at all and grows without limit as its classes become more finely interspersed.
    """
    neighbours = _dggs_neighbours(gdf, z7string)
    cells = gdf.to_crs(4326)

    area_m2 = 0.0
    n_sides, side_m = {}, {}
    for label, geom in cells.geometry.items():
        area, perimeter = _GEOD.geometry_area_perimeter(geom)
        area_m2 += abs(area)
        n_sides[label] = len(geom.exterior.coords) - 1
        side_m[label] = perimeter / n_sides[label]

    classes = cells.loc[cells[class_column].notna(), class_column].to_dict()

    # each shared side is reached from both of its cells, hence the halving
    edge_m = sum(
        side_m[label]
        for label in classes
        for nb in neighbours[label]
        if nb in classes and classes[nb] != classes[label]
    ) / 2

    if count_boundary:
        edge_m += sum(
            side_m[label] * (n_sides[label] - len(neighbours[label]))
            for label in classes
        )

    return float(edge_m / area_m2 * 10_000)

def shannons_diversity_index(gdf, class_column='class'):
    """Calculate Shannon's Diversity Index (SHDI) of an IGEO7 landscape.

    SHDI is minus the sum, across all classes, of the proportional abundance of each class multiplied by the natural logarithm of that proportion. Proportions are taken from cell counts rather than geometric areas, as IGEO7 cells at a given resolution are equal-area by construction; the exception are the 12 icosahedron pentagons, which cover only 5/6 of the area of a hexagon and are not corrected for here. Cells whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'

    Returns:
        float: SHDI, which is 0 when the landscape holds a single class and grows without limit as classes become more numerous and their areas more evenly distributed.
    """
    proportions = gdf[class_column].value_counts(normalize=True)
    return float(-(proportions * np.log(proportions)).sum())