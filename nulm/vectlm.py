"""
Class with some functions for calculating a selection of landscape metrics on vector polygons, passed as a GeoPandas GeoDataFrame. They mirror the respective methods provided in the hexlm and sqlm modules.
"""

import warnings

import geopandas as gpd

def validate_coverage(gdf: gpd.GeoDataFrame, grid_size: float = 1e-3, gap_width: float = 0.0, raise_on_invalid: bool = True) -> gpd.GeoDataFrame:
    """Snap a vector landscape to a common precision grid and check that it forms a valid polygonal coverage.

    Every metric in this module derives adjacency from the polygon geometries themselves, so it assumes that neighbouring polygons share their edges exactly, without overlap. Floating point noise from reprojection or file round-trips breaks that assumption silently: a gap of 1e-12 m is enough for two polygons to stop touching. This function snaps every vertex to a grid of grid_size, drops polygons that are missing or collapse to empty in the process, and validates the result as a coverage, i.e. no overlaps and no edges that nearly but not exactly coincide. Call it once on a landscape before computing any metrics on it.

    Nothing is reprojected: every length and area in this module is taken in the units of the CRS of gdf, so gdf must already be in a metric CRS suited to the study area. A warning is issued if its CRS is missing or not in metres, but choosing a sensible CRS is left to the caller.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing the landscape polygons, in a metric CRS.
        grid_size (float): Precision grid in CRS units (metres) that all vertices are snapped to. Default: 1e-3
        gap_width (float): Gaps narrower than this many CRS units (metres) are reported as invalid, as they are most likely slivers rather than intentional empty space. 0 accepts every gap as empty space. Default: 0.0
        raise_on_invalid (bool): Whether an invalid coverage raises a ValueError instead of a warning. Default: True

    Returns:
        geopandas.GeoDataFrame: A snapped copy of gdf in the same CRS, keeping the original index of all polygons that remain.
    """
    if gdf.crs is None:
        warnings.warn('gdf has no CRS, so grid_size, gap_width and all metrics are taken to be in metres without any check.')
    elif (unit := gdf.crs.axis_info[0].unit_name) not in ('metre', 'meter'):
        warnings.warn(f'The CRS of gdf ({gdf.crs.name}) is in {unit}, not metres, so grid_size, gap_width and all metrics are in {unit} as well.')

    out = gdf.copy()
    out.geometry = out.geometry.set_precision(grid_size)

    collapsed = out.geometry.isna() | out.geometry.is_empty
    if collapsed.any():
        warnings.warn(f'{collapsed.sum()} polygons are missing or collapsed to empty at grid_size={grid_size} and were dropped.')
        out = out[~collapsed]

    if not out.geometry.is_valid_coverage(gap_width=gap_width):
        invalid = (~out.geometry.invalid_coverage_edges(gap_width=gap_width).is_empty).sum()
        message = f'{invalid} of {len(out)} polygons have overlapping or misaligned edges (gap_width={gap_width}). Inspect them with gdf.geometry.invalid_coverage_edges().'
        if raise_on_invalid:
            raise ValueError(message)
        warnings.warn(message)

    return out

def edge_density(gdf: gpd.GeoDataFrame, class_column: str = 'class', count_boundary: bool = False) -> float:
    """Calculate the Edge Density (ED) of a vectorised landscape, in metres of edge per hectare of landscape.

    Edge is the boundary shared by two adjacent polygons of differing classes. Adjacency depends on the precision of the Polygon edges, as overlapping polygons are invalid in a landscape classification and gaps between polygons are treated as empty space (just like the outer boundary of the landscape). Cells with a NaN class value count as background and are not considered as contributing to the raw edge length, though their area do count toward the total landscape area.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        count_boundary (bool): Whether the sides that face out of the landscape count as edge. Default: False

    Returns:
        float: ED, which is 0 when the landscape holds no edge at all and grows without limit as its classes become more finely interspersed.
    """
    pass

def mean_patch_size():
    pass

def mean_shape_index():
    pass

def patch_density():
    pass

def patches():
    pass

def proportion():
    pass

def shannon_diversity_index():
    pass

def perimeter_area_fractal_dimension():
    pass

def mean_euclidean_nearest_neighbor_distance():
    pass