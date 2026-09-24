"""
<<< SQUare and hEXagonal Neutral Landscape Modelling >>>

This module provides some functionalities for sampling neutral landscape models onto "empty" grids, both of which are provided as GeoDataFrames.
The goal is to facilitate the comparison of neutral landscape models between hexagonal and square grid representation in the calculation of landscape metrics.
For this purpose, the current approach assigns the same fine-grained neutral landscape to both an IGEO7 grid and a square grid with the same cell count and area.
"""

import math
import numpy
from collections.abc import Hashable, Mapping

import geopandas as gpd

def sample_at_centroids(gdf_grid: gpd.GeoDataFrame, gdf_nlm: gpd.GeoDataFrame, value_column: str='value') -> gpd.GeoDataFrame:
    """Samples the values of a (typically square-pixel) neutral landscape model at the centroid of each cell of a dataframe.

    Args:
        gdf_grid (geopandas.GeoDataFrame): The grid GeoDataFrame to sample values for.
        gdf_nlm (geopandas.GeoDataFrame): GeoDataFrame of polygons covering gdf_grid, each carrying a value in value_column. Should use a metric CRS; the centroids of gdf_grid are computed after reprojecting to it.
        value_column (str): Name of the gdf_nlm column containing the values to sample; the sampled values are written to a column of the same name. Default: 'value'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf_grid (in its original CRS) with an appended value_column containing the value of the gdf_nlm polygon each cell centroid lies in, and NaN for centroids outside all polygons. Centroids on a shared polygon boundary take the value of one of the adjacent polygons.
    """
    result = gdf_grid.copy()

    centroids = gpd.GeoDataFrame(geometry=result.geometry.to_crs(gdf_nlm.crs).centroid, index=result.index, crs=gdf_nlm.crs)
    joined = gpd.sjoin(centroids, gdf_nlm[[value_column, gdf_nlm.geometry.name]], how='left', predicate='intersects')
    joined = joined[~joined.index.duplicated(keep='first')]  # centroids on a boundary intersect several polygons
    result[value_column] = joined[value_column]

    return result

def classify(gdf: gpd.GeoDataFrame, weights: Mapping[Hashable, float], match_weights: bool=True, value_column: str='value') -> gpd.GeoDataFrame:
    """Classifies the continuous values of a dataframe so that the class frequencies follow a given weight distribution as closely as possible. Assumes equal areas, thus frequencies are counted in cells.

    Classes are assigned in ascending order of value: the first key of weights receives the lowest values, the last key the highest. The boundary between two classes is placed at the cell count closest to the cumulative weight of all classes below it.

    Args:
        gdf (geopandas.GeoDataFrame): The grid GeoDataFrame to classify.
        weights (Mapping[Hashable, float]): Classes and their relative weights, ordered from lowest to highest values. Weights must be >=0 and need not sum to 1.
        match_weights (bool): If True, class frequencies are kept as close to weights as possible, even if cells with equal values end up in different classes (ties are then broken by row order). If False, cells with equal values always share a class, and each class boundary is moved to the nearest change in value instead, at the cost of distorting the class frequencies (and possibly leaving classes empty). Default: True
        value_column (str): Name of the GeoDataFrame column containing the continuous values to classify. Default: 'value'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing the keys of weights. If all keys are integers, the column is of nullable integer dtype ('Int64') and cells without a value are pandas.NA; otherwise it is of object dtype and they are NaN.
    """
    if not weights:
        raise ValueError("weights must contain at least one class.")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must not be negative.")
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("weights must not sum to 0.")

    result = gdf.copy()

    ordered = result[value_column].dropna().sort_values(kind='stable')  # stable, so ties are broken by row order
    n = len(ordered)

    # exact cell counts at which each class ends according to the weights (the last class always ends at n)
    targets = []
    cumulative_weight = 0
    for w in list(weights.values())[:-1]:
        cumulative_weight += w
        targets.append(n * cumulative_weight / total_weight)

    if match_weights:
        cuts = [math.floor(t + 0.5) for t in targets]
    else:
        # positions at which the value changes, i.e. the only cuts that keep equal values in the same class
        values = ordered.to_numpy()
        candidates = [0] + [i for i in range(1, n) if values[i] != values[i - 1]] + [n]
        cuts = [min(candidates, key=lambda c: (abs(c - t), c)) for t in targets]  # ties go to the lower cut
    cuts.append(n)

    classes = {}
    start = 0
    for key, end in zip(weights, cuts):
        for label in ordered.index[start:end]:
            classes[label] = key
        start = end

    result['class'] = result.index.map(classes)  # cells without a value are left unmapped = NaN
    if all(isinstance(key, int) and not isinstance(key, bool) for key in weights):
        result['class'] = result['class'].astype('Int64')
    return result

def nlm_to_gdf(gdf: gpd.GeoDataFrame, nlm: numpy.ndarray, value_column: str='value', row_column: str='row', col_column: str='col') -> gpd.GeoDataFrame:
    """Maps a two-dimensional neutral landscape model array (as generated by nlmpy) onto a square grid GeoDataFrame built by squlm.grid, one array element per cell.

    The array is read in the usual raster orientation, with its first row at the top: array row 0 is mapped to the topmost grid row. The grid then looks like the array does when plotted with matplotlib's imshow. squlm.grid counts rows upwards from the bottom, so the rows are flipped.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to map values to, with integer row and column numbers as produced by squlm.grid.
        nlm (numpy.ndarray): Two-dimensional float array with one element per grid cell, i.e. of shape (number of rows, number of columns). NaN elements (e.g. masked cells in nlmpy) are mapped as NaN.
        value_column (str): Name of the column the values are written to. Default: 'value'
        row_column (str): Name of the column holding each cell's row number. Default: 'row'
        col_column (str): Name of the column holding each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended value_column containing the value of the array element corresponding to each cell.
    """
    if nlm.ndim != 2:
        raise ValueError(f"nlm must be two-dimensional, but has {nlm.ndim} dimensions.")
    rows = gdf[row_column].to_numpy()
    cols = gdf[col_column].to_numpy()
    grid_shape = (int(rows.max()) + 1, int(cols.max()) + 1)
    if nlm.shape != grid_shape:
        raise ValueError(f"nlm has shape {nlm.shape}, but the grid has shape {grid_shape} (rows, columns).")

    result = gdf.copy()
    result[value_column] = nlm[nlm.shape[0] - 1 - rows, cols]  # flipped, as array row 0 is the top but grid row 0 the bottom

    return result