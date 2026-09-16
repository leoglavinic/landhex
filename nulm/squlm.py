"""
This module generates uniform landscapes on 'classic' grids of square cells, mirroring hexulm for IGEO7.
"""

from collections import deque

import geopandas as gpd
import numpy as np
from shapely.geometry import box

import hexulm

_ROOK = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN = _ROOK + ((-1, -1), (-1, 1), (1, -1), (1, 1))

def _grid_neighbours(gdf, row, col, eight_adj):
    """Map each gdf row label to the set of other row labels that are rook (or, with eight_adj, queen) neighbours, restricted to cells actually present in gdf."""
    rowcol_to_label = {rc: label for label, rc in zip(gdf.index, zip(gdf[row], gdf[col]))}
    offsets = _QUEEN if eight_adj else _ROOK
    return {
        label: {
            rowcol_to_label[(r + dr, c + dc)]
            for dr, dc in offsets
            if (r + dr, c + dc) in rowcol_to_label
        }
        for (r, c), label in rowcol_to_label.items()
    }

def grid(bounds, cell_size, crs, row='row', col='col'):
    """Build a grid of square cells inside a rectangular extent.

    As many whole cells as fit are laid out, centred within the extent so that any slack is shared equally between its sides. Rows count upwards from the bottom and columns rightwards from the left, so that (row, col) plays the role z7string plays for IGEO7: the sole source of adjacency for every function in this module and in sqlm. Cells are exactly equal-area in the given CRS.

    Args:
        bounds (tuple): The extent to fill as (minx, miny, maxx, maxy) in the unit of crs, e.g. a shapely geometry's .bounds or a GeoDataFrame's .total_bounds.
        cell_size (float): Side length of each cell in the unit of crs.
        crs: The coordinate reference system of bounds, in any form geopandas accepts. Should be metric for sqlm's per-hectare metrics to be meaningful.
        row (str): Name of the column that will hold each cell's row number. Default: 'row'
        col (str): Name of the column that will hold each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: The grid, one square cell per row, with integer row and col columns.
    """
    minx, miny, maxx, maxy = bounds
    # rounded before truncation so an extent of exactly n cells is not floored to n - 1 by floating-point error
    n_rows, n_cols = int(round((maxy - miny) / cell_size, 6)), int(round((maxx - minx) / cell_size, 6))
    x0 = minx + ((maxx - minx) - n_cols * cell_size) / 2
    y0 = miny + ((maxy - miny) - n_rows * cell_size) / 2

    rows, cols = (idx.ravel() for idx in np.indices((n_rows, n_cols)))
    geometry = [
        box(x0 + c * cell_size, y0 + r * cell_size, x0 + (c + 1) * cell_size, y0 + (r + 1) * cell_size)
        for r, c in zip(rows, cols)
    ]
    return gpd.GeoDataFrame({row: rows, col: cols}, geometry=geometry, crs=crs)

def checkerboard(gdf, row='row', col='col'):
    """Populate a square-grid dataframe with two landscape classes (0, 1) in a regular checkerboard pattern.

    The class is the parity of row + col, so no two rook-adjacent cells share a class; queen-adjacent (diagonal) cells always do. This is the square analogue of hexulm's three-colour checkerboard, which a hexagonal grid needs because its cells form triangles. No adjacency graph is involved.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing 0 or 1.
    """
    result = gdf.copy()
    result['class'] = (result[row] + result[col]) % 2
    return result

def rings_topo(gdf, start_index, n_rings, n_classes, width, eight_adj=False, row='row', col='col'):
    """Populate a square-grid dataframe with k-rings around a starting cell, itself assigned class 0. Class assignment within (0 to n_classes-1) will 'loop around' until all cells are assigned or n_rings have been drawn, with remaining cells being assigned the class 0.

    The k-ring is the set of cells at topological distance k from the start, found by breadth-first search over the adjacency graph exactly as hexulm.rings_topo does; here the adjacency is a choice, and it shapes the rings: rook adjacency gives diamonds (Manhattan distance), queen adjacency gives squares (Chebyshev distance).

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start_index (pandas.Index): Index of the centre of the rings in gdf.
        n_rings (int): Number of k-rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (int): Width of each k-ring in cells, must be >0.
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()
    neighbours = _grid_neighbours(result, row, col, eight_adj)

    max_dist = n_rings * width
    distance = {start_index: 0}
    queue = deque([start_index])
    while queue:
        u = queue.popleft()
        if distance[u] >= max_dist:
            continue
        for v in neighbours[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)

    classes = {
        label: (distance[label] // width) % n_classes if distance.get(label, max_dist) < max_dist else 0
        for label in result.index
    }
    result['class'] = result.index.map(classes)
    return result

def stripes_topo(gdf, n_classes, width, row='row', col='col'):
    """Populate a square-grid dataframe with stripes along its rows, i.e. running West to East.

    Mirrors hexulm.stripes_topo, whose stripes run along an arbitrarily chosen hexagonal axis: the stripe of a cell is its distance in rows from the row of gdf's first cell, so the pattern is anchored the same way. Rook and queen adjacency agree on this distance, hence no eight_adj parameter.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in cells, must be >0.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()
    result['class'] = ((result[row] - result[row].iloc[0]).abs() // width) % n_classes
    return result

def rings_phys(gdf, start_index, n_rings, n_classes, width):
    """Creates concentric rings around the centroid of the cell with a starting index in a square-grid dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is purely geometric, so this is hexulm.rings_phys applied unchanged.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start_index (pandas.Index): Index of the grid cell whose centroid will serve as the centre of the rings.
        n_rings (int): Number of rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (float): Width of each concentric ring in the unit of gdf.crs.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    return hexulm.rings_phys(gdf, start_index, n_rings, n_classes, width)

def stripes_phys(gdf, n_classes, width, bearing):
    """Creates stripes throughout a square-grid dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is purely geometric, so this is hexulm.stripes_phys applied unchanged.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in the unit of gdf.crs.
        bearing (int): Azimuth of the stripes in degrees. 0 means the stripes are oriented exactly from North to South, 90 means from West to East.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    return hexulm.stripes_phys(gdf, n_classes, width, bearing)
