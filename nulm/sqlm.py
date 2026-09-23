"""
Module for calculation of common landscape metrics on 'classic' grids of square cells, mirroring hexlm for IGEO7.
"""

import math
from collections import deque

import geopandas as gpd
import numpy as np
import pandas as pd

from squlm import _grid_neighbours

def _cell_size(gdf: gpd.GeoDataFrame) -> float:
    """Side length of a cell in the unit of gdf.crs, read off the first cell; every cell of a square grid is the same."""
    minx, _, maxx, _ = gdf.geometry.iloc[0].bounds
    return maxx - minx

def _patch_ids(gdf: gpd.GeoDataFrame, class_value: int | None, class_column: str, eight_adj: bool, row: str, col: str) -> pd.Series:
    """Patch id of each cell of class_value, or of every classified cell when class_value is None, as a Series."""
    ids = patches(gdf, class_column, eight_adj, row, col)
    keep = gdf[class_column].notna() if class_value is None else gdf[class_column] == class_value
    return ids[keep]

def edge_density(gdf: gpd.GeoDataFrame, class_column: str = 'class', count_boundary: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Edge Density (ED) of a square-grid landscape, in metres of edge per hectare of landscape.

    Edge is the boundary shared by two adjacent cells of differing classes. Only side-sharing (rook) neighbours have a boundary, so there is no adjacency choice here, as in FRAGSTATS; diagonal neighbours touch at a point of zero length. Every side has the same length, the cell size, and every cell the same area, its square, so ED is simply the count of unlike sides scaled by the grid's cell size; both are taken in the unit of gdf.crs, which must therefore be metric. Cells whose class is NaN count as background: their edges are excluded, but their area still counts towards the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        count_boundary (bool): Whether the sides that face out of the landscape count as edge. Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: ED, which is 0 when the landscape holds no edge at all and grows without limit as its classes become more finely interspersed.
    """
    neighbours = _grid_neighbours(gdf, row, col, eight_adj=False)
    classes = gdf.loc[gdf[class_column].notna(), class_column].to_dict()
    cell_size = _cell_size(gdf)

    # each shared side is reached from both of its cells, hence the halving
    n_edges = sum(
        1
        for label in classes
        for nb in neighbours[label]
        if nb in classes and classes[nb] != classes[label]
    ) / 2

    if count_boundary:
        n_edges += sum(4 - len(neighbours[label]) for label in classes)

    return float(n_edges * cell_size / (len(gdf) * cell_size ** 2) * 10_000)

def mean_patch_size(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Mean Patch Size (MPS, FRAGSTATS AREA_MN) of a square-grid landscape, in hectares.

    A patch is a maximal set of cells of one class that are connected through rook or, with eight_adj, queen adjacency (see patches). MPS is the mean number of cells per patch multiplied by the area of a cell, the square of the cell size in the unit of gdf.crs, which must therefore be metric. With class_value given only the patches of that class are averaged; otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: MPS in hectares, which equals the area of one cell when every patch is a single cell and grows as patches coalesce; NaN when the landscape holds no patch of the class.
    """
    ids = _patch_ids(gdf, class_value, class_column, eight_adj, row, col)
    if ids.empty:
        return float('nan')
    return float(ids.value_counts().mean() * _cell_size(gdf) ** 2 / 10_000)

def mean_shape_index(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Mean Shape Index (SHAPE_MN) of a square-grid landscape.

    The shape index of a patch is its perimeter divided by the smallest perimeter a patch of its area could have, so that the most compact patch scores 1 and increasingly convoluted ones score higher. The reference is the most compact polyomino, whose perimeter is known exactly (Harary & Harborth, 1976): a patch of n cells has no fewer than 2 * ceil(2 * sqrt(n)) boundary sides, which is precisely FRAGSTATS' minimum-perimeter rule for rasters. Both the perimeter and its minimum are therefore counted in cell sides rather than metres, which makes the index independent of cell size. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape; perimeter is thus always a matter of sides, i.e. rook adjacency, while eight_adj only decides which cells belong to the same patch. Sides facing out of the landscape always count, unlike in edge_density, because a truncated perimeter could otherwise fall below the minimum and yield an index under 1. SHAPE_MN is the unweighted mean over patches; with class_value given only the patches of that class are averaged, otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: SHAPE_MN, which is 1 when every patch is maximally compact and grows without limit as patches become more elongated or convoluted; NaN when the landscape holds no patch of the class.
    """
    patch_of = _patch_ids(gdf, class_value, class_column, eight_adj, row, col).to_dict()
    if not patch_of:
        return float('nan')
    sides = _grid_neighbours(gdf, row, col, eight_adj=False)

    n_cells, n_boundary = {}, {}
    for label, pid in patch_of.items():
        n_cells[pid] = n_cells.get(pid, 0) + 1
        n_boundary[pid] = n_boundary.get(pid, 0) + 4 - sum(patch_of.get(nb) == pid for nb in sides[label])

    # ceil(2 * sqrt(n)) = ceil(sqrt(4n)) in integer arithmetic, as 4n is a perfect square for the exactly compact sizes 1, 4, 9, ...
    return float(np.mean([
        n_boundary[pid] / (2 * (math.isqrt(4 * n - 1) + 1))
        for pid, n in n_cells.items()
    ]))

def patch_density(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Patch Density (PD) of a square-grid landscape, in patches per 100 hectares.

    A patch is a maximal set of cells of one class that are connected through rook or, with eight_adj, queen adjacency (see patches). PD is the number of patches divided by the landscape area, which is the number of cells multiplied by the area of a cell, the square of the cell size in the unit of gdf.crs, which must therefore be metric. With class_value given only the patches of that class are counted, still over the whole landscape area as in FRAGSTATS; otherwise every patch of every class is. Cells whose class is NaN count as background: they form no patches, but their area still counts towards the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches are counted, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: PD, which is 0 when the landscape holds no patch of the class and is largest when every cell of the class is a patch of its own.
    """
    ids = _patch_ids(gdf, class_value, class_column, eight_adj, row, col)
    return float(ids.nunique() / (len(gdf) * _cell_size(gdf) ** 2) * 1_000_000)

def patches(gdf: gpd.GeoDataFrame, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> pd.Series:
    """Label the patches of a square-grid landscape. A patch is a maximal set of cells of one class that are connected through adjacency, i.e. a connected component of the graph whose edges join neighbouring cells of the same class. Whether only side-sharing cells (rook adjacency) or also diagonal ones (queen adjacency) neighbour each other is the one choice a square grid forces that a hexagonal grid does not, and it can change the patch count drastically: under queen adjacency each colour of a checkerboard is a single patch. Patch ids are arbitrary consecutive integers from 0. Cells whose class is NaN count as background and are left unlabelled.

    Note that this method is the only instance of the eight_adj parameter being actually applied, according to the FRAGSTATS reference; all patch-based metrics rely on the result of this method being passed on to them, while cell-based metrics (percentage_like_adjacencies) ignore diagonal neighbourhoods in implementations other than this one.
    
    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        pandas.Series: The patch id of each cell, aligned to gdf.index, of nullable integer dtype with <NA> for background cells. Assign it to a column to inspect the patches on a map.
    """
    neighbours = _grid_neighbours(gdf, row, col, eight_adj)
    classes = gdf.loc[gdf[class_column].notna(), class_column].to_dict()

    ids, n_patches = {}, 0
    for seed in classes:
        if seed in ids:
            continue
        ids[seed] = pid = n_patches
        n_patches += 1
        queue = deque([seed])
        while queue:
            label = queue.popleft()
            for nb in neighbours[label]:
                if nb not in ids and nb in classes and classes[nb] == classes[label]:
                    ids[nb] = pid
                    queue.append(nb)

    return pd.Series(ids, dtype='Int64').reindex(gdf.index)

def percentage_like_adjacencies(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Percentage of Like Adjacencies (PLADJ) of a square-grid landscape. An adjacency is a pair of neighbouring cells, and it is a like adjacency when both hold the same class. PLADJ is the share of adjacencies that are like adjacencies, counted by the double-count method (each pair from both of its cells), which is what makes the class-level form well defined: with class_value given, it is the share of the adjacencies of cells of that class that lead to another cell of the same class; without it, it is the share across all classified cells. It is reported as a fraction rather than a percentage, as proportion is. FRAGSTATS counts only side-sharing pairs; eight_adj extends the count to diagonal pairs as well. Cells whose class is NaN count as background: adjacencies with them are excluded, as are the sides that face out of the landscape.

    NB: the FRAGSTATS reference implementation does not consider diagonal neighbours valid at all, only opting to count orthogonal ones. Running this method with eight_adj=True does not have any equivalent there.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose adjacencies are counted, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: PLADJ, which is 0 when no two neighbouring cells of the class share it (a rook checkerboard) and 1 when the class borders no other class; NaN when the class has no classified neighbours at all.
    """
    neighbours = _grid_neighbours(gdf, row, col, eight_adj)
    classes = gdf.loc[gdf[class_column].notna(), class_column].to_dict()
    cells = classes if class_value is None else [label for label, c in classes.items() if c == class_value]

    like = total = 0
    for label in cells:
        for nb in neighbours[label]:
            if nb in classes:
                total += 1
                like += classes[nb] == classes[label]

    return float(like / total) if total else float('nan')

def proportion(gdf: gpd.GeoDataFrame, class_value: int, class_column: str = 'class') -> float:
    """Calculate the Proportion of Landscape (PLAND) held by one class of a square-grid landscape.

    PLAND is the number of cells whose class is the given one, divided by the number of classified cells in the landscape. It is reported as a fraction rather than a percentage, so that it composes directly with the other proportional metrics here. The class of a cell is the one that was most dominant within it, so a cell contributes either all of its area to that class or none of it; the two readings converge as resolution grows finer. Proportions are taken from cell counts, which is exact as every cell of a square grid has the same area. Cells whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose proportion is wanted, as it appears in class_column.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'

    Returns:
        float: PLAND, which is 0 when the class is absent from the landscape and 1 when every classified cell holds it.
    """
    classes = gdf.loc[gdf[class_column].notna(), class_column]
    return float((classes == class_value).sum() / len(classes))

def shannon_diversity_index(gdf: gpd.GeoDataFrame, class_column: str = 'class') -> float:
    """Calculate Shannon's Diversity Index (SHDI) of a square-grid landscape.

    SHDI is minus the sum, across all classes, of the proportional abundance of each class multiplied by the natural logarithm of that proportion. Proportions are taken from cell counts, which is exact as every cell of a square grid has the same area. Cells whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'

    Returns:
        float: SHDI, which is 0 when the landscape holds a single class and grows without limit as classes become more numerous and their areas more evenly distributed.
    """
    proportions = gdf[class_column].value_counts(normalize=True)
    return float(-(proportions * np.log(proportions)).sum())
