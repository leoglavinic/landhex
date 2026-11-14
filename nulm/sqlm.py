"""
Module for calculation of common landscape metrics on 'classic' grids of square cells, mirroring hexlm for IGEO7.

Every function takes the grid as a GeoDataFrame or, for grids too large for one, as a squlm.SquareGrid (see squlm.from_polygons(compact=True)), with the same results.
"""

import math
from collections import deque
from functools import cached_property

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import _gridcore
from squlm import SquareGrid, _grid_neighbour_table, _grid_neighbours, _neighbour_table_from_rowcol


class _SquareArrays:
    """The arrays sqlm's functions work on, derived from a square grid once and on first use: class codes, the rook and queen neighbour tables and the patch ids under each. For a SquareGrid they are kept with the grid; for a GeoDataFrame they are derived anew for every call, so that changes to the frame are always seen."""
    def __init__(self, gdf, class_column: str, row: str, col: str):
        self.gdf, self.class_column, self.row, self.col = gdf, class_column, row, col
        self.compact = isinstance(gdf, SquareGrid)
        if self.compact:
            _gridcore.check_class_column(gdf, class_column)
            if (row, col) != (gdf.row, gdf.col):
                raise KeyError(f"The grid's rows and columns are {gdf.row!r} and {gdf.col!r}, not {row!r} and {col!r}.")
            self.codes, self.uniques = gdf.codes, gdf.uniques
        else:
            self.codes, self.uniques = _gridcore.factorize_classes(gdf[class_column])
        self.n = len(gdf)
        self._nbr, self._pid = {}, {}

    def class_mask(self, class_value) -> np.ndarray:
        """Which cells hold class_value, or are classified at all when it is None."""
        if class_value is None:
            return self.codes >= 0
        if self.compact:
            return self.codes == self.gdf.class_code(class_value)
        return (self.gdf[self.class_column] == class_value).fillna(False).to_numpy(dtype=bool)

    def nbr(self, eight_adj: bool) -> np.ndarray:
        """The rook (or, with eight_adj, queen) neighbour table; its first four columns are always the rook neighbours."""
        if eight_adj not in self._nbr:
            if self.compact:
                self._nbr[eight_adj] = _neighbour_table_from_rowcol(*self.gdf.rows_cols(), eight_adj)
            else:
                self._nbr[eight_adj] = _grid_neighbour_table(self.gdf, self.row, self.col, eight_adj)
        return self._nbr[eight_adj]

    def sides(self) -> np.ndarray:
        """The rook neighbour table, the cells across each side (the first four columns of the queen table, if only that has been built)."""
        if False not in self._nbr and True in self._nbr:
            return self._nbr[True][:, :4]
        return self.nbr(False)

    def pid(self, eight_adj: bool) -> np.ndarray:
        if eight_adj not in self._pid:
            self._pid[eight_adj] = _gridcore.label_patches(self.codes, self.nbr(eight_adj))
        return self._pid[eight_adj]

    @cached_property
    def cell_size(self) -> float:
        return self.gdf.side if self.compact else _cell_size(self.gdf)

    def cells(self, idx: np.ndarray) -> np.ndarray:
        """Polygons of the cells at positions idx."""
        return self.gdf.cells(idx) if self.compact else self.gdf.geometry.to_numpy()[idx]

def _arrays(gdf, class_column: str, row: str, col: str) -> _SquareArrays:
    """The _SquareArrays of gdf, kept with it if it is a SquareGrid."""
    if isinstance(gdf, SquareGrid):
        key = ('sqlm', class_column, row, col)
        if key not in gdf._cache:
            gdf._cache[key] = _SquareArrays(gdf, class_column, row, col)
        return gdf._cache[key]
    return _SquareArrays(gdf, class_column, row, col)

def _patch_sizes(a: _SquareArrays, class_value, eight_adj: bool) -> tuple[np.ndarray, np.ndarray]:
    """Number of cells and of perimeter sides of each patch of class_value (or of every class), in ascending patch id; sides are always rook neighbours."""
    pid = a.pid(eight_adj)
    keep = a.class_mask(class_value) & (pid >= 0)
    if not keep.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return _gridcore.patch_cells_and_sides(pid, a.sides(), 4, keep)

def _cell_size(gdf: gpd.GeoDataFrame) -> float:
    """Side length of a cell in the unit of gdf.crs, read off the first cell; every cell of a square grid is the same."""
    if isinstance(gdf, SquareGrid):
        return gdf.side
    minx, _, maxx, _ = gdf.geometry.iloc[0].bounds
    return maxx - minx

def _patch_ids(gdf: gpd.GeoDataFrame, class_value: int | None, class_column: str, eight_adj: bool, row: str, col: str) -> pd.Series:
    """Patch id of each cell of class_value, or of every classified cell when class_value is None, as a Series."""
    ids = patches(gdf, class_column, eight_adj, row, col)
    keep = gdf[class_column].notna() if class_value is None else gdf[class_column] == class_value
    return ids[keep]

def _patch_cells_and_sides(gdf: gpd.GeoDataFrame, patch_of: dict, row: str, col: str) -> tuple[dict, dict]:
    """Number of cells and of perimeter sides of each patch in patch_of, a mapping of row label to patch id, as two dicts keyed by patch id. A side is on the perimeter unless the cell across it belongs to the same patch; sides are always rook neighbours, whatever adjacency formed the patches."""
    sides = _grid_neighbours(gdf, row, col, eight_adj=False)
    n_cells, n_boundary = {}, {}
    for label, pid in patch_of.items():
        n_cells[pid] = n_cells.get(pid, 0) + 1
        n_boundary[pid] = n_boundary.get(pid, 0) + 4 - sum(patch_of.get(nb) == pid for nb in sides[label])
    return n_cells, n_boundary

def _nearest_same_class(geoms: gpd.GeoSeries, classes: pd.Series) -> gpd.GeoSeries:
    """Shortest line from each geometry in geoms to the nearest other one of the same class, classes giving the class of each geometry in the same order, for every geometry whose class has another; the lines are in the coordinates of geoms and indexed like it."""
    lines = []
    for value in classes.unique():
        group = geoms[(classes == value).to_numpy()]
        if len(group) < 2:
            continue
        src, dst = group.sindex.nearest(group, return_all=False, exclusive=True)
        lines.append(gpd.GeoSeries(shapely.shortest_line(group.to_numpy()[src], group.to_numpy()[dst]), index=group.index[src], crs=geoms.crs))
    return pd.concat(lines) if lines else gpd.GeoSeries(crs=geoms.crs)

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
    a = _arrays(gdf, class_column, row, col)
    sides = a.sides()
    cell_size = a.cell_size

    # each shared side is reached from both of its cells, hence the halving
    n_edges = int(_gridcore.unlike_sides(a.codes, sides).sum()) / 2

    if count_boundary:
        n_edges += int((4 - (sides >= 0).sum(axis=1))[a.codes >= 0].sum())

    return float(n_edges * cell_size / (a.n * cell_size ** 2) * 10_000)

def mean_euclidean_nearest_neighbor_distance(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', centroids: bool = False, eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Mean Euclidean Nearest-Neighbour Distance (ENN_MN) of a square-grid landscape, in metres.

    The nearest-neighbour distance of a patch is the shortest distance from it to any other patch of the same class, and ENN_MN is its unweighted mean over patches. FRAGSTATS defines that distance edge to edge but, on rasters, measures it from cell centre to cell centre, which adds about one cell size to every gap, half a cell on either side: an offset that shrinks with resolution and differs between grid geometries. By default it is therefore measured edge to edge, between the outlines of the two patches' cells, so that the remaining differences to hexlm and vectlm are only those of how the grid represents the landscape; with centroids, it is measured between the nearest two cell centres instead, as FRAGSTATS does. Measured edge to edge, two patches of a class that touch only at a corner, which are separate patches under rook adjacency, are 0 apart; the smallest gap between patches that do not touch is one cell size. Distances are taken in the unit of gdf.crs, which must therefore be metric. Patches without another patch of their class have no nearest neighbour and are left out of the mean, as in FRAGSTATS. With class_value given only the patches of that class are averaged; otherwise every patch of every class is, each measured to the nearest patch of its own class. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        centroids (bool): Whether to measure between the nearest cell centres of two patches, as FRAGSTATS does, rather than between their nearest edges or vertices. Default: False
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: ENN_MN in metres, which is small when the patches of each class lie close together and grows as they are spread further apart; NaN when no patch of the class has another patch of its class.
    """
    a = _arrays(gdf, class_column, row, col)
    pid = a.pid(eight_adj)
    mask = a.class_mask(class_value)
    if not mask.any():
        return float('nan')

    if centroids:
        # every cell of a patch, as the nearest centres need not lie on its outline
        idx = np.flatnonzero(mask)
        geoms = np.concatenate([shapely.centroid(a.cells(part)) for part in np.array_split(idx, max(1, len(idx) // 1_000_000))])
        centres, radius = shapely.get_coordinates(geoms), 0.0
    else:
        # the closest points of two patches lie on their outlines, so only cells with a side to another patch take part
        idx = np.flatnonzero(mask & (_gridcore.same_patch_sides(pid, a.sides()) < 4))
        geoms = a.cells(idx)
        centres, radii = _gridcore.polygon_centres(geoms)
        radius = float(radii.max())

    pids, first, second = _gridcore.nearest_other_patch(geoms, centres, radius, pid[idx], a.codes[idx])
    if len(pids) == 0:
        return float('nan')
    order = _gridcore.ordered_by_class_first_patch(pids, a.codes[idx][first])
    lines = shapely.shortest_line(geoms[first[order]], geoms[second[order]])
    return float(pd.Series(shapely.length(lines)).mean())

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
    a = _arrays(gdf, class_column, row, col)
    n_cells, _ = _patch_sizes(a, class_value, eight_adj)
    if len(n_cells) == 0:
        return float('nan')
    return float(n_cells.mean() * a.cell_size ** 2 / 10_000)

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
    n_cells, n_boundary = _patch_sizes(_arrays(gdf, class_column, row, col), class_value, eight_adj)
    if len(n_cells) == 0:
        return float('nan')

    # ceil(2 * sqrt(n)) = ceil(sqrt(4n)) in integer arithmetic, as 4n is a perfect square for the exactly compact sizes 1, 4, 9, ...
    return float(np.mean(n_boundary / (2 * (_gridcore.isqrt(4 * n_cells - 1) + 1))))

def mean_shape_index_circle(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the Mean Shape Index (SHAPE_MN) of a square-grid landscape, normalised against the circle of the same area rather than the most compact polyomino.

    The shape index of a patch is its perimeter P divided by the perimeter of the circle of its area A, 2 * sqrt(pi * A), which is the reference vectlm.mean_shape_index uses; the values are therefore directly comparable with those of vectlm, unlike those of mean_shape_index, whose lattice reference scores the most compact polyomino 1. P is the number of perimeter sides multiplied by the cell size and A the number of cells multiplied by its square, so the cell size cancels out and the index reduces to n_sides / (2 * sqrt(pi * n)): it is independent of cell size and CRS unit, and a single cell scores 2 / sqrt(pi), about 1.128, as a square polygon does in vectlm. No patch can reach 1, as no polyomino is a circle. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape; perimeter is thus always a matter of sides, i.e. rook adjacency, while eight_adj only decides which cells belong to the same patch. Sides facing out of the landscape always count, as in mean_shape_index and vectlm.mean_shape_index. SHAPE_MN is the unweighted mean over patches; with class_value given only the patches of that class are averaged, otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: SHAPE_MN, which is at least 2 / sqrt(pi) for a single cell and lower only for larger near-circular patches, approaching 1 as they grow, and grows without limit as patches become more elongated or convoluted; NaN when the landscape holds no patch of the class.
    """
    a = _arrays(gdf, class_column, row, col)
    n_cells, n_boundary = _patch_sizes(a, class_value, eight_adj)
    if len(n_cells) == 0:
        return float('nan')
    cell_size = a.cell_size

    return float(np.mean(n_boundary * cell_size / (2 * np.sqrt(math.pi * n_cells * cell_size ** 2))))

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
    a = _arrays(gdf, class_column, row, col)
    pid = a.pid(eight_adj)
    n_patches = len(np.unique(pid[a.class_mask(class_value) & (pid >= 0)]))
    return float(n_patches / (a.n * a.cell_size ** 2) * 1_000_000)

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
    pid = _arrays(gdf, class_column, row, col).pid(eight_adj)
    index = gdf.index if not isinstance(gdf, SquareGrid) else pd.RangeIndex(len(gdf))
    return pd.Series(pd.arrays.IntegerArray(np.where(pid >= 0, pid, 0), pid < 0), index=index)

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
    a = _arrays(gdf, class_column, row, col)
    like, total = _gridcore.like_adjacencies(a.codes, a.nbr(eight_adj), a.class_mask(class_value))
    return float(like / total) if total else float('nan')

def perimeter_area_fractal_dimension(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', min_patches: int = 10, eight_adj: bool = False, row: str = 'row', col: str = 'col') -> float:
    """Calculate the perimeter-area fractal dimension of the patches of a square-grid landscape (or a class within it), mirroring the PAFRAC metric in FRAGSTATS.

    PAFRAC is 2 divided by the slope of the least-squares line obtained by regressing the natural logarithm of patch area on the natural logarithm of patch perimeter across patches, area being the dependent variable as in FRAGSTATS. Compact shapes, whose area grows with the square of their perimeter, give a slope of 2 and thus a PAFRAC of 1; shapes so convoluted that their area grows only in proportion to their perimeter give a slope of 1 and a PAFRAC of 2. Area is counted in cells and perimeter in cell sides, as in mean_shape_index: converting them to the unit of gdf.crs would scale every patch by the same factors, which only shifts the intercept of the line on the log scale and leaves its slope unchanged, so the result is independent of cell size and CRS unit. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape; perimeter is thus always a matter of sides, i.e. rook adjacency, while eight_adj only decides which cells belong to the same patch. The lattice is not corrected for: small patches can only take a few (perimeter, area) pairs, a single cell always having 4 sides, so landscapes dominated by small patches pull the fit towards those points, just as in FRAGSTATS on rasters; likewise, boundaries running diagonally to the grid are lengthened into staircases. With class_value given only the patches of that class enter the regression; otherwise every patch of every class does. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified square grid GeoDataFrame.
        class_value: The landscape class whose patches enter the regression, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        min_patches (int): Fewest patches the regression is fitted to; with fewer, the result is NaN. FRAGSTATS uses 10. Default: 10
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        float: PAFRAC, which approaches 1 for patches of simple, compact shape and 2 for highly convoluted ones; NaN when there are fewer than min_patches patches of the class, or when every patch has the same perimeter, which leaves the slope undefined.
    """
    n_cells, n_boundary = _patch_sizes(_arrays(gdf, class_column, row, col), class_value, eight_adj)
    if len(n_cells) == 0 or len(n_cells) < min_patches:
        return float('nan')

    ln_area = np.log(n_cells)
    ln_perimeter = np.log(n_boundary)
    if np.ptp(ln_perimeter) == 0:
        return float('nan')

    slope = np.polyfit(ln_perimeter, ln_area, 1)[0]
    return float(2 / slope)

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
