"""
Module for calculation of common landscape metrics on IGEO7.
"""

import math
from collections import deque

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

from hexulm import _dggs_neighbours, _spherical_centroids
from z7py import get_cell_area_m2, get_z7string_resolution

_GEOD = pyproj.Geod(a=6371007.181, b=6371007.181)  # WGS84 authalic sphere, the surface IGEO7 is equal-area on

def _patch_ids(gdf: gpd.GeoDataFrame, class_value: int | None, class_column: str, z7string: str = 'z7string') -> pd.Series:
    """Patch id of each cell of class_value, or of every classified cell when class_value is None, as a Series."""
    ids = patches(gdf, class_column, z7string)
    keep = gdf[class_column].notna() if class_value is None else gdf[class_column] == class_value
    return ids[keep]

def _patch_cells_and_sides(gdf: gpd.GeoDataFrame, patch_of: dict, z7string: str) -> tuple[dict, dict]:
    """Number of cells and of perimeter sides of each patch in patch_of, a mapping of row label to patch id, as two dicts keyed by patch id. A side is on the perimeter unless the cell across it belongs to the same patch."""
    neighbours = _dggs_neighbours(gdf, z7string)
    n_cells, n_boundary = {}, {}
    for label, pid in patch_of.items():
        n_sides = len(gdf.geometry[label].exterior.coords) - 1
        n_cells[pid] = n_cells.get(pid, 0) + 1
        n_boundary[pid] = n_boundary.get(pid, 0) + n_sides - sum(patch_of.get(nb) == pid for nb in neighbours[label])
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

def _geodesic_sides(cells: gpd.GeoDataFrame) -> tuple[float, dict, dict]:
    """Total geodesic area (m²) of cells, which must be in longitude/latitude, along with the number of sides of each cell and its mean geodesic side length (m, its perimeter divided by its number of sides), as two dicts keyed by row label; all measured on the WGS84 authalic sphere."""
    area_m2 = 0.0
    n_sides, side_m = {}, {}
    for label, geom in cells.geometry.items():
        area, perimeter = _GEOD.geometry_area_perimeter(geom)
        area_m2 += abs(area)
        n_sides[label] = len(geom.exterior.coords) - 1
        side_m[label] = perimeter / n_sides[label]
    return area_m2, n_sides, side_m

def edge_density(gdf: gpd.GeoDataFrame, class_column: str = 'class', count_boundary: bool = False, z7string: str = 'z7string') -> float:
    """Calculate the Edge Density (ED) of an IGEO7 landscape, in metres of edge per hectare of landscape.

    Edge is the boundary shared by two adjacent cells of differing classes. Adjacency is taken from the DGGS index rather than from the geometries, because DGGRID's cell polygons do not tile cleanly: some truly adjacent cells are separated by a sliver of a gap and others overlap slightly, so intersecting the polygons both misses real edges and turns others into spurious slivers. Each shared side is instead measured as the mean of the two cells' own mean side length (their geodesic perimeter divided by their number of sides), which is immune to those artefacts; the per-side error this introduces is unbiased and cancels out over a landscape. Lengths and areas are computed geodesically on the WGS84 authalic sphere, which is the surface IGEO7 is equal-area on, so no projection distortion enters the result and the areas agree with the per-resolution cell area z7py tabulates. Cells whose class is NaN count as background: their edges are excluded, but their area still counts towards the landscape total.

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
    area_m2, n_sides, side_m = _geodesic_sides(cells)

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

def mean_euclidean_nearest_neighbor_distance(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', centroids: bool = False, z7string: str = 'z7string') -> float:
    """Calculate the Mean Euclidean Nearest-Neighbour Distance (ENN_MN) of an IGEO7 landscape, in metres.

    The nearest-neighbour distance of a patch is the shortest distance from it to any other patch of the same class, and ENN_MN is its unweighted mean over patches. FRAGSTATS defines that distance edge to edge but, on rasters, measures it from cell centre to cell centre, which adds about one cell width to every gap, half a cell on either side: an offset that shrinks with resolution and differs between grid geometries. By default it is therefore measured edge to edge, between the outlines of the two patches' cells, so that the remaining differences to sqlm and vectlm are only those of how the grid represents the landscape; with centroids, it is measured between the nearest two cell centres instead, as FRAGSTATS does, taking the spherical centroid of each cell. As three hexagons meeting at a vertex all share an edge with one another, two patches of a class never touch, and the smallest possible gap is one cell side. The imperfect tiling of DGGRID's cell polygons (see edge_density) does not matter here, as two patches of a class are always at least a cell apart. The nearest pair of points is searched for in longitude/latitude, with longitude scaled by the cosine of the landscape's mean latitude so that both axes have about the same scale, and the distance between that pair is then measured geodesically on the WGS84 authalic sphere, the surface IGEO7 is equal-area on, so no projection distortion enters the result. The scaling is exact only at the mean latitude, so where two candidates are nearly equidistant across a tall landscape, the search may settle on the marginally longer one; landscapes crossing the antimeridian are not supported. Patches without another patch of their class have no nearest neighbour and are left out of the mean, as in FRAGSTATS. With class_value given only the patches of that class are averaged; otherwise every patch of every class is, each measured to the nearest patch of its own class. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        centroids (bool): Whether to measure between the nearest cell centres of two patches, as FRAGSTATS does, rather than between their nearest edges or vertices. Default: False
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: ENN_MN in metres, which is small when the patches of each class lie close together and grows as they are spread further apart; NaN when no patch of the class has another patch of its class.
    """
    ids = _patch_ids(gdf, class_value, class_column, z7string)
    if ids.empty:
        return float('nan')

    cells = gdf.geometry[ids.index].to_crs(4326)
    geoms = gpd.points_from_xy(*_spherical_centroids(cells)) if centroids else cells.to_numpy()
    scale = math.cos(math.radians(cells.total_bounds[[1, 3]].mean()))
    geoms = shapely.transform(np.asarray(geoms), lambda xy: xy * [scale, 1])

    pids = ids.to_numpy(dtype=np.int64)
    patch_geoms = gpd.GeoDataFrame({'pid': pids}, geometry=geoms).dissolve('pid').geometry
    patch_class = gdf.loc[ids.index, class_column].groupby(pids).first()[patch_geoms.index]

    lines = _nearest_same_class(patch_geoms, patch_class)
    if lines.empty:
        return float('nan')
    ends = shapely.get_coordinates(lines.to_numpy()).reshape(-1, 2, 2) / [scale, 1]
    _, _, dist = _GEOD.inv(ends[:, 0, 0], ends[:, 0, 1], ends[:, 1, 0], ends[:, 1, 1])
    return float(dist.mean())

def mean_patch_size(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', z7string: str = 'z7string') -> float:
    """Calculate the Mean Patch Size (MPS, FRAGSTATS AREA_MN) of an IGEO7 landscape, in hectares.

    A patch is a maximal set of cells of one class that are connected through DGGS adjacency (see patches). MPS is the mean number of cells per patch multiplied by the area of a cell, which is constant across a resolution because IGEO7 cells are equal-area by construction; it is taken from z7py's per-resolution table, i.e. on the WGS84 authalic sphere, rather than measured from the geometries. The 12 icosahedron pentagons, which cover only 5/6 of the area of a hexagon, are not corrected for. With class_value given only the patches of that class are averaged; otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: MPS in hectares, which equals the area of one cell when every patch is a single cell and grows as patches coalesce; NaN when the landscape holds no patch of the class.
    """
    ids = _patch_ids(gdf, class_value, class_column, z7string)
    if ids.empty:
        return float('nan')
    cell_area_m2 = get_cell_area_m2(get_z7string_resolution(gdf[z7string].iloc[0]))
    return float(ids.value_counts().mean() * cell_area_m2 / 10_000)

def mean_shape_index(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', z7string: str = 'z7string') -> float:
    """Calculate the Mean Shape Index (SHAPE_MN) of an IGEO7 landscape.

    The shape index of a patch is its perimeter divided by the smallest perimeter a patch of its area could have, so that the most compact patch scores 1 and increasingly convoluted ones score higher. FRAGSTATS calibrates the raster form against a square; on a hexagonal grid the natural reference is the most compact polyhex, whose perimeter is known exactly (Harary & Harborth, 1976): a patch of n cells has no fewer than 2 * ceil(sqrt(12n - 3)) boundary sides. Both the perimeter and its minimum are therefore counted in cell sides rather than metres, which makes the index independent of resolution and needs no geodesic measurement; it does assume every cell is a hexagon, which the 12 icosahedron pentagons violate negligibly. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape. Sides facing out of the landscape always count, unlike in edge_density, because a truncated perimeter could otherwise fall below the minimum and yield an index under 1. SHAPE_MN is the unweighted mean over patches; with class_value given only the patches of that class are averaged, otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: SHAPE_MN, which is 1 when every patch is maximally compact and grows without limit as patches become more elongated or convoluted; NaN when the landscape holds no patch of the class.
    """
    patch_of = _patch_ids(gdf, class_value, class_column, z7string).to_dict()
    if not patch_of:
        return float('nan')
    n_cells, n_boundary = _patch_cells_and_sides(gdf, patch_of, z7string)

    # ceil(sqrt(m)) in integer arithmetic, as 12n - 3 is a perfect square for the exactly compact sizes 1, 7, 19, ...
    return float(np.mean([
        n_boundary[pid] / (2 * (math.isqrt(12 * n - 4) + 1))
        for pid, n in n_cells.items()
    ]))

def mean_shape_index_circle(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', z7string: str = 'z7string') -> float:
    """Calculate the Mean Shape Index (SHAPE_MN) of an IGEO7 landscape, normalised against the circle of the same area rather than the most compact polyhex.

    The shape index of a patch is its perimeter P divided by the perimeter of the circle of its area A, 2 * sqrt(pi * A), which is the reference vectlm.mean_shape_index uses; the values are therefore directly comparable with those of vectlm, unlike those of mean_shape_index, whose lattice reference scores the most compact polyhex 1. P is measured in metres, as in edge_density: each perimeter side counts with the mean side length of the cell it belongs to (that cell's geodesic perimeter divided by its number of sides), which is immune to the imperfect tiling of DGGRID's cell polygons. A is the number of cells multiplied by the cell area of the resolution, taken from z7py's per-resolution table as in mean_patch_size. Both are therefore on the WGS84 authalic sphere, the surface IGEO7 is equal-area on, so no projection distortion enters the result. A single regular hexagon scores 6 * s / (2 * sqrt(pi * 3 * sqrt(3) / 2 * s²)), about 1.050, and no patch can reach 1, as no polyhex is a circle. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape. Sides facing out of the landscape always count, as in mean_shape_index and vectlm.mean_shape_index. SHAPE_MN is the unweighted mean over patches; with class_value given only the patches of that class are averaged, otherwise every patch of every class is. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: SHAPE_MN, which is about 1.050 for a single cell and lower only for larger near-circular patches, approaching 1 as they grow, and grows without limit as patches become more elongated or convoluted; NaN when the landscape holds no patch of the class.
    """
    patch_of = _patch_ids(gdf, class_value, class_column, z7string).to_dict()
    if not patch_of:
        return float('nan')
    neighbours = _dggs_neighbours(gdf, z7string)
    _, n_sides, side_m = _geodesic_sides(gdf.loc[list(patch_of)].to_crs(4326))

    n_cells, perimeter_m = {}, {}
    for label, pid in patch_of.items():
        n_boundary = n_sides[label] - sum(patch_of.get(nb) == pid for nb in neighbours[label])
        n_cells[pid] = n_cells.get(pid, 0) + 1
        perimeter_m[pid] = perimeter_m.get(pid, 0.0) + n_boundary * side_m[label]

    cell_area_m2 = get_cell_area_m2(get_z7string_resolution(gdf[z7string].iloc[0]))
    return float(np.mean([
        perimeter_m[pid] / (2 * math.sqrt(math.pi * n * cell_area_m2))
        for pid, n in n_cells.items()
    ]))

def patch_density(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', z7string: str = 'z7string') -> float:
    """Calculate the Patch Density (PD) of an IGEO7 landscape, in patches per 100 hectares.

    A patch is a maximal set of cells of one class that are connected through DGGS adjacency (see patches). PD is the number of patches divided by the landscape area, which is the number of cells multiplied by the area of a cell; that area is constant across a resolution because IGEO7 cells are equal-area by construction, and is taken from z7py's per-resolution table, i.e. on the WGS84 authalic sphere, rather than measured from the geometries. The 12 icosahedron pentagons, which cover only 5/6 of the area of a hexagon, are not corrected for. With class_value given only the patches of that class are counted, still over the whole landscape area as in FRAGSTATS; otherwise every patch of every class is. Cells whose class is NaN count as background: they form no patches, but their area still counts towards the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches are counted, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: PD, which is 0 when the landscape holds no patch of the class and is largest when every cell of the class is a patch of its own.
    """
    ids = _patch_ids(gdf, class_value, class_column, z7string)
    cell_area_m2 = get_cell_area_m2(get_z7string_resolution(gdf[z7string].iloc[0]))
    return float(ids.nunique() / (len(gdf) * cell_area_m2) * 1_000_000)

def patches(gdf: gpd.GeoDataFrame, class_column: str = 'class', z7string: str = 'z7string') -> pd.Series:
    """Label the patches of an IGEO7 landscape.

    A patch is a maximal set of cells of one class that are connected through DGGS adjacency, i.e. a connected component of the graph whose edges join neighbouring cells of the same class. Adjacency is taken from the DGGS index rather than from the geometries (see edge_density for why). Patch ids are arbitrary consecutive integers from 0. Cells whose class is NaN count as background and are left unlabelled.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        pandas.Series: The patch id of each cell, aligned to gdf.index, of nullable integer dtype with <NA> for background cells. Assign it to a column to inspect the patches on a map.
    """
    neighbours = _dggs_neighbours(gdf, z7string)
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

def percentage_like_adjacencies(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', z7string: str = 'z7string') -> float:
    """Calculate the Percentage of Like Adjacencies (PLADJ) of an IGEO7 landscape.

    An adjacency is a pair of neighbouring cells, and it is a like adjacency when both hold the same class. PLADJ is the share of adjacencies that are like adjacencies, counted by the double-count method (each pair from both of its cells), which is what makes the class-level form well defined: with class_value given, it is the share of the adjacencies of cells of that class that lead to another cell of the same class; without it, it is the share across all classified cells. It is reported as a fraction rather than a percentage, as proportion is. Adjacency is taken from the DGGS index rather than from the geometries (see edge_density for why). Cells whose class is NaN count as background: adjacencies with them are excluded, as are the sides that face out of the landscape.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose adjacencies are counted, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: PLADJ, which is 0 when no two neighbouring cells of the class share it (a perfect checkerboard) and 1 when the class borders no other class; NaN when the class has no classified neighbours at all.
    """
    neighbours = _dggs_neighbours(gdf, z7string)
    classes = gdf.loc[gdf[class_column].notna(), class_column].to_dict()
    cells = classes if class_value is None else [label for label, c in classes.items() if c == class_value]

    like = total = 0
    for label in cells:
        for nb in neighbours[label]:
            if nb in classes:
                total += 1
                like += classes[nb] == classes[label]

    return float(like / total) if total else float('nan')

def perimeter_area_fractal_dimension(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', min_patches: int = 10, z7string: str = 'z7string') -> float:
    """Calculate the perimeter-area fractal dimension of the patches of an IGEO7 landscape (or a class within it), mirroring the PAFRAC metric in FRAGSTATS.

    PAFRAC is 2 divided by the slope of the least-squares line obtained by regressing the natural logarithm of patch area on the natural logarithm of patch perimeter across patches, area being the dependent variable as in FRAGSTATS. Compact shapes, whose area grows with the square of their perimeter, give a slope of 2 and thus a PAFRAC of 1; shapes so convoluted that their area grows only in proportion to their perimeter give a slope of 1 and a PAFRAC of 2. Area is counted in cells and perimeter in cell sides, as in mean_shape_index: converting them to metres would scale every patch by the same factors, which only shifts the intercept of the line on the log scale and leaves its slope unchanged, so no geodesic measurement is needed. This assumes every side has the same length, which the slight variation of IGEO7 side lengths across a study area violates negligibly; the 12 icosahedron pentagons simply contribute five sides. A side is on the perimeter when the cell across it belongs to another patch, is background, or lies outside the landscape. The lattice is not corrected for: small patches can only take a few (perimeter, area) pairs, a single cell always having 6 sides, so landscapes dominated by small patches pull the fit towards those points, just as in FRAGSTATS on rasters. With class_value given only the patches of that class enter the regression; otherwise every patch of every class does. Cells whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose patches enter the regression, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'
        min_patches (int): Fewest patches the regression is fitted to; with fewer, the result is NaN. FRAGSTATS uses 10. Default: 10
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        float: PAFRAC, which approaches 1 for patches of simple, compact shape and 2 for highly convoluted ones; NaN when there are fewer than min_patches patches of the class, or when every patch has the same perimeter, which leaves the slope undefined.
    """
    patch_of = _patch_ids(gdf, class_value, class_column, z7string).to_dict()
    n_cells, n_boundary = _patch_cells_and_sides(gdf, patch_of, z7string)
    if not n_cells or len(n_cells) < min_patches:
        return float('nan')

    ln_area = np.log([n_cells[pid] for pid in n_cells])
    ln_perimeter = np.log([n_boundary[pid] for pid in n_cells])
    if np.ptp(ln_perimeter) == 0:
        return float('nan')

    slope = np.polyfit(ln_perimeter, ln_area, 1)[0]
    return float(2 / slope)

def proportion(gdf: gpd.GeoDataFrame, class_value: int, class_column: str = 'class') -> float:
    """Calculate the Proportion of Landscape (PLAND) held by one class of an IGEO7 landscape.

    PLAND is the number of cells whose class is the given one, divided by the number of classified cells in the landscape. It is reported as a fraction rather than a percentage, so that it composes directly with the other proportional metrics here. The class of a cell is the one that was most dominant within it, so a cell contributes either all of its area to that class or none of it; the two readings converge as resolution grows finer. As in SHDI, proportions are taken from cell counts rather than geometric areas, as IGEO7 cells at a given resolution are equal-area by construction; the exception are the 12 icosahedron pentagons, which cover only 5/6 of the area of a hexagon and are not corrected for here. Cells whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified IGEO7 grid GeoDataFrame.
        class_value: The landscape class whose proportion is wanted, as it appears in class_column.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each cell. Default: 'class'

    Returns:
        float: PLAND, which is 0 when the class is absent from the landscape and 1 when every classified cell holds it.
    """
    classes = gdf.loc[gdf[class_column].notna(), class_column]
    return float((classes == class_value).sum() / len(classes))

def shannon_diversity_index(gdf: gpd.GeoDataFrame, class_column: str = 'class') -> float:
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