"""
Class with some functions for calculating a selection of landscape metrics on vector polygons, passed as a GeoPandas GeoDataFrame. They mirror the respective methods provided in the hexlm and sqlm modules.
"""

import warnings
from collections import deque
from collections.abc import Hashable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

def _warn_if_not_metric(gdf: gpd.GeoDataFrame, subject: str) -> None:
    """Warn when gdf has no CRS or one not in metres, as subject (a plural noun phrase) is then measured in whatever unit it has."""
    if gdf.crs is None:
        warnings.warn(f'gdf has no CRS, so {subject} are taken to be in metres without any check.')
    elif (unit := gdf.crs.axis_info[0].unit_name) not in ('metre', 'meter'):
        warnings.warn(f'The CRS of gdf ({gdf.crs.name}) is in {unit}, not metres, so {subject} are in {unit} as well.')

def _intersecting_pairs(gdf: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Positions of each pair of distinct polygons in gdf that intersect at all, as two aligned arrays, each pair once."""
    left, right = gdf.sindex.query(gdf.geometry, predicate='intersects')
    pairs = left < right
    return left[pairs], right[pairs]

def _shared_edges(gdf: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions of each pair of polygons in gdf whose boundaries share a line of positive length, as two aligned arrays, each pair once, along with the length of that line in the unit of gdf.crs."""
    left, right = _intersecting_pairs(gdf)
    boundaries = gdf.geometry.boundary.to_numpy()
    length = shapely.length(shapely.intersection(boundaries[left], boundaries[right]))
    shares_edge = length > 0
    return left[shares_edge], right[shares_edge], length[shares_edge]

def _polygon_neighbours(gdf: gpd.GeoDataFrame, point_adj: bool) -> dict[Hashable, set[Hashable]]:
    """Map each gdf row label to the set of other row labels whose polygons share an edge of positive length (or, with point_adj, touch at all), as found through the spatial index."""
    left, right = _intersecting_pairs(gdf)

    if not point_adj:
        # DE-9IM for 'nothing but isolated boundary points in common'; overlaps still count, so that an invalid coverage cannot split a patch
        geoms = gdf.geometry.to_numpy()
        shares_edge = ~shapely.relate_pattern(geoms[left], geoms[right], 'FF*F0****')
        left, right = left[shares_edge], right[shares_edge]

    neighbours = {label: set() for label in gdf.index}
    for a, b in zip(gdf.index[left], gdf.index[right]):
        neighbours[a].add(b)
        neighbours[b].add(a)
    return neighbours

def _patch_ids(gdf: gpd.GeoDataFrame, class_value: int | None, class_column: str, point_adj: bool) -> pd.Series:
    """Patch id of each polygon of class_value, or of every classified polygon when class_value is None, as a Series."""
    ids = patches(gdf, class_column, point_adj)
    keep = gdf[class_column].notna() if class_value is None else gdf[class_column] == class_value
    return ids[keep]

def _patch_perimeters_and_areas(gdf: gpd.GeoDataFrame, ids: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Perimeter and area of each patch in ids, the patch id of each polygon as _patch_ids returns it, as two Series indexed by patch id in the unit of gdf.crs. The perimeter is the summed perimeter of the patch's polygons less twice every edge shared between two of them, as such an edge lies inside the patch and is counted in the perimeter of both."""
    area = gdf.geometry.area[ids.index].groupby(ids).sum()
    perimeter = gdf.geometry.length[ids.index].groupby(ids).sum()

    patch_of = ids.reindex(gdf.index).fillna(-1).to_numpy(dtype=np.int64)
    left, right, length = _shared_edges(gdf)
    within = (patch_of[left] == patch_of[right]) & (patch_of[left] >= 0)
    interior = pd.Series(length[within]).groupby(patch_of[left][within]).sum()
    return perimeter - 2 * interior.reindex(perimeter.index, fill_value=0).to_numpy(), area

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

def _overlapping_pairs(geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of each pair of polygons whose interiors intersect (they overlap, or one contains the other), each pair once."""
    tree = shapely.STRtree(geoms)
    pairs = [tree.query(geoms, predicate=predicate) for predicate in ('overlaps', 'contains')]
    left, right = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])
    left, right = np.minimum(left, right), np.maximum(left, right)
    keep = left != right
    unique = np.unique(np.column_stack([left[keep], right[keep]]), axis=0)
    return unique[:, 0], unique[:, 1]

def _renode(geoms: np.ndarray, members: np.ndarray, rank: np.ndarray, grid_size: float) -> np.ndarray:
    """New geometries for the polygons geoms[members]: their boundaries are noded together on the precision grid and polygonised into faces that overlap nothing, and each face goes to the member of lowest rank among those containing it. Edges shared by members then match vertex for vertex. Faces inside no member (holes, gaps) are left out; a member that wins no face becomes None."""
    sub = geoms[members]
    lines = shapely.union_all(shapely.boundary(sub), grid_size=grid_size)
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
    faces = faces[shapely.area(faces) > 0]
    face_idx, member_idx = shapely.STRtree(sub).query(shapely.point_on_surface(faces), predicate='within')
    order = np.lexsort((rank[members][member_idx], face_idx))  # per face, the containing member of lowest rank first
    face_idx, member_idx = face_idx[order], member_idx[order]
    first = np.r_[True, face_idx[1:] != face_idx[:-1]] if len(face_idx) else np.zeros(0, dtype=bool)
    owner, owned = member_idx[first], faces[face_idx[first]]
    new = np.full(len(sub), None, dtype=object)
    order = np.argsort(owner, kind='stable')
    owner, owned = owner[order], owned[order]
    bounds = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1], True]) if len(owner) else np.zeros(1, dtype=np.int64)
    for start, stop in zip(bounds[:-1], bounds[1:]):
        new[owner[start]] = shapely.coverage_union_all(owned[start:stop])
    return new

def _repair_coverage(out: gpd.GeoDataFrame, grid_size: float, gap_width: float, class_column: str | None, priority, max_rounds: int) -> gpd.GeoDataFrame:
    """The body of validate_coverage(repair=True), see there."""
    out = out.explode(index_parts=False)
    out = out[out.geometry.geom_type == 'Polygon']
    geoms = out.geometry.to_numpy().copy()

    # rank 0 wins: the classes in priority in their order, then every other class; within one, the larger polygon, then the one listed first
    if priority is not None:
        if class_column is None:
            raise ValueError('A priority of classes needs the class_column they are read from.')
        order_of = {value: i for i, value in enumerate(priority)}
        class_rank = out[class_column].map(lambda v: order_of.get(v, len(order_of))).to_numpy()
    else:
        class_rank = np.zeros(len(out), dtype=np.int64)
    rank = np.empty(len(out), dtype=np.int64)
    rank[np.lexsort((np.arange(len(out)), -shapely.area(geoms), class_rank))] = np.arange(len(out))

    left, right = _overlapping_pairs(geoms)
    involved = np.unique(np.concatenate([left, right]))
    n_overlaps = len(left)
    for _ in range(max_rounds):
        if len(involved):
            geoms[involved] = _renode(geoms, involved, rank, grid_size)
        alive = np.flatnonzero(~shapely.is_missing(geoms) & ~shapely.is_empty(geoms))
        invalid = alive[~shapely.is_empty(shapely.coverage_invalid_edges(geoms[alive], gap_width=gap_width))]
        if len(invalid) == 0:
            break
        # the polygons on the other side of a mismatched edge, if not flagged themselves, are re-noded with it
        touching = shapely.STRtree(geoms[alive]).query(geoms[invalid], predicate='intersects')[1]
        involved = np.unique(np.concatenate([invalid, alive[touching]]))

    out = out.assign(geometry=geoms)
    out = out[~(out.geometry.isna() | out.geometry.is_empty)].explode(index_parts=False)
    out = out[out.geometry.geom_type == 'Polygon']
    if n_overlaps:
        warnings.warn(f'{n_overlaps} overlapping pairs of polygons were resolved' + (' by the class priority, then by area' if priority is not None else ' in favour of the larger polygon') + '.')
    return out.rename_axis('source_index').reset_index()

def validate_coverage(gdf: gpd.GeoDataFrame, grid_size: float = 1e-3, gap_width: float = 0.0, raise_on_invalid: bool = True, repair: bool = False, class_column: str | None = None, priority=None, max_rounds: int = 5) -> gpd.GeoDataFrame:
    """Snap a vector landscape to a common precision grid and check that it forms a valid polygonal coverage, optionally repairing it first.

    Every metric in this module derives adjacency from the polygon geometries themselves, so it assumes that neighbouring polygons share their edges exactly, without overlap. Floating point noise from reprojection or file round-trips breaks that assumption silently: a gap of 1e-12 m is enough for two polygons to stop touching. This function snaps every vertex to a grid of grid_size, drops polygons that are missing or collapse to empty in the process, and validates the result as a coverage, i.e. no overlaps and no edges that nearly but not exactly coincide. Call it once on a landscape before computing any metrics on it.

    Real land cover data rarely forms a clean coverage: polygons overlap where one feature lies over another (a road on a bridge over a river) or where digitising left slivers, and multipart polygons hold disconnected parts. With repair, multipart polygons are split into their parts, and every area covered by several polygons is given to exactly one of them: the one whose class comes first in priority (classes not listed rank after all listed ones), else the larger polygon, else the one listed first. Only the polygons involved are recomputed: their boundaries are noded together on the precision grid, so that edges they share match vertex for vertex. Where that adds a vertex to an edge shared with a polygon outside them, which the coverage check reports as a mismatched edge, the polygons on both sides are re-noded as well, for up to max_rounds rounds. Gaps are left as they are. As polygons may be split, the result has a new RangeIndex, and a 'source_index' column holding the index label of the polygon each part came from.

    Nothing is reprojected: every length and area in this module is taken in the units of the CRS of gdf, so gdf must already be in a metric CRS suited to the study area. A warning is issued if its CRS is missing or not in metres, but choosing a sensible CRS is left to the caller.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing the landscape polygons, in a metric CRS.
        grid_size (float): Precision grid in CRS units (metres) that all vertices are snapped to. Default: 1e-3
        gap_width (float): Gaps narrower than this many CRS units (metres) are reported as invalid, as they are most likely slivers rather than intentional empty space. 0 accepts every gap as empty space. Default: 0.0
        raise_on_invalid (bool): Whether an invalid coverage raises a ValueError instead of a warning. Default: True
        repair (bool): Whether to split multipart polygons and resolve overlaps and mismatched edges before validating. Default: False
        class_column (str): Name of the column holding the classes that priority refers to; needed with priority only. Default: None
        priority (sequence): Classes in order of precedence where polygons overlap, the first winning, e.g. roads before water so that bridges stay roads. Default: None, i.e. the larger polygon wins
        max_rounds (int): Largest number of rounds of re-noding with repair. Default: 5

    Returns:
        geopandas.GeoDataFrame: A snapped copy of gdf in the same CRS, keeping the original index of all polygons that remain; with repair, single-part polygons on a new RangeIndex with a 'source_index' column.
    """
    _warn_if_not_metric(gdf, 'grid_size, gap_width and all metrics')

    out = gdf.copy()
    out.geometry = out.geometry.set_precision(grid_size)

    collapsed = out.geometry.isna() | out.geometry.is_empty
    if collapsed.any():
        warnings.warn(f'{collapsed.sum()} polygons are missing or collapsed to empty at grid_size={grid_size} and were dropped.')
        out = out[~collapsed]

    if repair:
        out = _repair_coverage(out, grid_size, gap_width, class_column, priority, max_rounds)

    if not out.geometry.is_valid_coverage(gap_width=gap_width):
        invalid = (~out.geometry.invalid_coverage_edges(gap_width=gap_width).is_empty).sum()
        message = f'{invalid} of {len(out)} polygons have overlapping or misaligned edges (gap_width={gap_width}). Inspect them with gdf.geometry.invalid_coverage_edges().'
        if raise_on_invalid:
            raise ValueError(message)
        warnings.warn(message)

    return out

def edge_density(gdf: gpd.GeoDataFrame, class_column: str = 'class', count_boundary: bool = False) -> float:
    """Calculate the Edge Density (ED) of a vectorised landscape, in metres of edge per hectare of landscape.

    Edge is the boundary shared by two adjacent polygons of differing classes; the boundary between two polygons of the same class is interior to their patch and is not edge, however the landscape happens to be cut into polygons. Each shared boundary is measured as the length of the intersection of the two polygons' boundaries, so a partially shared side (a T-junction) contributes only the part actually shared, and polygons meeting at a single point contribute nothing. Adjacency depends on the precision of the polygon edges, as overlapping polygons are invalid in a landscape classification and gaps between polygons are treated as empty space (just like the outer boundary of the landscape); run the landscape through validate_coverage first. Lengths and areas are taken in the unit of gdf.crs, which must therefore be metric. Polygons whose class is NaN count as background: their edges are excluded, but their area still counts towards the landscape total, which is the summed area of all polygons, gaps excluded.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        count_boundary (bool): Whether the parts of a classified polygon's boundary that face out of the landscape, or into a gap within it, count as edge. Default: False

    Returns:
        float: ED, which is 0 when the landscape holds no edge at all and grows without limit as its classes become more finely interspersed.
    """
    _warn_if_not_metric(gdf, 'edge lengths and areas')
    classes = gdf[class_column].to_numpy()
    classified = gdf[class_column].notna().to_numpy()
    left, right, length = _shared_edges(gdf)

    unlike = classified[left] & classified[right] & (classes[left] != classes[right])
    edge_m = length[unlike].sum()

    if count_boundary:
        # whatever part of a classified polygon's boundary is shared with no other polygon, background or not, faces out of the landscape
        shared = np.bincount(left, length, len(gdf)) + np.bincount(right, length, len(gdf))
        edge_m += (gdf.geometry.length.to_numpy() - shared)[classified].sum()

    return float(edge_m / gdf.geometry.area.sum() * 10_000)

def mean_euclidean_nearest_neighbor_distance(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', point_adj: bool = False) -> float:
    """Calculate the Mean Euclidean Nearest-Neighbour Distance (ENN_MN) of a vectorised landscape, in metres.

    The nearest-neighbour distance of a patch is the shortest edge-to-edge distance from it to any other patch of the same class, as FRAGSTATS defines it, and ENN_MN is its unweighted mean over patches. Each patch is first merged from its polygons, so how the landscape happens to be cut into polygons does not matter. The grid modules measure edge to edge by default as well, between the outlines of the patches' cells, so that their results differ from these only by how the grid represents the landscape. Two patches of a class that touch only at a point, which are separate patches unless point_adj is given, are 0 apart. Distances are taken in the unit of gdf.crs, which must therefore be metric. Patches without another patch of their class have no nearest neighbour and are left out of the mean, as in FRAGSTATS. With class_value given only the patches of that class are averaged; otherwise every patch of every class is, each measured to the nearest patch of its own class. Polygons whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        float: ENN_MN in metres, which is small when the patches of each class lie close together and grows as they are spread further apart; NaN when no patch of the class has another patch of its class.
    """
    _warn_if_not_metric(gdf, 'nearest-neighbour distances')
    ids = _patch_ids(gdf, class_value, class_column, point_adj)
    if ids.empty:
        return float('nan')

    pids = ids.to_numpy(dtype=np.int64)
    patch_geoms = gpd.GeoDataFrame({'pid': pids}, geometry=gdf.geometry[ids.index].to_numpy(), crs=gdf.crs).dissolve('pid').geometry
    patch_class = gdf.loc[ids.index, class_column].groupby(pids).first()[patch_geoms.index]

    lines = _nearest_same_class(patch_geoms, patch_class)
    return float(lines.length.mean()) if len(lines) else float('nan')

def mean_patch_size(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', point_adj: bool = False) -> float:
    """Calculate the Mean Patch Size (MPS, FRAGSTATS AREA_MN) of a vectorised landscape, in hectares.

    A patch is a maximal set of polygons of one class that are connected through shared edges or, with point_adj, also through shared points (see patches). The area of a patch is the summed area of its polygons, which unlike on a grid differs from polygon to polygon, and MPS is the mean of those areas; how the landscape happens to be cut into polygons therefore does not matter, only how its classes are arranged. Areas are taken in the unit of gdf.crs, which must therefore be metric. With class_value given only the patches of that class are averaged; otherwise every patch of every class is. Polygons whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        float: MPS in hectares, which equals the mean polygon area when no two polygons of a class are adjacent and grows as patches coalesce; NaN when the landscape holds no patch of the class.
    """
    _warn_if_not_metric(gdf, 'patch areas')
    ids = _patch_ids(gdf, class_value, class_column, point_adj)
    if ids.empty:
        return float('nan')
    return float(gdf.geometry.area[ids.index].groupby(ids).sum().mean() / 10_000)

def mean_shape_index(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', point_adj: bool = False) -> float:
    """Calculate the Mean Shape Index (SHAPE_MN) of a vectorised landscape.

    The shape index of a patch is its perimeter divided by the smallest perimeter a patch of its area could have, so that the most compact patch scores 1 and increasingly convoluted ones score higher. On a grid that minimum is set by the most compact arrangement of cells (see hexlm and sqlm); free of a grid, it is the circle of the same area, whose perimeter is 2 * sqrt(pi * area). Values are therefore not directly comparable with those of the grid modules: a polygonal patch never quite reaches 1, a square scoring 2 / sqrt(pi), about 1.128. The perimeter of a patch is the summed perimeter of its polygons, less twice every edge shared between two polygons of that patch, so how the landscape happens to be cut into polygons does not matter; it includes the boundary of any holes, and sides facing out of the landscape or into a gap always count, unlike in edge_density, because a truncated perimeter could otherwise fall below the minimum and yield an index under 1. Lengths and areas are taken in the unit of gdf.crs, which must therefore be metric. SHAPE_MN is the unweighted mean over patches; with class_value given only the patches of that class are averaged, otherwise every patch of every class is. Polygons whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_value: The landscape class whose patches are averaged, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        float: SHAPE_MN, which approaches 1 when every patch is close to circular and grows without limit as patches become more elongated or convoluted; NaN when the landscape holds no patch of the class.
    """
    _warn_if_not_metric(gdf, 'patch perimeters and areas')
    ids = _patch_ids(gdf, class_value, class_column, point_adj)
    if ids.empty:
        return float('nan')
    perimeter, area = _patch_perimeters_and_areas(gdf, ids)
    return float((perimeter / (2 * np.sqrt(np.pi * area))).mean())

def patch_density(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', point_adj: bool = False) -> float:
    """Calculate the Patch Density (PD) of a vectorised landscape, in patches per 100 hectares.

    A patch is a maximal set of polygons of one class that are connected through shared edges or, with point_adj, also through shared points (see patches). PD is the number of patches divided by the landscape area, which is the summed area of all polygons, gaps excluded, as in edge_density; it is taken in the unit of gdf.crs, which must therefore be metric. As patches are counted rather than polygons, how the landscape happens to be cut into polygons does not matter, only how its classes are arranged. With class_value given only the patches of that class are counted, still over the whole landscape area as in FRAGSTATS; otherwise every patch of every class is. Polygons whose class is NaN count as background: they form no patches, but their area still counts towards the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_value: The landscape class whose patches are counted, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        float: PD, which is 0 when the landscape holds no patch of the class and is largest when no two polygons of the class are adjacent.
    """
    _warn_if_not_metric(gdf, 'landscape areas')
    ids = _patch_ids(gdf, class_value, class_column, point_adj)
    return float(ids.nunique() / gdf.geometry.area.sum() * 1_000_000)

def patches(gdf: gpd.GeoDataFrame, class_column: str = 'class', point_adj: bool = False) -> pd.Series:
    """Label the patches of a vectorised landscape.

    A patch is a maximal set of polygons of one class that are connected through adjacency, i.e. a connected component of the graph whose edges join neighbouring polygons of the same class. Adjacency is taken from the geometries themselves, so the landscape must form a clean coverage in which neighbours share their edges exactly; run it through validate_coverage first, as a sliver of a gap splits a patch just as a real one does. By default two polygons neighbour each other only when they share an edge of positive length, the vector counterpart of rook adjacency; with point_adj, polygons meeting at a single vertex do too, the counterpart of queen adjacency (sqlm's eight_adj). As on a square grid, this choice can change the patch count drastically. Each row is treated as one indivisible unit, so a MultiPolygon is a single patch member even when its parts are not connected; explode such rows beforehand (gdf.explode()) if their parts should be labelled separately. Patch ids are arbitrary consecutive integers from 0. Polygons whose class is NaN count as background and are left unlabelled.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        pandas.Series: The patch id of each polygon, aligned to gdf.index, of nullable integer dtype with <NA> for background polygons. Assign it to a column to inspect the patches on a map.
    """
    classes = gdf.loc[gdf[class_column].notna(), class_column].to_dict()

    multipart = (gdf.geometry.count_geometries() > 1) & gdf[class_column].notna()
    if multipart.any():
        warnings.warn(f'{multipart.sum()} classified rows hold multipart geometries, whose parts all share one patch id whether or not they are connected. Explode gdf first to label them separately.')

    neighbours = _polygon_neighbours(gdf, point_adj)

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

def perimeter_area_fractal_dimension(gdf: gpd.GeoDataFrame, class_value: int | None = None, class_column: str = 'class', min_patches: int = 10, point_adj: bool = False) -> float:
    """Calculate the perimeter-area fractal dimension of the patches of a vectorised landscape (or a class within it), mirroring the PAFRAC metric in FRAGSTATS.

    PAFRAC is 2 divided by the slope of the least-squares line obtained by regressing the natural logarithm of patch area on the natural logarithm of patch perimeter across patches, area being the dependent variable as in FRAGSTATS. Compact shapes, whose area grows with the square of their perimeter, give a slope of 2 and thus a PAFRAC of 1; shapes so convoluted that their area grows only in proportion to their perimeter give a slope of 1 and a PAFRAC of 2. Perimeter and area are those of mean_shape_index, so how the landscape happens to be cut into polygons does not matter; the perimeter includes the boundary of any holes, and sides facing out of the landscape or into a gap always count. Unlike on a grid, patches are free to take any perimeter for their area, so there are no lattice effects to speak of. The unit of length cancels out, as it only shifts the intercept of the line on the log scale and leaves its slope unchanged, but lengths and areas are taken in gdf.crs, which should therefore be an equal-area or at least a metric one suited to the study area. With class_value given only the patches of that class enter the regression; otherwise every patch of every class does. Polygons whose class is NaN count as background and form no patches.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons, with adjacent patches sharing an exact polygon edge without gaps.
        class_value: The landscape class whose patches enter the regression, as it appears in class_column, or None for all classes. Default: None
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'
        min_patches (int): Fewest patches the regression is fitted to; with fewer, the result is NaN. FRAGSTATS uses 10. Default: 10
        point_adj (bool): Whether polygons touching at a single point count as adjacent (queen adjacency) rather than only those sharing an edge (rook adjacency). Default: False

    Returns:
        float: PAFRAC, which approaches 1 for patches of simple, compact shape and 2 for highly convoluted ones; NaN when there are fewer than min_patches patches of the class, or when every patch has the same perimeter, which leaves the slope undefined.
    """
    _warn_if_not_metric(gdf, 'patch perimeters and areas')
    ids = _patch_ids(gdf, class_value, class_column, point_adj)
    if ids.nunique() < max(min_patches, 1):
        return float('nan')
    perimeter, area = _patch_perimeters_and_areas(gdf, ids)

    ln_perimeter, ln_area = np.log(perimeter.to_numpy()), np.log(area.to_numpy())
    # perimeters are measured, not counted, so congruent patches may differ by rounding alone; the slope through such noise is meaningless
    if np.ptp(ln_perimeter) < 1e-9:
        return float('nan')

    slope = np.polyfit(ln_perimeter, ln_area, 1)[0]
    return float(2 / slope)

def proportion(gdf: gpd.GeoDataFrame, class_value: int, class_column: str = 'class') -> float:
    """Calculate the Proportion of Landscape (PLAND) held by one class of a vectorised landscape.

    PLAND is the summed area of the polygons whose class is the given one, divided by the summed area of all classified polygons in the landscape. It is reported as a fraction rather than a percentage, so that it composes directly with the other proportional metrics here. Unlike on a grid, where the class of a cell is only the one most dominant within it, a polygon holds its class over all of its area, so PLAND is exact rather than an approximation that improves with resolution; but as polygons vary in size, it is weighted by area rather than taken from polygon counts. The unit of area cancels out, but areas are taken in gdf.crs, which should therefore be an equal-area or at least a metric one suited to the study area. Polygons whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons.
        class_value: The landscape class whose proportion is wanted, as it appears in class_column.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'

    Returns:
        float: PLAND, which is 0 when the class is absent from the landscape and 1 when every classified polygon holds it.
    """
    _warn_if_not_metric(gdf, 'class areas')
    classified = gdf[gdf[class_column].notna()]
    area = classified.geometry.area
    return float(area[classified[class_column] == class_value].sum() / area.sum())

def shannon_diversity_index(gdf: gpd.GeoDataFrame, class_column: str = 'class') -> float:
    """Calculate Shannon's Diversity Index (SHDI) of a vectorised landscape.

    SHDI is minus the sum, across all classes, of the proportional abundance of each class multiplied by the natural logarithm of that proportion. Proportions are weighted by area rather than taken from polygon counts, as polygons vary in size; they are those of proportion, so the unit of area cancels out, but gdf.crs should still be an equal-area or at least a metric one suited to the study area. Polygons whose class is NaN count as background and are excluded from the landscape total.

    Args:
        gdf (geopandas.GeoDataFrame): The classified GeoDataFrame containing non-overlapping polygons.
        class_column (str): Name of the GeoDataFrame column containing the landscape class of each polygon. Default: 'class'

    Returns:
        float: SHDI, which is 0 when the landscape holds a single class and grows without limit as classes become more numerous and their areas more evenly distributed.
    """
    _warn_if_not_metric(gdf, 'class areas')
    areas = gdf.geometry.area.groupby(gdf[class_column]).sum()
    proportions = areas[areas > 0] / areas.sum()
    return float(-(proportions * np.log(proportions)).sum())