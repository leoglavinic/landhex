"""
Array kernels shared by the grid modules (hexulm, hexlm, squlm, sqlm): patch labelling and counting over neighbour tables, nearest patches of a class, geodesic cell measures, majority classification of cells against classified polygons, and chunked GeoParquet output.

A neighbour table is an (N, k) int32 array of row positions, -1 where a neighbour is absent. Class codes are int32 positions into the sorted unique classes (as pd.factorize gives them), -1 for background. The numba kernels do no bounds checks, so a table pointing outside its arrays crashes the interpreter.
"""

import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd
import pyproj
import shapely

GEOD = pyproj.Geod(a=6371007.181, b=6371007.181)  # WGS84 authalic sphere, the surface IGEO7 is equal-area on
N_THREADS = max(1, min(8, os.cpu_count() or 1))



# ======== PATCHES AND COUNTS ========

@nb.njit(cache=True)
def label_patches(codes: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """Patch id of each cell, -1 where codes < 0, by the same breadth-first search as the patches() functions: seeds in row order, ids counted from 0."""
    n = codes.shape[0]
    pid = np.full(n, -1, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    n_patches = 0
    for seed in range(n):
        if codes[seed] < 0 or pid[seed] >= 0:
            continue
        pid[seed] = n_patches
        head, tail = 0, 1
        queue[0] = seed
        while head < tail:
            i = queue[head]
            head += 1
            for k in range(nbr.shape[1]):
                j = nbr[i, k]
                if j >= 0 and pid[j] < 0 and codes[j] == codes[i]:
                    pid[j] = n_patches
                    queue[tail] = j
                    tail += 1
        n_patches += 1
    return pid

def same_patch_sides(pid: np.ndarray, side_nbr: np.ndarray) -> np.ndarray:
    """Number of sides of each cell across which lies a cell of the same patch (meaningful for labelled cells only)."""
    valid = side_nbr >= 0
    return (valid & (pid[np.where(valid, side_nbr, 0)] == pid[:, None])).sum(axis=1)

def patch_cells_and_sides(pid: np.ndarray, side_nbr: np.ndarray, n_sides: np.ndarray | int, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number of cells and of perimeter sides of each patch with a cell in keep (a boolean mask of labelled cells), in ascending patch id, i.e. in order of each patch's first cell."""
    n_patches = int(pid.max()) + 1 if len(pid) else 0
    boundary = (n_sides - same_patch_sides(pid, side_nbr))[keep]
    n_cells = np.bincount(pid[keep], minlength=n_patches)
    n_boundary = np.bincount(pid[keep], weights=boundary, minlength=n_patches).astype(np.int64)
    present = n_cells > 0
    return n_cells[present], n_boundary[present]

def isqrt(x: np.ndarray) -> np.ndarray:
    """Element-wise math.isqrt of a non-negative int64 array."""
    s = np.floor(np.sqrt(x.astype(np.float64))).astype(np.int64)
    s -= s * s > x
    s += (s + 1) * (s + 1) <= x
    return s

def unlike_sides(codes: np.ndarray, side_nbr: np.ndarray) -> np.ndarray:
    """Number of sides of each classified cell across which lies a classified cell of another class (0 for background cells)."""
    valid = (side_nbr >= 0) & (codes >= 0)[:, None]
    other = codes[np.where(side_nbr >= 0, side_nbr, 0)]
    return (valid & (other >= 0) & (other != codes[:, None])).sum(axis=1)

def like_adjacencies(codes: np.ndarray, nbr: np.ndarray, cells: np.ndarray) -> tuple[int, int]:
    """Like and total adjacencies between classified cells, counted from the cells in the boolean mask cells (classified ones only)."""
    present = nbr >= 0
    other = codes[np.where(present, nbr, 0)]
    valid = present & (other >= 0) & (cells & (codes >= 0))[:, None]
    return int((valid & (other == codes[:, None])).sum()), int(valid.sum())



# ======== NEAREST PATCH OF A CLASS ========

def _kdtree(points):
    from scipy.spatial import cKDTree
    return cKDTree(points)

def nearest_other_patch(geoms: np.ndarray, centres: np.ndarray, radius: float, pid: np.ndarray, code: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every patch with another patch of its class, its id and the positions (into geoms) of its closest pair of geometries, one in it and one in the nearest other patch of its class.

    geoms are the cells (polygons or points) a patch's distance is measured between, centres a point inside each and radius a bound on the distance of any point of a geometry from its centre. The cells may be restricted to the ones on the outlines of the patches, as the closest points of two disjoint patches always lie there. Among equally close pairs, the one whose first geometry comes first wins.
    """
    out_p, out_a, out_b = [], [], []
    for value in np.unique(code):
        members = np.flatnonzero(code == value)
        patch_ids, local = np.unique(pid[members], return_inverse=True)
        if len(patch_ids) < 2:
            continue
        pts = centres[members]

        # nearest centre in another patch: any two patches differ in some bit of their local number
        d_best = np.full(len(members), np.inf)
        j_best = np.full(len(members), -1, dtype=np.int64)
        for bit in range(int(len(patch_ids) - 1).bit_length()):
            side = (local >> bit) & 1
            for s in (0, 1):
                query, target = np.flatnonzero(side == s), np.flatnonzero(side != s)
                if len(query) == 0 or len(target) == 0:
                    continue
                d, j = _kdtree(pts[target]).query(pts[query], k=1, workers=-1)
                better = d < d_best[query]
                d_best[query[better]] = d[better]
                j_best[query[better]] = target[j[better]]

        # that pair bounds each patch's distance from above, so its true closest pair has centres no further apart than the bound plus two radii
        upper = np.full(len(patch_ids), np.inf)
        np.minimum.at(upper, local, shapely.distance(geoms[members], geoms[members[j_best]]))
        reach = upper[local] + 2 * radius
        reach = reach * (1 + 1e-9) + 1e-9 * (radius + 1)  # slack for the rounding of the tree's distances against shapely's; extra pairs do no harm
        cand = np.flatnonzero(d_best <= reach)
        hits = _kdtree(pts).query_ball_point(pts[cand], reach[cand], workers=-1, return_sorted=True)
        lengths = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        a = np.repeat(cand, lengths)
        b = np.fromiter((x for h in hits for x in h), dtype=np.int64, count=int(lengths.sum()))
        other = local[a] != local[b]
        a, b = a[other], b[other]
        dist = shapely.distance(geoms[members[a]], geoms[members[b]])
        order = np.lexsort((b, a, dist, local[a]))
        a, b, grp = a[order], b[order], local[a][order]
        first = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
        out_p.append(patch_ids[grp[first]])
        out_a.append(members[a[first]])
        out_b.append(members[b[first]])
    if not out_p:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    return np.concatenate(out_p), np.concatenate(out_a), np.concatenate(out_b)

def ordered_by_class_first_patch(pids: np.ndarray, pcodes: np.ndarray) -> np.ndarray:
    """Positions that sort (pid, class) pairs by class, classes in order of their smallest pid, then by pid: the order in which the grid modules have always averaged per-patch nearest-neighbour distances."""
    if len(pids) == 0:
        return np.empty(0, dtype=np.int64)
    by_pid = np.argsort(pids, kind='stable')
    _, first = np.unique(pcodes[by_pid], return_index=True)
    rank = np.zeros(int(pcodes.max()) + 1, dtype=np.int64)
    rank[pcodes[by_pid][np.sort(first)]] = np.arange(len(first))
    return np.lexsort((pids, rank[pcodes]))



# ======== GEODESIC MEASURES ========

def ring_vertices(rings_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre (mean of the vertices, closing vertex excluded) and largest centre-to-vertex distance of each closed ring in an (N, k, 2) array."""
    vertices = rings_xy[:, :-1]
    centre = vertices.mean(axis=1)
    radius = np.sqrt(((vertices - centre[:, None]) ** 2).sum(axis=2)).max(axis=1) if len(vertices) else np.zeros(0)
    return centre, radius

def exterior_coords(geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices of the exterior rings of polygons one after another, with the (N + 1) offsets where each ring starts."""
    rings = shapely.get_exterior_ring(geoms)
    offsets = np.zeros(len(rings) + 1, dtype=np.int64)
    np.cumsum(shapely.get_num_coordinates(rings), out=offsets[1:])
    return shapely.get_coordinates(rings), offsets

def polygon_centres(geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre (mean of the exterior vertices, closing vertex excluded) and largest centre-to-vertex distance of each polygon."""
    coords, offsets = exterior_coords(geoms)
    n = np.diff(offsets)
    ring = np.repeat(np.arange(len(n)), n)
    closing = np.zeros(len(coords), dtype=bool)
    closing[offsets[1:] - 1] = True
    open_ = ~closing
    centre = np.column_stack([np.bincount(ring[open_], weights=coords[open_, k], minlength=len(n)) for k in (0, 1)]) / np.maximum(n - 1, 1)[:, None]
    radius = np.zeros(len(n))
    np.maximum.at(radius, ring, np.sqrt(((coords - centre[ring]) ** 2).sum(axis=1)))
    return centre, radius

def geodesic_sides_chunked(rings: np.ndarray, chunk: int = 100_000) -> tuple[float, np.ndarray]:
    """geodesic_sides for an (N, k, 2) array of closed rings, chunk rings at a time to bound memory, the chunks on N_THREADS threads (pyproj releases the GIL); the chunks' areas are added in order, so the result does not depend on the threads."""
    n, k = rings.shape[:2]
    side_m = np.empty(n)
    starts = range(0, n, chunk)

    def one(start):
        part = rings[start:start + chunk]
        area, side_m[start:start + len(part)] = geodesic_sides(part.reshape(-1, 2), np.arange(len(part) + 1) * k)
        return area

    with ThreadPoolExecutor(N_THREADS) as ex:
        areas = list(ex.map(one, starts))
    return float(sum(areas)), side_m

def geodesic_sides(coords: np.ndarray, offsets: np.ndarray) -> tuple[float, np.ndarray]:
    """Total geodesic area (m²) of closed rings in longitude/latitude, and the mean geodesic side length (m) of each, on the WGS84 authalic sphere.

    coords holds the vertices of all rings one after another, offsets (N + 1) where each ring starts. Side lengths are great-circle distances; areas follow the spherical excess of each edge as GeographicLib computes it on a sphere, which agrees with Geod.geometry_area_perimeter to about 1e-12.
    """
    n_vertices = np.diff(offsets)
    start = np.ones(len(coords), dtype=bool)
    start[offsets[1:] - 1] = False  # the closing vertex starts no side
    i = np.flatnonzero(start)
    lon1, lat1, lon2, lat2 = coords[i, 0], coords[i, 1], coords[i + 1, 0], coords[i + 1, 1]
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    omg = np.radians(lon2 - lon1)  # differences in degrees first, where they are exact
    sb1, cb1, sb2, cb2 = np.sin(np.radians(lat1)), np.cos(np.radians(lat1)), np.sin(np.radians(lat2)), np.cos(np.radians(lat2))
    excess = 2 * np.arctan2(np.sin(omg) * (sb1 * (1 + cb2) + sb2 * (1 + cb1)), (1 + np.cos(omg)) * (sb1 * sb2 + (1 + cb1) * (1 + cb2)))
    side_start = offsets[:-1] - np.arange(len(offsets) - 1)  # where each ring's sides start among the sides
    n_sides = n_vertices - 1
    nonempty = n_sides > 0
    perimeter = np.zeros(len(n_sides))
    ring_excess = np.zeros(len(n_sides))
    if nonempty.any():
        perimeter[nonempty] = np.add.reduceat(dist, side_start[nonempty])
        ring_excess[nonempty] = np.add.reduceat(excess, side_start[nonempty])
    side_m = np.divide(perimeter, n_sides, out=np.zeros(len(n_sides)), where=nonempty)
    return float((np.abs(ring_excess) * GEOD.a ** 2).sum()), side_m

def spherical_centroids(rings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitudes and latitudes (degrees) of the normalised mean of the unit vectors of the vertices of each closed ring in an (N, k, 2) array, the closing vertex excluded."""
    lon, lat = np.radians(rings[:, :-1, 0]), np.radians(rings[:, :-1, 1])
    x, y, z = (np.cos(lat) * np.cos(lon)).mean(axis=1), (np.cos(lat) * np.sin(lon)).mean(axis=1), np.sin(lat).mean(axis=1)
    hypot = np.fromiter(map(math.hypot, x.tolist(), y.tolist()), dtype=np.float64, count=len(x))  # math.hypot, as np.hypot differs in the last bit
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, hypot))



# ======== MAJORITY CLASSIFICATION ========

def subdivide(geoms: np.ndarray, codes: np.ndarray, max_vertices: int = 64, max_depth: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Cut polygons with more than max_vertices vertices into pieces by recursive bisection of their bounding boxes, keeping the code of each piece's polygon."""
    geoms, codes = np.asarray(geoms, dtype=object), np.asarray(codes)
    done_g, done_c = [], []
    for _ in range(max_depth):
        big = shapely.get_num_coordinates(geoms) > max_vertices
        done_g.append(geoms[~big])
        done_c.append(codes[~big])
        geoms, codes = geoms[big], codes[big]
        if len(geoms) == 0:
            break
        b = shapely.bounds(geoms)
        wide = (b[:, 2] - b[:, 0]) >= (b[:, 3] - b[:, 1])
        midx, midy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        lo = shapely.box(b[:, 0], b[:, 1], np.where(wide, midx, b[:, 2]), np.where(wide, b[:, 3], midy))
        hi = shapely.box(np.where(wide, midx, b[:, 0]), np.where(wide, b[:, 1], midy), b[:, 2], b[:, 3])
        halves = np.concatenate([shapely.intersection(geoms, lo), shapely.intersection(geoms, hi)])
        parts, idx = shapely.get_parts(halves, return_index=True)
        keep = shapely.get_type_id(parts) == 3  # polygons only
        geoms, codes = parts[keep], np.concatenate([codes, codes])[idx[keep]]
    else:
        done_g.append(geoms)
        done_c.append(codes)
    return np.concatenate(done_g), np.concatenate(done_c)

def _polygonal(geoms: np.ndarray) -> np.ndarray:
    """geoms with invalid ones repaired by make_valid and reduced to their polygonal parts, as gpd.overlay prepares its input."""
    invalid = ~shapely.is_valid(geoms)
    if not invalid.any():
        return geoms
    geoms = geoms.copy()
    fixed = shapely.make_valid(geoms[invalid])
    parts, idx = shapely.get_parts(fixed, return_index=True)
    poly = shapely.get_type_id(parts) == 3
    out = np.full(len(fixed), None, dtype=object)
    for i in np.unique(idx[poly]):
        mine = parts[poly & (idx == i)]
        out[i] = mine[0] if len(mine) == 1 else shapely.multipolygons(mine)
    geoms[invalid] = out
    return geoms

class MajorityClassifier:
    """Majority class of cells against a set of classified polygons, prepared once and applied to cells in chunks.

    A cell whose bounding box meets no polygon boundary lies within one polygon, or outside all, and takes the class under its centre on a raster of the polygons; this is tested on a raster of the boundaries, widened by a pixel, through a summed-area table, and errs only towards treating cells as mixed. The other cells are intersected exactly with the polygons, which are cut into pieces of few vertices so that the intersections stay cheap, and take the class covering most of their area, summed per class; ties go to the class that sorts first, and unclassified polygons compete as the last class. Where the two largest class areas of a cell are within 1e-9 of the cell's area of each other, cutting may have changed the outcome by rounding, so such cells are passed back to be decided against the uncut polygons.

    Args:
        geoms: The polygons, in the CRS of the cells.
        codes: Their class codes, int, 0 to n_codes - 1, the unclassified ones as n_codes - 1.
        n_codes: Number of codes.
        extent: (minx, miny, maxx, maxy) that every cell lies within.
        pixel: Pixel size of the rasters, about half a cell's width; enlarged if the rasters would exceed max_pixels.
    """
    def __init__(self, geoms: np.ndarray, codes: np.ndarray, n_codes: int, extent, pixel: float, max_vertices: int = 64, n_threads: int = N_THREADS, max_pixels: int = 60_000_000):
        self.n_codes = n_codes
        self.n_threads = n_threads
        self.geoms, self.codes = geoms, codes
        self.raster = None
        try:
            import rasterio.features
            import rasterio.transform
            from scipy import ndimage
        except ImportError:
            rasterio = None
        if rasterio is not None and len(geoms):
            width, height = extent[2] - extent[0], extent[3] - extent[1]
            pixel = max(pixel, math.sqrt(max(width, pixel) * max(height, pixel) / max_pixels))
            self.pixel = pixel
            self.ox, self.oy = extent[0] - 2.37 * pixel, extent[3] + 2.37 * pixel  # keeps round-number edges off pixel borders
            W = int(math.ceil((extent[2] - self.ox) / pixel)) + 3
            H = int(math.ceil((self.oy - extent[1]) / pixel)) + 3
            transform = rasterio.transform.from_origin(self.ox, self.oy, pixel, pixel)
            dtype, self.nodata = ('uint8', 255) if n_codes < 255 else ('int32', -1)
            order = np.argsort(-codes, kind='stable')  # burnt last, the lowest class wins where polygons overlap, as it wins ties
            self.raster = rasterio.features.rasterize(zip(geoms[order], codes[order].tolist()), out_shape=(H, W), transform=transform, fill=self.nodata, all_touched=False, dtype=dtype)
            edges = rasterio.features.rasterize(((g, 1) for g in shapely.boundary(geoms)), out_shape=(H, W), transform=transform, fill=0, all_touched=True, dtype='uint8')
            edges = ndimage.maximum_filter(edges, size=3)
            self.S = np.zeros((H + 1, W + 1), dtype=np.int32)
            np.cumsum(edges, axis=0, dtype=np.int32, out=self.S[1:, 1:])
            np.cumsum(self.S[1:, 1:], axis=1, out=self.S[1:, 1:])
            del edges
        self.pieces, self.pcodes = subdivide(geoms, codes, max_vertices)
        self.tree = shapely.STRtree(self.pieces)

    def _areas(self, cells, ci, pi):
        if self.n_threads > 1 and len(ci) > 20000:
            chunks = np.array_split(np.arange(len(ci)), self.n_threads * 4)
            with ThreadPoolExecutor(self.n_threads) as ex:
                return np.concatenate(list(ex.map(lambda s: shapely.area(shapely.intersection(cells[ci[s]], self.pieces[pi[s]])), chunks)))
        return shapely.area(shapely.intersection(cells[ci], self.pieces[pi]))

    def classify(self, bounds: np.ndarray, cells_for) -> tuple[np.ndarray, np.ndarray]:
        """Class codes of cells given by their (n, 4) bounds and a function returning the polygons of the cells at given positions; -1 where no polygon overlaps a cell. Also returns the positions of the cells whose outcome is too close to call here, see the class."""
        n = len(bounds)
        result = np.full(n, -1, dtype=np.int32)
        if self.raster is not None:
            p, ox, oy, S = self.pixel, self.ox, self.oy, self.S
            xmin, ymin, xmax, ymax = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
            c0, c1 = np.floor((xmin - ox) / p).astype(np.int64), np.floor((xmax - ox) / p).astype(np.int64)
            r0, r1 = np.floor((oy - ymax) / p).astype(np.int64), np.floor((oy - ymin) / p).astype(np.int64)
            pure = (S[r1 + 1, c1 + 1] - S[r0, c1 + 1] - S[r1 + 1, c0] + S[r0, c0]) == 0
            centre = self.raster[np.floor((oy - (ymin + ymax) / 2) / p).astype(np.int64), np.floor(((xmin + xmax) / 2 - ox) / p).astype(np.int64)].astype(np.int32)
            centre[centre == self.nodata] = -1
            result[pure] = centre[pure]
            idx = np.flatnonzero(~pure)
        else:
            idx = np.arange(n)
        if len(idx) == 0:
            return result, idx[:0]
        cells = np.asarray(cells_for(idx), dtype=object)
        ci, pi = self.tree.query(cells, predicate='intersects')
        area = self._areas(cells, ci, pi)
        table = np.bincount(ci * self.n_codes + self.pcodes[pi], weights=area, minlength=len(idx) * self.n_codes).reshape(len(idx), self.n_codes)
        best = table.argmax(axis=1).astype(np.int32)  # first maximum = lowest class
        top2 = -np.partition(-table, 1, axis=1)[:, :2] if self.n_codes > 1 else np.c_[table, np.zeros(len(idx))]
        close = (top2[:, 0] - top2[:, 1] <= 1e-9 * shapely.area(cells)) & np.isin(np.arange(len(idx)), ci)
        best[table.max(axis=1) <= 0] = -1
        result[idx] = best
        return result, idx[close]

def prepare_polygons(polygons, class_column: str) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Geometries (empty ones dropped, invalid ones repaired), class codes (unclassified as the last code) and sorted unique classes of classified polygons."""
    codes, uniques = factorize_classes(polygons[class_column])
    codes = np.where(codes < 0, len(uniques), codes).astype(np.int32)
    geoms = polygons.geometry.to_numpy()
    ok = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    geoms, codes = _polygonal(geoms[ok]), codes[ok]
    ok = ~shapely.is_missing(geoms)
    return geoms[ok], codes[ok], uniques

def overlay_majority(cells: np.ndarray, crs, polygons, class_column: str) -> pd.Series:
    """Majority class of each of cells by gpd.overlay, as _assign_majority computed it before MajorityClassifier, on a RangeIndex."""
    import geopandas as gpd
    grid = gpd.GeoDataFrame({'_cell': np.arange(len(cells))}, geometry=cells, crs=crs)
    pieces = gpd.overlay(grid, polygons[[class_column, polygons.geometry.name]], how='intersection', keep_geom_type=True)
    pieces['_area'] = pieces.area
    area = pieces.groupby(['_cell', class_column], dropna=False)['_area'].sum().reset_index()
    majority = area.loc[area.groupby('_cell')['_area'].idxmax()]
    return pd.Series(majority[class_column].to_numpy(), index=majority['_cell'].to_numpy()).reindex(pd.RangeIndex(len(cells)))

def resolve_close(codes: np.ndarray, positions: np.ndarray, cells: np.ndarray, crs, polygons, class_column: str, uniques: pd.Index) -> None:
    """Decide the cells at positions, whose two largest class areas were too close to call after cutting the polygons, against the uncut polygons by gpd.overlay; writes their codes (-1 for no class) into codes."""
    if len(positions) == 0:
        return
    values = overlay_majority(cells, crs, polygons, class_column)
    found = uniques.get_indexer(values.to_numpy()) if len(uniques) else np.full(len(values), -1)
    codes[positions] = np.where(values.notna().to_numpy(), found, -1)

def assign_majority(grid, polygons, class_column: str) -> pd.Series:
    """The body of hexulm._assign_majority and squlm._assign_majority, see there; computed with MajorityClassifier rather than gpd.overlay, with the same result."""
    cells = grid.geometry.to_numpy()
    geoms, pcodes, uniques = prepare_polygons(polygons, class_column)
    n_codes = len(uniques) + 1
    codes = np.full(len(cells), -1, dtype=np.int32)
    bounds = shapely.bounds(cells)
    usable = np.flatnonzero(~np.isnan(bounds).any(axis=1))
    if len(usable) and len(geoms):
        b = bounds[usable]
        extent = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
        near = np.sort(shapely.STRtree(geoms).query(shapely.box(*extent)))
        size = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        pixel = float(np.median(size)) / 2 if np.median(size) > 0 else max(extent[2] - extent[0], extent[3] - extent[1], 1.0) / 1000
        classifier = MajorityClassifier(geoms[near], pcodes[near], n_codes, extent, pixel)
        found, close = classifier.classify(b, lambda idx: cells[usable[idx]])
        found[found == n_codes - 1] = -1  # unclassified polygons won
        codes[usable] = found
        resolve_close(codes, usable[close], cells[usable[close]], grid.crs, polygons, class_column, uniques)
    return majority_series(codes, uniques, grid.index, polygons[class_column].dtype)



# ======== GEOPARQUET ========

WKB_POLYGON = lambda k: np.dtype([('order', 'u1'), ('type', '<u4'), ('rings', '<u4'), ('points', '<u4'), ('xy', '<f8', (k, 2))])  # noqa: E731

def geoparquet_schema(template, n_rows: int, bbox):
    """The schema, with 'geo' and 'pandas' metadata, that GeoDataFrame.to_parquet() writes for a frame like template (one row, RangeIndex) with n_rows rows within bbox."""
    import pyarrow.parquet as pq
    buf = io.BytesIO()
    template.to_parquet(buf)
    buf.seek(0)
    schema = pq.read_schema(buf)
    meta = dict(schema.metadata)
    geo, pandas_meta = json.loads(meta[b'geo']), json.loads(meta[b'pandas'])
    geo['columns'][geo['primary_column']]['bbox'] = [float(v) for v in bbox]
    pandas_meta['index_columns'][0]['stop'] = int(n_rows)  # a RangeIndex from 0
    meta[b'geo'], meta[b'pandas'] = json.dumps(geo).encode(), json.dumps(pandas_meta).encode()
    return schema.with_metadata(meta)

def wkb_polygons(rings: np.ndarray, large: bool = False):
    """Arrow binary array of ISO WKB polygons from an (n, k, 2) array of closed rings, byte-identical to shapely.to_wkb(flavor='iso')."""
    import pyarrow as pa
    n, k = rings.shape[:2]
    rec = np.zeros(n, dtype=WKB_POLYGON(k))
    rec['order'], rec['type'], rec['rings'], rec['points'], rec['xy'] = 1, 3, 1, k, rings
    offsets = np.arange(n + 1, dtype=np.int64 if large else np.int32) * rec.dtype.itemsize
    return pa.Array.from_buffers(pa.large_binary() if large else pa.binary(), n, [None, pa.py_buffer(offsets), pa.py_buffer(rec.tobytes())])

def fixed_strings(values: np.ndarray, large: bool = False):
    """Arrow string array from a numpy array of fixed-width bytes, all of the same length."""
    import pyarrow as pa
    n, width = len(values), values.dtype.itemsize
    offsets = np.arange(n + 1, dtype=np.int64 if large else np.int32) * width
    return pa.Array.from_buffers(pa.large_string() if large else pa.string(), n, [None, pa.py_buffer(offsets), pa.py_buffer(np.ascontiguousarray(values).tobytes())])

def class_array(codes: np.ndarray, uniques: pd.Index, arrow_type):
    """Arrow array of the class of each cell, null where codes < 0."""
    import pyarrow as pa
    values = np.asarray(uniques)[np.where(codes >= 0, codes, 0)] if len(uniques) else np.zeros(len(codes))
    return pa.array(values, type=arrow_type, mask=codes < 0, from_pandas=True)

def write_geoparquet(path, schema, n_rows: int, columns_for, chunk: int = 1 << 20) -> None:
    """Write n_rows rows in row groups of chunk rows, columns_for(start, stop) giving the arrow arrays of each in schema order."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    with pq.ParquetWriter(path, schema, compression='snappy') as writer:
        for start in range(0, max(n_rows, 1), chunk):
            stop = min(start + chunk, n_rows)
            if stop <= start:
                break
            writer.write_table(pa.Table.from_arrays(columns_for(start, stop), schema=schema))



# ======== COMPACT GRIDS ========

class CompactGrid:
    """Base of the compact grids of hexulm and squlm: class codes into uniques (-1 for no class) and a cache for the arrays the metric modules derive from the grid.

    Supports len(), grid[class_column] (a Series of the classes, nullable integer for integer classes) and the metric functions of hexlm and sqlm, which accept it in place of a GeoDataFrame.
    """
    def __init__(self, codes: np.ndarray, uniques: pd.Index, class_column: str):
        self.codes = np.ascontiguousarray(codes, dtype=np.int32)
        self.uniques = pd.Index(uniques)
        self.class_column = class_column
        self._cache = {}

    def __len__(self) -> int:
        return len(self.codes)

    def _columns(self) -> list[str]:
        return [self.class_column]

    @property
    def columns(self) -> pd.Index:
        return pd.Index(self._columns())

    def classes(self) -> pd.Series:
        """The class of each cell as a Series on a RangeIndex, of nullable integer dtype for integer classes."""
        values = pd.Series(np.asarray(self.uniques)[np.where(self.codes >= 0, self.codes, 0)] if len(self.uniques) else np.zeros(len(self.codes)))
        values = values.where(self.codes >= 0)
        if pd.api.types.is_integer_dtype(self.uniques.dtype):
            values = values.astype('Int64')
        return values.rename(self.class_column)

    def class_code(self, class_value) -> int:
        """Code of class_value, or -2 (matching no cell) if no cell holds it."""
        pos = self.uniques.get_indexer([class_value])[0] if len(self.uniques) else -1
        return int(pos) if pos >= 0 else -2

    def __getitem__(self, column: str) -> pd.Series:
        if column == self.class_column:
            return self.classes()
        raise KeyError(column)

def check_class_column(grid: CompactGrid, class_column: str) -> None:
    if class_column != grid.class_column:
        raise KeyError(f"The grid's classes are in {grid.class_column!r}, not {class_column!r}.")

def factorize_classes(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """int32 class codes (-1 for NA) and sorted uniques of a class column."""
    try:
        codes, uniques = pd.factorize(values, sort=True)
    except TypeError:  # classes of mixed types that cannot be sorted
        codes, uniques = pd.factorize(values)
    return codes.astype(np.int32), pd.Index(uniques)

def majority_series(codes: np.ndarray, uniques: pd.Index, index: pd.Index, class_dtype) -> pd.Series:
    """The classes of cells as _assign_majority has always returned them: aligned to index, NaN where a cell has no class, nullable integer for integer classes."""
    values = pd.Series(np.asarray(uniques)[np.where(codes >= 0, codes, 0)] if len(uniques) else np.full(len(codes), np.nan), index=index)
    values = values.where(codes >= 0)
    if pd.api.types.is_integer_dtype(class_dtype):
        values = values.astype('Int64')
    return values
