"""
This module generates uniform landscapes on IGEO7 (ISEA7H grid with Z7 index) ...
... and samples neutral landscape models on two-dimensional arrays (i.e. square ones, for instance generated with nlmpy) at the centroids of hexagonal IGEO7 GeoDataFrames.
"""

import math
import os
import shutil
import subprocess
import tempfile
import warnings
from collections import deque
from collections.abc import Hashable
from pathlib import Path

import geopandas as gpd
import numba as nb
import numpy as np
import pandas as pd
import pyproj
import shapely
from dggrid4py import DGGRIDv7

import _gridcore
from z7py import get_cls_m, get_neighbours, z7string_to_index, index_to_z7string
from z7py import z7 as _z7

_INVALID_NEIGHBOUR = 2**64 - 1  # z7py's sentinel for excluded/invalid neighbour slots
_GEOD = pyproj.Geod(a=6371007.181, b=6371007.181)  # WGS84 authalic sphere, the surface IGEO7 is equal-area on (as in hexlm)
# DGGRID on the PATH, else the project's pixi build; the bundled dggrid-windows-x64.exe lacks the GDAL support that clipping to a geometry needs
_DGGRID_EXECUTABLE = shutil.which('dggrid') or str(Path(__file__).resolve().parent.parent / '.pixi' / 'envs' / 'geo-env' / 'Library' / 'bin' / 'dggrid.exe')

# z7py's lookup tables, passed explicitly to its jitted get_neighbours from within the parallel loop below
_Z7_TABLES = (_z7._BASE_CELL_NEIGHBOURS_RAW, _z7._EXCLUDE_NEIGHBOURS, _z7._ROTATIONS, _z7._POLE_0_ROTATIONS, _z7._GBT_CW_0, _z7._GBT_CW_1, _z7._GBT_CCW_0, _z7._GBT_CCW_1)
_z7_get_neighbours = _z7.get_neighbours



# ======== DGGS ADJACENCY ========

def _z7strings_to_index(z7strings) -> np.ndarray:
    """Raw uint64 Z7 index of each Z7 string, as z7string_to_index gives it, vectorised for strings of one resolution."""
    b = np.asarray(z7strings).astype('S')
    if len(b) == 0:
        return np.empty(0, dtype=np.uint64)
    n_char = b.dtype.itemsize
    digits = b.view(np.uint8).reshape(len(b), n_char)
    if (digits == 0).any():  # strings of differing length, padded with NUL bytes: convert one by one
        return np.array([z7string_to_index(s) for s in np.asarray(z7strings).astype(str)], dtype=np.uint64)
    digits = digits - np.uint8(48)
    raw = (digits[:, 0].astype(np.uint64) * np.uint64(10) + digits[:, 1].astype(np.uint64)) << np.uint64(60)
    for i in range(20):
        d = digits[:, 2 + i].astype(np.uint64) if 2 + i < n_char else np.uint64(7)
        raw |= d << np.uint64(57 - 3 * i)
    return raw

@nb.njit(parallel=True, cache=True)
def _neighbours_raw(raw, bcn, excl, rot, pole0, cw0, cw1, ccw0, ccw1):
    out = np.empty((raw.shape[0], 6), dtype=np.uint64)
    for i in nb.prange(raw.shape[0]):
        out[i, :] = _z7_get_neighbours(raw[i], bcn, excl, rot, pole0, cw0, cw1, ccw0, ccw1)
    return out

@nb.njit(parallel=True, cache=True)
def _neighbour_positions(sorted_raw, order, nbr_raw):
    """Row position of each neighbour in nbr_raw, looked up in the sorted indices of the grid (the last row where an index occurs twice, as a dict built in row order keeps it); -1 if absent or repeated within a row."""
    n, m = nbr_raw.shape[0], sorted_raw.shape[0]
    out = np.full((n, 6), -1, dtype=np.int32)
    for i in nb.prange(n):
        for k in range(6):
            v = nbr_raw[i, k]
            lo, hi = 0, m
            while lo < hi:  # first entry greater than v
                mid = (lo + hi) >> 1
                if sorted_raw[mid] <= v:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > 0 and sorted_raw[lo - 1] == v:
                p = order[lo - 1]
                dup = False
                for j in range(k):
                    if out[i, j] == p:
                        dup = True
                if not dup:
                    out[i, k] = p
    return out

def _neighbour_table_from_index(raw: np.ndarray) -> np.ndarray:
    """(N, 6) int32 table of the row positions of each cell's DGGS neighbours among the raw Z7 indices raw, -1 where a neighbour is not present."""
    if len(raw) == 0:
        return np.empty((0, 6), dtype=np.int32)
    order = np.argsort(raw, kind='stable').astype(np.int32)
    return _neighbour_positions(raw[order], order, _neighbours_raw(raw, *_Z7_TABLES))

def _dggs_neighbour_table(gdf: gpd.GeoDataFrame, z7string: str) -> np.ndarray:
    """(N, 6) int32 table of the row positions (not labels) of each cell's true DGGS neighbours (per z7py) in gdf, -1 where a neighbour is not present in gdf; the same neighbours as _dggs_neighbours."""
    return _neighbour_table_from_index(_z7strings_to_index(gdf[z7string].to_numpy()))



# ======== UNIFORM LANDSCAPE MODELS ========

def _dggs_neighbours(gdf: gpd.GeoDataFrame, z7string: str) -> dict[Hashable, set[Hashable]]:
    """Map each gdf row label to the set of other row labels that are true DGGS neighbours (per z7py), restricted to cells actually present in gdf."""
    labels = list(gdf.index)
    neighbours = {}
    for label, row in zip(labels, _dggs_neighbour_table(gdf, z7string).tolist()):
        neighbours[label] = {labels[j] for j in row if j >= 0}
    return neighbours

def _label_for_z7string(gdf: gpd.GeoDataFrame, z7: str, z7string: str) -> Hashable:
    """Row label of the cell whose z7string column entry is z7, which must be present in gdf."""
    matches = gdf.index[gdf[z7string] == z7]
    if len(matches) == 0:
        raise KeyError(f"Z7 string {z7!r} is not present in gdf[{z7string!r}].")
    return matches[0]

def checkerboard(gdf: gpd.GeoDataFrame, z7string: str = 'z7string') -> gpd.GeoDataFrame:
    """Populate an IGEO7 dataframe with three landscape classes (0, 1, 2) in a hexagon-friendly 'checkerboard' pattern.

    Uses backtracking 3-colouring over the true DGGS adjacency graph (most-constrained cell first, backtrack on conflict) so that no two DGGS-adjacent cells ever end up sharing a class.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour.
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing 0, 1, or 2.
    """
    result = gdf.copy()
    neighbours = _dggs_neighbours(result, z7string)

    order = sorted(neighbours, key=lambda label: -len(neighbours[label]))
    classes = {}
    tried = {}
    i = 0
    while 0 <= i < len(order):
        label = order[i]
        used = {classes[n] for n in neighbours[label] if n in classes}
        candidates = [c for c in range(3) if c not in used and c not in tried.get(label, set())]
        if candidates:
            classes[label] = candidates[0]
            tried.setdefault(label, set()).add(candidates[0])
            i += 1
        else:
            tried.pop(label, None)
            classes.pop(label, None)
            i -= 1

    if i < 0:
        raise ValueError("No valid 3-colouring found for gdf's DGGS adjacency graph.")

    result['class'] = result.index.map(classes)
    return result

def rings_topo(gdf: gpd.GeoDataFrame, start: str, n_rings: int, n_classes: int, width: int, z7string: str = 'z7string') -> gpd.GeoDataFrame:
    """Populate an IGEO7 dataframe with k-rings around a starting cell, itself assigned class 0. Class assignment within (0 to n_classes-1) will 'loop around' until all cells are assigned or n_rings have been drawn, with remaining cells being assigned no class (pandas.NA).

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour.
        start (str): Z7 string representation of the centre of the rings, must be present within gdf.
        n_rings (int): Number of k-rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (int): Width of each k-ring in cells, must be >0.
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'
    
    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    result = gdf.copy()
    neighbours = _dggs_neighbours(result, z7string)

    start_label = _label_for_z7string(result, start, z7string)
    max_dist = n_rings * width
    distance = {start_label: 0}
    queue = deque([start_label])
    while queue:
        u = queue.popleft()
        if distance[u] >= max_dist:
            continue
        for v in neighbours[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)

    classes = {
        label: (distance[label] // width) % n_classes
        for label in result.index
        if label in distance and distance[label] < max_dist
    }
    result['class'] = result.index.map(classes).astype('Int64')  # cells beyond the last ring are left unmapped = pd.NA
    return result

def stripes_topo(gdf: gpd.GeoDataFrame, n_classes: int, width: int, z7string: str = 'z7string') -> gpd.GeoDataFrame:
    """Populate an IGEO7 dataframe with stripes along an arbitrarily chosen hexagonal axis. Note that crossing a base cell boundary also rotates the direction of the pattern along with it due to how z7py's ordering of the get_neighbours() output works.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the strips, must be >0.
        width (int): Width of each stripe in cells, must be >0.
        z7string (str): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()
    labels = list(result.index)
    z7_to_label = dict(zip(result[z7string], labels))
    raw = {label: z7string_to_index(s) for label, s in zip(labels, result[z7string])}

    # z7py fills the 6 slots of get_neighbours() with GBT directions 1-6, whose cyclic order around a cell is 0, 2, 1, 5, 3, 4;
    # the antipode of slot d is therefore 5 - d rather than (d + 3) % 6, and only the true antipode keeps the two arms of the spine collinear.
    AXIS_DIRECTION = 0
    OPPOSITE_DIRECTION = 5 - AXIS_DIRECTION
    start = labels[0]
    spine = {start}
    for direction in (AXIS_DIRECTION, OPPOSITE_DIRECTION):
        current = start
        while True:
            nb_raw = get_neighbours(raw[current])[direction]
            if nb_raw == _INVALID_NEIGHBOUR:
                break
            nb_label = z7_to_label.get(index_to_z7string(nb_raw))
            if nb_label is None or nb_label in spine:
                break
            spine.add(nb_label)
            current = nb_label

    neighbours = _dggs_neighbours(result, z7string)
    distance = {label: 0 for label in spine}
    queue = deque(spine)
    while queue:
        u = queue.popleft()
        for v in neighbours[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)

    classes = {
        label: (distance[label] // width) % n_classes if label in distance else 0
        for label in labels
    }
    result['class'] = result.index.map(classes)
    return result

def _check_geographic(gdf: gpd.GeoDataFrame) -> None:
    """Raise if gdf's coordinates are not longitude/latitude, which the geodesic constructions below read them as."""
    if gdf.crs is not None and not gdf.crs.is_geographic:
        raise ValueError(f"gdf must be in a geographic CRS (longitude/latitude), not {gdf.crs.name}.")

def _spherical_centroids(gdf: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Longitudes and latitudes (degrees) of the centroid of each cell of gdf, in row order.

    The centroid is the normalised mean of the unit vectors of the cell's vertices, which is exact for the regular cells of IGEO7 by symmetry and, unlike the planar centroid of the longitude/latitude polygon, is unaffected by the antimeridian and by the convergence of meridians towards the poles.
    """
    rings = shapely.get_exterior_ring(gdf.geometry.to_numpy())
    n_coords = shapely.get_num_coordinates(rings)
    if len(rings) and (n_coords == n_coords[0]).all() and n_coords[0] > 1:  # rings of one length: all at once, with the same result
        return _gridcore.spherical_centroids(shapely.get_coordinates(rings).reshape(len(rings), int(n_coords[0]), 2))
    lons, lats = [], []
    for geom in gdf.geometry:
        coords = np.asarray(geom.exterior.coords)[:-1]  # drop the closing vertex so no vertex is weighted twice
        lon, lat = np.radians(coords[:, 0]), np.radians(coords[:, 1])
        x, y, z = (np.cos(lat) * np.cos(lon)).mean(), (np.cos(lat) * np.sin(lon)).mean(), np.sin(lat).mean()
        lons.append(math.degrees(math.atan2(y, x)))
        lats.append(math.degrees(math.atan2(z, math.hypot(x, y))))
    return np.array(lons), np.array(lats)

def _cross_track(lons: np.ndarray, lats: np.ndarray, pivot: tuple[float, float], bearing: float) -> np.ndarray:
    """Signed geodesic distance (metres) of each point from the great circle through pivot with the given azimuth, positive to its right."""
    az, _, dist = _GEOD.inv(np.full_like(lons, pivot[0]), np.full_like(lats, pivot[1]), lons, lats)
    return _GEOD.a * np.arcsin(np.sin(dist / _GEOD.a) * np.sin(np.radians(az - bearing)))

def rings_phys(gdf: gpd.GeoDataFrame, start: str, n_rings: int, n_classes: int, width: float, z7string: str = 'z7string') -> gpd.GeoDataFrame:
    """Creates concentric rings around the centroid of the cell with a starting Z7 string representation in an IGEO7 dataframe and assigns their classes to the grid cells. Cells outside the outermost ring are assigned no class (pandas.NA). The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The ring of a cell is the geodesic distance between its centroid and that of the start cell, measured on the WGS84 authalic sphere (the surface IGEO7 is equal-area on, as in hexlm), divided by width. Measuring on the sphere rather than in a projection keeps the rings circular and their width true wherever the grid lies.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour, in longitude/latitude.
        start (str): Z7 string representation of the grid cell whose centroid will serve as the centre of the rings.
        n_rings (int): Number of rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (float): Width of each concentric ring in metres.
        z7string (string): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    _check_geographic(gdf)
    result = gdf.copy()
    lons, lats = _spherical_centroids(result)
    centre = result.index.get_loc(_label_for_z7string(result, start, z7string))
    _, _, dist = _GEOD.inv(np.full_like(lons, lons[centre]), np.full_like(lats, lats[centre]), lons, lats)
    ring = pd.Series(dist // width, index=result.index)
    result['class'] = (ring % n_classes).where(ring < n_rings).astype('Int64')  # cells beyond the last ring become pd.NA
    return result

def stripes_phys(gdf: gpd.GeoDataFrame, n_classes: int, width: float, bearing: float) -> gpd.GeoDataFrame:
    """Creates stripes throughout an IGEO7 dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The stripes are bands of equal geodesic width parallel to a great circle that runs through the centre of the landscape at the given azimuth; the stripe of a cell is the cross-track distance of its centroid from that great circle, measured on the WGS84 authalic sphere (the surface IGEO7 is equal-area on, as in hexlm). The bands are counted from the cell vertex that lies furthest to the left of the great circle, so that the first stripe starts at the landscape's edge. Over large extents a great circle departs from a constant compass bearing, so the azimuth is exact only at the centre.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour, in longitude/latitude.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (float): Width of each stripe in metres.
        bearing (float): Azimuth of the stripes in degrees. 0 means the stripes are oriented exactly from North to South, 90 means from West to East.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    _check_geographic(gdf)
    result = gdf.copy()
    lons, lats = _spherical_centroids(result)

    # centre of the landscape: normalised mean of the cell centroids' unit vectors
    lon_r, lat_r = np.radians(lons), np.radians(lats)
    x, y, z = (np.cos(lat_r) * np.cos(lon_r)).mean(), (np.cos(lat_r) * np.sin(lon_r)).mean(), np.sin(lat_r).mean()
    pivot = (math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y))))

    vertices = np.concatenate([np.asarray(geom.exterior.coords) for geom in result.geometry])
    offset_min = _cross_track(vertices[:, 0], vertices[:, 1], pivot, bearing).min()
    stripe = (_cross_track(lons, lats, pivot, bearing) - offset_min) // width
    result['class'] = (stripe % n_classes).astype(int)
    return result



# ======== LANDSCAPES FROM POLYGONS ========

def _assign_majority(grid: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, class_column: str) -> pd.Series:
    """Class of the polygons covering the largest share of each cell's area, as a Series indexed like grid, which must be in the CRS of polygons; NaN for cells no polygon overlaps. Unclassified (NaN) polygons compete as a class of their own, so a cell mostly covered by background stays background. Ties go to the class that sorts first, unclassified polygons last."""
    return _gridcore.assign_majority(grid, polygons, class_column)

class HexGrid(_gridcore.CompactGrid):
    """A classified IGEO7 grid held as arrays rather than as a GeoDataFrame, for grids too large for one; hexlm's functions accept it in place of a GeoDataFrame.

    It holds the Z7 string of each cell (fixed-width bytes), the closed ring of each cell in longitude/latitude (EPSG:4326) as an (N, 7, 2) array, and each cell's class as a code into the sorted unique classes (-1 for no class). Adjacency, patches and geodesic measures are computed once, on first use by hexlm, and kept with the grid, which is therefore not meant to be modified. grid[class_column] and grid[z7string] give the columns as Series; to_geodataframe() and to_parquet() give the GeoDataFrame that from_polygons(compact=False) would return, and the GeoParquet file its to_parquet() would write.
    """
    crs = pyproj.CRS.from_epsg(4326)

    def __init__(self, z7: np.ndarray, lonlat: np.ndarray, codes: np.ndarray, uniques: pd.Index, class_column: str, z7string: str = 'z7string'):
        super().__init__(codes, uniques, class_column)
        self.z7 = np.asarray(z7).astype('S')
        self.lonlat = lonlat
        self.z7string = z7string
        if lonlat.shape[1:] != (7, 2) or len(lonlat) != len(self.z7) or len(self.codes) != len(self.z7):
            raise ValueError("A HexGrid holds one 7-point ring (a hexagon), one Z7 string and one class code per cell.")

    @property
    def resolution(self) -> int:
        return self.z7.dtype.itemsize - 2

    def _columns(self) -> list[str]:
        return [self.z7string, 'geometry', self.class_column]

    def __getitem__(self, column: str) -> pd.Series:
        if column == self.z7string:
            return pd.Series(self.z7.astype(str).astype(object), name=self.z7string)
        return super().__getitem__(column)

    @property
    def total_bounds(self) -> np.ndarray:
        if len(self) == 0:
            return np.full(4, np.nan)
        lo, hi = self.lonlat.min(axis=(0, 1)), self.lonlat.max(axis=(0, 1))
        return np.array([lo[0], lo[1], hi[0], hi[1]])

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """The grid as a GeoDataFrame, as from_polygons(compact=False) returns it."""
        result = gpd.GeoDataFrame({self.z7string: self[self.z7string]}, geometry=shapely.polygons(self.lonlat), crs=4326)
        result[self.class_column] = self.classes().array
        return result

    def to_parquet(self, path, chunk: int = 1 << 20) -> None:
        """Write the grid to a GeoParquet file, chunk rows at a time; the file is the same as to_geodataframe().to_parquet(path) writes."""
        first = int(np.argmax(self.codes >= 0)) if len(self) else 0
        template = HexGrid(self.z7[first:first + 1], self.lonlat[first:first + 1], self.codes[first:first + 1], self.uniques, self.class_column, self.z7string).to_geodataframe()
        schema = _gridcore.geoparquet_schema(template, len(self), self.total_bounds)
        types = [schema.field(name).type for name in schema.names]
        large = [str(t).startswith('large_') for t in types]

        def columns(start, stop):
            return [
                _gridcore.fixed_strings(self.z7[start:stop], large[0]),
                _gridcore.wkb_polygons(self.lonlat[start:stop], large[1]),
                _gridcore.class_array(self.codes[start:stop], self.uniques, types[2]),
            ]
        _gridcore.write_geoparquet(path, schema, len(self), columns, chunk)

    @classmethod
    def read_parquet(cls, path, class_column: str, z7string: str = 'z7string') -> 'HexGrid':
        """Read a grid written by to_parquet (or by GeoDataFrame.to_parquet from from_polygons' result) back into a HexGrid."""
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=[z7string, 'geometry', class_column])
        z7 = np.asarray(table.column(z7string).to_numpy(zero_copy_only=False)).astype('S')
        wkb = table.column('geometry').combine_chunks()
        buffers = wkb.buffers()
        offset_type = np.int64 if str(wkb.type).startswith('large_') else np.int32
        offsets = np.frombuffer(buffers[1], dtype=offset_type, count=len(wkb) + 1, offset=wkb.offset * np.dtype(offset_type).itemsize)
        record = _gridcore.WKB_POLYGON(7)
        if len(wkb) and not (np.diff(offsets) == record.itemsize).all():
            raise ValueError("Every cell must be a hexagon (a 7-point ring) to be read into a HexGrid.")
        rec = np.frombuffer(buffers[2], dtype=record, count=len(wkb), offset=int(offsets[0])) if len(wkb) else np.zeros(0, dtype=record)
        codes, uniques = _gridcore.factorize_classes(table.column(class_column).to_pandas())
        return cls(z7, rec['xy'].copy(), codes, uniques, class_column, z7string)

def _physical_cores() -> int:
    try:
        import psutil
        return max(1, psutil.cpu_count(logical=False) or 1)
    except ImportError:
        return max(1, (os.cpu_count() or 2) // 2)

def _run_dggrid(executable: str, clips: list, resolution: int, working_dir: str) -> list[Path]:
    """Run one DGGRID process per clipping geometry (longitude/latitude), all at once, each in a directory of its own with the metafile dggrid4py writes for from_polygons' call, and return the FlatGeobuf files of cells they write."""
    runs = []
    try:
        for i, clip in enumerate(clips):
            run_dir = Path(working_dir) / f'run_{i}'
            run_dir.mkdir()
            clip_path, cells_path = run_dir / 'clip.fgb', run_dir / 'cells.fgb'
            gpd.GeoDataFrame(pd.DataFrame({'id': [1], 'geometry': [clip]}), geometry='geometry', crs=4326).to_file(clip_path, driver='FlatGeobuf')
            metafile = [
                'dggrid_operation GENERATE_GRID', 'dggs_type IGEO7', 'dggs_proj ISEA', 'dggs_aperture 7', 'dggs_topology HEXAGON', f'dggs_res_spec {resolution}',
                'precision 7', 'dggs_vert0_azimuth 0.0', 'dggs_vert0_lat 58.28252559', 'dggs_vert0_lon 11.25', 'dggs_orient_specify_type SPECIFIED',
                'clip_subset_type GDAL', f'clip_region_files {clip_path.resolve()}',
                'cell_output_type GDAL', 'cell_output_gdal_format FlatGeobuf', f'cell_output_file_name {cells_path.resolve()}',
                'point_output_type NONE', 'output_address_type Z7_STRING',
            ]
            (run_dir / 'metafile').write_text('\n'.join(metafile) + '\n', encoding='utf-8')
            log = open(run_dir / 'dggrid.log', 'wb')  # a file rather than a pipe nobody reads, which would fill up and stall DGGRID
            runs.append((subprocess.Popen([executable, 'metafile'], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT), log, run_dir, cells_path))
    finally:
        for process, log, run_dir, cells_path in runs:
            process.wait()
            log.close()
    for process, _, run_dir, cells_path in runs:
        if process.returncode != 0 or not cells_path.exists():
            tail = (run_dir / 'dggrid.log').read_text(errors='replace')[-2000:]
            raise RuntimeError(f"DGGRID failed (exit code {process.returncode}):\n{tail}")
    return [cells_path for _, _, _, cells_path in runs]

def _read_dggrid_cells(path, resolution: int, batch_size: int = 262_144):
    """Batches of (Z7 strings as fixed-width bytes, (m, 7, 2) rings in longitude/latitude) from a FlatGeobuf DGGRID wrote, read as Arrow without building geometries."""
    import pyogrio.raw
    record = _gridcore.WKB_POLYGON(7)
    width = 2 + resolution
    with pyogrio.raw.open_arrow(path, batch_size=batch_size, use_pyarrow=True) as (meta, reader):
        for batch in reader:
            m = len(batch)
            if m == 0:
                continue
            geom, names = batch.column(meta['geometry_name'] or 'wkb_geometry'), batch.column('name')
            gtype = np.int64 if str(geom.type).startswith('large_') else np.int32
            ntype = np.int64 if str(names.type).startswith('large_') else np.int32
            gb, nb_ = geom.buffers(), names.buffers()
            goff = np.frombuffer(gb[1], dtype=gtype, count=m + 1, offset=geom.offset * np.dtype(gtype).itemsize)
            noff = np.frombuffer(nb_[1], dtype=ntype, count=m + 1, offset=names.offset * np.dtype(ntype).itemsize)
            if not (np.diff(goff) == record.itemsize).all() or not (np.diff(noff) == width).all():
                raise ValueError("DGGRID returned cells other than hexagons (the 12 pentagons?), which a compact grid does not support; use compact=False.")
            rec = np.frombuffer(gb[2], dtype=record, count=m, offset=int(goff[0]))
            if not ((rec['order'] == 1) & (rec['type'] == 3) & (rec['rings'] == 1) & (rec['points'] == 7)).all():
                raise ValueError("DGGRID returned cells other than single-ring hexagons, which a compact grid does not support; use compact=False.")
            yield np.frombuffer(nb_[2], dtype=f'S{width}', count=m, offset=int(noff[0])), rec['xy']

def _overlap_filter(x: np.ndarray, y: np.ndarray, bbox) -> np.ndarray:
    """Which cells, given by the (m, 7) coordinates of their closed rings, overlap the box bbox by more than a touch, as intersects & ~touches decides it."""
    minx, miny, maxx, maxy = bbox.bounds
    inside = ((x > minx) & (x < maxx) & (y > miny) & (y < maxy)).all(axis=1)
    outside = (x <= minx).all(axis=1) | (x >= maxx).all(axis=1) | (y <= miny).all(axis=1) | (y >= maxy).all(axis=1)
    keep = inside.copy()
    edge = np.flatnonzero(~inside & ~outside)
    if len(edge):
        polys = shapely.polygons(np.stack([x[edge], y[edge]], axis=2))
        keep[edge] = shapely.intersects(polys, bbox) & ~shapely.touches(polys, bbox)
    return keep

def _compact_from_polygons(gdf: gpd.GeoDataFrame, resolution: int, class_column: str, clips: list, executable: str, bbox, deduplicate: bool) -> HexGrid:
    """Run DGGRID for clips, stream its cells through the overlap filter and the majority classification, and hold them in a HexGrid; with deduplicate, cells returned more than once are kept once and the grid is sorted by Z7 index."""
    import pyogrio
    to_crs = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(4326), gdf.crs, always_xy=True)
    geoms, pcodes, uniques = _gridcore.prepare_polygons(gdf, class_column)
    n_codes = len(uniques) + 1
    cls_m = get_cls_m(resolution)
    minx, miny, maxx, maxy = bbox.bounds
    classifier = _gridcore.MajorityClassifier(geoms, pcodes, n_codes, (minx - 3 * cls_m, miny - 3 * cls_m, maxx + 3 * cls_m, maxy + 3 * cls_m), cls_m / 2.2)

    with tempfile.TemporaryDirectory() as working_dir:
        paths = _run_dggrid(executable, clips, resolution, working_dir)
        capacity = sum(pyogrio.read_info(p)['features'] for p in paths)
        z7 = np.empty(capacity, dtype=f'S{2 + resolution}')
        lonlat = np.empty((capacity, 7, 2))
        codes = np.empty(capacity, dtype=np.int32)
        close_pos, close_cells = [], []
        n = 0
        for path in paths:
            for names, rings in _read_dggrid_cells(path, resolution):
                x, y = to_crs.transform(rings[:, :, 0].ravel(), rings[:, :, 1].ravel())
                x, y = np.asarray(x).reshape(-1, 7), np.asarray(y).reshape(-1, 7)
                keep = np.flatnonzero(_overlap_filter(x, y, bbox))
                if len(keep) == 0:
                    continue
                xy = np.stack([x[keep], y[keep]], axis=2)
                bounds = np.column_stack([xy[:, :, 0].min(axis=1), xy[:, :, 1].min(axis=1), xy[:, :, 0].max(axis=1), xy[:, :, 1].max(axis=1)])
                found, close = classifier.classify(bounds, lambda idx: shapely.polygons(xy[idx]))
                found[found == n_codes - 1] = -1  # unclassified polygons won
                m = len(keep)
                z7[n:n + m], lonlat[n:n + m], codes[n:n + m] = names[keep], rings[keep], found
                if len(close):
                    close_pos.append(n + close)
                    close_cells.append(shapely.polygons(xy[close]))
                n += m
    if close_pos:
        _gridcore.resolve_close(codes, np.concatenate(close_pos), np.concatenate(close_cells), gdf.crs, gdf, class_column, uniques)

    z7, lonlat, codes = z7[:n], lonlat[:n], codes[:n]
    if deduplicate:
        _, first = np.unique(_z7strings_to_index(z7), return_index=True)  # sorted by Z7 index, whatever the number of DGGRID runs
        z7, lonlat, codes = z7[first], lonlat[first], codes[first]
    return HexGrid(z7, lonlat, codes, uniques, class_column)

def from_polygons(gdf: gpd.GeoDataFrame, resolution: int, class_column: str, dggrid_executable: str | None = None, compact: bool = False, fast_dggrid: bool = False, n_jobs: int | None = None) -> gpd.GeoDataFrame | HexGrid:
    """Build an IGEO7 grid covering the bounding box of a GeoDataFrame of classified polygons and classify its cells by the majority rule.

    The grid holds every cell of the given resolution that overlaps the bounding box, as generated by DGGRID, so the cells cover all of it (save for the slivers DGGRID's cell polygons leave between some adjacent cells, see hexlm.edge_density) and overhang its edges. Each cell takes the class of the polygons covering the largest share of its area, summed per class; cells overlapping no polygon get no class (NaN, or pandas.NA for integer classes), and unclassified polygons compete as a class of their own. Areas are taken in the CRS of gdf, which should therefore be an equal-area or at least a metric one suited to the study area; the cells are reprojected to it for the overlay only.

    Large grids (millions of cells) do not fit in memory as a GeoDataFrame; with compact, the grid is returned as a HexGrid instead, built from DGGRID's output as a stream, which every function of hexlm accepts. With fast_dggrid, DGGRID clips to the rectangle around the bounding box in longitude/latitude rather than to the box itself, which it tests far faster, and runs as n_jobs processes on strips of it at once; the cells are the same, but sorted by Z7 index rather than in DGGRID's order.

    Args:
        gdf (geopandas.GeoDataFrame): The classified polygons, in a CRS that must be set.
        resolution (int): The IGEO7 resolution of the grid, between 0 and 15.
        class_column (str): Name of the gdf column containing the class of each polygon; the cells' classes are written to a column of the same name.
        dggrid_executable (str): Path to a DGGRID executable built with GDAL. Default: None, i.e. DGGRID on the PATH, else the project's pixi build
        compact (bool): Whether to return a HexGrid rather than a GeoDataFrame. Default: False
        fast_dggrid (bool): Whether to clip to a rectangle and split DGGRID's work into parallel strips, which sorts the cells by Z7 index. Default: False
        n_jobs (int): Number of DGGRID processes with fast_dggrid. Default: None, i.e. one per physical CPU core

    Returns:
        geopandas.GeoDataFrame | HexGrid: The classified grid in longitude/latitude (EPSG:4326), as the other functions of this module expect it, with a 'z7string' column containing the Z7 string representation of each cell and a class_column containing its majority class; a HexGrid holding the same with compact.
    """
    if gdf.crs is None:
        raise ValueError("gdf must have a CRS, so that the IGEO7 cells can be laid out where its polygons are.")
    bbox = shapely.box(*gdf.total_bounds)
    clip = gpd.GeoSeries([bbox.segmentize(bbox.length / 400)], crs=gdf.crs).to_crs(4326)  # densified, so its edges stay true to the box in longitude/latitude
    # DGGRID's clipping misses some cells that overlap the edge of the clipping geometry by part of their area, so ask for a margin of one cell length ...
    # ... in degrees of longitude, the shorter ones, at the box's most poleward latitude; the cells are filtered to those overlapping the box below
    max_lat = min(np.abs(clip.total_bounds[[1, 3]]).max(), 89.0)
    margin = get_cls_m(resolution) / (111_320 * math.cos(math.radians(max_lat)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Geometry is in a geographic CRS')  # the margin is meant in degrees
        clip = clip.buffer(margin, join_style='mitre')
    executable = dggrid_executable or _DGGRID_EXECUTABLE

    if compact or fast_dggrid:
        if fast_dggrid:
            # one strip of the clip's envelope per process, each widened by the margin so that no cell on a seam is missed; cells on a seam come twice
            lon0, lat0, lon1, lat1 = clip.total_bounds
            seams = np.linspace(lon0, lon1, max(1, n_jobs or _physical_cores()) + 1)
            clips = [shapely.box(max(lon0, a - margin), lat0, min(lon1, b + margin), lat1) for a, b in zip(seams[:-1], seams[1:])]
        else:
            clips = [clip.union_all()]
        grid = _compact_from_polygons(gdf, resolution, class_column, clips, executable, bbox, deduplicate=fast_dggrid)
        return grid if compact else grid.to_geodataframe()

    with tempfile.TemporaryDirectory() as working_dir:
        dggrid = DGGRIDv7(executable=executable, working_dir=working_dir, capture_logs=True, silent=True)
        cells = dggrid.grid_cell_polygons_for_extent(dggs_type='IGEO7', resolution=resolution, clip_geom=clip.union_all(), output_address_type='Z7_STRING')
    cells = cells.set_crs(4326, allow_override=True).rename(columns={'name': 'z7string'})

    # cells that merely touch the box hold none of its area
    projected = cells.to_crs(gdf.crs)
    overlaps = (projected.intersects(bbox) & ~projected.touches(bbox)).to_numpy()
    result = cells[overlaps].reset_index(drop=True)
    result[class_column] = _assign_majority(projected[overlaps].reset_index(drop=True), gdf, class_column)
    return result
