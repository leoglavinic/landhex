"""
This module generates uniform landscapes on IGEO7 (ISEA7H grid with Z7 index) ...
... and samples neutral landscape models on two-dimensional arrays (i.e. square ones, for instance generated with nlmpy) at the centroids of hexagonal IGEO7 GeoDataFrames.
"""

import math
import shutil
import tempfile
from collections import deque
from collections.abc import Hashable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
from dggrid4py import DGGRIDv7

from z7py import get_cls_m, get_neighbours, z7string_to_index, index_to_z7string

_INVALID_NEIGHBOUR = 2**64 - 1  # z7py's sentinel for excluded/invalid neighbour slots
_GEOD = pyproj.Geod(a=6371007.181, b=6371007.181)  # WGS84 authalic sphere, the surface IGEO7 is equal-area on (as in hexlm)
# DGGRID on the PATH, else the project's pixi build; the bundled dggrid-windows-x64.exe lacks the GDAL support that clipping to a geometry needs
_DGGRID_EXECUTABLE = shutil.which('dggrid') or str(Path(__file__).resolve().parent.parent / '.pixi' / 'envs' / 'geo-env' / 'Library' / 'bin' / 'dggrid.exe')



# ======== UNIFORM LANDSCAPE MODELS ========

def _dggs_neighbours(gdf: gpd.GeoDataFrame, z7string: str) -> dict[Hashable, set[Hashable]]:
    """Map each gdf row label to the set of other row labels that are true DGGS neighbours (per z7py), restricted to cells actually present in gdf."""
    z7_to_label = dict(zip(gdf[z7string], gdf.index))
    neighbours = {}
    for label, s in zip(gdf.index, gdf[z7string]):
        raw = z7string_to_index(s)
        present = set()
        for nb_raw in get_neighbours(raw):
            if nb_raw == _INVALID_NEIGHBOUR:
                continue
            nb_label = z7_to_label.get(index_to_z7string(nb_raw))
            if nb_label is not None:
                present.add(nb_label)
        neighbours[label] = present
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
    """Class of the polygons covering the largest share of each cell's area, as a Series indexed like grid, which must be in the CRS of polygons; NaN for cells no polygon overlaps. Unclassified (NaN) polygons compete as a class of their own, so a cell mostly covered by background stays background."""
    cells = gpd.GeoDataFrame({'_cell': grid.index}, geometry=grid.geometry.to_numpy(), crs=grid.crs)
    pieces = gpd.overlay(cells, polygons[[class_column, polygons.geometry.name]], how='intersection', keep_geom_type=True)
    pieces['_area'] = pieces.area
    area = pieces.groupby(['_cell', class_column], dropna=False)['_area'].sum().reset_index()
    majority = area.loc[area.groupby('_cell')['_area'].idxmax()]
    classes = pd.Series(majority[class_column].to_numpy(), index=majority['_cell'].to_numpy()).reindex(grid.index)
    if pd.api.types.is_integer_dtype(polygons[class_column]):
        classes = classes.astype('Int64')  # cells without a class would otherwise turn the integer classes into floats
    return classes

def from_polygons(gdf: gpd.GeoDataFrame, resolution: int, class_column: str, dggrid_executable: str | None = None) -> gpd.GeoDataFrame:
    """Build an IGEO7 grid covering the bounding box of a GeoDataFrame of classified polygons and classify its cells by the majority rule.

    The grid holds every cell of the given resolution that overlaps the bounding box, as generated by DGGRID, so the cells cover all of it (save for the slivers DGGRID's cell polygons leave between some adjacent cells, see hexlm.edge_density) and overhang its edges. Each cell takes the class of the polygons covering the largest share of its area, summed per class; cells overlapping no polygon get no class (NaN, or pandas.NA for integer classes), and unclassified polygons compete as a class of their own. Areas are taken in the CRS of gdf, which should therefore be an equal-area or at least a metric one suited to the study area; the cells are reprojected to it for the overlay only.

    Args:
        gdf (geopandas.GeoDataFrame): The classified polygons, in a CRS that must be set.
        resolution (int): The IGEO7 resolution of the grid, between 0 and 15.
        class_column (str): Name of the gdf column containing the class of each polygon; the cells' classes are written to a column of the same name.
        dggrid_executable (str): Path to a DGGRID executable built with GDAL. Default: None, i.e. DGGRID on the PATH, else the project's pixi build

    Returns:
        geopandas.GeoDataFrame: The classified grid in longitude/latitude (EPSG:4326), as the other functions of this module expect it, with a 'z7string' column containing the Z7 string representation of each cell and a class_column containing its majority class.
    """
    if gdf.crs is None:
        raise ValueError("gdf must have a CRS, so that the IGEO7 cells can be laid out where its polygons are.")
    bbox = shapely.box(*gdf.total_bounds)
    clip = gpd.GeoSeries([bbox.segmentize(bbox.length / 400)], crs=gdf.crs).to_crs(4326)  # densified, so its edges stay true to the box in longitude/latitude
    # DGGRID's clipping misses some cells that overlap the edge of the clipping geometry by part of their area, so ask for a margin of one cell length ...
    # ... in degrees of longitude, the shorter ones, at the box's most poleward latitude; the cells are filtered to those overlapping the box below
    max_lat = min(np.abs(clip.total_bounds[[1, 3]]).max(), 89.0)
    clip = clip.buffer(get_cls_m(resolution) / (111_320 * math.cos(math.radians(max_lat))), join_style='mitre')

    with tempfile.TemporaryDirectory() as working_dir:
        dggrid = DGGRIDv7(executable=dggrid_executable or _DGGRID_EXECUTABLE, working_dir=working_dir, capture_logs=True, silent=True)
        cells = dggrid.grid_cell_polygons_for_extent(dggs_type='IGEO7', resolution=resolution, clip_geom=clip.union_all(), output_address_type='Z7_STRING')
    cells = cells.set_crs(4326, allow_override=True).rename(columns={'name': 'z7string'})

    # cells that merely touch the box hold none of its area
    projected = cells.to_crs(gdf.crs)
    overlaps = (projected.intersects(bbox) & ~projected.touches(bbox)).to_numpy()
    result = cells[overlaps].reset_index(drop=True)
    result[class_column] = _assign_majority(projected[overlaps].reset_index(drop=True), gdf, class_column)
    return result
