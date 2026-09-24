"""
This module generates uniform landscapes on IGEO7 (ISEA7H grid with Z7 index) ...
... and samples neutral landscape models on two-dimensional arrays (i.e. square ones, for instance generated with nlmpy) at the centroids of hexagonal IGEO7 GeoDataFrames.
"""

import math
from collections import deque
from collections.abc import Hashable

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from z7py import get_neighbours, z7string_to_index, index_to_z7string

_INVALID_NEIGHBOUR = 2**64 - 1  # z7py's sentinel for excluded/invalid neighbour slots
_GEOD = pyproj.Geod(a=6371007.181, b=6371007.181)  # WGS84 authalic sphere, the surface IGEO7 is equal-area on (as in hexlm)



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
