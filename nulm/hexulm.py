"""
This module generates uniform landscapes on IGEO7 (ISEA7H grid with Z7 index) ...
... and samples neutral landscape models on two-dimensional arrays (i.e. square ones, for instance generated with nlmpy) at the centroids of hexagonal IGEO7 GeoDataFrames.
"""

import math
from collections import deque
from collections.abc import Hashable, Mapping

import geopandas as gpd
from shapely.geometry import Polygon

from z7py import get_neighbours, z7string_to_index, index_to_z7string

_INVALID_NEIGHBOUR = 2**64 - 1  # z7py's sentinel for excluded/invalid neighbour slots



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

def _rings_phys_by_label(gdf: gpd.GeoDataFrame, centre_label: Hashable, n_rings: int, n_classes: int, width: float) -> gpd.GeoDataFrame:
    """Concentric rings around the centroid of the cell at row label centre_label; the purely geometric core of rings_phys, shared with squlm.rings_phys, whose square grids carry no Z7 strings to resolve."""
    result = gdf.copy()
    centre = result.geometry.loc[centre_label].centroid
    ring = result.geometry.centroid.distance(centre) // width
    result['class'] = (ring % n_classes).where(ring < n_rings).astype('Int64')  # cells beyond the last ring become pd.NA
    return result

def rings_phys(gdf: gpd.GeoDataFrame, start: str, n_rings: int, n_classes: int, width: float, z7string: str = 'z7string') -> gpd.GeoDataFrame:
    """Creates concentric rings around the centroid of the cell with a starting Z7 string representation in an IGEO7 dataframe and assigns their classes to the grid cells. Cells outside the outermost ring are assigned no class (pandas.NA). The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour.
        start (str): Z7 string representation of the grid cell whose centroid will serve as the centre of the rings.
        n_rings (int): Number of rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (float): Width of each concentric ring in the unit of gdf.crs.
        z7string (string): Name of the GeoDataFrame column containing the z7string representation of each cell in IGEO7. Default: 'z7string'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """

    return _rings_phys_by_label(gdf, _label_for_z7string(gdf, start, z7string), n_rings, n_classes, width)

def stripes_phys(gdf: gpd.GeoDataFrame, n_classes: int, width: float, bearing: float) -> gpd.GeoDataFrame:
    """Creates stripes throughout an IGEO7 dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in the unit of gdf.crs.
        bearing (int): Azimuth of the stripes in degrees. 0 means the stripes are oriented exactly from North to South, 90 means from West to East.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()

    theta = math.radians(bearing)
    direction = (math.sin(theta), math.cos(theta))  # unit vector along the stripes' length
    across = (math.cos(theta), -math.sin(theta))  # unit vector across the stripes' width

    minx, miny, maxx, maxy = result.total_bounds
    pivot = ((minx + maxx) / 2, (miny + maxy) / 2)
    corners = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]

    def project(point: tuple[float, float], axis: tuple[float, float]) -> float:
        return (point[0] - pivot[0]) * axis[0] + (point[1] - pivot[1]) * axis[1]

    offset_min = min(project(c, across) for c in corners)
    offset_max = max(project(c, across) for c in corners)
    half_length = math.hypot(maxx - minx, maxy - miny)  # generous margin along the stripes' length

    def to_xy(offset: float, length: float) -> tuple[float, float]:
        return (
            pivot[0] + offset * across[0] + length * direction[0],
            pivot[1] + offset * across[1] + length * direction[1],
        )

    n_stripes = math.ceil((offset_max - offset_min) / width)
    stripes = []
    classes = []
    for i in range(n_stripes):
        o0, o1 = offset_min + i * width, offset_min + (i + 1) * width
        stripes.append(Polygon(to_xy(o, l) for o, l in [
            (o0, -half_length), (o1, -half_length), (o1, half_length), (o0, half_length)
        ]))
        classes.append(i % n_classes)

    stripes_gdf = gpd.GeoDataFrame({'class': classes}, geometry=stripes, crs=result.crs)
    centroids = gpd.GeoDataFrame(geometry=result.geometry.centroid, index=result.index, crs=result.crs)
    joined = gpd.sjoin(centroids, stripes_gdf, how='left', predicate='within')
    result['class'] = joined['class'].fillna(0).astype(int)

    return result



# ======== SAMPLING AND CLASSIFICATION OF NEUTRAL LANDSCAPES ========

def sample_at_centroids(gdf_hex: gpd.GeoDataFrame, gdf_nlm: gpd.GeoDataFrame, value_column: str='value') -> gpd.GeoDataFrame:
    """Samples the values of a (typically square-pixel) neutral landscape model at the centroid of each cell of an IGEO7 dataframe.

    Args:
        gdf_hex (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to sample values for.
        gdf_nlm (geopandas.GeoDataFrame): GeoDataFrame of polygons covering gdf_hex, each carrying a value in value_column. Should use a metric CRS; the centroids of gdf_hex are computed after reprojecting to it.
        value_column (str): Name of the gdf_nlm column containing the values to sample; the sampled values are written to a column of the same name. Default: 'value'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf_hex (in its original CRS) with an appended value_column containing the value of the gdf_nlm polygon each cell centroid lies in, and NaN for centroids outside all polygons. Centroids on a shared polygon boundary take the value of one of the adjacent polygons.
    """
    result = gdf_hex.copy()

    centroids = gpd.GeoDataFrame(geometry=result.geometry.to_crs(gdf_nlm.crs).centroid, index=result.index, crs=gdf_nlm.crs)
    joined = gpd.sjoin(centroids, gdf_nlm[[value_column, gdf_nlm.geometry.name]], how='left', predicate='intersects')
    joined = joined[~joined.index.duplicated(keep='first')]  # centroids on a boundary intersect several polygons
    result[value_column] = joined[value_column]

    return result

def classify(gdf: gpd.GeoDataFrame, weights: Mapping[Hashable, float], match_weights: bool=True, value_column: str='value') -> gpd.GeoDataFrame:
    """Classifies the continuous values of an IGEO7 dataframe so that the class frequencies follow a given weight distribution as closely as possible. As all IGEO7 cells of one resolution have equal areas, frequencies are counted in cells.

    Classes are assigned in ascending order of value: the first key of weights receives the lowest values, the last key the highest. The boundary between two classes is placed at the cell count closest to the cumulative weight of all classes below it.

    Args:
        gdf (geopandas.GeoDataFrame): The IGEO7 grid GeoDataFrame to classify.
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