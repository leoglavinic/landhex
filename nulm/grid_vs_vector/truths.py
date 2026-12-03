"""
Vector truth generators of the grid vs. vector experiment (brief §4): neutral landscapes as contoured continuous fields (route A) or natively built piecewise-constant fields (route B), and deterministic uniform landscapes (route C).

Every truth is a GeoDataFrame in the experiment's CRS with integer classes 0 … k-1 in a 'class' column (int64), single-part polygons forming a clean coverage of the truth domain, an axis-aligned square centred on C. No truth is polygonised from a raster in the grid frame, so that no grid is favoured by pixel edges aligned with its own.
"""

import math
import warnings
from collections.abc import Callable
from typing import Any

import contourpy
import geopandas as gpd
from nlmpy import nlmpy
import numpy as np
import shapely
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import MultiPoint, Point, Polygon

from grid_vs_vector import config
from grid_vs_vector.grids import GridSet
import vectlm

PRECISION = 1e-3  # metres, the grid vectlm.validate_coverage snaps to


# ======== SHARED ========

def domain(grids: GridSet, params: dict[str, Any]) -> Polygon:
    """The truth domain of a configuration: the axis-aligned square centred on C with half-side r_max + 2 * max(g, c), g being its feature scale."""
    half = grids.r_max + 2 * max(config.feature_scale_m(params), grids.cell_size)
    cx, cy = grids.centre
    # corners on the precision grid, so that snapping the truth leaves its outline, and hence its area, unchanged
    return shapely.set_precision(shapely.box(cx - half, cy - half, cx + half, cy + half), PRECISION)


def footprint_union(grids: GridSet) -> Polygon:
    """The union of the square and the hex footprint, over which class thresholds are taken."""
    return shapely.union(grids.square_footprint, grids.hex_footprint)


def thresholds(values: np.ndarray, weights: np.ndarray, proportions: list[float]) -> np.ndarray:
    """Area-weighted quantile thresholds τ_1 … τ_(k-1) of values, so that class j holds the values in [τ_j, τ_(j+1)) and receives about proportions[j] of the total weight, class 0 the lowest values.

    Each value is placed at the midpoint of its share of the cumulative weight, and τ_j is the smallest value whose midpoint lies beyond the cumulative proportion of classes 0 … j-1; with fine samples of a continuous field this is the ordinary weighted quantile, with a few large pieces it gives each piece to the class its weight mostly falls in.

    Args:
        values (numpy.ndarray): The values, one per sample or piece.
        weights (numpy.ndarray): The area each value stands for within the footprints; at least one must be positive.
        proportions (list[float]): Target proportions of the k classes, summing to 1.

    Returns:
        numpy.ndarray: The k-1 thresholds, non-decreasing; +inf for a class no value reaches.
    """
    order = np.argsort(values, kind='mergesort')
    v, w = values[order], weights[order]
    keep = w > 0
    v, w = v[keep], w[keep]
    midpoints = (np.cumsum(w) - w / 2) / w.sum()
    cumulative = np.cumsum(proportions)[:-1]
    index = np.searchsorted(midpoints, cumulative, side='right')
    return np.array([v[i] if i < len(v) else np.inf for i in index])


def classify(values: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Class of each value given the thresholds: the number of thresholds it reaches."""
    return np.searchsorted(taus, values, side='right').astype(np.int64)


def rotate_about(geoms: np.ndarray, theta_deg: float, centre: tuple[float, float]) -> np.ndarray:
    """geoms, given in a frame centred on the origin, rotated anticlockwise by theta_deg and translated so that the origin lands on centre."""
    ct, st = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    cx, cy = centre
    return shapely.transform(geoms, lambda xy: np.column_stack([cx + ct * xy[:, 0] - st * xy[:, 1], cy + st * xy[:, 0] + ct * xy[:, 1]]))


def coverage_from_pieces(geoms: np.ndarray, classes: np.ndarray, area: Polygon, crs: Any = config.CRS) -> gpd.GeoDataFrame:
    """Turn pieces that partition area (up to floating-point noise) into a clean coverage of it.

    The pieces' boundaries are noded together on the precision grid, the faces of the resulting linework are polygonised, each face takes the class of the piece it overlaps most, and the faces are dissolved per class with a coverage union, which keeps every shared vertex. Neighbouring polygons therefore share their edges exactly, as vectlm requires, however the pieces were computed.

    Args:
        geoms (numpy.ndarray): The pieces, polygonal.
        classes (numpy.ndarray): The integer class of each piece.
        area (shapely.Polygon): The region the pieces partition; faces outside it are dropped.
        crs: CRS of the result. Default: the experiment's

    Returns:
        geopandas.GeoDataFrame: Single-part polygons with an int64 'class' column, validated with vectlm.validate_coverage.
    """
    # The intersection can return a GeometryCollection, a polygon with stray lines or points where a piece touches the edge of area along a
    # side (as on the jagged hex footprint). shapely.boundary is undefined for collections and returns None, so such a piece's outline would be
    # missing from the linework and the faces on either side of it would merge; only the polygonal parts are kept, each with its piece's class.
    parts, index = shapely.get_parts(shapely.intersection(geoms, area), return_index=True)
    parts, inner = shapely.get_parts(parts, return_index=True)  # a collection may hold a MultiPolygon
    index = index[inner]
    keep = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 0)
    geoms, classes = parts[keep], np.asarray(classes)[index[keep]]

    linework = shapely.union_all(np.append(shapely.boundary(geoms), area.boundary), grid_size=PRECISION)
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(linework)))
    faces = faces[shapely.area(faces) > 0]
    faces = faces[shapely.contains_properly(area.buffer(PRECISION), shapely.point_on_surface(faces))]

    tree = shapely.STRtree(geoms)
    face_idx, piece_idx = tree.query(faces, predicate='intersects')
    overlap = shapely.area(shapely.intersection(faces[face_idx], geoms[piece_idx]))
    best = {}
    for f, p, a in zip(face_idx, piece_idx, overlap):
        if a > best.get(f, (None, -1.0))[1]:
            best[f] = (p, a)
    face_class = np.array([classes[best[f][0]] if f in best else -1 for f in range(len(faces))])
    assert (face_class >= 0).all(), f'{(face_class < 0).sum()} faces overlap no piece'

    polys, polys_class = [], []
    for value in np.unique(face_class):
        merged = shapely.coverage_union_all(faces[face_class == value])
        parts = shapely.get_parts(merged)
        polys.extend(parts)
        polys_class.extend([value] * len(parts))
    gdf = gpd.GeoDataFrame({'class': np.asarray(polys_class, dtype=np.int64)}, geometry=polys, crs=crs)
    gdf = gdf[gdf.geometry.geom_type == 'Polygon'].reset_index(drop=True)
    return vectlm.validate_coverage(gdf, grid_size=PRECISION)


# ======== ROUTE A: CONTOURED CONTINUOUS FIELDS ========

def _sampling_axes(area: Polygon, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned sample coordinates spanning area's bounds exactly, no coarser than spacing."""
    minx, miny, maxx, maxy = area.bounds
    nx = math.ceil((maxx - minx) / spacing) + 1
    ny = math.ceil((maxy - miny) / spacing) + 1
    return np.linspace(minx, maxx, nx), np.linspace(miny, maxy, ny)


def _region_at_least(generator: contourpy.ContourGenerator, tau: float, z_max: float) -> shapely.Geometry:
    """The region where the contoured field is at least tau, as one (multi)polygon."""
    if not np.isfinite(tau) or tau > z_max:
        return Polygon()
    points, offsets = generator.filled(tau, z_max + 1)
    polygons = []
    for pts, offs in zip(points, offsets):
        rings = [pts[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
        polygons.append(shapely.make_valid(Polygon(rings[0], rings[1:])))
    return shapely.union_all(polygons) if polygons else Polygon()


def _off_plateaus(taus: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Thresholds moved off plateau values of the sampled field: a threshold equal to a value taken by more than one sample (a flat region, as in randomClusterNN's piecewise-constant lattice) would be contoured along the plateau itself, giving degenerate regions that touch at single points. It is lowered to the midpoint with the next lower sampled value, so the plateau stays in the upper class and the contour runs through the ramp around it."""
    # The linear interpolation reproduces a plateau's value only up to rounding, so samples within a tolerance of the threshold count as
    # the plateau, and the threshold moves to the midpoint with the first value below that tolerance; with exact equality, the "next lower
    # value" was the plateau itself one rounding step down, the midpoint rounded back onto the plateau, and the contours ran along it.
    values = np.unique(Z)
    tol = 1e-9 * float(values[-1] - values[0]) if len(values) else 0.0
    out = np.array(taus, dtype=float)
    for i, tau in enumerate(out):
        on_plateau = np.count_nonzero(np.abs(Z - tau) <= tol) > 1
        below = np.searchsorted(values, tau - tol, side='left')  # values[below - 1] is the largest value below the tolerance
        if on_plateau and below > 0:
            out[i] = (values[below - 1] + tau) / 2
    return out


def contour_truth(field: Callable[[np.ndarray, np.ndarray], np.ndarray], spacing: float, area: Polygon, fp_union: Polygon, proportions: list[float]) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """Route A: sample a continuous field on a fine axis-aligned lattice over area, class it by area-weighted quantiles over the footprints and contour the classes.

    Args:
        field (callable): f(x, y) on arrays of grid-frame coordinates.
        spacing (float): Largest spacing of the sampling lattice, in metres.
        area (shapely.Polygon): The truth domain.
        fp_union (shapely.Polygon): The union of both footprints, over which the quantiles are taken.
        proportions (list[float]): Target class proportions.

    Returns:
        tuple: The truth and a dict with the thresholds' count of sampled values within the footprints.
    """
    xs, ys = _sampling_axes(area, spacing)
    X, Y = np.meshgrid(xs, ys)
    Z = field(X, Y)
    inside = shapely.contains_xy(fp_union, X, Y)
    taus = _off_plateaus(thresholds(Z[inside], np.ones(inside.sum()), proportions), Z)

    generator = contourpy.contour_generator(xs, ys, Z, fill_type='OuterOffset')
    z_max = float(Z.max())
    k = len(proportions)
    pieces, classes = [], []
    covered = Polygon()
    for j in range(k - 1, 0, -1):
        region = _region_at_least(generator, taus[j - 1], z_max)
        piece = shapely.difference(region, covered)
        pieces.append(piece)
        classes.append(j)
        covered = shapely.union(covered, region)
    pieces.append(shapely.difference(area, covered))
    classes.append(0)

    pieces_flat, classes_flat = [], []
    for piece, value in zip(pieces, classes):
        parts = [p for p in shapely.get_parts(piece) if p.geom_type == 'Polygon' and p.area > 0]
        pieces_flat += parts
        classes_flat += [value] * len(parts)
    truth = coverage_from_pieces(np.array(pieces_flat, dtype=object), np.array(classes_flat), area)
    return truth, {'n_samples_in_footprints': int(inside.sum())}


def _lattice_field(generator: str, params: dict[str, Any], grids: GridSet, area: Polygon, rng: np.random.Generator) -> tuple[Callable, dict[str, float]]:
    """An nlmpy field on a lattice of cell size g, rotated by θ and offset by (u, v) relative to the grid frame, interpolated linearly between the lattice cell centres."""
    g = params['g_cells'] * grids.cell_size
    theta = float(rng.uniform(0, 360))
    u, v = (float(x) for x in rng.uniform(0, g, 2))
    ct, st = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    cx, cy = grids.centre

    half = (area.bounds[2] - area.bounds[0]) / 2
    reach = half * (abs(ct) + abs(st)) + 2 * g  # the rotated domain, the offset and one lattice cell of margin
    n = 2 * math.ceil(reach / g)
    centres = (np.arange(n) + 0.5 - n / 2) * g

    if generator == 'random':
        array = nlmpy.random(n, n)
    elif generator == 'mpd':
        array = nlmpy.mpd(n, n, params['h'])
    elif generator == 'randomClusterNN':
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=DeprecationWarning, message='.*ndimage.measurements.*')
            array = nlmpy.randomClusterNN(n, n, params['p'], n='4-neighbourhood')
    else:
        raise ValueError(generator)
    interpolator = RegularGridInterpolator((centres, centres), array, method='linear')

    def field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx, dy = x - cx, y - cy
        qx = ct * dx + st * dy - u  # into the lattice frame: rotate by -θ, then remove the offset
        qy = -st * dx + ct * dy - v
        return interpolator(np.column_stack([qy.ravel(), qx.ravel()])).reshape(x.shape)

    return field, {'theta_deg': theta, 'u_m': u, 'v_m': v, 'lattice_n': n}


def _gradient_field(generator: str, grids: GridSet, rng: np.random.Generator) -> tuple[Callable, dict[str, float]]:
    """An analytic gradient in the grid frame: planar at bearing β, edge-shaped across a centre line through C + (a, b), or the distance to a source within the square footprint."""
    cx, cy = grids.centre
    c = grids.cell_size
    if generator == 'planarGradient':
        beta = float(rng.uniform(0, 360))
        sb, cb = math.sin(math.radians(beta)), math.cos(math.radians(beta))
        return (lambda x, y: (x - cx) * sb + (y - cy) * cb), {'beta_deg': beta}
    if generator == 'edgeGradient':
        beta = float(rng.uniform(0, 360))
        a, b = (float(x) for x in rng.uniform(-c / 2, c / 2, 2))
        across = math.radians(beta + 90)
        sb, cb = math.sin(across), math.cos(across)
        return (lambda x, y: -np.abs((x - cx - a) * sb + (y - cy - b) * cb)), {'beta_deg': beta, 'a_m': a, 'b_m': b}
    if generator == 'distanceGradient':
        minx, miny, maxx, maxy = grids.square_footprint.bounds
        sx, sy = float(rng.uniform(minx, maxx)), float(rng.uniform(miny, maxy))
        return (lambda x, y: np.hypot(x - sx, y - sy)), {'src_dx_m': sx - cx, 'src_dy_m': sy - cy}
    raise ValueError(generator)


# ======== ROUTE B: PIECEWISE-CONSTANT VECTOR FIELDS ========

def _classify_pieces(pieces: np.ndarray, values: np.ndarray, fp_union: Polygon, area: Polygon, proportions: list[float]) -> gpd.GeoDataFrame:
    """Class pieces by the area-weighted quantiles of their values over the footprints and turn them into a coverage of area."""
    weights = shapely.area(shapely.intersection(pieces, fp_union))
    taus = thresholds(values, weights, proportions)
    return coverage_from_pieces(pieces, classify(values, taus), area)


def _element_truth(params: dict[str, Any], grids: GridSet, area: Polygon, fp_union: Polygon, rng: np.random.Generator) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """randomElementNN: Voronoi cells of uniformly placed points, each with a value from U(0, 1)."""
    c = grids.cell_size
    half = (area.bounds[2] - area.bounds[0]) / 2
    n_elements = max(1, round(area.area / (params['element_cells'] * c ** 2)))
    theta = float(rng.uniform(0, 360))
    points = rng.uniform(-half, half, (n_elements, 2))
    values = rng.uniform(0, 1, n_elements)
    if n_elements == 1:
        cells = np.array([area])
    else:
        envelope = shapely.box(-3 * half, -3 * half, 3 * half, 3 * half)
        diagram = shapely.voronoi_polygons(MultiPoint(points), extend_to=envelope, ordered=True)
        cells = rotate_about(np.asarray(shapely.get_parts(diagram)), theta, grids.centre)
    truth = _classify_pieces(cells, values, fp_union, area, params_proportions(params))
    return truth, {'theta_deg': theta, 'n_elements': n_elements}


def _hexagon(width: float) -> np.ndarray:
    """Vertices of a regular hexagon of flat-to-flat width, centred on the origin, with two sides parallel to the x-axis."""
    radius = width / math.sqrt(3)
    angles = np.radians(np.arange(0, 360, 60))
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _painter_truth(generator: str, params: dict[str, Any], grids: GridSet, area: Polygon, fp_union: Polygon, rng: np.random.Generator) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """randomRectangularCluster and randomHexCluster: shapes of random size and value painted over one another, later ones on top, until they cover the domain (in a lattice frame rotated by θ about C)."""
    c = grids.cell_size
    min_l, max_l = params['minL_cells'] * c, params['maxL_cells'] * c
    theta = float(rng.uniform(0, 360))
    ct, st = abs(math.cos(math.radians(theta))), abs(math.sin(math.radians(theta)))
    half = (area.bounds[2] - area.bounds[0]) / 2 * (ct + st)  # the lattice-frame square that holds the rotated domain
    lattice_domain = shapely.box(-half, -half, half, half)
    margin_x = max_l if generator == 'randomRectangularCluster' else 2 * max_l / math.sqrt(3)  # the shapes' largest bounding box

    shapes, values = [], []
    uncovered = lattice_domain
    while not uncovered.is_empty:
        batch = []
        for _ in range(25):
            if generator == 'randomRectangularCluster':
                w, h = rng.uniform(min_l, max_l, 2)
                x0, y0 = rng.uniform(-half - max_l, half), rng.uniform(-half - max_l, half)
                shape = shapely.box(x0, y0, x0 + w, y0 + h)
            else:
                width = rng.uniform(min_l, max_l)
                x0, y0 = rng.uniform(-half - margin_x, half), rng.uniform(-half - max_l, half)
                vertices = _hexagon(width)
                shape = Polygon(vertices + [x0 - vertices[:, 0].min(), y0 - vertices[:, 1].min()])
            batch.append(shape)
            values.append(rng.uniform(0, 1))
        shapes += batch
        uncovered = shapely.difference(uncovered, shapely.union_all(batch))

    # visible part of each shape, from the last painted down, until the domain is covered
    pieces, piece_values = [], []
    uncovered = lattice_domain
    for shape, value in zip(reversed(shapes), reversed(values)):
        visible = shapely.intersection(shape, uncovered)
        if not visible.is_empty:
            for part in shapely.get_parts(visible):
                if part.geom_type == 'Polygon' and part.area > 0:
                    pieces.append(part)
                    piece_values.append(value)
            uncovered = shapely.difference(uncovered, shape)
            if uncovered.is_empty:
                break
    pieces = rotate_about(np.array(pieces, dtype=object), theta, grids.centre)
    truth = _classify_pieces(pieces, np.array(piece_values), fp_union, area, params_proportions(params))
    return truth, {'theta_deg': theta, 'n_shapes': len(shapes), 'n_visible': len(pieces)}


# ======== ROUTE C: UNIFORM LANDSCAPES ========

def _stripes_truth(params: dict[str, Any], grids: GridSet, area: Polygon) -> gpd.GeoDataFrame:
    """Bands of width w at bearing β, one centred on C (class 0), band j of class j mod k."""
    w = params['w_cells'] * grids.cell_size
    beta = math.radians(params['bearing_deg'])
    along = np.array([math.sin(beta), math.cos(beta)])
    across = np.array([math.cos(beta), -math.sin(beta)])
    C = np.array(grids.centre)
    corners = shapely.get_coordinates(area)[:-1] - C
    offsets = corners @ across
    length = 2 * np.abs(corners).max() * math.sqrt(2)
    j_min, j_max = math.floor(offsets.min() / w - 0.5), math.ceil(offsets.max() / w + 0.5)

    bands, classes = [], []
    for j in range(j_min, j_max + 1):
        lo, hi = (j - 0.5) * w, (j + 0.5) * w
        ring = [C + lo * across - length * along, C + hi * across - length * along, C + hi * across + length * along, C + lo * across + length * along]
        bands.append(shapely.intersection(Polygon(ring), area))
        classes.append(j % params['k'])
    return coverage_from_pieces(np.array(bands, dtype=object), np.array(classes), area)


def _rings_truth(params: dict[str, Any], grids: GridSet, area: Polygon) -> gpd.GeoDataFrame:
    """Annuli of width w around C, ring i of class i mod k; the outermost ring takes the rest of the domain, so no background remains."""
    w = params['w_cells'] * grids.cell_size
    n_rings = math.ceil((grids.r_max + grids.cell_size) / w) + 1
    centre = Point(grids.centre)
    discs = [centre.buffer(i * w, quad_segs=64) if i else Polygon() for i in range(n_rings)]
    rings = [shapely.difference(discs[i + 1], discs[i]) for i in range(n_rings - 1)]
    rings.append(shapely.difference(area, discs[-1]))
    classes = [i % params['k'] for i in range(n_rings)]
    return coverage_from_pieces(np.array(rings, dtype=object), np.array(classes), area)


# ======== ENTRY POINT ========

def params_proportions(params: dict[str, Any]) -> list[float]:
    """The target class proportions of a configuration."""
    return list(params['weights'])


def generate(params: dict[str, Any], grids: GridSet, rng: np.random.Generator | None = None) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """Generate the vector truth of one replicate of a configuration.

    Args:
        params (dict): The configuration's parameters (in cells), including 'family' and 'generator'.
        grids (GridSet): The grids of the configuration's extent N, from stage 0.
        rng (numpy.random.Generator): The replicate's own generator; nlmpy's legacy global RNG must have been seeded by the caller. Unused for uniform landscapes. Default: None

    Returns:
        tuple: The truth (GeoDataFrame with an int64 'class' column, single-part polygons, valid coverage of the truth domain) and a dict of placement parameters (θ, u, v, β, …) and generator diagnostics.
    """
    generator = params['generator']
    area = domain(grids, params)
    fp_union = footprint_union(grids)
    proportions = params_proportions(params)

    if generator in config.LATTICE_GENERATORS:
        field, placement = _lattice_field(generator, params, grids, area, rng)
        spacing = min(grids.cell_size, params['g_cells'] * grids.cell_size) / 8
        truth, info = contour_truth(field, spacing, area, fp_union, proportions)
    elif generator in config.GRADIENT_GENERATORS:
        field, placement = _gradient_field(generator, grids, rng)
        truth, info = contour_truth(field, grids.cell_size / 8, area, fp_union, proportions)
    elif generator == 'randomElementNN':
        truth, placement = _element_truth(params, grids, area, fp_union, rng)
        info = {}
    elif generator in config.PAINTER_GENERATORS:
        truth, placement = _painter_truth(generator, params, grids, area, fp_union, rng)
        info = {}
    elif generator == 'stripes':
        truth, placement, info = _stripes_truth(params, grids, area), {}, {}
    elif generator == 'rings':
        truth, placement, info = _rings_truth(params, grids, area), {}, {}
    else:
        raise ValueError(f'unknown generator {generator!r}')

    truth = truth.explode(index_parts=False).reset_index(drop=True)
    truth['class'] = truth['class'].astype(np.int64)
    return truth, {**placement, **info}
