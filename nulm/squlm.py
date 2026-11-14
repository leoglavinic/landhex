"""
This module generates uniform landscapes on 'classic' grids of square cells, mirroring hexulm for IGEO7.
"""

import math
import warnings
from collections import deque
from collections.abc import Hashable
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import Point, Polygon, box

import _gridcore
from z7py import get_cell_area_m2

_ROOK = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN = _ROOK + ((-1, -1), (-1, 1), (1, -1), (1, 1))

def _neighbour_table_from_rowcol(rows: np.ndarray, cols: np.ndarray, eight_adj: bool) -> np.ndarray:
    """(N, 4) int32 table of the row positions of each cell's rook neighbours, in the order of _ROOK, or (N, 8) of its queen neighbours, in the order of _QUEEN (the rook ones first); -1 where a neighbour is not present. Where two cells share a row and column, the later one is found, as a dict built in row order keeps it."""
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    offsets = _QUEEN if eight_adj else _ROOK
    if len(rows) == 0:
        return np.empty((0, len(offsets)), dtype=np.int32)
    r = rows - rows.min() + 1
    c = cols - cols.min() + 1
    pos = np.full((int(r.max()) + 2, int(c.max()) + 2), -1, dtype=np.int32)
    pos[r, c] = np.arange(len(r), dtype=np.int32)
    return np.stack([pos[r + dr, c + dc] for dr, dc in offsets], axis=1)

def _grid_neighbour_table(gdf: gpd.GeoDataFrame, row: str, col: str, eight_adj: bool) -> np.ndarray:
    """(N, 4) int32 table of the row positions (not labels) of each cell's rook neighbours in gdf, or (N, 8) of its queen neighbours with eight_adj, the rook ones first; -1 where a neighbour is not present. The same neighbours as _grid_neighbours."""
    return _neighbour_table_from_rowcol(gdf[row].to_numpy(), gdf[col].to_numpy(), eight_adj)

def _grid_neighbours(gdf: gpd.GeoDataFrame, row: str, col: str, eight_adj: bool) -> dict[Hashable, set[Hashable]]:
    """Map each gdf row label to the set of other row labels that are rook (or, with eight_adj, queen) neighbours, restricted to cells actually present in gdf."""
    labels = list(gdf.index)
    table = _grid_neighbour_table(gdf, row, col, eight_adj)
    # a cell sharing its row and column with a later one is shadowed by it, as in a dict built in row order
    rows, cols = gdf[row].to_numpy(), gdf[col].to_numpy()
    shadowed = pd.DataFrame({'r': rows, 'c': cols}).duplicated(keep='last').to_numpy() if len(gdf) else np.zeros(0, dtype=bool)
    return {
        labels[i]: {labels[j] for j in nbrs if j >= 0}
        for i, nbrs in enumerate(table.tolist())
        if not shadowed[i]
    }

def _label_for_point(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float]) -> Hashable:
    """Row label of the cell containing start, a shapely Point or an (x, y) pair in gdf's CRS. Cell boundaries are inclusive, so a point on a shared edge or corner (the centre of an even-sized grid, say) resolves to the first of the cells meeting there rather than to none of them."""
    point = start if isinstance(start, Point) else Point(start)
    matches = gdf.index[gdf.geometry.intersects(point)]
    if len(matches) == 0:
        raise KeyError(f"point ({point.x}, {point.y}) does not fall inside any cell of gdf.")
    return matches[0]

def grid(bounds: tuple[float, float, float, float], cell_size: float, crs: Any, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Build a grid of square cells covering a rectangular extent.

    Every cell whose centre falls within the extent is laid out, i.e. the extent divided by the cell size rounded to the nearest whole number of cells per axis, and the cells are centred on the extent so that any overhang or slack (less than half a cell) is shared equally between its sides. This is the same rule as keeping the IGEO7 cells whose centroid lies within a clipping box, so that both grids cover about the same area. Rows count upwards from the bottom and columns rightwards from the left, so that (row, col) plays the role z7string plays for IGEO7: the sole source of adjacency for every function in this module and in sqlm. Cells are exactly equal-area in the given CRS.

    Args:
        bounds (tuple): The extent to fill as (minx, miny, maxx, maxy) in the unit of crs, e.g. a shapely geometry's .bounds or a GeoDataFrame's .total_bounds.
        cell_size (float): Side length of each cell in the unit of crs.
        crs: The coordinate reference system of bounds, in any form geopandas accepts. Should be metric for sqlm's per-hectare metrics to be meaningful.
        row (str): Name of the column that will hold each cell's row number. Default: 'row'
        col (str): Name of the column that will hold each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: The grid, one square cell per row, with integer row and col columns.
    """
    n_rows, n_cols, x0, y0 = _grid_layout(bounds, cell_size)
    rows, cols = (idx.ravel() for idx in np.indices((n_rows, n_cols)))
    geometry = shapely.box(x0 + cols * cell_size, y0 + rows * cell_size, x0 + (cols + 1) * cell_size, y0 + (rows + 1) * cell_size)
    return gpd.GeoDataFrame({row: rows, col: cols}, geometry=geometry, crs=crs)

def _grid_layout(bounds: tuple[float, float, float, float], cell_size: float) -> tuple[int, int, float, float]:
    """Number of rows and columns and the lower left corner (x0, y0) of the grid laid out by grid."""
    minx, miny, maxx, maxy = bounds
    n_rows, n_cols = round((maxy - miny) / cell_size), round((maxx - minx) / cell_size)
    x0 = minx + ((maxx - minx) - n_cols * cell_size) / 2
    y0 = miny + ((maxy - miny) - n_rows * cell_size) / 2
    return n_rows, n_cols, x0, y0

def checkerboard(gdf: gpd.GeoDataFrame, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with two landscape classes (0, 1) in a regular checkerboard pattern.

    The class is the parity of row + col, so no two rook-adjacent cells share a class; queen-adjacent (diagonal) cells always do. This is the square analogue of hexulm's three-colour checkerboard, which a hexagonal grid needs because its cells form triangles. No adjacency graph is involved.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing 0 or 1.
    """
    result = gdf.copy()
    result['class'] = (result[row] + result[col]) % 2
    return result

def rings_topo(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float], n_rings: int, n_classes: int, width: int, eight_adj: bool = False, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with k-rings around a starting cell, itself assigned class 0. Class assignment within (0 to n_classes-1) will 'loop around' until all cells are assigned or n_rings have been drawn, with remaining cells being assigned no class (pandas.NA).

    The k-ring is the set of cells at topological distance k from the start, found by breadth-first search over the adjacency graph exactly as hexulm.rings_topo does; here the adjacency is a choice, and it shapes the rings: rook adjacency gives diamonds (Manhattan distance), queen adjacency gives squares (Chebyshev distance).

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start (shapely.geometry.Point | tuple): Centre of the rings, as a point in gdf's CRS; the rings start from the cell containing it. Mirrors hexulm.rings_topo's Z7 string, which a square grid has no equivalent of: pass the centroid of the IGEO7 cell you would give there to centre both grids on the same place.
        n_rings (int): Number of k-rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (int): Width of each k-ring in cells, must be >0.
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    result = gdf.copy()
    neighbours = _grid_neighbours(result, row, col, eight_adj)

    start_label = _label_for_point(result, start)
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

def stripes_topo(gdf: gpd.GeoDataFrame, n_classes: int, width: int, row: str = 'row') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with stripes along its rows, i.e. running West to East.

    Mirrors hexulm.stripes_topo, whose stripes run along an arbitrarily chosen hexagonal axis: the stripe of a cell is its distance in rows from the row of gdf's first cell, so the pattern is anchored the same way. Rook and queen adjacency agree on this distance, hence no eight_adj parameter.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in cells, must be >0.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()
    result['class'] = ((result[row] - result[row].iloc[0]).abs() // width) % n_classes
    return result

def rings_phys(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float], n_rings: int, n_classes: int, width: float) -> gpd.GeoDataFrame:
    """Creates concentric rings around the centroid of the cell containing a starting point in a square-grid dataframe and assigns their classes to the grid cells. Cells outside the outermost ring are assigned no class (pandas.NA). The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is planar: distances are measured between cell centroids in gdf's CRS, which must therefore be metric. It mirrors hexulm.rings_phys, which measures the same distances geodesically.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start (shapely.geometry.Point | tuple): A point in gdf's CRS; the centroid of the cell containing it serves as the centre of the rings. Mirrors hexulm.rings_phys's Z7 string, which a square grid has no equivalent of: pass the centroid of the IGEO7 cell you would give there to centre both grids on the same place.
        n_rings (int): Number of rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (float): Width of each concentric ring in the unit of gdf.crs.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    result = gdf.copy()
    centre = result.geometry.loc[_label_for_point(result, start)].centroid
    ring = result.geometry.centroid.distance(centre) // width
    result['class'] = (ring % n_classes).where(ring < n_rings).astype('Int64')  # cells beyond the last ring become pd.NA
    return result

def stripes_phys(gdf: gpd.GeoDataFrame, n_classes: int, width: float, bearing: float) -> gpd.GeoDataFrame:
    """Creates stripes throughout a square-grid dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is planar: the stripes are bands of the given width in gdf's CRS, which must therefore be metric, laid out from the corner of gdf's bounding box that lies furthest across them. It mirrors hexulm.stripes_phys, which measures the same offsets geodesically.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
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

def _warn_if_not_metric(gdf: gpd.GeoDataFrame, subject: str) -> None:
    """Warn when gdf has no CRS or one not in metres, as subject (a plural noun phrase) is then measured in whatever unit it has."""
    if gdf.crs is None:
        warnings.warn(f'gdf has no CRS, so {subject} are taken to be in metres without any check.')
    elif (unit := gdf.crs.axis_info[0].unit_name) not in ('metre', 'meter'):
        warnings.warn(f'The CRS of gdf ({gdf.crs.name}) is in {unit}, not metres, so {subject} are in {unit} as well.')

def _assign_majority(grid: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, class_column: str) -> pd.Series:
    """Class of the polygons covering the largest share of each cell's area, as a Series indexed like grid, which must be in the CRS of polygons; NaN for cells no polygon overlaps. Unclassified (NaN) polygons compete as a class of their own, so a cell mostly covered by background stays background. Ties go to the class that sorts first, unclassified polygons last."""
    return _gridcore.assign_majority(grid, polygons, class_column)

class SquareGrid(_gridcore.CompactGrid):
    """A classified square grid held as its layout and an array of classes rather than as a GeoDataFrame, for grids too large for one; sqlm's functions accept it in place of a GeoDataFrame.

    The cells are those grid lays out for the same rows, columns, corner and cell size, in the same row-major order (rows counted from the bottom); each cell's class is a code into the sorted unique classes (-1 for no class). Adjacency and patches are computed once, on first use by sqlm, and kept with the grid, which is therefore not meant to be modified. grid[class_column], grid[row] and grid[col] give the columns as Series; to_geodataframe() and to_parquet() give the GeoDataFrame that from_polygons(compact=False) would return, and the GeoParquet file its to_parquet() would write.
    """
    def __init__(self, n_rows: int, n_cols: int, x0: float, y0: float, cell_size: float, crs, codes: np.ndarray, uniques: pd.Index, class_column: str, row: str = 'row', col: str = 'col'):
        super().__init__(codes, uniques, class_column)
        self.n_rows, self.n_cols, self.x0, self.y0, self.cell_size = int(n_rows), int(n_cols), x0, y0, cell_size
        self.crs = None if crs is None else pyproj.CRS.from_user_input(crs)
        self.row, self.col = row, col
        if len(self.codes) != self.n_rows * self.n_cols:
            raise ValueError("A SquareGrid holds one class code per cell.")

    def _columns(self) -> list[str]:
        return [self.row, self.col, 'geometry', self.class_column]

    def rows_cols(self, idx: np.ndarray | slice = slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """Row and column (int64) of the cells at positions idx."""
        positions = np.arange(len(self), dtype=np.int64)[idx]
        return positions // self.n_cols, positions % self.n_cols

    def __getitem__(self, column: str) -> pd.Series:
        if column in (self.row, self.col):
            rows, cols = self.rows_cols()
            return pd.Series(rows if column == self.row else cols, name=column)
        return super().__getitem__(column)

    def cell_bounds(self, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        """(n, 4) bounds of the cells at positions idx, exactly as grid computes them."""
        rows, cols = self.rows_cols(idx)
        s = self.cell_size
        return np.column_stack([self.x0 + cols * s, self.y0 + rows * s, self.x0 + (cols + 1) * s, self.y0 + (rows + 1) * s])

    def cells(self, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        """The polygons of the cells at positions idx, identical to grid's."""
        b = self.cell_bounds(idx)
        return shapely.box(b[:, 0], b[:, 1], b[:, 2], b[:, 3])

    def rings(self, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        """(n, 5, 2) closed rings of the cells at positions idx, in the vertex order of shapely.box."""
        b = self.cell_bounds(idx)
        x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        return np.stack([np.stack([x1, y0], 1), np.stack([x1, y1], 1), np.stack([x0, y1], 1), np.stack([x0, y0], 1), np.stack([x1, y0], 1)], axis=1)

    @property
    def side(self) -> float:
        """Side length of a cell as sqlm has always read it off a cell's bounds, (x0 + cell_size) - x0, which may differ from cell_size in the last bits."""
        return (self.x0 + 1 * self.cell_size) - (self.x0 + 0 * self.cell_size)

    @property
    def total_bounds(self) -> np.ndarray:
        if len(self) == 0:
            return np.full(4, np.nan)
        first, last = self.cell_bounds(np.array([0])), self.cell_bounds(np.array([len(self) - 1]))
        return np.array([first[0, 0], first[0, 1], last[0, 2], last[0, 3]])

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """The grid as a GeoDataFrame, as from_polygons(compact=False) returns it."""
        rows, cols = self.rows_cols()
        result = gpd.GeoDataFrame({self.row: rows, self.col: cols}, geometry=self.cells(), crs=self.crs)
        result[self.class_column] = self.classes().array
        return result

    def to_parquet(self, path, chunk: int = 1 << 20) -> None:
        """Write the grid to a GeoParquet file, chunk rows at a time; the file is the same as to_geodataframe().to_parquet(path) writes."""
        import pyarrow as pa
        first = int(np.argmax(self.codes >= 0)) if len(self) else 0
        rows, cols = self.rows_cols(np.array([first]))
        template = gpd.GeoDataFrame({self.row: rows, self.col: cols}, geometry=self.cells(np.array([first])), crs=self.crs)
        template[self.class_column] = self.classes().iloc[[first]].reset_index(drop=True).array
        schema = _gridcore.geoparquet_schema(template, len(self), self.total_bounds)
        types = [schema.field(name).type for name in schema.names]

        def columns(start, stop):
            rows, cols = self.rows_cols(slice(start, stop))
            return [
                pa.array(rows, type=types[0]),
                pa.array(cols, type=types[1]),
                _gridcore.wkb_polygons(self.rings(slice(start, stop)), str(types[2]).startswith('large_')),
                _gridcore.class_array(self.codes[start:stop], self.uniques, types[3]),
            ]
        _gridcore.write_geoparquet(path, schema, len(self), columns, chunk)

    @classmethod
    def read_parquet(cls, path, class_column: str, cell_size: float, row: str = 'row', col: str = 'col') -> 'SquareGrid':
        """Read a grid written by to_parquet (or by GeoDataFrame.to_parquet from from_polygons' result) back into a SquareGrid. The cell size cannot be read back exactly from the coordinates, so it must be given, e.g. get_cell_area_m2(resolution) ** 0.5 for a grid from from_polygons; it is checked against the first cell."""
        import json
        import pyarrow.parquet as pq
        file = pq.ParquetFile(path)
        table = file.read(columns=[row, col, class_column])
        rows, cols = table.column(row).to_numpy(), table.column(col).to_numpy()
        n_rows, n_cols = (int(rows.max()) + 1, int(cols.max()) + 1) if len(rows) else (0, 0)
        expected_rows, expected_cols = np.divmod(np.arange(n_rows * n_cols, dtype=np.int64), max(n_cols, 1))
        if len(rows) == 0 or len(rows) != n_rows * n_cols or not (np.array_equal(rows, expected_rows) and np.array_equal(cols, expected_cols)):
            raise ValueError("The file does not hold a complete grid in row-major order, as from_polygons writes it.")
        geo = json.loads(file.schema_arrow.metadata[b'geo'])
        column = geo['primary_column']
        x0, y0, maxx, maxy = shapely.from_wkb(file.read_row_group(0, columns=[column]).column(column)[0].as_py()).bounds  # only the first cell's
        if (x0 + 1 * cell_size, y0 + 1 * cell_size) != (maxx, maxy):
            raise ValueError(f"cell_size {cell_size!r} does not reproduce the grid's first cell.")
        crs = geo['columns'][column].get('crs')
        crs = pyproj.CRS.from_json_dict(crs) if crs else None
        codes, uniques = _gridcore.factorize_classes(table.column(class_column).to_pandas())
        return cls(n_rows, n_cols, x0, y0, cell_size, crs, codes, uniques, class_column, row, col)

def from_polygons(gdf: gpd.GeoDataFrame, resolution: int, class_column: str, compact: bool = False, chunk_rows: int = 256) -> gpd.GeoDataFrame | SquareGrid:
    """Build a square grid covering the bounding box of a GeoDataFrame of classified polygons and classify its cells by the majority rule. Mirrors hexulm.from_polygons.

    The cells have the area of an IGEO7 cell of the given resolution, as tabulated by z7py, and are laid out as by grid, except that each axis holds as many whole cells as it takes to cover the bounding box rather than the nearest number: the cells cover all of it, overhanging opposite edges equally by less than a cell in total. Each cell takes the class of the polygons covering the largest share of its area, summed per class; cells overlapping no polygon get no class (NaN, or pandas.NA for integer classes), and unclassified polygons compete as a class of their own. The grid is built in the CRS of gdf, which must therefore be metric for the cells to have the intended area.

    Large grids (millions of cells) do not fit in memory as a GeoDataFrame; with compact, the grid is returned as a SquareGrid instead, classified chunk_rows rows at a time, which every function of sqlm accepts.

    Args:
        gdf (geopandas.GeoDataFrame): The classified polygons.
        resolution (int): The IGEO7 resolution whose cell area the square cells take, between 0 and 15.
        class_column (str): Name of the gdf column containing the class of each polygon; the cells' classes are written to a column of the same name.
        compact (bool): Whether to return a SquareGrid rather than a GeoDataFrame. Default: False
        chunk_rows (int): Number of grid rows classified at a time with compact. Default: 256

    Returns:
        geopandas.GeoDataFrame | SquareGrid: The classified grid in the CRS of gdf, with integer 'row' and 'col' columns as produced by grid and a class_column containing each cell's majority class; a SquareGrid holding the same with compact.
    """
    _warn_if_not_metric(gdf, 'the side lengths of the cells')
    cell_size = get_cell_area_m2(resolution) ** 0.5  # side length of a square with the area of one IGEO7 cell
    minx, miny, maxx, maxy = gdf.total_bounds
    # whole cells enough to cover each axis (less a tolerance, so an exact fit gains no extra cell from rounding error), centred on the box
    half_width = math.ceil((maxx - minx) / cell_size - 1e-9) * cell_size / 2
    half_height = math.ceil((maxy - miny) / cell_size - 1e-9) * cell_size / 2
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    bounds = (cx - half_width, cy - half_height, cx + half_width, cy + half_height)

    if not compact:
        result = grid(bounds, cell_size, gdf.crs)
        result[class_column] = _assign_majority(result, gdf, class_column)
        return result

    n_rows, n_cols, x0, y0 = _grid_layout(bounds, cell_size)
    geoms, pcodes, uniques = _gridcore.prepare_polygons(gdf, class_column)
    n_codes = len(uniques) + 1
    result = SquareGrid(n_rows, n_cols, x0, y0, cell_size, gdf.crs, np.full(n_rows * n_cols, -1, dtype=np.int32), uniques, class_column)
    if len(result) and len(geoms):
        extent = (x0, y0, x0 + n_cols * cell_size, y0 + n_rows * cell_size)
        classifier = _gridcore.MajorityClassifier(geoms, pcodes, n_codes, extent, cell_size / 2)
        close_pos = []
        for start in range(0, len(result), chunk_rows * n_cols):
            span = np.arange(start, min(start + chunk_rows * n_cols, len(result)))
            found, close = classifier.classify(result.cell_bounds(span), lambda idx: result.cells(span[idx]))
            found[found == n_codes - 1] = -1  # unclassified polygons won
            result.codes[span] = found
            close_pos.append(span[close])
        close_pos = np.concatenate(close_pos)
        _gridcore.resolve_close(result.codes, close_pos, result.cells(close_pos), gdf.crs, gdf, class_column, uniques)
    return result
