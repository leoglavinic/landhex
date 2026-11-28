# Making `estonia/estonia.ipynb` fast: findings and implementation plan

This document is for the engineer or coding agent who will implement the speed-up. It is self-contained: it describes what the notebook does, why it currently cannot finish, what to change, and reference code that was prototyped and checked against the current implementation.

Nothing in the repository has been changed yet. All numbers below were measured on the author's laptop (Intel i5-8265U, 4 cores / 8 threads, 8 GB RAM, Windows 11), mostly on battery with the CPU throttled to about 1.5 GHz. Treat absolute timings as rough; on mains power they are roughly 2–3 times better.

## 1. What the notebook does

The notebook kernel is the venv `C:\Users\Leo\geo-env` (Python 3.12.10, geopandas 1.1.4, shapely 2.1.2, numba 0.67, scipy 1.18, rasterio 1.5.1, pyogrio 0.11.1). It is not the pixi environment; only `dggrid.exe` is taken from `.pixi/envs/geo-env/Library/bin`.

**Input.** `estonia/landscapes/alutaguse_etak_tyyp_t.gpkg`: 5,360 single-part valid polygons, 337,964 vertices, 10 classes in the int32 column `kood`, EPSG:3301, covering exactly 650000–675000 / 6550000–6575000 (25 × 25 km). The largest polygon has 20,341 vertices; 21 polygons with more than 1,000 vertices cover 82 % of the area. The polygon areas sum to 625.00015 km², so the coverage has about 149 m² of sliver overlap. A second file, `haanja_etak_tyyp_t.gpkg`, has 22,418 polygons and 1.2M vertices on the same extent size.

**Steps.**

1. Read the polygons and reproject to EPSG:3301 if the CRS is not metric.
2. `hexulm.from_polygons(gdf, 14, 'kood')`: DGGRID generates every IGEO7 resolution-14 cell overlapping the bounding box; each cell gets the class covering most of its area. Saved with `to_parquet`.
3. `squlm.from_polygons(gdf, 14, 'kood')`: a square grid with the same cell area (side 8.6718 m), classified the same way. Saved with `to_parquet`.
4. Ten metrics (SHDI, NP, PD, AREA_MN, ED, SHAPE_MN_circle, SHAPE_MN, PAFRAC, PLADJ, ENN_MN) for four variants (vector, hexagon, square rook, square queen), one function call each, with the CSV rewritten after every call.

**Scale.** A resolution-14 cell is 75.2 m². DGGRID generates 8,287,196 hexagons, of which 8,273,003 overlap the box. The square grid is 2883 × 2883 = 8,311,689 cells.

**Outputs (these must stay the same).**

| File | Content |
|---|---|
| `output/<stub>_res14_hexgrid.parquet` | GeoParquet, EPSG:4326, RangeIndex, columns `z7string` (str), `geometry` (DGGRID's 7-point rings), `kood` (Int64) |
| `output/<stub>_res14_sqgrid.parquet` | GeoParquet, EPSG:3301, RangeIndex, columns `row`, `col` (int64, row-major, rows counted from the bottom), `geometry`, `kood` (Int64) |
| `output/<stub>_res14_metrics.csv` | index `metric`, columns `vector`, `hexagon`, `square_rook`, `square_queen` |

## 2. Why it never finishes

| # | Cause | Where | Measured | For this run |
|---|---|---|---|---|
| 0 | `pyarrow` is not installed | `ls_hex.to_parquet(...)` | raises `ImportError: Missing optional dependency 'pyarrow.parquet'` | the run crashes at the first save, after the hex grid is built |
| 1 | Every cell is a shapely polygon in a GeoDataFrame | both `from_polygons` | 601 bytes per hexagon, 361 per square | 5.0 GB + 3.0 GB before any copy (`to_crs`, overlay pieces); the machine has 8 GB, so it swaps |
| 2 | Hex adjacency through scalar z7py calls | `hexulm._dggs_neighbours` | 1.5 ms per cell | about 3.4 h per call; the notebook triggers 12 calls (about 41 h). The returned dict of sets alone is about 4.4 GB |
| 3 | `gpd.overlay` of each cell with whole polygons | `_assign_majority` in `hexulm` and `squlm` | 1.8 ms (hex) and 2.1 ms (square) per cell against the real polygons | about 4.2 h + 4.8 h |
| 4 | DGGRID clips every candidate cell against a 400-vertex polygon | `hexulm.from_polygons` | 44 min for the full grid (14.2M cells tested, 8.29M accepted) | 44 min on battery, perhaps 15 min on mains |
| 5 | Python loop over `box()` | `squlm.grid` | 65 µs per cell | about 9 min |
| 6 | One pyproj call per cell through shapely objects | `hexlm._geodesic_sides` | 69–348 µs per cell | 10–48 min per call, called by ED and SHAPE_MN_circle |
| 7 | Dict/set/deque loops over cells; `gdf.geometry[label].exterior.coords` per cell | `patches`, `_patch_cells_and_sides`, PLADJ, ED | 3–10 µs per cell and call on squares | minutes per call, several GB of dicts |
| 8 | Patches and adjacency recomputed in every metric | `hexlm`, `sqlm` | patches 7× (hex) and 14× (square); `_grid_neighbours` 23× | multiplies rows 2 and 7 |
| 9 | ENN dissolves every patch and searches nearest patches with brute-force distances | `mean_euclidean_nearest_neighbor_distance` | about 60 µs per cell on a 1 km window | at least 8 min each, growing faster than linearly |
| 10 | Vector adjacency and shared edges recomputed per metric | `vectlm` | 81 s for all vector metrics | not a bottleneck |

The numba dispatch overhead in row 2 comes from calling jitted z7py functions with `np.uint64` scalars from Python: `index_to_z7string` alone makes 16 such calls per neighbour.

Taken together the current code needs more than two days even without swapping.

Two smaller observations: notebook cell 2 creates a `DGGRIDv7` instance that is never used, and `dggrid4py`'s `run()` calls `os.chdir`, so it must not be used from several threads.

## 3. Target design

Three principles:

1. **Arrays, not objects.** A grid is a class-code array plus either a (N, 7, 2) coordinate array (hexagons) or an origin and cell size (squares). Adjacency is an (N, k) int32 table of row positions with −1 for "absent". Shapely geometries are only created for the few cells that need exact geometry.
2. **Do each expensive thing once.** Adjacency, patch labels and per-cell geodesic measures are computed once per grid and reused by all metrics.
3. **Stream the big I/O.** DGGRID's FlatGeobuf is read as Arrow batches and the parquet is written in chunks, so memory stays bounded.

Measured with prototypes at full scale (same machine, on battery):

| Stage | Time | Notes |
|---|---|---|
| DGGRID, as now | 44 min | unchanged single run |
| DGGRID with a rectangle clip and 4 parallel strips | not measured at full scale | 1.7× and about 4.7× on crops, measured separately |
| Hex: read FlatGeobuf as Arrow, parse | 167 s | 20 µs per cell |
| Hex: project to EPSG:3301, overlap filter | 31 s | |
| Hex: classify | 84 s + 20 s setup | 8.3 % of cells need exact areas |
| Hex: write GeoParquet in chunks | 16 s | 487 MB |
| Hex: adjacency table | 9 s | |
| Hex: patches, NP, PD, AREA_MN, SHAPE_MN, PAFRAC, PLADJ | 6 s | |
| Hex: geodesic side lengths and area | 112 s vectorised, or about 4.4 min bit-identical | see WP3 |
| Hex: ENN_MN | 20 s | |
| Square: classify all cells | 40 s | 7.6 % of cells need exact areas; 457 MB RSS |
| Square: all metrics, rook and queen | 46 s | 873 MB RSS |
| Vector metrics, as now | 81 s | |

Peak memory of the whole hex pipeline was 2.6 GB. Writing the square parquet was not measured at full scale.

## 4. Work packages

Do them in this order. WP0–WP5 keep every public signature and make the modules fast for GeoDataFrames of moderate size. WP6–WP7 add the compact path the notebook needs on an 8 GB machine. WP8–WP9 are optional.

### WP0 — Environment and safety net

- Install `pyarrow` into `C:\Users\Leo\geo-env` (26.0.1 worked with numpy 2.5.2 / pandas 2.3.3 in a test venv). Ask the user before changing the environment.
- Before touching any module, freeze reference outputs of the **current** code on small crops: a 1 km window at (656000, 6566000) classified against the full polygon set (about 13.5k cells per grid, 204 rook / 174 queen / 184 hex patches), and a 2 km crop run end to end. Store classes, `patches()` ids and all metric values with `repr`. The current hex metrics take 20–60 s each on 13.5k cells, so this takes several minutes.
- The `nulm` modules are a shared library, so every existing function keeps its signature, return type and results, including the private helpers `hexulm._dggs_neighbours` (dict of sets) and `_assign_majority`. New behaviour is added beside them or behind new optional parameters.

### WP1 — Hex adjacency as a table

Add `hexulm._dggs_neighbour_table(gdf, z7string) -> np.ndarray` of shape (N, 6), int32 row positions, −1 where the neighbour is not in the grid. Use it in every `hexlm` function instead of `_dggs_neighbours`.

- Convert the strings to packed uint64 indices in numpy (all strings of one grid have the same length).
- Call `z7py.z7.get_neighbours` from inside one `@njit(parallel=True)` loop, passing its lookup tables explicitly.
- Map neighbour indices to row positions by binary search in the sorted index array; drop a neighbour repeated within a row, as the set did.

Verified: neighbour sets identical to `_dggs_neighbours` for all 13,502 cells of the test window; 9 s for 8.27M cells against 3.4 h. Reference code in appendix A.1.

For squares, add `squlm._grid_neighbour_table(gdf, row, col, eight_adj)` built from a 2-D position array (appendix A.2). The first four columns are the rook neighbours.

### WP2 — Metric kernels on arrays

Replace the dict loops in `hexlm` and `sqlm` with the kernels in appendix A.3. Inputs are `codes` (int32 from `pd.factorize`, −1 for NaN) and the neighbour table.

- **Patches:** union-find over the table, with the smallest row number as root. Numbering the roots in row order reproduces the ids of the current BFS exactly, so `patches()` returns the same Series.
- **Per-patch cells and perimeter sides:** `np.bincount`. Sides are always the rook table for squares and the 6-column table for hexagons; a cell's side count is its coordinate count minus one.
- **SHAPE_MN, PAFRAC, PD, AREA_MN, PLADJ, square ED:** direct array expressions in the same order of operations as now.

Verified on the test window: patch ids identical; every square metric and hex NP, PD, AREA_MN, SHAPE_MN, PAFRAC, PLADJ bit-identical.

Details to keep:

- `sqlm._cell_size` returns `maxx - minx` of the first cell, which is `(x0 + cell) - x0` in floating point, not `cell`. Use the same expression wherever the cell size is derived without a geometry.
- `class_value` filtering: label all patches first, then keep the cells of that class, as `_patch_ids` does.
- numba kernels have no bounds checks. Passing a neighbour table that points outside the arrays crashes the interpreter.

### WP3 — Hex side lengths and area (`hexlm._geodesic_sides`)

ED and SHAPE_MN_circle need each cell's geodesic perimeter and the summed geodesic area. Compute them once per grid. There are two variants:

- **Bit-identical (default).** Call `_GEOD.polygon_area_perimeter(lons_row, lats_row)` on rows of the coordinate array instead of `geometry_area_perimeter(geom)`. For polygons without holes this is the same GeographicLib call and gave identical values. Accumulate the area with a plain sequential `+=`. The edge sum in `edge_density` uses Python's `sum()`, which is Neumaier-compensated since Python 3.12; appendix A.4 replicates it. With these, `edge_density` was bit-identical for `count_boundary` False and True. Cost: 28–32 µs per cell on battery, about 4.4 min for the full grid. It can be spread over processes with `joblib` (installed).
- **Vectorised.** Side lengths from `_GEOD.inv` on all edges and the area from the spherical excess formula GeographicLib uses on a sphere (appendix A.4). ED differed by 9e-13 relative and SHAPE_MN_circle by 2e-16; 112 s at full scale. It changes the last digits of `hexlm.edge_density`, so use it only if the user agrees to that.

### WP4 — ENN without dissolving

The distance between two patches is the smallest distance between any two of their cells, and that minimum is always reached by cells on the patch outline. So:

1. Keep only cells with at least one side not shared with their own patch.
2. Per class, find for each such cell the nearest cell centre belonging to another patch. Any two patches differ in some bit of their number, so for each bit build a KD-tree of the cells whose patch has that bit set and one of the rest, and query each side against the other.
3. The edge-to-edge distance of those pairs is an upper bound per patch. The true closest pair has centres within that bound plus twice the cell circumradius; enumerate those pairs with `query_ball_point`, compute exact `shapely.distance`, and keep the closest pair per patch.
4. Take `shapely.shortest_line` of the winning pair; from there on the code is as now (planar length for squares, geodesic length of the unscaled endpoints for hexagons).

Verified: ENN_MN bit-identical on the test window for hexagon, rook and queen. Full scale: 15 s per square variant (380k outline cells), 20 s for hexagons (426k). Reference code in appendix A.5.

For `centroids=True`, step 2 already gives the answer. `hexulm._spherical_centroids` is a per-cell loop and should be vectorised for that case.

`vectlm`'s ENN can stay as it is (21 s).

### WP5 — Majority classification without `gpd.overlay`

Replace the body of `_assign_majority` in both modules; signature and result stay.

1. **Pure cells by raster.** Rasterise the class codes at about half a cell per pixel (pixel-centre rule) and, separately, all polygon boundaries with `all_touched=True`, widened by one pixel. With a summed-area table, four lookups tell whether a cell's bounding box touches any boundary pixel. If not, the whole cell lies in one polygon (or outside all) and takes the class of the pixel under its centre. The test only errs towards "mixed".
2. **Mixed cells exactly.** Cut polygons with many vertices into pieces by recursive bisection of their bounding box. Query an STRtree of the pieces with the mixed cells, compute `shapely.area(shapely.intersection(...))` for the pairs (GEOS releases the GIL, so threads help), sum per cell and class, take the first maximum in class order, and drop zero areas as `keep_geom_type=True` did.

Verified with the prototype in appendix A.6: classes identical to the current function on the 1 km window against the full polygon set (both grids) and on a 2 km crop end to end (same cells, classes, coordinates and row order). Full scale: 40 s for squares, about 105 s for hexagons.

Refinements that are **not yet tested**:

- Keep the current pandas aggregation (`groupby(...).sum()`, `idxmax`) on the pair table, ordered by cell and then polygon, so that sums are formed as before when no polygon is cut.
- Cutting a polygon changes area sums in the last bits. For cells whose two largest class areas differ by less than about 1e-9 relative, recompute against the uncut polygons so that exact ties resolve as before. This matters for synthetic landscapes with boundaries that bisect cells.
- Burn polygons in descending class order so that the lowest class wins where polygons overlap.
- Cap the raster size (for example 60M pixels) by enlarging the pixel; the test stays correct, only more cells count as mixed.
- If `rasterio` is unavailable, treat every cell as mixed.

Also in this package: `squlm.grid` should build its cells with vectorised `shapely.box(x0 + cols * s, y0 + rows * s, x0 + (cols + 1) * s, y0 + (rows + 1) * s)`. Coordinates and WKB are identical to `shapely.geometry.box` (checked).

### WP6 — Compact grids for large runs

At resolution 14 the grids cannot be GeoDataFrames on this machine. Add a compact representation and let the metric functions accept it in place of a GeoDataFrame. Names are suggestions.

- `hexulm.from_polygons(..., compact=True)` returns an object holding `z7` (fixed-width bytes or uint64), `lonlat` ((N, 7, 2) float64, optionally a memmap), the classes, and caches for the adjacency table, patch ids and geodesic measures. It supports `len()` and `to_parquet(path)`.
- `squlm.from_polygons(..., compact=True)` returns an object holding `n_rows`, `n_cols`, `x0`, `y0`, `cell_size`, the CRS and the classes, with the same methods. Rows are row-major, as `np.indices` produces them.
- `hexlm` / `sqlm` functions extract their arrays through one helper that handles both a GeoDataFrame and a compact grid. For GeoDataFrames nothing is cached, so there is no stale-cache risk.
- The compact hex path assumes every cell is a 7-point ring. Fall back to the GeoDataFrame path or raise if DGGRID returns anything else (the 12 pentagons).

**Hex creation, streaming.** Run DGGRID as now but keep the FlatGeobuf on disk, then:

1. Read it with `pyogrio.raw.open_arrow(path, batch_size=..., use_pyarrow=True)`. View the WKB buffer as fixed 125-byte records and the names buffer as 16-byte strings (appendix A.7). Do not page through the file with `skip_features`: skipping costs as much as reading (5 s to skip 150k features).
2. Project the coordinates with one `pyproj.Transformer.from_crs(4326, gdf.crs, always_xy=True)`; this gives the same floats as `to_crs`.
3. Apply the overlap filter. Cells with all vertices strictly inside the box are kept, cells entirely on one outer side are dropped, and only the remaining edge cells go through `intersects & ~touches` in shapely.
4. Classify the batch with WP5 on bounds and vertices.

Do not switch DGGRID to a text output format: text is rounded to 7 decimals, whereas the GDAL output carries full doubles. GPKG output is unusably slow and the native shapefile writer fails on 16-character ids.

**Parquet, chunked.** Take the schema from geopandas itself: write a one-row GeoDataFrame with the right columns and dtypes to a `BytesIO` with `to_parquet`, read the schema back, then set the `bbox` in the `geo` metadata and the RangeIndex `stop` in the `pandas` metadata. Write row groups with `pq.ParquetWriter`, assembling the WKB with numpy (appendix A.8). Verified on the two 1 km test grids: schema, both metadata blobs and the frame read back with `gpd.read_parquet` were equal to `GeoDataFrame.to_parquet`'s.

### WP7 — Notebook

- `from_polygons(..., compact=True)` for both grids, then `.to_parquet(path)`; the metrics cell can stay as it is.
- Remove the unused `DGGRIDv7` instance in cell 2.
- Optional: reuse an existing grid parquet instead of regenerating it, behind an explicit flag.

### WP8 — DGGRID speed-ups (opt-in)

DGGRID is the largest remaining cost. Two changes, both verified to return the same cells with identical WKB after the overlap filter:

- **Rectangle clip.** Use the lon/lat envelope of the current buffered clip polygon (5 vertices instead of 401). DGGRID's per-cell clip test costs in proportion to the clip polygon's vertices. 14.0 s → 8.1 s on a 2 km crop.
- **Parallel strips.** Split the bounding box into one strip per physical core, run one `dggrid.exe` per strip with `subprocess` (own working directory and metafile each), concatenate, and drop duplicate `z7string`s. 110 s → 23 s on a 5 km window with 4 strips.

Both change the row order, which today is whatever FlatGeobuf's Hilbert packing produces. Sort the result by Z7 index so the order does not depend on the strip count. Keep the current single run as the default of `from_polygons` so existing results stay reproducible, and enable the fast mode only where asked (the notebook).

The metafile dggrid4py writes for the current call is:

```
dggrid_operation GENERATE_GRID
dggs_type IGEO7
dggs_proj ISEA
dggs_aperture 7
dggs_topology HEXAGON
dggs_res_spec 14
precision 7
dggs_vert0_azimuth 0.0
dggs_vert0_lat 58.28252559
dggs_vert0_lon 11.25
dggs_orient_specify_type SPECIFIED
clip_subset_type GDAL
clip_region_files <clip.fgb>
cell_output_type GDAL
cell_output_gdal_format FlatGeobuf
cell_output_file_name <cells.fgb>
point_output_type NONE
output_address_type Z7_STRING
```

### WP9 — Vector metrics (optional)

`_intersecting_pairs` (4 s), `_polygon_neighbours` (5 s) and `_shared_edges` (9 s) are recomputed in most metrics. Computing them once per landscape would cut the 81 s to roughly a third. The Haanja file is about four times larger, so it matters more there.

## 5. Acceptance criteria

- On the frozen crops from WP0: identical cell sets, coordinates and classes; identical `patches()` Series; every metric with identical `repr`, except hex ED and SHAPE_MN_circle if the user chooses the vectorised variant of WP3 (then relative difference below 1e-9).
- Parquet files written by the compact path read back equal (`assert_geodataframe_equal` with dtype, index and CRS checks) to what the GeoDataFrame path writes on a crop, with equal schema metadata.
- The full notebook runs to completion on the 8 GB laptop with peak memory below about 3 GB.

For reference, the prototypes produced these full-scale values (hex side lengths vectorised; treat as a plausibility check, not a frozen reference):

| Metric | vector | hexagon | square rook | square queen |
|---|---|---|---|---|
| SHDI | 0.81764 | 0.81719 | 0.81718 | 0.81718 |
| NP | 4928 | 6764 | 10952 | 5471 |
| PD | 7.8848 | 10.8723 | 17.5221 | 8.7531 |
| AREA_MN | 12.6826 | 9.1977 | 5.7071 | 11.4246 |
| ED | 32.5935 | 38.9346 | 38.6864 | 38.6864 |
| SHAPE_MN_circle | 1.54469 | 1.69851 | 1.45553 | 1.79403 |
| SHAPE_MN | 1.54469 | 1.39610 | 1.24555 | 1.53293 |
| PAFRAC | 1.22920 | 1.32636 | 1.27679 | 1.32464 |
| PLADJ | — | 0.98200 | 0.98322 | 0.98013 |
| ENN_MN | 94.2964 | 67.8775 | 39.6221 | 86.5775 |

## Appendix A — Reference code

These are the prototypes that produced the results above, lightly tidied. Adapt names, docstrings and comment style to the modules.

### A.1 Hex adjacency table

```python
import numba as nb
import numpy as np
from z7py import z7 as _z7

_BCN, _EXCL, _ROT, _POLE0 = _z7._BASE_CELL_NEIGHBOURS_RAW, _z7._EXCLUDE_NEIGHBOURS, _z7._ROTATIONS, _z7._POLE_0_ROTATIONS
_CW0, _CW1, _CCW0, _CCW1 = _z7._GBT_CW_0, _z7._GBT_CW_1, _z7._GBT_CCW_0, _z7._GBT_CCW_1
_z7_get_neighbours = _z7.get_neighbours


def z7strings_to_index(z7strings):
    """Vectorised z7py.z7string_to_index for strings of one resolution."""
    b = np.asarray(z7strings).astype('S')
    n_char = b.dtype.itemsize
    digits = b.view(np.uint8).reshape(len(b), n_char) - np.uint8(48)
    raw = (digits[:, 0].astype(np.uint64) * np.uint64(10) + digits[:, 1].astype(np.uint64)) << np.uint64(60)
    for i in range(20):
        d = digits[:, 2 + i].astype(np.uint64) if 2 + i < n_char else np.uint64(7)
        raw |= d << np.uint64(57 - 3 * i)
    return raw


@nb.njit(parallel=True, cache=True)
def _neighbours_raw(raw):
    out = np.empty((raw.shape[0], 6), dtype=np.uint64)
    for i in nb.prange(raw.shape[0]):
        out[i, :] = _z7_get_neighbours(raw[i], _BCN, _EXCL, _ROT, _POLE0, _CW0, _CW1, _CCW0, _CCW1)
    return out


@nb.njit(parallel=True, cache=True)
def _lookup(sorted_raw, order, nbr_raw):
    n = nbr_raw.shape[0]
    out = np.full((n, 6), -1, dtype=np.int32)
    for i in nb.prange(n):
        for k in range(6):
            v = nbr_raw[i, k]
            lo, hi = 0, sorted_raw.shape[0]
            while lo < hi:
                mid = (lo + hi) >> 1
                if sorted_raw[mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < sorted_raw.shape[0] and sorted_raw[lo] == v:
                p = order[lo]
                dup = False
                for j in range(k):
                    if out[i, j] == p:
                        dup = True
                if not dup:
                    out[i, k] = p
    return out


def hex_neighbour_table(z7strings):
    raw = z7strings_to_index(z7strings)
    order = np.argsort(raw, kind='stable').astype(np.int32)
    return _lookup(raw[order], order, _neighbours_raw(raw))
```

### A.2 Square adjacency table

```python
_ROOK = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN = _ROOK + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def square_neighbour_table(row, col, eight_adj):
    r = row - row.min() + 1
    c = col - col.min() + 1
    pos = np.full((r.max() + 2, c.max() + 2), -1, dtype=np.int32)
    pos[r, c] = np.arange(len(r), dtype=np.int32)
    return np.stack([pos[r + dr, c + dc] for dr, dc in (_QUEEN if eight_adj else _ROOK)], axis=1)
```

### A.3 Patches and counting kernels

```python
@nb.njit(cache=True)
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@nb.njit(cache=True)
def label_patches(codes, nbr):
    """Patch id per cell (-1 where codes < 0), numbered by each patch's first cell, as the BFS in patches() numbers them."""
    n = codes.shape[0]
    parent = np.arange(n).astype(np.int32)
    for i in range(n):
        if codes[i] < 0:
            continue
        for k in range(nbr.shape[1]):
            j = nbr[i, k]
            if j > i and codes[j] == codes[i]:
                ri, rj = _find(parent, i), _find(parent, j)
                if ri < rj:
                    parent[rj] = ri
                elif rj < ri:
                    parent[ri] = rj
    pid = np.full(n, -1, dtype=np.int64)
    n_patches = 0
    for i in range(n):  # a root precedes its members, so one pass numbers the patches in order of their first cell
        if codes[i] < 0:
            continue
        r = _find(parent, i)
        if r == i:
            pid[i] = n_patches
            n_patches += 1
        else:
            pid[i] = pid[r]
    return pid


def same_patch_sides(pid, side_nbr):
    valid = side_nbr >= 0
    return (valid & (pid[np.where(valid, side_nbr, 0)] == pid[:, None])).sum(axis=1)


def patch_cells_and_sides(pid, side_nbr, n_sides):
    keep = pid >= 0
    n_patches = int(pid.max()) + 1 if keep.any() else 0
    n_cells = np.bincount(pid[keep], minlength=n_patches)
    boundary = (n_sides - same_patch_sides(pid, side_nbr))[keep]
    return n_cells, np.bincount(pid[keep], weights=boundary, minlength=n_patches).astype(np.int64)


def isqrt(x):
    s = np.floor(np.sqrt(x.astype(np.float64))).astype(np.int64)
    s -= s * s > x
    s += (s + 1) * (s + 1) <= x
    return s


def unlike_sides(codes, side_nbr):
    valid = (side_nbr >= 0) & (codes >= 0)[:, None]
    other = codes[np.where(side_nbr >= 0, side_nbr, 0)]
    return (valid & (other >= 0) & (other != codes[:, None])).sum(axis=1)


def pladj(codes, nbr, class_code=None):
    valid = (nbr >= 0) & (codes >= 0)[:, None]
    other = codes[np.where(nbr >= 0, nbr, 0)]
    valid &= other >= 0
    if class_code is not None:
        valid &= (codes == class_code)[:, None]
    total = int(valid.sum())
    return int((valid & (other == codes[:, None])).sum()) / total if total else float('nan')
```

The metrics then read, for squares (`cell` as `_cell_size` returns it, `n = len(gdf)`):

```python
ED              = float(unlike_sides(codes, rook).sum() / 2 * cell / (n * cell ** 2) * 10_000)
PD              = float(n_patches / (n * cell ** 2) * 1_000_000)
AREA_MN         = float(n_cells.mean() * cell ** 2 / 10_000)
SHAPE_MN_circle = float(np.mean(n_boundary * cell / (2 * np.sqrt(np.pi * n_cells * cell ** 2))))
SHAPE_MN        = float(np.mean(n_boundary / (2 * (isqrt(4 * n_cells - 1) + 1))))
```

and for hexagons (`cell_area` from z7py, `side_m` from A.4):

```python
PD              = float(n_patches / (n * cell_area) * 1_000_000)
AREA_MN         = float(n_cells.mean() * cell_area / 10_000)
SHAPE_MN        = float(np.mean(n_boundary / (2 * (isqrt(12 * n_cells - 4) + 1))))
perimeter_m     = np.bincount(pid, weights=(6 - same_patch_sides(pid, nbr)) * side_m)
SHAPE_MN_circle = float(np.mean(perimeter_m / (2 * np.sqrt(np.pi * n_cells * cell_area))))
```

PAFRAC is unchanged: `np.polyfit(np.log(n_boundary), np.log(n_cells), 1)` with the existing guards.

### A.4 Geodesic measures and bit-identical edge density

```python
# bit-identical: lonlat is (N, 7, 2), closed rings in degrees
lons, lats = np.ascontiguousarray(lonlat[:, :, 0]), np.ascontiguousarray(lonlat[:, :, 1])
area, perimeter = np.empty(len(lonlat)), np.empty(len(lonlat))
for i in range(len(lonlat)):
    area[i], perimeter[i] = _GEOD.polygon_area_perimeter(lons[i], lats[i])
side_m = perimeter / 6
area_m2 = 0.0
for v in np.abs(area).tolist():  # sequential, as the current loop adds them
    area_m2 += v


@nb.njit(cache=True)
def neumaier_repeat(values, repeats):
    """sum(v for v, r in zip(values, repeats) for _ in range(r)), added as CPython >= 3.12 adds floats."""
    s, c = 0.0, 0.0
    for i in range(values.shape[0]):
        x = values[i]
        for _ in range(repeats[i]):
            t = s + x
            if abs(s) >= abs(x):
                c += (s - t) + x
            else:
                c += (x - t) + s
            s = t
    if c != 0.0 and np.isfinite(c):
        s += c
    return s


edge_m = neumaier_repeat(side_m, unlike_sides(codes, nbr).astype(np.int64)) / 2
# count_boundary: edge_m += neumaier_repeat(side_m * (6 - (nbr >= 0).sum(axis=1)), ones) over the classified cells
ED = float(edge_m / area_m2 * 10_000)
```

```python
def geodesic_sides_vectorised(lonlat):
    """Not bit-identical: total area (m2) and mean side length (m) per cell."""
    lon1, lat1, lon2, lat2 = lonlat[:, :-1, 0], lonlat[:, :-1, 1], lonlat[:, 1:, 0], lonlat[:, 1:, 1]
    _, _, dist = _GEOD.inv(lon1.ravel(), lat1.ravel(), lon2.ravel(), lat2.ravel())
    side_m = dist.reshape(lon1.shape).sum(axis=1) / lon1.shape[1]
    omg = np.radians(lon2 - lon1)  # differences in degrees first, where they are exact
    sb1, cb1, sb2, cb2 = np.sin(np.radians(lat1)), np.cos(np.radians(lat1)), np.sin(np.radians(lat2)), np.cos(np.radians(lat2))
    excess = 2 * np.arctan2(np.sin(omg) * (sb1 * (1 + cb2) + sb2 * (1 + cb1)), (1 + np.cos(omg)) * (sb1 * sb2 + (1 + cb1) * (1 + cb2)))
    return float((np.abs(excess.sum(axis=1)) * _GEOD.a ** 2).sum()), side_m
```

### A.5 Nearest patch of the same class

`bverts` are the corners ((M, k, 2), ring not closed) of the patch-outline cells only, in the plane the search runs in: the CRS for squares, longitude scaled by the cosine of the mean latitude for hexagons. `bpid` and `bcode` are their patch ids and class codes. The outline cells are `np.flatnonzero((pid >= 0) & (same_patch_sides(pid, side_nbr) < n_sides))`.

```python
from scipy.spatial import cKDTree


def nearest_other_patch(bverts, bpid, bcode):
    """(patch ids, a, b): for every patch with another patch of its class, positions of its closest pair of cells."""
    centre = bverts.mean(axis=1)
    radius = np.sqrt(((bverts - centre[:, None]) ** 2).sum(axis=2)).max()
    cells = shapely.polygons(np.concatenate([bverts, bverts[:, :1]], axis=1))
    out_p, out_a, out_b = [], [], []
    for code in np.unique(bcode):
        members = np.flatnonzero(bcode == code)
        patch_ids, local = np.unique(bpid[members], return_inverse=True)
        if len(patch_ids) < 2:
            continue
        pts = centre[members]
        d_best = np.full(len(members), np.inf)
        j_best = np.full(len(members), -1, dtype=np.int64)
        for bit in range(int(len(patch_ids) - 1).bit_length()):
            side = (local >> bit) & 1
            for s in (0, 1):
                query, target = np.flatnonzero(side == s), np.flatnonzero(side != s)
                if len(query) == 0 or len(target) == 0:
                    continue
                d, j = cKDTree(pts[target]).query(pts[query], k=1, workers=-1)
                better = d < d_best[query]
                d_best[query[better]] = d[better]
                j_best[query[better]] = target[j[better]]
        upper = np.full(len(patch_ids), np.inf)
        np.minimum.at(upper, local, shapely.distance(cells[members], cells[members[j_best]]))
        reach = upper[local] + 2 * radius
        cand = np.flatnonzero(d_best <= reach)
        hits = cKDTree(pts).query_ball_point(pts[cand], reach[cand], workers=-1)
        lengths = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        a = np.repeat(cand, lengths)
        b = np.fromiter((x for h in hits for x in h), dtype=np.int64, count=int(lengths.sum()))
        other = local[a] != local[b]
        a, b = a[other], b[other]
        dist = shapely.distance(cells[members[a]], cells[members[b]])
        order = np.lexsort((dist, local[a]))
        a, b, grp = a[order], b[order], local[a][order]
        first = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
        out_p.append(patch_ids[grp[first]])
        out_a.append(members[a[first]])
        out_b.append(members[b[first]])
    if not out_p:
        z = np.empty(0, dtype=np.int64)
        return z, z, z
    return np.concatenate(out_p), np.concatenate(out_a), np.concatenate(out_b)
```

Then `lines = shapely.shortest_line(closed(bverts[a]), closed(bverts[b]))`; squares take `shapely.length(lines).mean()`, hexagons divide the endpoints' longitude by the scale and average `_GEOD.inv` distances.

### A.6 Majority classifier

```python
import math
from concurrent.futures import ThreadPoolExecutor
import rasterio.features, rasterio.transform
from scipy import ndimage


def subdivide(geoms, codes, max_vertices=64, max_depth=40):
    geoms, codes = np.asarray(geoms, dtype=object), np.asarray(codes)
    done_g, done_c = [], []
    for _ in range(max_depth):
        big = shapely.get_num_coordinates(geoms) > max_vertices
        done_g.append(geoms[~big]); done_c.append(codes[~big])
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
        done_g.append(geoms); done_c.append(codes)
    return np.concatenate(done_g), np.concatenate(done_c)


class MajorityClassifier:
    """Prepare once per polygon set, then classify chunks of cells given as (n, k, 2) corner arrays in the polygons' CRS."""
    NODATA = 255

    def __init__(self, polygons, class_column, extent, pixel, max_vertices=64, n_threads=4):
        codes, self.uniques = pd.factorize(polygons[class_column], sort=True)
        self.n_codes = len(self.uniques) + 1
        codes = np.where(codes < 0, self.n_codes - 1, codes).astype(np.int32)  # unclassified polygons: the last class
        geoms = polygons.geometry.to_numpy()
        self.pixel = pixel
        self.ox, self.oy = extent[0] - 2.37 * pixel, extent[3] + 2.37 * pixel  # keeps round-number edges off pixel borders
        W = int(math.ceil((extent[2] - self.ox) / pixel)) + 3
        H = int(math.ceil((self.oy - extent[1]) / pixel)) + 3
        transform = rasterio.transform.from_origin(self.ox, self.oy, pixel, pixel)
        self.class_raster = rasterio.features.rasterize(zip(geoms, codes.tolist()), out_shape=(H, W), transform=transform, fill=self.NODATA, all_touched=False, dtype='uint8')
        edges = rasterio.features.rasterize(((g, 1) for g in shapely.boundary(geoms)), out_shape=(H, W), transform=transform, fill=0, all_touched=True, dtype='uint8')
        edges = ndimage.maximum_filter(edges, size=3)
        self.S = np.zeros((H + 1, W + 1), dtype=np.int32)
        np.cumsum(edges, axis=0, dtype=np.int32, out=self.S[1:, 1:])
        np.cumsum(self.S[1:, 1:], axis=1, out=self.S[1:, 1:])
        self.pieces, self.pcodes = subdivide(geoms, codes, max_vertices)
        self.tree = shapely.STRtree(self.pieces)
        self.n_threads = n_threads

    def _areas(self, cells, ci, pi):
        if self.n_threads > 1 and len(ci) > 20000:
            chunks = np.array_split(np.arange(len(ci)), self.n_threads * 4)
            with ThreadPoolExecutor(self.n_threads) as ex:
                return np.concatenate(list(ex.map(lambda s: shapely.area(shapely.intersection(cells[ci[s]], self.pieces[pi[s]])), chunks)))
        return shapely.area(shapely.intersection(cells[ci], self.pieces[pi]))

    def classify(self, vertices):
        """int32 class codes into self.uniques (the code len(uniques) is the unclassified polygons); -1 where no polygon overlaps."""
        p, ox, oy, S = self.pixel, self.ox, self.oy, self.S
        x, y = vertices[:, :, 0], vertices[:, :, 1]
        xmin, xmax, ymin, ymax = x.min(axis=1), x.max(axis=1), y.min(axis=1), y.max(axis=1)
        c0, c1 = np.floor((xmin - ox) / p).astype(np.int64), np.floor((xmax - ox) / p).astype(np.int64)
        r0, r1 = np.floor((oy - ymax) / p).astype(np.int64), np.floor((oy - ymin) / p).astype(np.int64)
        pure = (S[r1 + 1, c1 + 1] - S[r0, c1 + 1] - S[r1 + 1, c0] + S[r0, c0]) == 0
        result = self.class_raster[np.floor((oy - y.mean(axis=1)) / p).astype(np.int64), np.floor((x.mean(axis=1) - ox) / p).astype(np.int64)].astype(np.int32)
        result[result == self.NODATA] = -1
        idx = np.flatnonzero(~pure)
        if len(idx):
            cells = shapely.polygons(np.concatenate([vertices[idx], vertices[idx][:, :1]], axis=1))
            ci, pi = self.tree.query(cells, predicate='intersects')
            area = self._areas(cells, ci, pi)
            table = np.bincount(ci * self.n_codes + self.pcodes[pi], weights=area, minlength=len(idx) * self.n_codes).reshape(len(idx), self.n_codes)
            best = table.argmax(axis=1).astype(np.int32)  # first maximum = lowest class
            best[table.max(axis=1) <= 0] = -1
            result[idx] = best
        return result
```

Used at full scale with `pixel = cell_size / 2` for squares and `get_cls_m(res) / 2.2` for hexagons, and an `extent` that covers every cell (the box plus three cell lengths for hexagons). For the GeoDataFrame drop-in, the same test works from `shapely.bounds(cells)` alone and the mixed cells' own geometries.

### A.7 Reading DGGRID's FlatGeobuf as a stream

```python
WKB = np.dtype([("order", "u1"), ("type", "<u4"), ("rings", "<u4"), ("points", "<u4"), ("xy", "<f8", (7, 2))])  # 125 bytes

with pyogrio.raw.open_arrow(path, batch_size=262144, use_pyarrow=True) as (meta, reader):
    for batch in reader:
        geom, names = batch.column(meta["geometry_name"] or "wkb_geometry"), batch.column("name")
        m = len(batch)
        gb, nb_ = geom.buffers(), names.buffers()
        goff = np.frombuffer(gb[1], dtype=np.int32, count=m + 1, offset=geom.offset * 4)
        assert (np.diff(goff) == WKB.itemsize).all()  # every cell a 7-point ring
        rec = np.frombuffer(gb[2], dtype=WKB, count=m, offset=int(goff[0]))
        assert ((rec["type"] == 3) & (rec["points"] == 7)).all()
        lonlat = rec["xy"]  # (m, 7, 2)
        noff = np.frombuffer(nb_[1], dtype=np.int32, count=m + 1, offset=names.offset * 4)
        assert (np.diff(noff) == 16).all()  # 2 + resolution characters
        z7 = np.frombuffer(nb_[2], dtype="S16", count=m, offset=int(noff[0]))
```

The overlap filter on the projected coordinates `x`, `y` (each (m, 7)):

```python
inside = ((x > minx) & (x < maxx) & (y > miny) & (y < maxy)).all(axis=1)
outside = (x <= minx).all(axis=1) | (x >= maxx).all(axis=1) | (y <= miny).all(axis=1) | (y >= maxy).all(axis=1)
keep = inside.copy()
edge = np.flatnonzero(~inside & ~outside)
polys = shapely.polygons(np.stack([x[edge], y[edge]], axis=2))
keep[edge] = shapely.intersects(polys, bbox) & ~shapely.touches(polys, bbox)
```

### A.8 Chunked GeoParquet identical to `GeoDataFrame.to_parquet`

```python
import io, json
import pyarrow as pa, pyarrow.parquet as pq


def geoparquet_schema(template, n_rows, bbox):
    """The schema, with 'geo' and 'pandas' metadata, that to_parquet() writes for a frame like template with n_rows rows."""
    buf = io.BytesIO()
    template.iloc[:1].to_parquet(buf)
    buf.seek(0)
    schema = pq.read_schema(buf)
    meta = dict(schema.metadata)
    geo, pandas_meta = json.loads(meta[b"geo"]), json.loads(meta[b"pandas"])
    geo["columns"][geo["primary_column"]]["bbox"] = [float(v) for v in bbox]
    pandas_meta["index_columns"][0]["stop"] = int(n_rows)  # a RangeIndex from 0
    meta[b"geo"], meta[b"pandas"] = json.dumps(geo).encode(), json.dumps(pandas_meta).encode()
    return schema.with_metadata(meta)


def wkb_array(xy):
    """Arrow binary array of ISO WKB polygons from (n, k, 2) closed rings; byte-identical to shapely.to_wkb(flavor='iso')."""
    n, k = xy.shape[:2]
    rec = np.zeros(n, dtype=np.dtype([("order", "u1"), ("type", "<u4"), ("rings", "<u4"), ("points", "<u4"), ("xy", "<f8", (k, 2))]))
    rec["order"], rec["type"], rec["rings"], rec["points"], rec["xy"] = 1, 3, 1, k, xy
    offsets = np.arange(n + 1, dtype=np.int32) * rec.dtype.itemsize
    return pa.Array.from_buffers(pa.binary(), n, [None, pa.py_buffer(offsets), pa.py_buffer(rec.tobytes())])


with pq.ParquetWriter(path, schema, compression="snappy") as writer:
    for start in range(0, n, 1 << 20):
        ...  # one pa.Table.from_arrays(columns, schema=schema) per chunk; nullable classes via pa.array(values, mask=codes < 0)
```

Square rings are `(x1, y0), (x1, y1), (x0, y1), (x0, y0), (x1, y0)`, the order `box()` uses.
