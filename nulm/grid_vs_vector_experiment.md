# Grid vs. vector experiment: implementation brief

This brief specifies an experiment to implement in this repository. Read all of it before writing code. Where it says **must**, do not deviate without asking. Where something is unspecified, choose the simplest option and record the choice in the final report.

## 0. Goal

Find out which of three grid paradigms best approximates landscape metrics computed on a vector polygon landscape (the "vector truth"):

| Paradigm id | Grid | Adjacency |
|---|---|---|
| `sq4` | square grid, cell area equal to an IGEO7 res-14 cell | 4 neighbours (rook) |
| `sq8` | the same square grid | 8 neighbours (queen) |
| `hex` | IGEO7 res 14 hexagons, the same number of cells as the square grid | 6 neighbours (DGGS) |
| `vector_sq`, `vector_hex` | the vector truth clipped to the square or hex footprint | shared edges (`point_adj=False`) |

Each grid is compared with the truth clipped to its own footprint: `sq4` and `sq8` with `vector_sq`, and `hex` with `vector_hex`.

**Neutral landscapes:** 50 random replicates per configuration. **Uniform landscapes:** one deterministic run per configuration.

## 1. Environment and constraints

- **Interpreter:** `C:\Users\Leo\geo-env\Scripts\python.exe`, the venv the notebooks use. The pixi environments do **not** contain shapely or geopandas.
- **Available:** shapely 2.1.2, geopandas 1.1.4, pyproj 3.7.2, matplotlib 3.11.1, scipy 1.18.1, contourpy 1.3.3, nlmpy, tqdm, joblib, seaborn, dggrid4py, z7py.
- **Not available:** pyarrow, statsmodels, scikit-image. Don't install anything without asking. Write results as CSV, and use `scipy.stats` for the tests.
- **DGGRID:** use `hexulm._DGGRID_EXECUTABLE`, the pixi build with GDAL. The bundled `dggrid-windows-x64.exe` lacks GDAL.
- **CRS:** the nulm modules never reproject or hardcode a CRS; choosing one is the caller's job. EPSG:3301 therefore lives **only in the experiment's config** and is passed explicitly. Never write `3301` into `hexlm`, `sqlm`, `vectlm`, `hexulm` or `squlm`.
- **Existing behaviour:** don't change any existing function's behaviour in the nulm modules. The only permitted additions are listed in §6.2.
- **Windows:** multiprocessing uses *spawn*. Everything that runs in workers must be a top-level function in an importable `.py` module, behind an `if __name__ == "__main__":` guard. Don't run the experiment from a notebook.
- **Git:** don't commit anything unless asked. Never commit outputs.

## 2. Fixed spatial setup

### 2.1 CRS: EPSG:3301 (Estonian Coordinate System of 1997)
This has been checked. It's Lambert Conformal Conic (2SP), in metres. At Tartu:
- the linear scale factor is k = 0.999945;
- the areal scale is 0.999890 (an area error of 1.1 × 10⁻⁴);
- grid north is 2.33° off true north.

It's conformal, not equal-area, but the 10⁻⁴ distortion is orders of magnitude below the discretisation errors under study. Use it for the truth, the square grid, all overlays and all plots.

All bearings in this experiment are measured clockwise from **3301 grid north**, i.e. the +y axis.

hexlm still measures hex lengths and areas geodesically, as designed. The ~1.1 × 10⁻⁴ systematic offset this creates in hex areas relative to the 3301 truth is acceptable. Mention it in the report; don't correct it.

### 2.2 Centre and cell size
- **Reference point:** Tartu Town Hall Square, approximately 58.3806 °N, 26.7224 °E.
- **C** is the centroid, in EPSG:3301, of the IGEO7 res-14 cell that contains the reference point. C is the same for **every** configuration and replicate.
- **Cell side:** c = √(`z7py.get_cell_area_m2(14)`) ≈ 8.672 m, where the cell area is ≈ 75.2 m².
- **Resolution:** IGEO7 is used at resolution 14 only.

### 2.3 Grids (built once per extent N ∈ {32, 64, 128} and cached)
- **Square grid:** N × N cells built with `squlm.grid(bounds, c, crs=3301)`. Lay it out so that cell `(row, col) = (N//2, N//2)` has its centroid exactly at C:
  - x from Cx − (N//2 + 0.5)·c to Cx + (N − N//2 − 0.5)·c;
  - y likewise.

  Assert that the grid has exactly N² cells and that every cell's area is c² (relative tolerance 1e-9).
- **Hex grid:** the N² IGEO7 res-14 cells closest to S, the centre of the square footprint, in the **Chebyshev (square) distance** max(|dx|, |dy|), so that the hex footprint covers the same square as the square grid, up to its jagged edges, and the two grids differ only in their tessellation, not in the window they sample. S is C for odd N and C − (c/2, c/2) for even N.
  1. Generate cells with `DGGRIDv7.grid_cell_polygons_for_extent`, as `hexulm.from_polygons` does, clipped to a disc around S of radius √2·(N/2 + 1)·c + 3·`get_cls_m(14)`, which holds the square of half-side (N/2 + 1)·c. The margin is there because DGGRID's clipping misses edge cells.
  2. Sort by the Chebyshev distance in 3301 from each cell's centroid to S, then by the Euclidean distance to S, so that a partly taken outermost layer fills from the middle of each side outwards. Round distances to 1 mm and break remaining ties by `z7string`.
  3. Take the first N², so that the hex grid has exactly as many cells as the square grid. Then order them by distance to C, so that the first cell contains C.
  4. Assert the following:
     - the first cell contains C;
     - √2 times the N²-th cell's Chebyshev distance lies at least 2 cells inside the clip radius, so that no closer cell can have been missed;
     - every hex polygon has 6 vertices (no pentagons near Tartu);
     - the Hausdorff distance between the hex and square footprints is below 2·c.

  Keep the hex grid in EPSG:4326 with a `z7string` column, which is what hexlm uses, plus a 3301 copy for overlays and plots.
- **Footprints:**
  - The square footprint is its bounding box.
  - The hex footprint is the union of the N² cells in 3301, **cleaned**. DGGRID cell polygons leave slivers, so the raw union contains tiny holes and gaps. Drop interior rings smaller than 1 % of a cell area and `make_valid` the result.
  - Assert that the hex footprint area is within 0.1 % of N²·c² × 0.99989.
- **r_max:** the largest distance from C to any vertex of either footprint. This sets the truth domain (§4).
- **Cache:** save the grids, footprints, C and r_max per N (pickle is fine) to `output/grid_vs_vector/cache/`. Stage 0 (§9) is the only place DGGRID is called.

## 3. Code layout

Create a new package `nulm/grid_vs_vector/`:

```
nulm/grid_vs_vector/
    config.py      # constants (CRS, reference point, resolution, base seed, paths) and the design: builds the list of configurations
    grids.py       # stage 0: square/hex grids, footprints, centre C, cache read/write
    truths.py      # vector truth generators (neutral + uniform) -> GeoDataFrame[class:int64, geometry] in 3301
    sampling.py    # clipping truths to footprints, majority classification of both grids
    metrics.py     # the paradigm x metric table (section 6) -> long-format rows
    run.py         # stage 1 CLI: parallel simulation with a progress bar, resume, pilot mode
    plots.py       # stage 2 CLI: per-configuration figures and index
    analysis.py    # stage 3 CLI: errors, summaries, tests, analysis figures
    tests/         # pytest tests (section 13)
```

Write outputs to `nulm/output/grid_vs_vector/`. Match the style of the existing modules: type hints, and docstrings with an `Args:`/`Returns:` section.

## 4. Vector truth generation

Every truth is a GeoDataFrame in EPSG:3301 with integer classes `0 … k−1` (dtype `int64`, no NaN), single-part polygons (explode at the end), and a clean coverage. Run `vectlm.validate_coverage` on it. It covers the **truth domain**: an axis-aligned square centred on C with half-side r_max + 2·max(g, c), where g is the feature scale (§4.1).

**Do not build a truth by polygonising a raster in the grid frame.** Pixel edges aligned with the square grid would favour `sq4`/`sq8`, and corner-only contacts would make the vector NP depend on `point_adj`. Use the three routes below instead.

Every class threshold is an **area-weighted quantile**: for weights [w₀, …, w₍k−1₎], class j receives the values between the cumulative quantiles. Compute the quantiles **over the union of both footprints** (not the whole domain), so that both footprints get close to the target proportions. Class 0 takes the lowest values.

### 4.1 Route A: continuous fields, contoured
Applies to: `random`, `mpd`, `randomClusterNN`, `planarGradient`, `edgeGradient`, `distanceGradient`.

1. **Lattice-based fields** (`random`, `mpd`, `randomClusterNN`):
   - Generate an nlmpy array on a lattice of cell size **g = (g/c)·c** in a *lattice frame*, rotated by θ and offset by (u, v) relative to the grid frame (§8).
   - Size the lattice so that it covers the truth domain after rotation, plus one lattice cell of margin on every side.
   - Calls: `nlmpy.random(nRow, nCol)`, `nlmpy.mpd(nRow, nCol, h)` and `nlmpy.randomClusterNN(nRow, nCol, p, n='4-neighbourhood')`.
   - Treat the values as samples at the lattice cell centres, and interpolate with `scipy.interpolate.RegularGridInterpolator(method='linear')`.
2. **Analytic gradients** (evaluated directly in the grid frame, no lattice):
   - `planarGradient`: f(x, y) = (x − Cx)·sin β + (y − Cy)·cos β, with β ~ U[0°, 360°).
   - `edgeGradient`: f = −|(x − Cx − a)·sin β′ + (y − Cy − b)·cos β′|, where β′ = β + 90° is the across direction. The centre line passes through C + (a, b), with (a, b) ~ U(−c/2, c/2)². This mirrors nlmpy's `1 − 2|0.5 − planar|`: it's highest on the centre line and falls off symmetrically.
   - `distanceGradient`: f = the Euclidean distance to **one** source point drawn uniformly within the square footprint. Its classes are then concentric around that source.
3. **Sampling:** evaluate f on a fine, axis-aligned sampling lattice over the truth domain with spacing t = min(c, g)/8, or c/8 for the gradients.
4. **Contouring:** with `contourpy.contour_generator(x, y, z, fill_type="OuterOffset")`, build the nested regions R_j = {f ≥ τ_j} for j = 1 … k−1, using `filled(τ_j, z.max() + 1)`. Convert the outer and hole rings to shapely polygons. The classes are then:
   - class 0 = domain − R₁;
   - class j = R_j − R₍j+1₎;
   - class k−1 = R₍k−1₎.

   Building classes as set differences guarantees shared boundaries. Explode, attach the classes and run `validate_coverage`.

### 4.2 Route B: piecewise-constant vector fields, built natively
- **`randomElementNN`:**
  - Number of elements = max(1, round(domain area / (s·c²))), where s is the element size in cells.
  - Place the points uniformly in the domain (in the lattice frame, then rotate the polygons by θ about C).
  - Each element gets a value from U(0, 1).
  - Cells: `shapely.voronoi_polygons(MultiPoint, extend_to=domain)` ∩ domain.
- **`randomRectangularCluster`** mirrors `nlmpy.randomRectangularCluster`, whose source is in `geo-env\Lib\site-packages\nlmpy\nlmpy.py`. That function is a painter's algorithm: later rectangles overwrite earlier ones, and rectangles are added until every element has a value. The vector version:
  1. Draw width and height independently from U[minL, maxL)·c. Draw the lower-left corner uniformly in [domain_min − maxL·c, domain_max) on each axis. Draw a value from U(0, 1).
  2. Keep adding rectangles until their union covers the domain, checking the union every 25 rectangles.
  3. Compute the visible pieces in **reverse** order: visible_i = rect_i − covered; covered ∪= rect_i. Stop as soon as `covered` contains the domain, since all earlier rectangles are invisible.
  4. The rectangles are axis-aligned in the lattice frame. Rotate the result by θ about C.
- **`randomHexCluster`** is new and mirrors `randomRectangularCluster` with hexagons:
  - Each shape is a **regular hexagon** whose flat-to-flat width is drawn from U[minL, maxL)·c.
  - All hexagons share one orientation in the lattice frame (two sides parallel to its x-axis).
  - Placement, values, painter's order, the coverage check and the rotation by θ are as for the rectangles.
  - Because rectangles are drawn axis-aligned and hexagons share an orientation, each generator on its own leans towards one grid at some rotations. The random θ averages this out, and having both generators makes any residual alignment advantage visible in the results.

For all three, assign the classes by the area-weighted quantiles of the piece values over the union of the footprints, dissolve by class, intersect with the domain, explode and run `validate_coverage`. Rotating shared vertices with the same affine operation keeps the coverage consistent, but validate anyway.

### 4.3 Route C: uniform landscapes (deterministic, analytic)
- **Stripes:**
  - Bands of width w at bearing β (0° = N–S, measured from grid north).
  - The band boundaries are the lines through C + (j + ½)·w·**n** for integer j, where **n** is the across-track unit vector. One band is therefore centred on C, and that band is class 0.
  - Band j gets class j mod k.
  - Build each band as a polygon clipped to the domain.
- **Rings:**
  - Annuli of width w centred on **C**, which is the centroid of the central cell in both grids.
  - Use `Point.buffer(r, quad_segs=64)` differences.
  - Use enough rings to fill the domain: n_rings = ⌈(r_max + c)/w⌉ + 1.
  - Ring i gets class i mod k.
  - Don't vary the centre, and don't leave any background.
- **Ties:** at 0° and 90°, some stripe edges pass exactly through square cell centres, which creates ties for the majority rule. Don't alter the rule. Count the near-ties instead, as described in §5.

## 5. Per-replicate pipeline (`sampling.py` and `metrics.py`)

1. **Generate the truth** (§4).
2. **Clip to the footprints.** `vector_sq` = truth ∩ square footprint (`clip_by_rect`); `vector_hex` = truth ∩ cleaned hex footprint. Explode both and run `validate_coverage` on each.
3. **Classify the square grid** by majority only. Use `squlm._assign_majority(square_grid_3301, truth_prefiltered, 'class')`, where `truth_prefiltered` is the full truth pre-cut with `clip_by_rect` to the footprint's bounding box plus one cell. Classify against the unclipped truth, not against `vector_sq`, so that no sliver at the footprint edge is lost.
   - `_assign_majority` is identical in `squlm` and `hexulm`. Import it from one of them; don't create a third copy.
   - The same classified square grid serves `sq4`, `sq8` and the merged `sq` paradigm.
4. **Classify the hex grid** the same way, using the 3301 copy of the hex cells, then copy the classes onto the 4326 hex grid for hexlm. **No centroid classification anywhere.**
5. **Check the classes.** Both grids must have integer classes (`Int64`) and **no NA**. Assert this.
6. **Record diagnostics:**
   - class proportions (PLAND) per paradigm;
   - the number of truth polygons per footprint;
   - `n_tied_cells`: cells whose top two class areas differ by less than 1e-9 relative;
   - `np_point_adj`: NP of each clipped truth with `point_adj=True`, which should equal NP with `point_adj=False`;
   - wall time per stage.
7. **Compute the metrics** (§6).

## 6. Metrics

### 6.1 Metric × paradigm table
All metrics are computed at landscape level (`class_value=None`, `class_column='class'`). Values are stored **in the units the modules return**: SHDI unitless, NP a count, PD per 100 ha, AREA_MN in ha, ED in m/ha, ENN_MN in m. Verify these units for each module before relying on them.

| Metric id | Function | `vector_sq`, `vector_hex` | `sq4` | `sq8` | `sq` | `hex` |
|---|---|---|---|---|---|---|
| `SHDI` | `shannon_diversity_index` | ✓ | – | – | ✓ | ✓ |
| `NP` | `patches(...).nunique()` | ✓ `point_adj=False` | ✓ `eight_adj=False` | ✓ `eight_adj=True` | – | ✓ |
| `PD` | `patch_density` | ✓ | ✓ | ✓ | – | ✓ |
| `AREA_MN` | `mean_patch_size` | ✓ | ✓ | ✓ | – | ✓ |
| `ED` | `edge_density(count_boundary=False)` | ✓ | – | – | ✓ | ✓ |
| `SHAPE_MN_CIRC` | `vectlm.mean_shape_index`; **new** `sqlm/hexlm.mean_shape_index_circle` | ✓ | ✓ | ✓ | – | ✓ |
| `SHAPE_MN_LAT` | existing `sqlm/hexlm.mean_shape_index` (polyomino/polyhex) | – | ✓ | ✓ | – | ✓ |
| `PAFRAC` | `perimeter_area_fractal_dimension(min_patches=10)` | ✓ | ✓ | ✓ | – | ✓ |
| `PLADJ` | `percentage_like_adjacencies` | – | ✓ `eight_adj=False` | ✓ `eight_adj=True` | – | ✓ |
| `ENN_MN` | `mean_euclidean_nearest_neighbor_distance(centroids=False)` | ✓ | ✓ | ✓ | – | ✓ |

Notes on the table:
- `sq` means one square result for metrics that don't depend on adjacency (SHDI, ED). Compute it once with `eight_adj` left at its default, and label it `sq (4 = 8)` in plots.
- `vector_*` always uses `point_adj=False`.
- `SHAPE_MN_LAT` and `PLADJ` have no vector counterpart and are analysed **grid against grid only** (§12.3). Don't drop them.
- `sq4` PLADJ is the FRAGSTATS definition. `sq8` PLADJ (`eight_adj=True`) has no FRAGSTATS equivalent; say so in the plot legends.
- The order of metrics in every table and figure is: SHDI, NP, PD, AREA_MN, ED, SHAPE_MN_CIRC, SHAPE_MN_LAT, PAFRAC, PLADJ, ENN_MN.

### 6.2 New functions (the only permitted changes to the nulm modules)
Add `mean_shape_index_circle` to `sqlm.py` and `hexlm.py`. Place it right after `mean_shape_index`, with the same signature as `mean_shape_index` in each module and a docstring in the same style. It normalises against the circle of the same area, so its values are comparable with `vectlm.mean_shape_index`. For each patch, compute P / (2·√(π·A)), then average over patches without weighting.

- **sqlm:** P = (perimeter sides from `_patch_cells_and_sides`) × cell size, and A = n_cells × cell size². This reduces to n_sides / (2√(π·n)). A single cell scores 2/√π ≈ 1.128.
- **hexlm:**
  - P = the sum over the patch's perimeter sides of the owning cell's mean geodesic side length, computed exactly as `edge_density` does (geodesic perimeter / number of sides, on `_GEOD`).
  - A = n_cells × `get_cell_area_m2(res)`, as `mean_patch_size` does.
  - You may factor the geodesic side-length computation into a private helper shared with `edge_density`, **but** `edge_density`'s output must stay bit-identical. Test this on the files in `vector_test_landscapes/` and the existing grids in `empty_grids/`.

Leave the existing `mean_shape_index` functions untouched.

## 7. Experimental design (`config.py`)

The design varies **one factor at a time** around a baseline. Generate it as a set of configurations, drop duplicates by `config_id`, and keep it data-driven so that a factorial design would only need a config change. Run **no** two-factor grids.

`config_id` = the first 10 hex characters of the SHA-1 of the canonical JSON of the parameters (sorted keys). **Never** use Python's `hash()`, which is randomised per process.

For every configuration, store each spatial parameter both in cells and in metres (× c), and report it **in metres** in all outputs.

### 7.1 Neutral landscapes (50 replicates each)
**Baseline:** N = 64, k = 2 classes, equal proportions, g/c = 4.

The generator-specific parameters at baseline are:
- `mpd`: h = 0.5;
- `randomClusterNN`: p = 0.3;
- `randomElementNN`: element size 16 cells, consistent with g/c = 4;
- `randomRectangularCluster` and `randomHexCluster`: sizes 2–8 cells.

The generators are `random`, `planarGradient`, `edgeGradient`, `distanceGradient`, `mpd`, `randomRectangularCluster`, `randomHexCluster`, `randomElementNN` and `randomClusterNN`.

| Factor | Levels | Applies to |
|---|---|---|
| Number of classes k | 2, 3, 5, 8, always with equal proportions | all |
| Minority share (k = 2 only; class 1 is the minority) | 0.1, 0.2, 0.3, 0.4, 0.5 | all |
| Extent N | 32, 64, 128 | all |
| Feature scale g/c | 2, 4, 8 | `random`, `mpd`, `randomClusterNN` |
| Element size (cells per element) | 1, 4, 16, 64, 256 | `randomElementNN` |
| Shape size minL–maxL (cells) | 1–4, 2–8, 4–16 | `randomRectangularCluster`, `randomHexCluster` |
| `h` | 0, 0.25, 0.5, 0.75, 1 | `mpd` |
| `p` | 0.1, 0.2, 0.3, 0.4, 0.5 | `randomClusterNN` |

That gives 112 configurations × 50 replicates = **5,600 replicates**:

| Generator | Configurations |
|---|---|
| `random` | 12 |
| `planarGradient`, `edgeGradient`, `distanceGradient` | 10 each |
| `mpd` | 16 |
| `randomRectangularCluster` | 12 |
| `randomHexCluster` | 12 |
| `randomElementNN` | 14 |
| `randomClusterNN` | 16 |

Assert this count.

### 7.2 Uniform landscapes (one run each, deterministic)
**Baseline:** w = 2 cells, k = 2, β = 0° (stripes only), N = 64.

| Factor | Levels | Applies to |
|---|---|---|
| Width w (cells) | 0.5, 0.75, 1, 1.5, 2, 3, 4 | rings, stripes |
| Number of classes k | 2, 3, 5 | rings, stripes |
| Bearing β | 0°, 10°, …, 90° | stripes |
| Extent N | 32, 64, 128 | rings, stripes |

That gives 20 stripe configurations and 11 ring configurations, **31 in total**. Assert this count.

### 7.3 Expected degenerate configurations
These are expected and must **not** crash; record NaN where a metric is undefined.

- With the largest features (g/c = 8, element size 64–256, shape sizes 4–16) and with strongly unequal proportions, landscapes can contain few patches, or a single class; at the extents N ≥ 32 this is rarer than it was at N = 8 and 16.
- ENN_MN is undefined when no class has two patches.
- PAFRAC needs at least 10 patches.
- ED and SHDI are 0 for a single-class landscape.

## 8. Randomness and reproducibility

- **Seeds:** for each (config_id, replicate), derive `np.random.SeedSequence([BASE_SEED, int(config_id, 16), replicate])`. From it, create:
  - a `numpy.random.Generator` for this experiment's own draws;
  - an integer seed for `np.random.seed(...)`, set **at the start of every task**. nlmpy uses the legacy global RNG and takes no seed argument.
- **Per-replicate placement (neutral only):**
  - rotation θ ~ U[0°, 360°);
  - for lattice fields, a lattice offset (u, v) ~ U[0, g)²;
  - Route B generators already place everything continuously, so they need only θ;
  - the gradients use their own random direction, offset or source (§4.1).

  Record θ, u and v in the results.
- **Uniform runs:** no randomness.
- **Determinism test:** running the same task twice, including in different worker processes, must produce identical rows.

## 9. Stages, parallelisation and performance

1. **Stage 0, `grids.py`** (serial, run once): build and cache the grids, footprints, C and r_max for N = 32, 64, 128. Print the checks from §2.3.
2. **Stage 1, `run.py`** (parallel):
   - **Tasks:** one task per (configuration, replicate); the uniform configurations are tasks with `replicate = 0`. Sort the tasks by estimated cost (N² first), largest first, for load balancing.
   - **Executor:** `concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count() - 1, initializer=...)`. The initializer loads the grid cache **once per worker** into a module global. Never pickle grids into each task.
   - **Threads:** before creating the pool, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1` in `os.environ`. Spawned workers inherit these, which prevents thread oversubscription.
   - **Progress:** a single `tqdm` bar in the main process over all tasks, updated as futures complete, showing the current generator and N as a postfix. Use `as_completed` with bounded submission (keep ≈ 4 × workers tasks in flight) rather than `executor.map`, so that the bar, resuming and error handling all work.
   - **Results:** workers return a list of plain dicts, never GeoDataFrames. The main process buffers rows per configuration and writes `results/raw/{config_id}.csv` once all of that configuration's replicates are done.
   - **Resume:** with `--resume`, skip configurations whose shard already exists with the full number of replicates.
   - **Errors:** a task that raises is caught in the worker and returned as an error row with its traceback. It must not kill the run. Report the failures at the end, and exit non-zero if any occurred.
   - **Sample artefacts:** for replicate 0 of every configuration, the worker also writes `samples/{config_id}.gpkg`, containing layers `vector_sq`, `vector_hex`, `square_grid` and `hex_grid` with their classes, for stage 2.
   - **Warnings:** suppress only the warnings you know to expect, and do it in the workers: the scipy `ndimage.measurements` DeprecationWarning from `nlmpy.randomClusterNN`, and geopandas' geographic-CRS warnings where they're benign. Don't silence warnings globally.
   - **Modes:** `--pilot` runs the baseline configuration of every generator plus the uniform baselines with 3 replicates. It prints the median wall time per stage (generate, clip, classify, metrics per paradigm) and the projected total for the full run. Run the pilot first, and report the projection before starting the full run.
3. **Stage 2, `plots.py`** (parallel over configurations): call `matplotlib.use("Agg")` before importing pyplot, and call `plt.close(fig)` after every save. Read only the CSV shards and the sample GeoPackages.
4. **Stage 3, `analysis.py`:** pandas only, run serially.

**Performance notes:**
- Landscapes have at most 16,384 cells (N = 128; 4,096 at the baseline). The grids are handled as the nulm modules' compact grids (`squlm.SquareGrid`, `hexulm.HexGrid`), so that sqlm and hexlm derive adjacency, patches and geodesic measures once per grid rather than once per metric, and cells are classified with `_gridcore.MajorityClassifier`, which intersects only the cells a truth boundary crosses. The top-two margins diagnostic likewise intersects only those cells, found segment by segment. Per-replicate cost is then dominated by the truth construction (contouring, painter's algorithm), the clipping and the vector metrics.
- Pre-cut the truth with `clip_by_rect` before any overlay.
- Keep the fine sampling lattice no finer than the t in §4.1 says.
- Don't optimise the nulm modules unless the pilot shows they dominate. If you do optimise them, outputs must stay identical: test this against the pre-change outputs.

## 10. Output files

```
output/grid_vs_vector/
    cache/                        # stage 0
    results/raw/{config_id}.csv   # stage 1, one row per (replicate, paradigm, metric)
    results/diagnostics.csv       # stage 1, one row per replicate (section 5 step 6, plus theta/u/v and timings)
    results/configs.csv           # every configuration: id, family, generator, all parameters in cells and metres
    samples/{config_id}.gpkg      # stage 1, replicate 0
    figures/configs/{config_id}_sample.png
    figures/configs/{config_id}_metrics.png
    figures/analysis/...          # stage 3
    tables/...                    # stage 3
    index.md                      # stage 2, one section per configuration
```

**Raw row schema:** `config_id, family (neutral|uniform), generator, replicate, paradigm, metric, value`. The parameters live in `configs.csv`; join on `config_id`.

## 11. Per-configuration figures (`plots.py`)

**Classes are coloured with one fixed categorical palette** in every figure: Okabe–Ito, class 0 → 7, consistent everywhere. **Paradigms also have fixed colours:**
- vector: grey, with the two footprints in two shades;
- `sq4` and `sq8`: two blues;
- `sq` (4 = 8): a blue in between;
- `hex`: orange.

### 11.1 `{config_id}_sample.png`: an example of the truths and the sampling (replicate 0)
- A 2 × 2 layout:
  - top left: `vector_sq`;
  - top right: the classified square grid;
  - bottom left: `vector_hex`;
  - bottom right: the classified hex grid.
- On both grid panels, draw the truth boundaries as thin black lines over the cell fills, so that the effect of sampling is visible. Draw the grid cell outlines as very thin grey lines.
- Use the same axis limits and an equal aspect ratio in all panels. Label the axes in metres relative to C, as x − Cx and y − Cy, and add a scale bar.
- The suptitle states the generator and **every parameter value**, with spatial values in metres and the cell equivalent in brackets, plus θ for neutral configurations.
- Include a class legend.

### 11.2 `{config_id}_metrics.png`: metric values across replicates
- One subplot per metric, in the order of §6.1.
- **Neutral:** box plots across the 50 replicates for each paradigm. The four paradigms are vector, `sq4`, `sq8` and `hex`. Vector is drawn as **two adjacent boxes** (□ and ⬡ footprint) because the two clipped truths are different landscapes.
  - For SHDI and ED, show a single `sq (4 = 8)` box instead of `sq4`/`sq8`.
  - For SHAPE_MN_LAT and PLADJ, show no vector box, and add the subplot note "grid vs grid only".
  - Overlay the individual replicate values as jittered points.
  - Note the number of NaN replicates under each box.
- **Uniform:** one value per paradigm, so use the same layout with dots or bars instead of boxes.
- The y-axis labels include units. The suptitle repeats the parameter list.

### 11.3 `index.md`
One section per configuration, grouped by family, then generator, then the factor being varied. Each section contains:
- a table of all parameter values (metres and cells);
- the number of valid and failed replicates;
- links to both PNGs.

## 12. Analysis (`analysis.py`)

### 12.1 Signed error against the truth
- **Pairs:** `sq4`–`vector_sq`, `sq8`–`vector_sq` and `hex`–`vector_hex`; for SHDI and ED, where rook and queen adjacency agree, `sq`–`vector_sq` and `hex`–`vector_hex`.
- **Signed error per replicate:**
  - `log_ratio` = ln(grid / truth) for NP, PD, AREA_MN, ED, SHAPE_MN_CIRC and ENN_MN (positive, ratio-scale metrics; NaN when either value is ≤ 0 or NaN);
  - `difference` = grid − truth for SHDI (may be 0, already logarithmic) and PAFRAC (a dimension between 1 and 2).
- **Grid-only metrics (PLADJ, SHAPE_MN_LAT):** no truth; per replicate, the paired differences of the values `hex − sq4`, `hex − sq8` and `sq4 − sq8`.

### 12.2 Description (all configurations)
Per (grid or comparison, configuration, metric): replicates, n (defined values), mean, SD, median, quartiles and IQR, in `tables/error_summary.csv` and `tables/grid_difference_summary.csv`; box plots in `figures/analysis/boxplots/{family}_{generator}_{metric}.png`, the uniform landscapes as single points.

### 12.3 Tests (neutral configurations)
- Paired two-sided `scipy.stats.wilcoxon` per (configuration, metric), on the replicates where both sides are defined; zero differences are dropped (scipy's default), and both n_pairs and n_nonzero are reported.
  - **Accuracy:** on |error|, `hex` against `sq4` and `hex` against `sq8` (`hex` against `sq` for SHDI and ED).
  - **Grid-only metrics:** on the values, `hex` against `sq4`, `hex` against `sq8` and `sq4` against `sq8`.
- **Multiple testing:** Benjamini–Hochberg over all tests together; significant at p_BH < 0.05.
- **Effect size:** the share of replicates in which the first grid wins (smaller |error|; for the grid-only metrics, the higher value), ties counting half; also the median paired difference.
- Results in `tables/tests.csv`; per metric and comparison, the number of configurations favouring each side, not significant or not testable, in `tables/test_counts.csv`.
- The uniform landscapes have one run per configuration and are not tested.

### 12.4 Diagnostics (internal, `tables/diagnostics/`)
- The PD × AREA_MN = 100 identity and the mirroring of the PD, AREA_MN and NP errors.
- `vector_sq` against `vector_hex`, per metric.
- PLAND drift (grid against truth) per class.
- The share of replicates where `np_point_adj` ≠ NP, with the exceptions.
- `n_tied_cells` per uniform configuration.

## 13. Validation and tests (`tests/`, pytest)
1. **Grids:** the checks in §2.3, i.e. cell counts, areas, that C sits in the central cell in both grids, and the cleanliness of the hex footprint.
2. **New shape functions:**
   - `sqlm.mean_shape_index_circle` on a classified square grid must equal `vectlm.mean_shape_index` on the same cells as polygons (`point_adj=False` against `eight_adj=False`) to 1e-9.
   - A single cell must score 2/√π.
   - For hexlm, compare against the closed form for a regular hexagon, n_sides·s / (2√(π·n·(3√3/2)s²)), to 1e-3.
   - `edge_density` outputs must be unchanged on the existing test landscapes.
3. **Truths:**
   - every generator yields integer classes, a valid coverage (`validate_coverage` passes) and full coverage of the domain (area difference < 1e-6 relative);
   - the proportions are within tolerance of their targets for a large, smooth case;
   - NP is the same with `point_adj=True` and `point_adj=False`.
4. **Majority:** both grids have no NA classes, and a stripe truth with w = 1 cell and β = 0° whose edges coincide with square cell edges is reproduced exactly by the square grid.
5. **Reproducibility:** the determinism test in §8.
6. **Metric cross-check:** for a square grid turned into polygons, `vectlm` must agree with `sqlm` (`eight_adj=False`) on NP, PD, AREA_MN and ED. ENN_MN agrees on all patches except those that touch only at a corner: rook adjacency makes them separate patches at distance 0, and `vectlm` with `point_adj=False` must give 0 there too.

## 14. Order of work and acceptance
1. Write §6.2 (the new functions) and its tests. Run the existing notebooks' metric cells only if needed for the bit-identity check.
2. Stage 0 and its checks.
3. The truth generators, each with a quick sample figure and its tests.
4. The per-replicate pipeline and the metric table.
5. `run.py --pilot`. **Stop and report** the timing projection and any failures before the full run.
6. The full run, then stage 2, then stage 3.
7. **Final report:** what was run (configuration and replicate counts), failures, any choices made where this brief was silent, the pilot and full-run timings, and the key findings: which paradigm wins per metric, and where in the factor space the ranking flips.
