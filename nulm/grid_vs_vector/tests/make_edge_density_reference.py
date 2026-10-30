"""
One-off: freeze hexlm.edge_density outputs of the pre-change hexlm (commit 6314ca9), so that test_shape_index can check that factoring out the geodesic side lengths left them bit-identical.

Inputs are the classified IGEO7 grids in empty_grids/ and the vector landscapes in vector_test_landscapes/, the latter gridded at IGEO7 resolution 11 (res 14 would make ~200k cells of their 4 km extent) and stored as fixtures, as gridding them needs DGGRID. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.tests.make_edge_density_reference
"""

import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import geopandas as gpd
import pyogrio

import grid_vs_vector  # noqa: F401  (puts nulm/ on sys.path)
import hexulm

REFERENCE_COMMIT = '6314ca9'
NULM = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / 'fixtures'
HEX_FIXTURES = FIXTURES / 'vector_test_landscapes_igeo7_res11.gpkg'
REFERENCE = FIXTURES / 'edge_density_reference.json'
GRID_RESOLUTION = 11


def _reference_hexlm():
    """The hexlm module as it was at REFERENCE_COMMIT, imported under another name."""
    source = subprocess.run(['git', 'show', f'{REFERENCE_COMMIT}:nulm/hexlm.py'], cwd=NULM, capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / 'hexlm_reference.py'
    path.write_text(source, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('hexlm_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_cases() -> list[tuple[str, gpd.GeoDataFrame, str, str]]:
    """Every (case id, grid, class column, z7string column) the reference covers; reads the gridded vector landscapes from the fixture."""
    cases = []
    for path in sorted((NULM / 'empty_grids').glob('*igeo7*classified*.gpkg')):
        gdf = gpd.read_file(path)
        for column in ('land_int', '_majority', 'centroid_int'):
            if column in gdf.columns:
                cases.append((f'{path.stem}:{column}', gdf, column, 'name'))
    for layer, _ in pyogrio.list_layers(HEX_FIXTURES):
        cases.append((f'vector_test_landscapes:{layer}', gpd.read_file(HEX_FIXTURES, layer=layer), 'class_id', 'z7string'))
    return cases


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    if not HEX_FIXTURES.exists():
        for path in sorted((NULM / 'vector_test_landscapes').glob('*.gpkg')):
            for layer, _ in pyogrio.list_layers(path):
                polygons = gpd.read_file(path, layer=layer)[['class_id', 'geometry']]
                grid = hexulm.from_polygons(polygons, GRID_RESOLUTION, 'class_id')
                grid.to_file(HEX_FIXTURES, layer=layer, driver='GPKG')
                print(f'gridded {layer}: {len(grid)} cells')

    hexlm_reference = _reference_hexlm()
    values = {}
    for case, gdf, column, z7 in reference_cases():
        for count_boundary in (False, True):
            values[f'{case}:count_boundary={count_boundary}'] = repr(hexlm_reference.edge_density(gdf, column, count_boundary, z7))
    REFERENCE.write_text(json.dumps({'commit': REFERENCE_COMMIT, 'values': values}, indent=1), encoding='utf-8')
    print(f'{len(values)} reference values written to {REFERENCE}')


if __name__ == '__main__':
    main()
