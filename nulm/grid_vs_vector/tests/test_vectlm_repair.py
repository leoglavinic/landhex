"""
vectlm.validate_coverage(repair=True): overlaps resolved by class priority or by area, multipart polygons split, mismatched edges re-noded, and the result a valid coverage of the same area; without repair, the behaviour is unchanged.
"""

import warnings

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

import vectlm


def _frame(geoms, classes) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({'class': classes}, geometry=list(geoms), crs=3301)


def _repair(gdf, **kwargs) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return vectlm.validate_coverage(gdf, repair=True, class_column='class', **kwargs)


def _assert_clean(out: gpd.GeoDataFrame, area: float) -> None:
    assert out.geometry.is_valid_coverage()
    assert (out.geometry.geom_type == 'Polygon').all()
    assert np.isclose(out.area.sum(), area, rtol=1e-9)
    assert out.index.is_unique and 'source_index' in out.columns


def test_without_repair_an_overlap_still_raises():
    gdf = _frame([box(0, 0, 2, 2), box(1, 0, 3, 2)], ['a', 'b'])
    try:
        vectlm.validate_coverage(gdf)
    except ValueError:
        return
    raise AssertionError('an overlap passed validation without repair')


def test_priority_decides_an_overlap():
    gdf = _frame([box(0, 0, 10, 10), box(8, 0, 12, 10)], ['water', 'road'])  # the road is smaller, but has priority
    out = _repair(gdf, priority=['road'])
    _assert_clean(out, 120)
    assert np.isclose(out.loc[out['class'] == 'road'].area.sum(), 40)
    assert np.isclose(out.loc[out['class'] == 'water'].area.sum(), 80)


def test_without_priority_the_larger_polygon_wins():
    gdf = _frame([box(0, 0, 10, 10), box(8, 0, 12, 10)], ['water', 'road'])
    out = _repair(gdf)
    _assert_clean(out, 120)
    assert np.isclose(out.loc[out['class'] == 'water'].area.sum(), 100)
    assert np.isclose(out.loc[out['class'] == 'road'].area.sum(), 20)


def test_contained_polygon():
    gdf = _frame([box(0, 0, 10, 10), box(4, 4, 6, 6)], ['forest', 'pond'])
    kept = _repair(gdf, priority=['pond'])  # the pond punches a hole into the forest
    _assert_clean(kept, 100)
    assert np.isclose(kept.loc[kept['class'] == 'pond'].area.sum(), 4)
    assert len(kept.loc[kept['class'] == 'forest'].iloc[0].geometry.interiors) == 1
    lost = _repair(gdf)  # the larger forest wins, and the pond vanishes
    _assert_clean(lost, 100)
    assert set(lost['class']) == {'forest'}


def test_bridge_splits_the_river_and_keeps_the_banks_matching():
    # a river between two banks, and a road crossing all three; the road shares edges with the banks but overlaps them only in the river
    river = box(0, 4, 20, 6)
    bank_south = shapely.difference(box(0, 0, 20, 4), box(9, 0, 11, 4))
    bank_north = shapely.difference(box(0, 6, 20, 10), box(9, 6, 11, 10))
    road = box(9, 0, 11, 10)
    gdf = _frame([river, bank_south, bank_north, road], ['water', 'land', 'land', 'road'])
    out = _repair(gdf, priority=['road'])
    _assert_clean(out, 200)
    assert len(out.loc[out['class'] == 'water']) == 2  # cut in two by the bridge
    assert np.isclose(out.loc[out['class'] == 'road'].area.sum(), 20)
    assert vectlm.patches(out).nunique() == 2 + 4 + 1  # two river parts, each bank cut in two by the road, and the road


def test_multipart_polygons_are_split():
    gdf = _frame([MultiPolygon([box(0, 0, 1, 1), box(2, 0, 3, 1)]), box(1, 0, 2, 1)], ['a', 'b'])
    out = _repair(gdf)
    _assert_clean(out, 3)
    assert (out['source_index'] == 0).sum() == 2


def test_mismatched_edge_is_renoded():
    # the left square carries an extra vertex on the edge it shares with the right one
    left = Polygon([(0, 0), (2, 0), (2, 1), (2, 2), (0, 2)])
    right = box(2, 0, 4, 2)
    gdf = _frame([left, right], ['a', 'b'])
    out = _repair(gdf)
    _assert_clean(out, 8)
    assert np.isclose(vectlm.edge_density(out, 'class') * out.area.sum() / 10_000, 2)
