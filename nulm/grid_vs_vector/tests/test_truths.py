"""
Brief §13.3: every generator yields integer classes, a valid and full coverage of the truth domain, and the same NP under both polygon adjacencies; proportions meet their targets in a large, smooth case.
"""

import numpy as np
import shapely

from grid_vs_vector import config, grids, truths
import vectlm


def _configs_for_tests() -> list[dict]:
    """Every generator's baseline at the smallest extent, plus a few demanding variants."""
    all_configs = config.build_configs()
    levels = {f: spec['levels'] for f, spec in config.DESIGN['neutral']['factors'].items()}
    chosen = [c for c in all_configs if 'N' in c['factors'] and c['params']['N'] == min(config.EXTENTS)]
    extra = [
        c for c in all_configs
        if (c['generator'] == 'random' and c['params'].get('g_cells') == min(levels['g_cells']))
        or (c['generator'] == 'randomRectangularCluster' and c['params'].get('minL_cells') == min(levels['shape_size'])[0])
        or (c['generator'] == 'randomElementNN' and c['params'].get('element_cells') == max(levels['element_cells']))
        or (c['generator'] == 'stripes' and c['params'].get('bearing_deg') == 30)
        or (c['generator'] == 'rings' and c['params']['k'] == 5)
        or (c['generator'] == 'mpd' and c['params']['k'] == 8)
    ]
    assert {c['generator'] for c in chosen} == set(config.NEUTRAL_GENERATORS) | set(config.UNIFORM_GENERATORS)
    return chosen + extra


def _generate(cfg: dict, replicate: int = 0):
    rng, legacy_seed = config.seeds(cfg['config_id'], replicate)
    np.random.seed(legacy_seed)
    g = grids.load(cfg['params']['N'])
    truth, _ = truths.generate(cfg['params'], g, rng)
    return truth, g


def test_truths_are_clean_full_coverages():
    for cfg in _configs_for_tests():
        truth, g = _generate(cfg)
        label = f'{cfg["generator"]} {cfg["params"]}'
        assert str(truth['class'].dtype) == 'int64' and truth['class'].notna().all(), label
        assert truth['class'].between(0, cfg['params']['k'] - 1).all(), label
        assert (truth.geometry.geom_type == 'Polygon').all(), label
        vectlm.validate_coverage(truth, grid_size=truths.PRECISION)  # raises on an invalid coverage
        area = truths.domain(g, cfg['params']).area
        assert abs(truth.area.sum() / area - 1) < 1e-6, label
        assert shapely.union_all(truth.geometry.to_numpy()).equals_exact(truths.domain(g, cfg['params']), 1e-6) or abs(shapely.union_all(truth.geometry.to_numpy()).area / area - 1) < 1e-9, label
        np_edge = vectlm.patches(truth, point_adj=False).nunique()
        np_point = vectlm.patches(truth, point_adj=True).nunique()
        assert np_edge == np_point, f'{label}: NP {np_edge} with edges only, {np_point} with points'


def test_proportions_meet_targets_in_large_smooth_case():
    all_configs = config.build_configs()
    planar_k5 = next(c for c in all_configs if c['generator'] == 'planarGradient' and c['params']['k'] == 5)
    mpd_minority = next(c for c in all_configs if c['generator'] == 'mpd' and c['params']['weights'] == [0.9, 0.1])
    for base in (planar_k5, mpd_minority):
        cfg = {**base, 'params': {**base['params'], 'N': max(config.EXTENTS)}}
        truth, g = _generate(cfg)
        footprints = truths.footprint_union(g)
        within = shapely.area(shapely.intersection(truth.geometry.to_numpy(), footprints))
        shares = np.bincount(truth['class'].to_numpy(), within, minlength=cfg['params']['k']) / footprints.area
        assert np.allclose(shares, cfg['params']['weights'], atol=0.005), (cfg['generator'], shares)


def test_thresholds():
    values = np.arange(10, dtype=float)
    taus = truths.thresholds(values, np.ones(10), [0.3, 0.7])
    assert list(truths.classify(values, taus)) == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    taus = truths.thresholds(values, np.ones(10), [0.25, 0.25, 0.5])
    assert np.bincount(truths.classify(values, taus)).tolist() == [3, 2, 5]
