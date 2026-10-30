"""
Constants and experimental design of the grid vs. vector experiment.

The design varies one factor at a time around a baseline (one baseline per generator); configurations are deduplicated by config_id, the first 10 hex digits of the SHA-1 of the canonical JSON of their parameters. The factors and their levels are data, so that a factorial design would only need a change to DESIGN.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from z7py import get_cell_area_m2

import grid_vs_vector  # noqa: F401  (puts nulm/ on sys.path)

# ======== SPATIAL SETUP ========

CRS = 'EPSG:3301'  # Estonian Coordinate System of 1997; the nulm modules take it from the data and never assume it
REFERENCE_LONLAT = (26.7224, 58.3806)  # Tartu Town Hall Square
RESOLUTION = 14
CELL_AREA_M2 = get_cell_area_m2(RESOLUTION)
CELL_SIZE = math.sqrt(CELL_AREA_M2)  # c, the side of a square with the area of one IGEO7 cell
EXTENTS = (8, 16, 32)
AREAL_SCALE = 0.999890  # of EPSG:3301 at Tartu, see the brief

# ======== RANDOMNESS ========

BASE_SEED = 20261028
N_REPLICATES = 50

# ======== PATHS ========

NULM_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = NULM_DIR / 'output' / 'grid_vs_vector'
CACHE_DIR = OUTPUT_DIR / 'cache'
RESULTS_DIR = OUTPUT_DIR / 'results'
RAW_DIR = RESULTS_DIR / 'raw'
DIAGNOSTICS_DIR = RESULTS_DIR / 'diagnostics'  # per-configuration shards, concatenated into results/diagnostics.csv
SAMPLES_DIR = OUTPUT_DIR / 'samples'
FIGURES_DIR = OUTPUT_DIR / 'figures'
TABLES_DIR = OUTPUT_DIR / 'tables'

# ======== METRICS AND PARADIGMS ========

METRICS = ('SHDI', 'NP', 'PD', 'AREA_MN', 'ED', 'SHAPE_MN_CIRC', 'SHAPE_MN_LAT', 'PAFRAC', 'PLADJ', 'ENN_MN')
METRIC_UNITS = {
    'SHDI': '–', 'NP': 'count', 'PD': 'patches / 100 ha', 'AREA_MN': 'ha', 'ED': 'm / ha',
    'SHAPE_MN_CIRC': '–', 'SHAPE_MN_LAT': '–', 'PAFRAC': '–', 'PLADJ': 'fraction', 'ENN_MN': 'm',
}
PARADIGMS = ('vector_sq', 'vector_hex', 'sq4', 'sq8', 'sq', 'hex')
GRID_PARADIGMS = ('sq4', 'sq8', 'sq', 'hex')
TRUTH_OF = {'sq4': 'vector_sq', 'sq8': 'vector_sq', 'sq': 'vector_sq', 'hex': 'vector_hex'}
ADJACENCY_FREE_METRICS = ('SHDI', 'ED')  # one square result 'sq' (4 = 8)
GRID_ONLY_METRICS = ('SHAPE_MN_LAT', 'PLADJ')  # no vector counterpart

# ======== DESIGN ========

LATTICE_GENERATORS = ('random', 'mpd', 'randomClusterNN')
GRADIENT_GENERATORS = ('planarGradient', 'edgeGradient', 'distanceGradient')
PAINTER_GENERATORS = ('randomRectangularCluster', 'randomHexCluster')
NEUTRAL_GENERATORS = ('random', 'planarGradient', 'edgeGradient', 'distanceGradient', 'mpd', 'randomRectangularCluster', 'randomHexCluster', 'randomElementNN', 'randomClusterNN')
UNIFORM_GENERATORS = ('stripes', 'rings')

# per family: the baseline shared by all generators, the generator-specific baseline parameters, and each factor's levels and the generators it applies to
DESIGN: dict[str, dict[str, Any]] = {
    'neutral': {
        'replicates': N_REPLICATES,
        'baseline': {'N': 16, 'k': 2, 'weights': (0.5, 0.5)},
        'generator_baseline': {
            'random': {'g_cells': 4},
            'mpd': {'g_cells': 4, 'h': 0.5},
            'randomClusterNN': {'g_cells': 4, 'p': 0.3},
            'randomElementNN': {'element_cells': 16},
            'randomRectangularCluster': {'minL_cells': 2, 'maxL_cells': 8},
            'randomHexCluster': {'minL_cells': 2, 'maxL_cells': 8},
            'planarGradient': {}, 'edgeGradient': {}, 'distanceGradient': {},
        },
        'factors': {
            'k': {'levels': (2, 3, 5, 8), 'applies_to': NEUTRAL_GENERATORS},
            'minority_share': {'levels': (0.1, 0.2, 0.3, 0.4, 0.5), 'applies_to': NEUTRAL_GENERATORS},
            'N': {'levels': EXTENTS, 'applies_to': NEUTRAL_GENERATORS},
            'g_cells': {'levels': (0.5, 1, 2, 4, 8), 'applies_to': LATTICE_GENERATORS},
            'element_cells': {'levels': (1, 4, 16, 64, 256), 'applies_to': ('randomElementNN',)},
            'shape_size': {'levels': ((1, 4), (2, 8), (4, 16)), 'applies_to': PAINTER_GENERATORS},
            'h': {'levels': (0, 0.25, 0.5, 0.75, 1), 'applies_to': ('mpd',)},
            'p': {'levels': (0.1, 0.2, 0.3, 0.4, 0.5), 'applies_to': ('randomClusterNN',)},
        },
        'expected_counts': {'random': 14, 'planarGradient': 10, 'edgeGradient': 10, 'distanceGradient': 10, 'mpd': 18, 'randomRectangularCluster': 12, 'randomHexCluster': 12, 'randomElementNN': 14, 'randomClusterNN': 18},
    },
    'uniform': {
        'replicates': 1,
        'baseline': {'N': 16, 'k': 2, 'weights': (0.5, 0.5), 'w_cells': 2},
        'generator_baseline': {'stripes': {'bearing_deg': 0}, 'rings': {}},
        'factors': {
            'w_cells': {'levels': (0.5, 0.75, 1, 1.5, 2, 3, 4), 'applies_to': UNIFORM_GENERATORS},
            'k': {'levels': (2, 3, 5), 'applies_to': UNIFORM_GENERATORS},
            'bearing_deg': {'levels': tuple(range(0, 91, 10)), 'applies_to': ('stripes',)},
            'N': {'levels': EXTENTS, 'applies_to': UNIFORM_GENERATORS},
        },
        'expected_counts': {'stripes': 20, 'rings': 11},
    },
}

# spatial parameters stored in cells, with their metric counterpart's name and power of the cell size (2 for areas)
SPATIAL_PARAMS = {'N': ('extent_m', 1), 'g_cells': ('g_m', 1), 'element_cells': ('element_m2', 2), 'minL_cells': ('minL_m', 1), 'maxL_cells': ('maxL_m', 1), 'w_cells': ('w_m', 1)}


def _apply_level(params: dict[str, Any], factor: str, level: Any) -> dict[str, Any]:
    """Copy of params with one factor set to level; k sets equal proportions, minority_share sets k = 2 with class 1 the minority."""
    params = dict(params)
    if factor == 'k':
        params['k'] = level
        params['weights'] = tuple([1 / level] * level)
    elif factor == 'minority_share':
        params['k'] = 2
        params['weights'] = (1 - level, level)
    elif factor == 'shape_size':
        params['minL_cells'], params['maxL_cells'] = level
    else:
        params[factor] = level
    return params


def canonical_json(params: dict[str, Any]) -> str:
    """The canonical JSON of a parameter dict: sorted keys, no whitespace, tuples as lists."""
    return json.dumps(params, sort_keys=True, separators=(',', ':'))


def config_id(params: dict[str, Any]) -> str:
    """First 10 hex digits of the SHA-1 of the canonical JSON of params; stable across processes, unlike hash()."""
    return hashlib.sha1(canonical_json(params).encode('utf-8')).hexdigest()[:10]


def with_metres(params: dict[str, Any]) -> dict[str, Any]:
    """Copy of params with the metric counterpart of every spatial parameter added (cells multiplied by the cell size, or its square for areas)."""
    out = dict(params)
    for name, (metric_name, power) in SPATIAL_PARAMS.items():
        if name in params:
            out[metric_name] = params[name] * CELL_SIZE ** power
    return out


def feature_scale_m(params: dict[str, Any]) -> float:
    """Feature scale g (metres) of a configuration, which sets the margin of its truth domain: the lattice cell size for lattice fields, the side of a square element for randomElementNN, the largest shape for the painter's generators and the cell size otherwise."""
    if 'g_cells' in params:
        return params['g_cells'] * CELL_SIZE
    if 'element_cells' in params:
        return math.sqrt(params['element_cells']) * CELL_SIZE
    if 'maxL_cells' in params:
        return params['maxL_cells'] * CELL_SIZE
    return CELL_SIZE


def build_configs(design: dict[str, dict[str, Any]] = DESIGN) -> list[dict[str, Any]]:
    """All configurations of the one-factor-at-a-time design, deduplicated by config_id and sorted by family, generator and config_id.

    Args:
        design (dict): The design, as DESIGN.

    Returns:
        list[dict]: One dict per configuration with 'config_id', 'family', 'generator', 'replicates', 'factors' (the factors whose sweep it belongs to, 'baseline' for the baseline) and 'params', the hashed parameters in cells; the canonical parameters include the family and generator.
    """
    configs: dict[str, dict[str, Any]] = {}
    for family, spec in design.items():
        for generator, generator_params in spec['generator_baseline'].items():
            baseline = {'family': family, 'generator': generator, **spec['baseline'], **generator_params}
            variants = [('baseline', baseline)]
            for factor, factor_spec in spec['factors'].items():
                if generator in factor_spec['applies_to']:
                    variants += [(factor, _apply_level(baseline, factor, level)) for level in factor_spec['levels']]
            for factor, params in variants:
                params = json.loads(canonical_json(params))  # tuples to lists, so that the stored params are what was hashed
                cid = config_id(params)
                entry = configs.setdefault(cid, {'config_id': cid, 'family': family, 'generator': generator, 'replicates': spec['replicates'], 'factors': [], 'params': params})
                if params == baseline_json(baseline):
                    if 'baseline' not in entry['factors']:
                        entry['factors'].append('baseline')
                if factor != 'baseline' and factor not in entry['factors']:
                    entry['factors'].append(factor)
    return sorted(configs.values(), key=lambda c: (c['family'], c['generator'], c['config_id']))


def baseline_json(params: dict[str, Any]) -> dict[str, Any]:
    """params round-tripped through the canonical JSON, as build_configs stores them."""
    return json.loads(canonical_json(params))


def check_design(configs: list[dict[str, Any]], design: dict[str, dict[str, Any]] = DESIGN) -> None:
    """Assert the number of configurations per generator and family that the brief states (118 neutral, 31 uniform)."""
    for family, spec in design.items():
        counts = {g: sum(c['family'] == family and c['generator'] == g for c in configs) for g in spec['generator_baseline']}
        assert counts == spec['expected_counts'], f'{family}: {counts} != {spec["expected_counts"]}'
    n_neutral = sum(c['family'] == 'neutral' for c in configs)
    n_uniform = sum(c['family'] == 'uniform' for c in configs)
    assert n_neutral == 118 and n_uniform == 31, (n_neutral, n_uniform)
    assert sum(c['replicates'] for c in configs) == 118 * N_REPLICATES + 31


def pilot_configs(configs: list[dict[str, Any]], replicates: int = 3) -> list[dict[str, Any]]:
    """The baseline configuration of every generator (neutral and uniform), each with the given number of replicates."""
    return [{**c, 'replicates': replicates} for c in configs if 'baseline' in c['factors']]


def seeds(cid: str, replicate: int) -> tuple[np.random.Generator, int]:
    """The experiment's own Generator and the integer seed for nlmpy's legacy global RNG of one task, both derived from SeedSequence([BASE_SEED, int(config_id, 16), replicate])."""
    sequence = np.random.SeedSequence([BASE_SEED, int(cid, 16), replicate])
    legacy_seed = int(sequence.generate_state(1, dtype=np.uint32)[0])
    return np.random.default_rng(sequence), legacy_seed


def configs_table(configs: list[dict[str, Any]]) -> 'pd.DataFrame':
    """One row per configuration with its id, family, generator, factors and every parameter in cells and metres, as written to results/configs.csv."""
    import pandas as pd
    rows = []
    for c in configs:
        params = with_metres(c['params'])
        row = {'config_id': c['config_id'], 'family': c['family'], 'generator': c['generator'], 'replicates': c['replicates'], 'factors': ';'.join(c['factors'])}
        row.update({key: value for key, value in params.items() if key not in ('family', 'generator', 'weights')})
        row['weights'] = ';'.join(f'{w:.6g}' for w in params['weights'])
        row['minority_share'] = min(params['weights']) if params['k'] == 2 else float('nan')
        row['feature_scale_m'] = feature_scale_m(params)
        rows.append(row)
    return pd.DataFrame(rows)


def describe(params: dict[str, Any], placement: dict[str, float] | None = None) -> str:
    """One-line description of a configuration for figure titles: generator and every parameter, spatial ones in metres with the cell equivalent in brackets, plus the placement angle of a neutral replicate."""
    parts = [params['generator']]
    for key, value in params.items():
        if key in ('family', 'generator'):
            continue
        if key == 'weights':
            parts.append('weights=' + '/'.join(f'{w:.2g}' for w in value))
        elif key in SPATIAL_PARAMS:
            metric_name, power = SPATIAL_PARAMS[key]
            unit = 'm²' if power == 2 else 'm'
            parts.append(f'{metric_name[:-2] if power == 1 else metric_name[:-3]}={value * CELL_SIZE ** power:.4g} {unit} ({value:g} cells)')
        else:
            parts.append(f'{key}={value:g}' if isinstance(value, (int, float)) else f'{key}={value}')
    if placement:
        for key in ('theta_deg', 'beta_deg'):
            if key in placement and np.isfinite(placement[key]):
                parts.append(f'{key[:-4]}={placement[key]:.1f}°')
    return ', '.join(parts)


if __name__ == '__main__':
    all_configs = build_configs()
    check_design(all_configs)
    for family in DESIGN:
        for generator, n in DESIGN[family]['expected_counts'].items():
            print(f'{family:8s} {generator:26s} {n:3d}')
    print(f'{len(all_configs)} configurations, {sum(c["replicates"] for c in all_configs)} tasks')
