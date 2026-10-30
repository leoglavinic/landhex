"""
Grid vs. vector experiment: how well do square (rook, queen) and IGEO7 hexagonal grids approximate landscape metrics computed on vector polygon landscapes? See grid_vs_vector_experiment.md for the brief.
"""

import sys
from pathlib import Path

# the nulm modules (hexlm, sqlm, vectlm, hexulm, squlm) import one another as top-level modules, so their directory must be importable, in spawned workers too
_NULM = str(Path(__file__).resolve().parent.parent)
if _NULM not in sys.path:
    sys.path.insert(0, _NULM)
