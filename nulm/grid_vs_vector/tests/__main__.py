"""
Run the grid vs. vector tests without pytest, which the geo-env interpreter lacks: every test_* function of every test_*.py module here, in order, with a summary. With pytest installed, `python -m pytest grid_vs_vector/tests` collects the same functions.

    python -m grid_vs_vector.tests [substring ...]
"""

import importlib
import sys
import time
import traceback
from pathlib import Path


def main(filters: list[str]) -> int:
    failed, passed = [], 0
    for path in sorted(Path(__file__).parent.glob('test_*.py')):
        module = importlib.import_module(f'grid_vs_vector.tests.{path.stem}')
        for name in sorted(n for n in dir(module) if n.startswith('test_') and callable(getattr(module, n))):
            test_id = f'{path.stem}::{name}'
            if filters and not any(f in test_id for f in filters):
                continue
            start = time.perf_counter()
            try:
                getattr(module, name)()
                passed += 1
                print(f'PASS {test_id} ({time.perf_counter() - start:.1f} s)')
            except Exception:  # noqa: BLE001
                failed.append(test_id)
                print(f'FAIL {test_id} ({time.perf_counter() - start:.1f} s)\n{traceback.format_exc()}')
    print(f'\n{passed} passed, {len(failed)} failed' + (':\n  ' + '\n  '.join(failed) if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
