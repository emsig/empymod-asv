"""Memory: peak of the allocations of the work, traced with tracemalloc.

Not the peak memory of the process (asv `peakmem_`): that is dominated by the
imports, varies between runs and with the numba cache, and hides changes of
the work itself. tracemalloc counts the allocations made while the work runs
(NumPy arrays, also those allocated inside numba functions), in bytes; nearly
deterministic.
"""
import empymod

from ._common import SUITE_VERSION, traced_peak
from .model import INVERSION, halfspace, survey

CASES = {
    **{k: ('dipole', INVERSION[k]) for k in (
        'frequency-standard', 'frequency-lagged', 'time-standard',
        'time-lagged')},
    'frequency-standard-loop': ('dipole', lambda: {
        **INVERSION['frequency-standard'](), 'loop': 'freq'}),
    'survey': ('dipole', survey),
    'analytical': ('analytical', lambda: halfspace(100, 1000)),
}


class Memory:
    """Calls of `model`: the inversions (`-loop` with loop='freq'), the survey,
    and `analytical` (half-space, 100 frequencies, 1000 offsets)."""
    version = SUITE_VERSION
    unit = 'bytes'
    params = list(CASES)
    param_names = ['case']

    def track_peak(self, case):
        name, inputs = CASES[case]
        func, inp = getattr(empymod, name), inputs()
        return traced_peak(lambda: func(**inp))
