"""Benchmarks for empymod.utils: input checks, and the import time.

Everything outside the kernel and the transform takes 40-50 % of the time of a
small call (one frequency, one offset); it does not matter for large ones. The
checks of source and receiver are only covered by the small calls in `model`.
"""
import numpy as np

from empymod import utils

from ._common import (
    HAS_WAVEFORM,
    SUITE_VERSION,
    check_time,
    frequencies,
    layered,
)


class Checks:
    """Input checks for the marine model with 5 layers."""
    version = SUITE_VERSION

    def setup_cache(self):
        depth, res = layered()
        return {'depth': depth, 'res': res, 'one': np.ones(res.size),
                'freq': frequencies(20), 'time': np.logspace(-1, 1, 21)}

    def time_check_model(self, c):
        utils.check_model(c['depth'], c['res'], None, None, None, None, None,
                          False, 0)

    def time_check_frequency(self, c):
        one = c['one']
        utils.check_frequency(c['freq'], c['res'], one, one, one, one, one, 0)

    def time_check_hankel(self, c):
        utils.check_hankel('dlf', {}, 0)

    def time_check_time(self, c):
        check_time(c['time'], 'dlf', {})


TIMES = np.logspace(-5, -2, 31)


class CheckWaveform:
    """Check of a waveform (from v2.6.0)."""
    version = SUITE_VERSION

    if not HAS_WAVEFORM:
        def setup(self):
            raise NotImplementedError

    def time_check_waveform(self):
        utils.check_waveform(TIMES, [-1e-3, 0, 1e-6], [1, 1, 0], 0)


class Import:
    """`import empymod` in a new process (includes NumPy, SciPy, numba)."""
    version = SUITE_VERSION

    def timeraw_import(self):
        return "import empymod"
