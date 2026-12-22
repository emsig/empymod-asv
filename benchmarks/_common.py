"""Shared models, surveys and helpers for the empymod benchmarks.

The suite covers empymod from v2.0.3 onwards. The few differences between the
versions are handled here, with feature checks, not version numbers.
"""
import inspect
import tracemalloc

import numpy as np
import scipy.fftpack  # noqa: F401  (see the end of the file)
import scipy.integrate  # noqa: F401
import scipy.interpolate  # noqa: F401
import scipy.special  # noqa: F401

from empymod import filters, kernel, utils

# Version of the suite's benchmarks, given to asv as `version` of every
# class. asv otherwise identifies a benchmark by the hash of its own code
# only, not of the helpers here: a change of the inputs would mix new results
# into the old series. With it set, asv also ignores edits of the benchmarks'
# own code: bump it for any change of a benchmark or of its inputs.
SUITE_VERSION = '2.0'

MU0 = 4e-7*np.pi        # Magnetic permeability of free space (H/m)
EPS0 = 8.8541878128e-12  # Electric permittivity of free space (F/m)


def layered(nlay=5):
    """Marine model: depths (nlay-1) and resistivities (nlay).

    Air, 1000 m of sea water, sediments. With 5 layers the canonical model
    with a 100 m thick resistor 1 km below the seafloor; else sediments down
    to 4000 m with resistivities of 1, 2, and 3 Ohm.m in turn.
    """
    if nlay == 5:
        return (np.array([0., 1000, 2000, 2100]),
                np.array([2e14, 0.3, 1, 100, 1]))
    depth = np.r_[0, np.linspace(1000, 4000, nlay-2)]
    return depth, np.r_[2e14, 0.3, 1.0 + np.arange(nlay-2) % 3]


def offsets(noff):
    """`noff` offsets between 500 m and 10 km; 5 km if only one."""
    return np.linspace(500, 10000, noff) if noff > 1 else np.array([5000.])


def frequencies(nfreq):
    """`nfreq` frequencies between 0.01 and 100 Hz; 1 Hz if only one."""
    return np.logspace(-2, 2, nfreq) if nfreq > 1 else np.array([1.])


def hankel_filter():
    """Default filter of the Hankel transform (201 points)."""
    if HAS_FILTER_CLASSES:
        return filters.Hankel().key_201_2009
    return filters.key_201_2009()


def wavenumber_input(nfreq, noff, nlay=5, lsrc=1, lrec=1, ab=11, lambd=None):
    """Positional arguments of `kernel.wavenumber`, as a dict.

    Isotropic model; direct field in the wavenumber domain. Source and
    receiver are 90 % and 95 % down in their layer (500 m if it is the last
    one; in the air 100 m and 50 m above the sea).
    """
    depth, res = layered(nlay)
    depth = np.r_[-np.inf, depth]

    def depth_in(layer, fraction):
        if layer == 0:
            return -1000*(1 - fraction)
        bottom = depth[layer+1] if layer < nlay-1 else depth[layer]+500
        return float(depth[layer] + fraction*(bottom-depth[layer]))

    iw = 2j*np.pi*frequencies(nfreq)[:, None]
    eta = 1/res + iw*EPS0
    zeta = iw*MU0*np.ones(nlay)
    if lambd is None:
        lambd = hankel_filter().base/offsets(noff)[:, None]
    return {
        # 0-d arrays, as in the models (else numba compiles another version).
        'zsrc': np.array(depth_in(lsrc, .9)),
        'zrec': np.array(depth_in(lrec, .95)),
        'lsrc': np.array(lsrc), 'lrec': np.array(lrec), 'depth': depth,
        'etaH': eta, 'etaV': eta.copy(), 'zetaH': zeta, 'zetaV': zeta.copy(),
        'lambd': lambd, 'ab': ab, 'xdirect': False,
        'msrc': ab % 10 > 3, 'mrec': ab // 10 > 3,
    }


def check_time(time, ft, ftarg):
    """time, freq, ft, ftarg from `utils.check_time` (all versions)."""
    new = {'new': True} if HAS_CHECK_TIME_NEW else {}
    return utils.check_time(time, 0, ft, dict(ftarg), 0, **new)[:4]


def traced_peak(func):
    """Peak memory (bytes) traced by tracemalloc while running `func`.

    Counts the allocations of the work only (NumPy arrays, also inside numba
    functions), not the baseline of the imports; nearly deterministic.
    """
    func()  # warm-up (numba compilation, caches)
    tracemalloc.start()
    try:
        func()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# Features that are not in all versions since v2.0.3.
# - Filters as attributes of classes, instead of functions.
HAS_FILTER_CLASSES = hasattr(filters, 'Hankel')
# - `new` of check_time: returns also the waveform (v2.6.0).
HAS_CHECK_TIME_NEW = 'new' in inspect.signature(utils.check_time).parameters
# - Arbitrary waveforms (v2.6.0).
HAS_WAVEFORM = hasattr(utils, 'check_waveform')

# Warm-up of each benchmark process: asv determines the number of calls per
# sample during its warm-up of 0.1 s. A slower first call ends that with one
# call per sample, too noisy for fast functions. The first call would be slow
# because numba compiles or loads the kernel, and because empymod imports parts
# of SciPy only when needed (from v2.2.0; hence the imports at the top).
kernel.wavenumber(*wavenumber_input(1, 1).values())
