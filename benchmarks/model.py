"""Benchmarks for empymod.model: calls as made by the users.

Hankel DLF: `standard` (default, pts_per_dec=0) or `lagged` (pts_per_dec=-1).
"""
import numpy as np

import empymod

from ._common import SUITE_VERSION, frequencies, layered, offsets

STANDARD = {'htarg': {'pts_per_dec': 0}}
LAGGED = {'htarg': {'pts_per_dec': -1}}


def marine(nlay=5, noff=1, **kwargs):
    """Input: source 50 m above the seafloor, receivers on the seafloor."""
    depth, res = layered(nlay)
    return {'src': [0, 0, 950], 'rec': [offsets(noff), np.zeros(noff), 1000],
            'depth': depth, 'res': res, 'freqtime': 1.0, 'verb': 0, **kwargs}


def land(nlay=20, noff=1, **kwargs):
    """Input: source and receivers on the surface; layers down to 3000 m."""
    return {'src': [0, 0, 0], 'rec': [offsets(noff), np.zeros(noff), 0],
            'depth': np.linspace(0, 3000, nlay-1),
            'res': np.r_[2e14, 10.0*(1 + np.arange(nlay-1) % 3)],
            'freqtime': 1.0, 'verb': 0, **kwargs}


def cole_cole(inp, p_dict):
    """Induced polarisation: Cole-Cole model (conductivity, Pelton et al.)."""
    iwtc = np.outer(2j*np.pi*p_dict['freq'], inp['tau'])**inp['c']
    rho = inp['res']*(1 - inp['m']*(1 - 1/(1 + iwtc)))
    eta = 1/rho + p_dict['etaH'].imag*1j
    return eta, eta


def ip_resistivity():
    """The marine model with polarisable sediments, for the hook `res`."""
    res = layered()[1]
    m = np.array([0, 0, .1, .3, .1])
    return {'res': res, 'm': m, 'tau': np.ones(5), 'c': np.full(5, .5),
            'func_eta': cole_cole}


class _Calls:
    """Calls `FUNC(**CASES[case]())`; inputs from `setup_cache`."""
    version = SUITE_VERSION
    param_names = ['case']


def survey(nsrc=100, nrec=100):
    """Many sources and receivers, all combinations; direct field separate."""
    x = np.linspace(0, 10000, nsrc)
    return marine(
        src=[x, np.zeros(nsrc), 950],
        rec=[np.linspace(-9950, 9950, nrec), np.full(nrec, 500.), 1000],
        freqtime=frequencies(20), xdirect=True, **LAGGED)


DIPOLE = {
    # Overhead: 1 frequency, 1 offset
    '1x1': lambda: marine(),
    # 20 frequencies, 20 offsets
    'magnetic-anisotropic': lambda: marine(
        noff=20, freqtime=frequencies(20), ab=51, aniso=[1, 1, 2, 1, 2],
        epermH=[1, 80, 10, 5, 10], epermV=[1, 80, 5, 5, 5],
        mpermH=[1, 1, 1, 2, 1], mpermV=[1, 1, 1, 3, 1], **LAGGED),
    'ip': lambda: marine(
        noff=20, freqtime=frequencies(20), res=ip_resistivity(), **LAGGED),
    # 20 frequencies, 100 sources x 100 receivers = 10,000 offsets
    'survey': survey,
}


class Dipole(_Calls):
    """`dipole`, 5 layers: one frequency and offset; and 20 x 20 for a
    magnetic receiver with anisotropy, electric permittivity, and magnetic
    permeability; and with induced polarisation (`res` dict).

    survey: 10,000 offsets, 20 frequencies; with the lagged DLF, it is the
    interpolation that takes most of the time, not the kernel."""
    params = list(DIPOLE)

    def setup_cache(self):
        return {k: v() for k, v in DIPOLE.items()}

    def time_dipole(self, c, case):
        empymod.dipole(**c[case])


INVERSION = {
    'frequency-standard': lambda: marine(
        20, 50, freqtime=np.logspace(-1, 1, 15), **STANDARD),
    'frequency-lagged': lambda: marine(
        20, 50, freqtime=np.logspace(-1, 1, 15), **LAGGED),
    'frequency-lagged-land': lambda: land(
        20, 50, freqtime=np.logspace(-1, 1, 15), **LAGGED),
    'time-standard': lambda: marine(  # Only 5 offsets, else 10 x the memory
        20, 5, freqtime=np.logspace(-1, 1, 15), signal=0, **STANDARD),
    'time-lagged': lambda: marine(
        20, 50, freqtime=np.logspace(-1, 1, 15), signal=0, **LAGGED),
}


class Inversion(_Calls):
    """`dipole` as called in an inversion: 20 layers, 15 frequencies or
    times, 50 offsets (5 for `time-standard`); marine, one on land."""
    params = list(INVERSION)

    def setup_cache(self):
        return {k: v() for k, v in INVERSION.items()}

    def time_dipole(self, c, case):
        empymod.dipole(**c[case])


def tem_loop():
    """Land TEM: square loop (40 x 40 m), Hz in its centre, 31 times."""
    return {
        'src': [[20, 20, -20, -20], [20, -20, -20, 20],
                [-20, 20, 20, -20], [20, 20, -20, -20], 0, 0],
        'rec': [0, 0, 0, 0, 90], 'depth': [0, 30, 60],
        'res': [2e14, 50, 10, 100], 'freqtime': np.logspace(-5, -2, 31),
        'signal': -1, 'mrec': True, 'srcpts': 3, 'strength': 1, 'verb': 0,
    }


def rotated(n):
    """`n` source and `n` receiver depths, arbitrary rotation."""
    return marine(
        src=[np.zeros(n), np.zeros(n), np.linspace(900, 950, n), 30, 10],
        rec=[np.full(n, 3000.), np.zeros(n), np.linspace(960, 999, n), 20, 5])


BIPOLE = {
    '1x1': lambda: marine(src=[0, 0, 950, 0, 0], rec=[5000, 0, 1000, 0, 0]),
    'depths': lambda: rotated(10),
    'finite': lambda: marine(
        src=[-50, 50, 0, 0, 950, 960], rec=[2000, 2100, 0, 100, 990, 1000],
        freqtime=[0.1, 1.0, 10.0], srcpts=5, recpts=5, strength=1),
    'wire': lambda: marine(
        src=[-500, 500, 0, 0, 950, 950],
        rec=[np.linspace(2000, 9000, 20), np.zeros(20), 1000, 0, 0],
        freqtime=[0.1, 1.0, 10.0], srcpts=50, strength=1, **LAGGED),
    'tem-loop': tem_loop,
}


class Bipole(_Calls):
    """`bipole`: one frequency and offset (overhead); 10 x 10 source and
    receiver depths, rotated (boreholes); finite source and receiver (5 x 5
    points, 3 frequencies); long wire (50 points, 20 receivers, 3 frequencies),
    with the lagged DLF: many small kernel calls, so mostly overhead per call;
    TEM with a square loop (4 sides, 3 points each)."""
    params = list(BIPOLE)

    def setup_cache(self):
        return {k: v() for k, v in BIPOLE.items()}

    def time_bipole(self, c, case):
        empymod.bipole(**c[case])


def halfspace(nfreq=20, noff=100):
    """Input for `analytical`: diffusive half-space."""
    return {'src': [0, 0, 100], 'rec': [offsets(noff), np.zeros(noff), 150],
            'res': 3.0, 'freqtime': frequencies(nfreq), 'solution': 'dhs',
            'verb': 0}


class Analytical:
    """`analytical`: diffusive half-space, 20 frequencies, 100 offsets."""
    version = SUITE_VERSION

    def setup_cache(self):
        return halfspace()

    def time_analytical(self, c):
        empymod.analytical(**c)
