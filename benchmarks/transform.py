"""Benchmarks for empymod.transform: Hankel and Fourier transforms.

The DLF without the kernel (`Dlf`), as the kernel dominates otherwise; the
Fourier transforms take a synthetic frequency-domain response. Hankel QWE and
QUAD call the kernel while they run, so they are timed including it.
"""
import numpy as np

from empymod import kernel, transform, utils

from ._common import (
    SUITE_VERSION,
    check_time,
    hankel_filter,
    offsets,
    wavenumber_input,
)

# Method: pts_per_dec, varying angles
DLF = {
    'standard': (0, False),
    'lagged': (-1, False),
    'lagged-varying': (-1, True),
    'splined': (10, False),
}


class Dlf:
    """`dlf` for a Hankel transform; 5 frequencies, 50 offsets.

    As in empymod, all frequencies at once for the standard DLF, else one after
    the other. All offsets are in the same direction, except for
    `lagged-varying` (the angles hardly matter for the other methods).
    """
    version = SUITE_VERSION
    params = list(DLF)
    param_names = ['method']

    def setup_cache(self):
        out = {}
        off = offsets(50)
        filt = hankel_filter()
        for method, (ppd, varying) in DLF.items():
            lambd, int_pts = transform.get_dlf_points(filt, off, ppd)
            inp = wavenumber_input(5, 50, lambd=lambd)
            PJ = kernel.wavenumber(*inp.values())
            if ppd == 0:
                signals = [PJ]
            else:
                signals = [tuple(None if x is None else x[i:i+1] for x in PJ)
                           for i in range(5)]
            ang = np.linspace(0, 1, 50)*varying
            fact = kernel.angle_factor(ang, 11, False, False)
            out[method] = signals, (lambd, off, filt, ppd), {
                'ang_fact': fact, 'ab': 11, 'int_pts': int_pts}
        return out

    def time_dlf(self, c, method):
        signals, args, kwargs = c[method]
        for signal in signals:
            transform.dlf(signal, *args, **kwargs)


class HankelAdaptive:
    """Hankel QWE (5 offsets) and QUAD (1 offset, 500 m); 1 frequency.

    The settings are chosen such that both converge to the result of the DLF;
    QUAD needs `b=1` for it (default 0.1).
    """
    version = SUITE_VERSION

    def setup_cache(self):
        out = {}
        for ht, off, htarg in (
                ('qwe', offsets(5), {
                    'pts_per_dec': 0, 'rtol': 1e-8, 'atol': 1e-20,
                    'nquad': 51, 'maxint': 100, 'diff_quad': 1e10}),
                ('quad', np.array([500.]), {
                    'a': 1e-6, 'b': 1, 'pts_per_dec': 100, 'rtol': 1e-8,
                    'atol': 1e-20, 'limit': 500})):
            inp = wavenumber_input(1, off.size)
            del inp['lambd']
            inp['off'] = off
            inp['ang_fact'] = kernel.angle_factor(
                    np.zeros(off.size), 11, False, False)
            inp['htarg'] = utils.check_hankel(ht, htarg, 0)[1]
            out[ht] = inp
        return out

    def time_qwe(self, c):
        transform.hankel_qwe(**c['qwe'])

    def time_quad(self, c):
        transform.hankel_quad(**c['quad'])


FOURIER = {
    'dlf-standard': ('dlf', {'pts_per_dec': 0}),
    'dlf-lagged': ('dlf', {'pts_per_dec': -1}),
    'dlf-splined': ('dlf', {'pts_per_dec': 10}),
    'qwe': ('qwe', {}),
    'fftlog': ('fftlog', {}),
    'fft': ('fft', {}),
}


class Fourier:
    """Fourier transforms to 21 times (0.1 - 10 s), one offset."""
    version = SUITE_VERSION
    params = list(FOURIER)
    param_names = ['method']

    def setup_cache(self):
        out = {}
        for name, (ft, ftarg) in FOURIER.items():
            time, freq, ft, ftarg = check_time(
                    np.logspace(-1, 1, 21), ft, ftarg)
            fEM = 1e-12*np.exp(-np.sqrt(2j*np.pi*freq))
            out[name] = 'fourier_'+ft, (fEM, time, freq, ftarg)
        return out

    def time_fourier(self, c, method):
        func, args = c[method]
        getattr(transform, func)(*args)
