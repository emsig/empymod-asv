"""Benchmarks for empymod.kernel: wavenumber-domain kernels, closed forms.

The run time is linear in frequencies x offsets x wavenumbers x layers, so one
size is enough: 5 frequencies, 10 offsets, 201 wavenumbers, 5 layers. All
inputs come from `setup_cache` and there is no `setup`: with a `setup`,
asv_runner (0.3.2) times only one call per sample (asv#966).
"""
import numpy as np

from empymod import kernel

from ._common import (
    EPS0,
    MU0,
    SUITE_VERSION,
    frequencies,
    offsets,
    wavenumber_input,
)

# Layers of source and receiver; they decide which parts of the kernels run.
LAYERS = {
    'same': {'lsrc': 1, 'lrec': 1},
    'above': {'lsrc': 2, 'lrec': 1},  # receiver above source
    'below': {'lsrc': 1, 'lrec': 2},  # receiver below source
    'apart': {'lsrc': 0, 'lrec': 4},  # first and last layer
    'air': {'lsrc': 0, 'lrec': 0},    # both in the first layer (land)
}

WAVENUMBER = {
    **LAYERS,
    'TM': {'ab': 33},           # only TM
    'TE': {'ab': 16},           # only TE
    '50-layers': {'nlay': 50, 'lsrc': 1, 'lrec': 25},
    '1x1': {'nfreq': 1, 'noff': 1},  # 1 frequency, 1 offset: overhead
}


class Wavenumber:
    """`wavenumber`; includes `greenfct`, `reflections`, and `fields`."""
    version = SUITE_VERSION
    params = list(WAVENUMBER)
    param_names = ['case']

    def setup_cache(self):
        return {k: tuple(wavenumber_input(**{'nfreq': 5, 'noff': 10, **v})
                         .values()) for k, v in WAVENUMBER.items()}

    def time_wavenumber(self, c, case):
        kernel.wavenumber(*c[case])


class ReflectionsFields:
    """`reflections` and `fields` (TM) on their own."""
    version = SUITE_VERSION
    params = ['same', 'apart']
    param_names = ['case']

    def setup_cache(self):
        out = {}
        for case in self.params:
            i = wavenumber_input(5, 10, **LAYERS[case])
            Gam = np.sqrt(i['lambd'][None, :, None, :]**2 +
                          (i['zetaH']*i['etaH'])[:, None, :, None])
            refl = (i['depth'], i['etaH'], Gam, i['lrec'], i['lsrc'])
            Rp, Rm = kernel.reflections(*refl)
            fields = (i['depth'], Rp, Rm, Gam, i['lrec'], i['lsrc'],
                      i['zsrc'], i['ab'], True)
            out[case] = refl, fields
        return out

    def time_reflections(self, c, case):
        kernel.reflections(*c[case][0])

    def time_fields(self, c, case):
        kernel.fields(*c[case][1])


class ClosedForm:
    """Full-space and half-space solutions, 100 offsets.

    `fullspace` and `halfspace` in the frequency domain for 20 frequencies;
    `halfspace` in the time domain for 20 times.
    """
    version = SUITE_VERSION

    def setup_cache(self):
        off = offsets(100)
        ang = np.linspace(0, 1, 100)
        iw = 2j*np.pi*frequencies(20)
        eta = 1/3 + iw*EPS0
        zeta = iw*MU0
        real = np.full((1, 1), 1/3)
        times = np.logspace(-1, 1, 20)[:, None]
        return {
            'fullspace': (off, ang, 900., 950., eta, eta, zeta, zeta, 11,
                          False, False),
            'frequency': (off, ang, 100., 150., real, real, iw[:, None], 11,
                          None),
            'time': (off, ang, 100., 150., real, real, times, 11, 0),
        }

    def time_fullspace(self, c):
        kernel.fullspace(*c['fullspace'])

    def time_halfspace_frequency(self, c):
        kernel.halfspace(*c['frequency'])

    def time_halfspace_time(self, c):
        kernel.halfspace(*c['time'])
