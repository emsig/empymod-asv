# Benchmarks for empymod using airspeed velocity

[![asv](https://img.shields.io/badge/benchmark-asv-blue.svg?style=flat)](https://emsig.xyz/empymod-asv)

Currently there are benchmarks for:

   - `kernel`: `wavenumber`, `greenfct`, `reflections`, `fields`;
   - `transform`: `fht`, `hqwe`, `hquad`, `ffht`, `fqwe`, `fftlog`, `fft`,
     `dlf`;
   - `model`: `bipole`, `dipole`, `analytical`.

The benchmarks are not very extensive, but sufficiently enough to catch any
serious regression. The results have to be interpreted carefully, taking the
whole modelling chain into account (calculation as well as Hankel- and Fourier
transforms and interpolation, if applicable). An improvement or a regression in
one of the functions does not necessarily mean an improvement or a regression
in the overall calculation (specifically true for the functions in
`transform`).

The benchmarks run for all commits of empymod, back to the first one; they
adapt to the API of each version, and benchmarks of features that did not
exist yet are skipped. Old versions of empymod do not run with new NumPy
versions, so there are three environments (see `asv.conf.json`):

| Python | NumPy  | Commits            | Note                               |
|--------|--------|--------------------|------------------------------------|
| 3.8    | 1.17   | first – v2.2.2     | macOS: osx-64, runs with Rosetta   |
| 3.12   | 1.26   | v2.0.3 – main      |                                    |
| 3.14   | latest | v2.3.2 – main      |                                    |

The overlaps allow to compare the environments. Each environment is a
separate series in the graphs. No benchmarks are carried out for `numexpr`
(installed in the 3.8 environment, as it was required by the first versions),
as `numexpr` really only helps if `empymod` is run in parallel; benchmarks are
run single-threaded, so there is not much difference between `opt=None` and
`opt='parallel'`.

Some commits fail in parts, because the code itself failed at that commit:
the lagged Fourier DLF for a single time until 43f58d2 (Dec 2016), `bipole`
from its start (200e376) until the fix 9e24a72 (Jan 2017), `analytical`
(`dhs`, `dfs`) with several offsets and frequencies from its start (599a740)
until 7f989a9 (Fixes #2; Jul 2017), and the import at 8fb50c6 and e07f93d
(Jun 2018; numexpr info).

## Setup

- conda (e.g. miniforge) for the environments, and asv (tested with 0.6.6;
  e.g. `uvx asv`).
- This repo and `empymod-bench` side by side (the results go to
  `../empymod-bench/results`).
- Network access: asv clones empymod from GitHub, and pip fetches the build
  requirements of each commit from PyPI.
- `asv machine --yes` once per machine. Each machine is a separate series in
  the graphs; timings are only comparable within a machine.
- The newest environment takes the latest versions when it is created; on
  another machine (or later) these differ. The older environments are
  pinned to the tested versions.
- macOS: the 3.8 environment is osx-64 and needs Rosetta
  (`softwareupdate --install-rosetta`); its timings are emulated.
- Tested on macOS (arm64) only. On Linux, the 3.8 environment is native
  (linux-64, no `CONDA_SUBDIR`); `libcxx` 14 is then probably not needed.
  Windows is not tested.

## Running

asv runs the first-parent commits of `main`:

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
asv run -E conda:3.8 v2.2.2          # first commit - v2.2.2
asv run -E conda:3.12 v2.0.2..main   # v2.0.3 - main
asv run -E conda:3.14 v2.3.1..main   # v2.3.2 - main
asv publish
asv gh-pages
```

For new commits later, add `--skip-existing-commits` to the last two runs.
The results are written to `../empymod-bench/results` (commit and push them
there); `asv gh-pages` pushes the html to the `gh-pages` branch of this repo.

In theory `asv` does not know about threading, everything is run with a single
thread. However, there are cases where `OpenMP/OpenBLAS/MKL` might try some
"smart" threading. On my machine, three benchmarks immediately send the CPU
usage to 100%. However, instead of speeding things up this attempt of using
several threads slows things down. Ensure `asv` is only using one thread on
your machine (see `asv`-issue
[#671](https://github.com/airspeed-velocity/asv/issues/671)); hence the
`export` above.

The results which are shown on
[emsig.xyz/empymod-asv](https://emsig.xyz/empymod-asv) are stored in the
[github.com/emsig/empymod-bench](https://github.com/emsig/empymod-bench)-repo.
