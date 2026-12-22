# Benchmarks for empymod using airspeed velocity

[![asv](https://img.shields.io/badge/benchmark-asv-blue.svg?style=flat)](https://emsig.xyz/empymod-asv)

**This is the first suite (tag `suite-v1`), replaced in December 2026 by a new
one on `main`.** See the comparison at the end. Its results are in
`empymod-bench/suite-v1`; to see them, set `results_dir` in `asv.conf.json` to
`../empymod-bench/suite-v1`, and run `asv publish` and `asv preview`.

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

## Comparison with the new suite

The new suite starts at v2.0.3 (this one at the first commit) and has 56
benchmarks (this one 53). A few benchmarks of this suite timed fast functions
with only one call per sample, which is noisy; the new one avoids it.

| Part                      | This suite (v1)                              | New suite (v2)                              |
|---------------------------|----------------------------------------------|---------------------------------------------|
| Environments              | Python 3.8, 3.12, 3.14                       | Python 3.12, 3.14; all direct dependencies pinned |
| `wavenumber`              | 1 x 1 x 1 and 100 x 100 x 201 (frequencies x offsets x wavenumbers); source and receiver in the same layer | 5 x 10 x 201; same layer, above, below, far apart, both in the air; TM only, TE only; 50 layers; 1 x 1 x 201 |
| `greenfct`                | separate                                     | within `wavenumber`                         |
| `reflections`, `fields`   | small and big, same layer                    | one size, same layer and far apart          |
| Full-space, half-space    | through `analytical` (`fs`, `dhs`, `dfs`)    | kernel functions, half-space in frequency and time; `analytical` (`dhs`) |
| Hankel DLF with kernel    | standard, lagged, splined; 2 sizes           | through `dipole` and `bipole` (standard, lagged) |
| `dlf` alone               | standard, lagged, splined; 2 sizes           | standard, lagged (same or varying angles), splined |
| Hankel QWE                | standard and splined; 2 sizes                | standard, 5 offsets, converged              |
| Hankel QUAD               | 2 sizes                                      | 1 offset, converged to the right result     |
| Fourier transforms        | DLF (3 methods), QWE, FFTLog, FFT; 1 and 11 times | the same, 21 times                     |
| `dipole`                  | 5 layers, frequency and time, `loop` None, `freq`, `off` | 1 frequency and offset; inversion-like calls (20 layers, 15 frequencies or times, 50 offsets), marine and land, standard and lagged; survey with 10,000 offsets |
| `dipole`, special cases   | `ab` 12, 16, 42; land; anisotropy; permittivity and permeability; high frequencies | magnetic receiver with anisotropy, permittivity and permeability; induced polarisation |
| `bipole`                  | finite (2 sources, 2 receivers); rotated, time domain | 1 frequency and offset; 10 x 10 depths; finite; long wire; TEM loop |
| Input checks, import time | -                                            | yes                                         |
| Memory                    | -                                            | 7 cases (peak of the allocations)           |
