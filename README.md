# Benchmarks for empymod using airspeed velocity

[![asv](https://img.shields.io/badge/benchmarked%20by-asv-blue.svg?style=flat)](https://emsig.xyz/empymod-asv)

The benchmarks cover the computationally expensive parts of empymod, from
v2.0.3 onwards, in run time and memory:

| Module         | Benchmarks                                                |
|----------------|-----------------------------------------------------------|
| `kernel.py`    | `wavenumber` (source and receiver in the same layer, above, below, far apart, both in the air; TM or TE only; 50 layers; overhead), `reflections`, `fields`; `fullspace`, `halfspace` |
| `transform.py` | DLF (standard, lagged, splined) without the kernel; Hankel QWE and QUAD; Fourier transforms (DLF, QWE, FFTLog, FFT) |
| `utils.py`     | input checks; import time                                 |
| `model.py`     | `dipole` and `bipole` as called by users: small calls (overhead), magnetic receiver with anisotropy, induced polarisation, many depths, finite bipoles, long wire, TEM loop, survey with 10,000 offsets; inversion-like calls (20 layers, 15 frequencies or times, 50 offsets), standard and lagged DLF; `analytical` |
| `memory.py`    | memory of the work (tracemalloc peak) of the inversion-like calls, the survey, and `analytical` |

How it is measured:

- All inputs are deterministic, and each benchmark does the same work in every
  version; the few differences between versions are handled with feature checks
  in `benchmarks/_common.py`. `check_waveform` is skipped before v2.6.0.
- The time of the kernel is linear in frequencies x offsets x wavenumbers x
  layers, so it is benchmarked for one size.
- The inputs come from `setup_cache`, and there is no `setup`: with a `setup`,
  asv_runner (0.3.2, pinned) times only one call per sample, which is too
  noisy for calls of microseconds. For the same reason `_common.py` runs a
  small kernel call at the start of each process: if the first timed call is
  slow (loading the compiled kernel), asv would also stay at one call.
- Memory is the peak of the allocations of the work (tracemalloc; NumPy
  arrays, also those allocated inside numba functions), not the peak memory of
  the process, which is dominated by the imports.
- `SUITE_VERSION` in `benchmarks/_common.py` is the `version` of every
  benchmark: asv otherwise identifies a benchmark by its own code only, not
  by the inputs built in `_common.py`. With it set, asv also ignores edits
  of the benchmarks' own code: bump it for any change of a benchmark or of
  its inputs; asv then hides the old results until the commits are run
  again. To change a single benchmark later, give only its class a new
  `version`; new benchmarks need no change of the version.
- The benchmarks measure run time and memory; accuracy is tested in empymod
  itself.
- Not covered: `gradient` (needs empygrad), a waveform through `dipole` or
  `bipole` (only its check), `loop='off'`, step responses of the half-space,
  compilation time of numba, filter design (`fdesign`), `tmtemod`, file I/O.

Before improving the speed or memory of a function, write a benchmark for it.

The first suite (from the first commit) is in the tag `suite-v1`, its results
in `empymod-bench` (`suite-v1/`), and its graphs on
[emsig.xyz/empymod-asv/v1](https://emsig.xyz/empymod-asv/v1/).

Old versions of empymod do not run with NumPy 2, so there are two
environments (see `asv.conf.json`):

| Python | NumPy  | SciPy  | numba  | Commits       |
|--------|--------|--------|--------|---------------|
| 3.12   | 1.26.4 | 1.13.1 | 0.60.0 | v2.0.3 – main |
| 3.14   | 2.5.5  | 1.18.1 | 0.67.0 | v2.3.2 – main |

The overlap allows to compare the environments. Each environment is a
separate series in the graphs.

## Setup

- conda (e.g. miniforge) for the environments, and asv (tested with 0.6.6;
  e.g. `uvx asv`).
- This repo and `empymod-bench` side by side (the results go to
  `../empymod-bench/results`).
- Network access: asv clones empymod from GitHub, and pip fetches the build
  requirements of each commit from PyPI.
- `asv machine --yes` once per machine. Each machine is a separate series in
  the graphs; timings are only comparable within a machine.
- The direct dependencies are pinned (`asv.conf.json`), so an environment
  created on another machine or later has the same versions of them (not of
  indirect ones, such as BLAS). Update them on purpose; then run all commits
  of that environment again.
- Tested on macOS (arm64); meant to run on Linux (x86_64) as well. Windows
  is not tested.

## Running

asv runs the first-parent commits of `main`. Leave the machine alone while it
runs, other load changes the timings by 10-20 %:

```
asv run --interleave-rounds -E conda:3.12 v2.0.3~1..main  # v2.0.3 - main
asv run --interleave-rounds -E conda:3.14 v2.3.2~1..main  # v2.3.2 - main
./publish.sh
asv preview               # check it
git push origin gh-pages
```

A commit takes about 1.5 minutes (Apple silicon, including the installation).
With `--interleave-rounds`, asv runs the two rounds of a commit at different
times, so that a slow phase of the machine does not affect both. Still, repeat
a commit that stands out before believing it.

For new commits later, add `--skip-existing` (not `--skip-existing-commits`,
which skips a commit as soon as one of the environments has results).
`asv.conf.json` sets the threading variables to 1 in the benchmark
environments, as outlined in the
[asv-docs](https://asv.readthedocs.io/en/stable/tuning.html#library-settings).
The results are written to `../empymod-bench/results` (commit and push them
there). `publish.sh` builds the website in the `gh-pages` branch of this repo,
including the pages of the first suite (`v1/`). Do not use `asv gh-pages`
directly: it replaces the whole website, and `v1/` would be lost.

The results which are shown on
[emsig.xyz/empymod-asv](https://emsig.xyz/empymod-asv) are stored in the
[github.com/emsig/empymod-bench](https://github.com/emsig/empymod-bench)-repo;
its README summarises them.
