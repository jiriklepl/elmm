# Fortran ELMM vs. elmm-gpu on the MFF clusters

These scripts build both implementations on a GPU node, run them on the same case
from the same random initial field, and report the time-loop speedup and the
difference of all output fields.

| file | runs on | purpose |
|---|---|---|
| `run_on_node.sh` | head node | writes `OUTPUT/job.sbatch` and submits it |
| `job.sh` | worker | builds both codes (cached), runs them, compares |
| `fetch-sources.sh` | head node | checks out the pinned sources (`sources.lock`) and downloads the CGAL headers into the cache; `run_on_node.sh` calls it |
| `Apptainer.def`, `build-image.sh` | worker | toolchain image (CUDA 12.8, gfortran, FFTW, BLAS/LAPACK, Boost, GMP/MPFR, CMake 4, NumPy) |

## One-time setup

```bash
# on the Chimera head node, in this repository (on storage the workers see, e.g. /home or /work)
srun -p gpu-short -A kdss -c 8 --mem 16G -t 1:00:00 cluster/build-image.sh   # -> elmm-compare.sif
```

Fakeroot builds need the administrators to add you to `/etc/subuid` and `/etc/subgid`.
Without an image, `--runtime native` uses the worker's own toolchain. That needs
`gfortran`, FFTW (single, double and OpenMP), BLAS, LAPACK, CUDA, CMake ≥ 4.0, OpenSSL,
Boost headers, GMP and MPFR (CGAL, for the obstacles of `horseshoe`)
and Python with NumPy.

## Running a comparison

The option names follow the `fortran-abomination` launcher:

```bash
cluster/run_on_node.sh -p gpu-short -A kdss --steps 300 --case channel --precision dp \
    --mem 0 --time 2:00:00 --fast-fp bw01
cluster/run_on_node.sh -p gpu-short -A kdss --steps 300 --case channel --precision sp \
    --mem 0 --time 2:00:00 --fast-fp --grid 256x256x64 bw01
```

Without `-c` and `--threads` the job takes every CPU of the node and the Fortran run
gets one thread per core, so that the baseline has the whole machine.

`--help` lists all options. The main ones:

| option | meaning |
|---|---|
| `--precision sp\|dp` | precision of *both* builds (default `sp`, like ELMM's release build) |
| `--grid NXxNYxNZ` | override the cell counts; the domain size stays as configured |
| `--steps N` | cap the number of time steps of both runs |
| `-c N\|all` | CPUs of the job (default `all`: every CPU of the node, asked from `sinfo`) |
| `--threads N\|all` | OpenMP threads of the Fortran run (default `all`: one per allocated core). It also selects the random initial field, which elmm-gpu reproduces with `--rng-threads N`. |
| `--fast-fp` | Fortran built as ELMM's own release build (`src/make_release`: `-O5 -ffast-math -fno-protect-parens -funroll-loops -march=native -mtune=native -flto`), GPU with `--use_fast_math`. Without it: `-O3 -march=native`, and IEEE-accurate CUDA math. |
| `--repeats N` | run both codes N times; the report uses the median loop time |
| `--config DIR` | any ELMM case directory within the supported subset (see the top-level README), e.g. `tests/cases/inlet_walls` for the turbulent inlet with an outflow |
| `--no-wait`, `--interactive`, `--dry-run` | submission mode; `--dry-run` only prints the job script |

Results go to `results/NODE-TIMESTAMP-…/` unless `-o DIR` is given:

- `summary.txt` — step counts, loop times and speedup, and per-field relative L2 and
  max errors. The verdict is PASS when every run is complete (no divergence, no clock
  time limit, no `STOP` or runtime error), all took the same number of steps, the same
  final VTK files exist on both sides with the same grid and arrays, every array's rel.
  L2 error is ≤ 1 % with its non-finite values in the same places, and the time stamps
  agree to 1e-3; `tools/compare_runs.py` lists every criterion. Frames and profiles are
  not compared. It ends with the GPU kernel profile (device time per kernel group and
  step) from a separate short `elmm-gpu --profile` run.
- `report.json` — the same in machine-readable form, with the reasons of a FAIL under
  `failures`, plus the node, GPU architecture and source revisions. The speedup is
  `null` unless every run is complete and all took the same number of steps.
- `case/` (the configuration both runs used), `fortran/runN/`, `gpu/runN/` (outputs and
  logs) and `slurm-JOBID.out`. An output directory that already holds these from an
  earlier run is refused, so that no file of another case or run is mixed in.

The Fortran run is ELMM as its authors build and run it, as far as the scripts can
tell:
- with `--fast-fp`, the compiler command lines are those of ELMM's SConstruct for
  `make_release` (checked against `scons -n`), including its per-file exceptions;
- the sources are unchanged. Only a compiler that rejects `geometricshapes.f90`
  (gfortran ≥ 15) gets a copy with three functions declared `impure`; the build says so;
- `OMP_SCHEDULE` is unset. ELMM leaves the schedule of its loops to that variable
  (`schedule(runtime)`), so they run with the OpenMP runtime's default;
- threads are pinned, one per core (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`), and
  their number is fixed (`OMP_DYNAMIC=FALSE`).

Both programs report the wall time of their time loop ("Total wall clock time for
time steps"). The speedup compares those, not process times: initialization and the
final output files are excluded, while per-step outputs (frames) are included in both.

## Builds and the cache

The cache (`--cache`, default `REPO/.cache`) holds:
- the pinned sources (`src/`), fetched on the head node because workers reach the
  internet unreliably;
- the builds (`build/`):
  - Fortran: one build per precision / flags variant;
  - elmm-gpu: an incremental CMake build per variant and GPU architecture, so changes
    in this repository are rebuilt automatically;
  - both are also keyed by the CPU model (the Fortran build uses `-march=native`) and
    the compiler versions, so container and native runs do not share build directories.

Concurrent jobs share the cache through file locks. Delete `build/` to force clean
rebuilds.

The Fortran reference is ELMM `master` (`sources.lock`), the revision elmm-gpu was
ported from and validated against. It is built by `tools/build_elmm_reference.sh`
(no SCons), which can also be used on its own.
