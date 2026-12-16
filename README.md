# elmm-gpu

A C++/CUDA reimplementation of the time loop of [ELMM](https://bitbucket.org/LadaF/elmm)
(Extended Large-eddy Microscale Model, Fortran) for NVIDIA GPUs. It reads unmodified
ELMM case directories and writes ELMM-compatible output files. It uses
[poisson-solver](https://github.com/jiriklepl/poisson-solver), the GPU port of
PoisFFT, for the pressure equation.

It covers the code paths of all four ELMM examples (`channel`, `cbl`, `DIPLOS`,
`horseshoe`) exactly, plus the variants listed in
[Supported configuration subset](#supported-configuration-subset), and rejects anything
else with an explicit error.

The `DIPLOS` and `horseshoe` examples ship with `les.conf` and `boundconds.conf` in an
old positional format that the current ELMM revision cannot parse. `cases/diplos` and
`cases/horseshoe` contain the same cases in the current format: `inlet.conf`, which
ELMM no longer reads, is folded into `ic(stg=(...))`.

| case `channel` (128×64×64, 2.5k steps to t=50) | time loop | per step |
|---|---|---|
| ELMM (gfortran 16, `-O3 -fopenmp`, single precision, 10 threads) | 142.6 s | 55.4 ms |
| elmm-gpu on RTX 3060 Ti (development GPU) | 3.77 s | 1.50 ms (**~37×**) |

The Fortran baseline above is a plain `-O3` build on a shared desktop. For a fair
comparison on the target node, with ELMM's release flags (`--fast-fp`), see
[cluster/README.md](cluster/README.md); it automates building and comparing both
codes on a Slurm GPU node.

The production target is an RTX PRO 6000 (Blackwell, sm_120). Its large L2 cache
holds the whole working set of this case (~65 MB), so per-step costs there are
dominated by kernel count and latency rather than DRAM bandwidth. The design below
optimises for that; see [Performance](#performance).

## Build

Requirements: CMake ≥ 4.0 (required by poisson-solver), a C++20 compiler, CUDA Toolkit (tested with 13.5),
OpenSSL Crypto (needed by poisson-solver), Boost headers (needed by CGAL). cxxopts,
Catch2, poisson-solver, VkFFT and CGAL (headers only) are fetched automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release        # default architectures: 86;120
cmake --build build -j
ctest --test-dir build                                 # unit + regression tests
```

Options:
- `-DCMAKE_CUDA_ARCHITECTURES=120` builds for the target only.
- `-DELMM_DOUBLE_PRECISION=ON` builds in double precision. ELMM's release build is
  single precision, and both GPUs have 1/64-rate FP64.
- `-DFETCHCONTENT_SOURCE_DIR_POISSON_SOLVER=<checkout>` uses a local poisson-solver.
- `-DELMM_FAST_MATH=ON` compiles the CUDA code with `--use_fast_math`.
- `-DELMM_WITH_CGAL=OFF` builds without CGAL; obstacles from OFF files are then rejected.
  As in ELMM, CGAL is only used once at start-up, to classify the grid points against
  the polyhedra.

### Formatting, static analysis and hooks

- `.clang-format`: Google style at 120 columns, west const; all sources follow it.
- `.clang-tidy`: every check family (`bugprone`, the static analyzer, `cert`,
  `concurrency`, `cppcoreguidelines`, `google`, `misc`, `modernize`, `performance`,
  `portability`, `readability`) minus a list of checks that do not fit numerical GPU code,
  each with its reason in the file; all sources pass it. clang reads the CUDA files through
  a database that `tools/clang_tidy_db.py` derives from CMake's (nvcc's options are not
  clang's):

  ```bash
  python3 tools/clang_tidy_db.py build
  run-clang-tidy -p build/clang-tidy 'elmm/(src|tests)/'
  find src tests -name '*.hpp' -o -name '*.cuh' | xargs -P "$(nproc)" -n 1 clang-tidy -p build/clang-tidy --quiet
  ```
- `ruff.toml` for the Python tools; ShellCheck for the scripts.
- `.git-blame-ignore-revs` lists the commit that reformatted everything; use it with
  `git config blame.ignoreRevsFile .git-blame-ignore-revs`.

`.githooks/pre-commit` checks the staged changes with clang-format (the changed lines),
clang-tidy (the staged files, whole), `tools/lint_docs.py` (quirk citations, glossary
terms), ShellCheck and ruff (`ruff check`, `ruff format --check`).
`.githooks/pre-push` builds and runs `ctest` (where there is a GPU). Enable them once per
clone:

```bash
git config core.hooksPath .githooks
```

For changes that must leave the outputs alone, `tools/golden.py` compares every output file
of 22 case variants, byte for byte, and the CUDA graphs' node counts between two builds.

`ELMM_BUILD_DIR` selects the build directory (default `build`, whose
`compile_commands.json` clang-tidy reads), `ELMM_SKIP_HOOKS=clang-tidy,ctest` skips
checks, and `ELMM_HOOKS_STRICT=1` makes a missing tool an error instead of a skipped check.

## Run

```bash
build/src/elmm-gpu -c cases/channel                    # writes cases/channel/output/
build/src/elmm-gpu -c cases/channel -o out/ --max-steps 100 -q
```

| option | meaning |
|---|---|
| `-c, --case DIR` | ELMM case directory (`main.conf`, `grid.conf`, ...) |
| `-o, --output DIR` | output directory (default `<case>/output/`) |
| `-b, --batch N` | time steps per host synchronisation (default 64) |
| `--max-steps N`, `--end-time T` | override `time_stepping.conf` |
| `--rng-threads N` | reproduce the random initial field of an ELMM run with `OMP_NUM_THREADS=N` (default 1) |
| `--stg-dt aliased\|dtmin` | the time step of the initial turbulence generator, and the one InitialConditions leaves (see [ELMM quirks](#elmm-quirks-reproduced-on-purpose), 3) |
| `--no-graphs` | launch kernels individually instead of CUDA graphs (debugging) |
| `--no-output`, `-q` | benchmarking: no files, no per-step lines |
| `--profile` | print the device time of each kernel group per step (sampled every 8th step; the loop itself gets slower) |
| `--dump-obstacles FILE` | write the obstacle set-up (forcing stencils, wall-model points) as text and exit; for comparing with a debug build of ELMM |
| `-d, --device N` | CUDA device index (default 0) |

Output files have the same names and byte layout as ELMM's: `out.vtk`, `U/V/W.vtk`,
`avg.vtk`, `U/V/Wavg.vtk`, `frame-<label>-<n>.vtk`, `frame-<label>-times.txt`,
`times.unf`, `Retau.unf`, `tflux.unf`, `mflux.unf`, and the profile directories
`average_profiles*/` and `instant_profiles/` (text files in gfortran's list-directed
and `g0` number formats). Temperature and moisture appear in `out.vtk`, `avg.vtk`
and the frames when enabled.

Passive scalars add `scalars.vtk`, `scalars_avg.vtk` (mean, variance), the mean
scalar fluxes `scalflu/v/w.vtk` (total, advective and turbulent parts) and
`scalsumtime.unf`. `avg_UU_prime` adds the resolved and subgrid stresses to `avg.vtk`
and writes `U/V/Wrms.vtk` and `U/V/Wrms_sgs.vtk`.

The console prints the same `tstep:`/`dt:` lines, in batches. As in ELMM, the run
stops at the end time, then (from the third step on) when `dt` falls below `dt_min`
("Solution diverged. 1"), then at the step cap, and every `check_period` steps when
the time loop has taken longer than `clock_time_limit`. The outputs are written in
every case. The exit status is 2 after a diverged run (ELMM exits with 0), 1 on an error,
and 0 otherwise.

## Source layout

```
src/
  main.cpp                    CLI (cxxopts)
  config/                     ELMM's 3 config formats -> typed Config (+ validation of the supported subset;
                              EffectiveConfig::derive checks what needs derived values)
  core/                       precision, CUDA RAII helpers, field Layout + ghost-cell rules, grid geometry
  init/                       bit-exact ports of ELMM's RNG (xoroshiro128+ / ziggurat) and the synthetic
                              turbulence generator; initial velocity, scalar profiles, hydrostatic pressure
  physics/
    momentum_kernels.cu       stage prologue (SGS viscosity, wall model, advection), explicit filter,
                              fused momentum update (forcing, buoyancy, diffusion, RK3)
    sgs.cuh, advection.cuh,   subgrid models, momentum advection schemes,
    wall_functions.cuh        smooth / rough / Monin-Obukhov wall functions
    scalar_kernels.cu         temperature, moisture and passive scalars: ghost cells, kappa-scheme
                              advection, diffusion, area sources, RK3 (kappa.hpp: the limited flux)
    pressure_kernels.cu       divergence, projection, ghost filling (free slip, outflow, inlet)
    ibm_kernels.cu            immersed boundaries: forcing points, solid-cell viscosity, wall-model points
    inlet_kernels.cu          turbulent inlet: the turbulence generator on the device; boundary flux correction
    step_clock.hpp            the step clock: ELMM's rules for the step length, the time after a step,
                              the stop and the outputs due (host and device, tested on the host)
    step_kernels.cu           step begin/end bookkeeping, time averages, frames
    stats_kernels.cu          Reynolds and subgrid stresses, scalar statistics, scalar sums
    profile_kernels.cu        vertical profiles and the end-of-step wall model of the scalar points
    poisson.{hpp,cpp}         wrapper over poisson-solver (FFT/DCT, FD2 eigenvalues)
    state.hpp                 device-resident step state (dt, time, output triggers, ...)
  geometry/                   obstacles: OFF polyhedra through CGAL (polyhedron_cgal.cpp), cell types,
                              immersed-boundary stencils and wall-model points (obstacles.cpp)
  io/                         byte-compatible legacy-VTK writer, ELMM output files, profile files
  solver/effective_config.*   the effective configuration: command-line overrides and the values ELMM
                              derives (time-step bounds, wall-model mode, the obstacle set-up and its
                              dependency levels, SGS constants, scalar sides, area sources, ground
                              fluxes, output switches and schedule, ring capacities), worked out once
                              on the host
  solver/output_pipeline.*    the output pipeline: accumulation buffers, the rings the device fills during a
                              batch (time series, scalar sums, frames, instantaneous profiles), draining
                              them, and the files; one end-of-step sequence for the initial state and steps
  solver/rk3_step.*           the RK3 step: the launches of the three stages and the order in which ghost
                              cells are completed between them, for a mode fixed at set-up
  solver/simulation.*         orchestration: initial conditions, CUDA graphs, batching
  solver/turbulent_inlet.*    the turbulent inlet on the device: the generator's state, the normals of a
                              batch drawn on the host with ELMM's random streams
tests/                        Catch2 tests (parsers, config, RNG, kernels, end-to-end regressions);
                              tests/cases: small variants of the examples for the features they do not use
cases/                        the four ELMM examples (DIPLOS and horseshoe converted to the current format)
tools/                        Fortran reference build/run, case overrides, comparison tools
cluster/                      Slurm/Apptainer scripts comparing both codes on a GPU node
docs/ANALYSIS.md              analysis of the ELMM code path and the mapping to the GPU kernels
```

## Design

The details of what ELMM executes for the channel case are in
[docs/ANALYSIS.md](docs/ANALYSIS.md). The main design decisions:

**Data layout.**
- Every field is a dense, first-index-fastest array with 3 ghost layers around the
  pressure grid. The interior is indexed from 1, exactly as ELMM's
  `U(-2:Unx+3,...)`.
- All fields share one `Layout`, so kernels share index arithmetic.
- `poisson-solver` consumes the pressure-sized arrays directly (ghost widths 3/3).

**Ghost cells by scattering.**
- For periodic sides and no-slip walls every ghost value is a signed copy of one
  interior value, or zero on a wall face.
- The kernel that computes a value therefore also writes all its ghost images
  (`store_with_ghosts`). This replaces ELMM's separate `BoundUVW` / `BoundViscosity`
  / `Bound_Pr` sweeps.
- Free-slip walls and the outflow copy one value into all three ghost layers, and the
  ghost cells of the inlet depend on the inlet planes. The scatter writes the first
  layer at most; a small kernel over the boundary planes (`launch_replicate_ghosts`)
  completes them, in ELMM's x, y, z order.
- A test checks that the result equals the gather form (`BoundUVW`).

**Kernels per Runge–Kutta stage.**

| # | kernel | ELMM routines |
|---|---|---|
| 1 | `stage_prologue` | `SubgridModel` (sigma) + `BoundViscosity`, `ComputeUVWFluxesWM`, `CD4divU/V/W` + ghosts, `TimeStepLength` (stage 1). These only need the stage-start velocity, so they share one launch with block-uniform roles. |
| 2 | `filter_xy` | x and y passes of `Filter3ord` (shared-memory tiles) |
| 3 | `momentum` | z pass of `Filter3ord`, `MomentumDiffusion_nobranch_2ord` with wall-model fluxes, RK3 combination, `PressureGrad`, `+U`, `BoundUVW(U2)` |
| 4 | `divergence` | `PrePoisson` |
| 5 | Poisson solve | `Poiss_PoisFFT` (poisson-solver: DCT-II in z, R2C FFT in x/y; 9 launches incl. pack/unpack) |
| 6 | `projection` | `PostPoisson` (+ ghosts of the new velocity and pressure) |

A full step adds a begin-step kernel and the end-of-step kernels: time advance, output
decisions, wall u* sample and pressure reference, time averages, frames. That is
about 46 graph nodes per step.

**Momentum kernel threading.**
- One thread per (point, component). The component is a template parameter and
  blocks are component-uniform, so each thread issues one burst of independent loads.
- The three components of one plane are adjacent in launch order, so they share
  the viscosity and pressure loads through L2.
- Stencils address relative to a centre pointer, so offsets compile to immediate
  load offsets.

**No host round trips.**
- `dt`, time, step counter, stop condition, averaging weights and frame triggers live
  in a device-resident `StepState`.
- One complete time step is captured as a CUDA graph, in two instances because U and
  U2 swap roles each step.
- The host launches batches of steps without synchronising. Every kernel returns
  immediately once the run has stopped, so a batch never overshoots `end_time`.
- Between batches the host drains a ring of time-series samples (for the console and
  `times.unf`/`Retau.unf`) and the frame slices written in that batch.

**Reproducible results.** Every sum over the grid is formed in a fixed order: per block,
then over the blocks in their index order (no atomic additions of floating-point
values). Two runs of the same case give byte-identical outputs, and so do runs with a
different batch length or without CUDA graphs.
- On the development machine (WSL2) a stream launch costs ~13 µs, against ~0.6 µs
  per graph node.

**Lazy pressure reference.**
- ELMM shifts the pressure after every stage so that its mean over the top layer is
  zero.
- The pressure enters the dynamics only through differences, so the shift is applied
  when pressure is output (frames, averages, final files). It is computed once per
  step inside the end-of-step kernel instead of three reductions per step.

**Obstacles (immersed boundaries).**
- The set-up runs once on the host (`geometry/`): CGAL classifies the grid points
  against the polyhedra, as in ELMM, and the forcing-point stencils, the viscosity
  stencils of the solid cells and the wall-model points are built from that. It
  reproduces ELMM's lists bit for bit.
- In each stage, `ib_wall` (solid-cell viscosity, wall model of all wall points) runs
  after the prologue. `ib_apply` (forcing points: `IBMomentum`; plus the interior of
  the solids: `NullInterior`) runs after the momentum update and after the projection.
  The mass sources of the forcing points are subtracted in the divergence kernel.
- `ib_apply` gathers all values before it writes any, as ELMM does: where a body
  stands on a wall or crosses a periodic side, the stencils read ghost images of
  forcing points, including their own.
- For the same reason the tendencies of solid points matter. ELMM applies every
  wall-model flux to both points of the face, so the solid point behind a wall point
  loses the viscous flux through it as well and gets the opposite wall flux.
- The momentum kernel finds the wall-model points of a velocity point through a
  per-point index (`ObstacleDev::wall_map`). Without obstacles the faster plane-based
  wall models are used. The obstacle code paths are template parameters, so cases
  without obstacles keep the lean kernels.

**Scalars.**
- The scalar update is bound by memory traffic, not by the flux limiter: replacing the
  limiter with a trivial formula changes its time by 6 %.
- A block is therefore a tile of 31×8 cells that marches through 16 levels and
  evaluates every face flux once: the x and y fluxes pass to the neighbouring thread
  through shared memory, the z flux and the values along z stay in registers.
- Up to four scalars share one launch, and with it the reads of the velocity and of
  the diffusivity.
- With side walls or obstacles a cell-wise kernel with per-cell face masks is used
  instead (closed faces, wall fluxes of the scalar wall points).

**Turbulent inlet.**
- ELMM advances its synthetic turbulence generator once per time step. The host draws
  the normal deviates of a whole batch of steps with ELMM's random streams (they do not
  depend on the solution) and uploads them.
- One kernel per step filters them, advances the time-correlated fields with the
  previous step's `dt`, and writes the inlet planes. The step therefore stays inside
  the CUDA graph, and the device needs no random number generator.

**Precision.** `real` is `float` by default, like ELMM's release build, and
`double` with `-DELMM_DOUBLE_PRECISION=ON`. Host code is compiled with
`-ffp-contract=off` so the initial conditions reproduce ELMM's float arithmetic.
Times are `real` too, as ELMM's `real(tim)` with `tim = knd`: the step clock
accumulates the time, clips the last step, snaps to the end time within 5
`spacing`s, weighs the averages and schedules frames in the working precision, so
that `times.unf` and the frame times of a single-precision run match ELMM's to the
bit.

## Validation

All comparisons are against the Fortran ELMM built from the same sources; see
`tools/run_reference.sh`, `tools/compare_runs.py`, `tools/compare_vtk.py` and
`tools/compare_stats.py`. `compare_runs.py` (used by the cluster jobs) passes a pair
of runs only when both logs show a complete run (no diverged run, `STOP` or runtime
error), the step counts agree, the same final VTK files exist on both sides with the
same grid and arrays, every array is within the tolerance with its non-finite values
in the same places, and `times.unf` agrees; the other time series must have the same
records and NaN, and their values are informational. Frames and profiles are not
part of its verdict. `make_case.py` copies a case into a new directory and changes
only the values it is asked to.

1. **Initial conditions, single precision.** The port of the turbulence generator and its RNG reproduces ELMM's
   random initial field exactly: the normal deviates are bit-identical, and a test
   checks this. After the initial projection (FFTW vs VkFFT) all fields agree to
   ~1e-6 relative, and so does the wall friction velocity.
2. **Double precision.** Both codes run in double precision. After 1 and 10 steps
   the output fields (written as float32) agree to rel. L2 ~1e-10, at most one
   float32 ULP. This confirms the algorithm, boundary conditions and operation
   order are reproduced to rounding.
3. **Single precision, short term.** After 10 steps velocities agree to rel. L2
   ~5e-6, the `dt` sequence is identical, and Re_tau agrees to 2e-5.
4. **Full run t = 0..50, statistics.** With the same random field as a 10-thread
   ELMM run (`--rng-threads 10`):
   - the wall u* history agrees to < 0.01 % up to t = 30, after which the two chaotic
     flows drift apart (0.4 % at t = 50);
   - window means of u* agree to within 0.05 %;
   - the time-averaged U(z) profile agrees to 6e-4;
   - 2573 vs 2574 steps.
5. **Configuration variants**, each compared with ELMM over 10 steps (single precision,
   rel. L2 of the velocities ≤ 1e-5):
   - a grid that is not a multiple of the kernel block sizes (100×44×37);
   - periodic z;
   - sigma model without the explicit filter;
   - laminar (`type=none`, no wall model);
   - Coriolis force with a pressure gradient in y;
   - rough walls (`z0 > 0`);
   - time averages (complete and unfinished windows) and frames.
6. **`cbl` (convective boundary layer)**, 64×64×32, 20 steps, `OMP_NUM_THREADS=1`:
   - double precision: the randomised initial temperature and moisture are
     bit-identical; after 20 steps all fields agree to rel. L2 ≤ 3e-10 (temperature
     and moisture float32-identical), the `dt` sequence and
     `times/Retau/tflux/mflux.unf` to ≤ 1e-13, and the profiles to
     ~1e-6 except where they subtract nearly equal numbers (variances above the
     randomised layer, derived `profother` columns); 72 of the 105 profile files are
     byte-identical;
   - single precision: fields agree to rel. L2 ≤ 1.2e-3 after 20 steps, the time
     series to 1e-4.
7. **`DIPLOS` (passive scalars from area sources, MTS model)**, 96×48×48,
   `OMP_NUM_THREADS=1`, with the averaging window moved to start at t = 0 so that
   the statistics are exercised:
   - double precision, 20 steps: all 68 output fields (velocity, pressure, scalars,
     their averages and variances, resolved and subgrid stresses, mean scalar
     fluxes) agree to rel. L2 ≤ 4e-8, most to ~1e-10; the largest errors are in the
     turbulent scalar fluxes, which are differences of nearly equal terms.
     `scalsumtime.unf` agrees to 1e-14;
   - single precision: all fields agree to rel. L2 ≤ 2e-5, the time series to 5e-5.
8. **`horseshoe` (polyhedral obstacle, walls on four sides)**, 100×75×15,
   `OMP_NUM_THREADS=1`, against ELMM built with CGAL:
   - the cell types, the 10308 forcing stencils, the 3592 solid-cell viscosity
     stencils and the 68246 wall-model points (with their wall-distance vectors) are
     bit-identical to a debug build of ELMM that dumps them;
   - double precision, 10 steps: fields agree to rel. L2 ≤ 1.1e-9 (U float32-identical),
     the `dt` sequence and `Retau.unf` to 2e-14. Without the obstacle (walls only)
     all fields are float32-identical;
   - single precision, 20 steps: fields agree to rel. L2 ≤ 1.9e-5, `Retau.unf` to 5e-6.
9. **Variants from a code review**, double precision, 1 to 40 steps each. About 75
   configurations derived from the four cases agree with ELMM to rel. L2 ≤ 6e-8
   (most to ~1e-9; the eddy viscosity of one nearly quiescent case to 3e-7), including
   frame and profile files:
   - obstacles standing on the floor, reaching the top (no-slip or free-slip),
     crossing periodic sides in x, y or z, and with every advection scheme and
     subgrid model;
   - `cbl` and `DIPLOS` with every scalar boundary type, no-slip and free-slip tops,
     the MTS model, averaging, and grids that are no multiples of the block sizes;
   - walls in y with periodic or free-slip z, and the explicit filter.
10. **Walls and subgrid models:** free-slip and no-slip walls in x and y in the
    combinations that ELMM's Poisson solver supports, `WALE` and `sigma_stability`:
    double precision, 10 steps, rel. L2 ≤ 6e-9.
11. **Scalars with side walls and obstacles**, double precision, 10 steps: a box on a
    rough floor with buoyancy, moisture, surface fluxes and three passive scalars from
    area sources agrees to rel. L2 ≤ 3e-10; the 17936 scalar wall points with their
    area factors are bit-identical to ELMM's. The `horseshoe` geometry with
    temperature cannot serve as a reference: ELMM produces NaN there in the first step
    (quirk 23), and so does elmm-gpu.
12. **Turbulent inlet with an outflow**, double precision: 150 steps agree to rel. L2
    1.8e-10 (the same with batches of 7 steps and without CUDA graphs); with the mass
    flux correction, free-slip sides, another grid, the `horseshoe` obstacle, and with
    buoyancy, moisture and passive scalars around a box, 10 steps agree to ≤ 2.5e-10.
13. `ctest` covers:
   - the parsers, the readers' tracking of the fields and namelist entries they read,
     and the channel configuration;
   - the effective configuration: the command-line overrides, the time-step bounds of a
     grid changed after loading, the ring capacities, the wall-model values of `cbl`
     and `horseshoe`, and the time step InitialConditions leaves in both `--stg-dt`
     models;
   - the step clock on the host: the step length, the snap to the end time, the order
     of the stop conditions, the averaging weight (also of the initial state), frames,
     the weight of the profile windows and the instantaneous profiles;
   - RNG bit-exactness, and one step of the turbulence generator on the host against
     one on the device;
   - ghost scatter vs gather;
   - the Poisson residual against the discrete Laplacian;
   - divergence after projection;
   - that host copies and memsets are ordered with the solver stream's kernels;
   - the obstacle set-up of `horseshoe` against ELMM's counts;
   - end-to-end regressions of `channel` (10 steps), `cbl`, `DIPLOS` and `horseshoe`
     (20 steps) against ELMM values;
   - the same for seven variants in `tests/cases` (10 steps): turbulent inlet with the
     mass flux correction; inlet with a box, buoyancy, moisture and passive scalars;
     `WALE`; `sigma_stability`; `Smagorinsky` with advective CD2 advection; no
     advection; free-slip walls in y;
   - bit-identical fields with and without CUDA graphs over two steps of each family of
     step modes (plain; scalars with the filter; inlet with side walls; obstacles with
     inlet and scalars), with a divergence-free projected velocity, and with different
     batch lengths; the stop at the end time; a run of zero steps; the kernel timings (`--profile`)
     of the case with the most kernel groups;
   - one GPU run per stop status (end time, diverged run, step cap, clock time limit);
   - configurations that must be rejected, each with its message (unknown fields,
     `output.conf` entries outside ELMM's namelist, fields that must be objects,
     numbers out of the working precision's range, grids beyond the launch limits,
     duplicate frame labels, empty forcing tables, inconsistent time-step bounds);
   - the per-axis resolution of the pressure-gradient tables;
   - the output pipeline on its own on an 8³ grid: the planes of a frame arrive where
     the writer reads them, an overflowing frame ring is reported, and a second run
     into the same directory keeps none of the first run's time-series samples;
   - the output files of a short `cbl` run (final fields, averages, frames, time
     series, profiles), parsed for their layout, and that a write error on closing a
     file stops the run;
   - (`tools`, Python) the verdicts of `compare_runs.py` and the overrides of
     `make_case.py` on small synthetic files.

## Performance

Per-stage kernel times on the RTX 3060 Ti (nsys, steady state, channel case):

| kernel | µs |
|---|---|
| stage_prologue | 140 |
| momentum | 93 |
| projection | 71 |
| filter_xy | 60 |
| Poisson (2× DCT + 2× FFT, pack/unpack/divide) | 74 |
| divergence | 24 |

On the 3060 Ti (4 MB L2) every kernel except the prologue runs close to the measured
DRAM bandwidth (~300 GB/s for stencil access). The prologue is instruction bound
(advection and sigma).

The optimisation steps, in order (ms/step on the 3060 Ti):

| step | ms/step |
|---|---|
| first working version | 5.0 |
| ghost scatter without local-memory arrays | 2.8 |
| one thread per component | 2.5 |
| fused prologue, interleaved components, lazy pressure reference | 2.15 |
| relative stencil addressing | 1.83 |
| further tuning | 1.71 |
| current (full run including outputs) | 1.50 |

Scaling: a 256×128×128 channel (8× the cells) runs at 13.8 ms/step, i.e. throughput
stays ~300 Mcell-steps/s. ELMM on the same machine needed 6.2 s/step for that
grid; it slows down super-linearly here and was not investigated further.

Expected behaviour on the RTX PRO 6000:
- It has ~4.8× the bandwidth and ~7× the FP32 throughput, and its L2 holds the whole
  channel working set. The bandwidth-bound kernels will therefore run from L2.
- The fixed ~46 graph nodes per step and the small single-block kernels will
  matter more there.

With scalars the scalar transport is the largest part: `DIPLOS` at 384×192×192
(single precision, three scalars) runs at 52 ms/step on the 3060 Ti, 25 % of it in
the scalar update (4.4 ms per stage for the three scalars). The first, cell-wise
version of that kernel took 9.2 ms per stage (67 ms/step):

| scalar update, three scalars, per stage | ms |
|---|---|
| cell-wise: six face fluxes per cell, one launch per scalar | 9.2 |
| marching tiles: every face flux once | 7.3 |
| the same with all scalars in one launch | 4.4 |

The first step gained less than halving the arithmetic suggests because the kernel is
bound by memory traffic: with the limiter replaced by a trivial formula it still takes
6.9 ms. Sharing the velocity and diffusivity reads between the scalars is what removes
traffic. `cbl` at 256×256×128 (temperature and moisture, profiles) runs at 40 ms/step.
The vertical profiles take 1.8 ms of it; they took 2.7 ms while each level was summed by
a single block (130 blocks on 38 multiprocessors). Now the columns of a level are split
over about 16 blocks per multiprocessor, and their partial sums are added in a fixed
order, so the result does not depend on scheduling.

With obstacles, `horseshoe` at 200×150×30 runs at 3.3 ms/step on the 3060 Ti. The
immersed-boundary kernels take ~16 % of it (`ib_wall` 9 %, `ib_apply` 7 %). The
host-side obstacle set-up takes 2.4 s there, most of it in CGAL queries (spread over
the CPU threads).

The turbulent inlet costs 12 µs per step for a 152×32 inlet plane (0.4 % of a step at
200×152×32), plus drawing the normal deviates on the host once per batch.

Ideas not yet implemented:
- The marching scalar kernel for cases with side walls or obstacles (they use the
  cell-wise kernel with face masks), and one launch for the ghost cells of all scalars.
- Programmatic dependent launch (sm_90+) to overlap kernel tails.
- Writing the divergence directly into poisson-solver's workspace, which removes
  its pack/unpack kernels. This needs a small API addition to the library.
- Shared-memory face fluxes in the advection kernel.

## Supported configuration subset

Anything outside this list is rejected at start-up with a message naming the feature.
So are fields of the tree-structured files (`time_stepping.conf`, `boundconds.conf`,
`frames.conf`, ...) that nothing reads: ELMM skips them, so that a misspelt name would
silently keep its default. As in ELMM, `output.conf` may only hold members of `store`
and `display`, and `stg=` and `flags=` must be objects, `name=(...)`; ELMM stops on
anything else, and on `Uinlet` defined twice (an `ic()` and its `stg=(...)`) or missing
for a generator with the constant profile. Numbers that ELMM converts but that have no effect here (such as
`inlet_plane_i` of the turbulence generator) must still be valid numbers.

- **Grid:** uniform (no grid files), at least 8 cells per direction, at most 262140
  in y and 16383 in z (CUDA launches at most 65535 blocks along y and z); with the 3
  ghost layers on every side, fewer than 2^31 cells in all (the kernels index with
  32-bit integers), i.e. up to about 1280^3. Lengths and cell sizes must be normal
  numbers in the working precision (single precision rejects e.g. 1e40 or 1e-44).
- **Velocity boundary conditions:**
  - periodic, no-slip or free-slip walls on every pair of sides, in any combination
    except the two for which ELMM has no Poisson solver either (walls in x and z with
    periodic y; walls in x and y with periodic z);
  - a turbulent inlet in the west (`bc(side=w, type=turbulent_inlet, stg=(...))`, or
    with the generator given in `ic(stg=(...))`) with a Neumann outflow in the east
    (`type=neumann`), with walls in y and z;
  - with walls in x or y, or with an inlet, vertical profiles are not supported.
- **Obstacles** (`obstacles.conf`): `obstacle_file(file=...)` with a closed,
  triangulated OFF polyhedron (ELMM would silently use only the first three vertices
  of other faces), and `obstacles_bbox(...)`. Immersed boundaries with forcing points,
  mass sources and the wall model on the solid surfaces (smooth: ELMM ignores
  roughness given there), also with temperature, moisture and passive scalars. Not
  together with profiles or the explicit filter, and not touching the inlet or
  outflow plane. The viscosity stencils of the solid cells may depend on each other in
  at most 8 levels (quirk 19).
- **Numerics:**
  - advection `advection_method` 0 (none), 2 (CD2, skew-symmetric), 4 (`CD4div`),
    5 (CD2 divergence form), 6 (CD2 advective form);
  - `discretization_order` 2, explicit diffusion;
  - subgrid model `none`, `Smagorinsky`, `sigma`, `Vreman`, `MTS`, `WALE` or
    `sigma_stability` (the last one with scalars only together with buoyancy and
    profiles, see quirk 21);
  - wall model on all no-slip walls and obstacle surfaces: smooth, rough, and with a
    surface heat flux the Monin-Obukhov law; smooth walls (obstacle surfaces always
    are) need a positive viscosity, as ELMM checks at its first wall-model point;
  - explicit filter on or off;
  - mean pressure gradients (uniform, `pressure_gradient_profile.conf`, or from a
    `geostrophic_wind_profile.conf`; both tables may be given unless both have more
    than one row, which ELMM cannot allocate), Coriolis force. As in ELMM, each axis
    is resolved separately in the order `large_scale.conf`, pressure table, wind
    table: a one-row table sets both uniform values, a longer one the input profile of
    each axis where it is not zero everywhere, and an input profile takes precedence over
    the uniform value. A table that is present must hold at least one row (ELMM stops on
    an empty one); its rows end at the first line that does not hold three numbers.
- **Temperature and moisture** (`thermal.conf`, `moisture.conf`, with
  `temp_profile.conf` / `moist_profile.conf`):
  - advection with the flux-limited kappa scheme, diffusion with the subgrid
    diffusivity (Pr_sgs = 0.6), buoyancy (virtual temperature with moisture);
  - boundary conditions on all six sides: periodic, Dirichlet, Neumann, constant
    flux (except on the northern side) or zero gradient (on the northern side only
    with nx = ny, quirk 25); surface fluxes through the wall-model points;
  - behind a turbulent inlet a Dirichlet western side takes the initial profiles as
    its values (ELMM's `TempIn`, `MoistIn`);
  - piecewise-linear initial profiles with random perturbations, hydrostatic
    initial pressure.
- **Passive scalars** (`scalars.conf`, `area_sources.conf`):
  - up to 99 scalars (the outputs number them with two digits) sharing one set of
    boundary conditions, transported like temperature;
  - area sources of `Circle` shape;
  - the same boundary conditions as temperature, also where the velocity is periodic.
- **Initial conditions:** `ic(stg=(...))` with the constant, logarithmic or power-law
  profile, or `ic(inlet_type=zero|constant|shear|parabolic|geostrophic)`.
- **Time stepping:** variable time steps (CFL), with a nonzero `U_max` (ELMM requires it
  also when `dt_min` is given) and `dt_min` ≤ `dt_max`;
  `clock_time_limit` (with a unit: s, m, h, d or w) and `check_period`.
- **Other files:** `pressure_solution.conf` (`bottom_pressure`; `check_divergence`,
  `check_mass_flux`, `report_mass_flux` and `report_total_mass_flux`, which only print;
  and `correct_mass_flux_west` / `correct_mass_flux_east`, which spread the net flux
  through the open sides over them before the Poisson solve; ignored on wall and
  periodic sides, as in ELMM, where it changes nothing on free-slip ones),
  `cmd.conf` (`enable_top_sponge`, which has no effect in ELMM because the sponge
  height cannot be configured, `windangle`, `tilesize`, `debugparam`, `debuglevel`).
- **Outputs:**
  - `out.vtk` (p, temperature, moisture, ptype, div, visc, u), `U/V/W.vtk`, time
    averages including `avg_UU_prime` (over a window of positive length: ELMM divides
    by it), 2D `vtk_frame_domain` slices (at most 8 domains; p, passive scalars or their
    sum, temperature, moisture, u; the label is part of the file names and must not
    contain `/`);
  - passive scalars: `scalars`, `scalars_avg`, `scalars_variance`,
    `avg_flux_scalar`, `scalsum_time`;
  - `times.unf`, `Retau.unf`, `tflux.unf`, `mflux.unf`;
  - vertical profiles (`profiles.conf`: average, instantaneous and running-average
    profiles).
- **Not supported yet:**
  - `plane` obstacles;
  - inlets on other sides, inlets from files, Dirichlet and no-backflow velocity
    conditions, the `xcdf` inlet method;
  - line, point and volume scalar sources, puffs, deposition, gravitational
    settling, buoyant scalars, scalar removal zones; vertical profiles with passive
    scalars;
  - 4th-order projection and diffusion, implicit diffusion;
  - liquid water, sponges that act, fixed flow rate, probes, staggered frames,
    3D frames, vorticity / lambda2 frames, `scalars_max`, `scalars_intermitency`,
    `avg_flux_scalar_sgs`, `scaltotsum_time`, the interpolation outputs `U_interp`,
    `V_interp`, `W_interp`, `delta_time.unf`;
  - grids from files, steady runs, constant time steps, restarts;
  - MPI / multiple domains.

## ELMM quirks reproduced on purpose

These were found during the analysis. They are reproduced so that results match the
reference, and are worth reporting upstream.

1. **`les.conf`:** `wall_model(...)` objects are handled by `get_filter`
   (`initial.f90`, `get_les`). `wall_model(type=default)` therefore enables the
   explicit filter (`filtertype=1`, which also doubles the filter width of every subgrid
   model, Vreman's constant and the width in the subgrid TKE, `filter_ratios`), while
   the wall model is enabled anyway by default.
2. **Flux correction of the turbulence generator:** `turbinlet.f90` *adds* `(sum(Uin) - compat)/N`
   (`call add(g%Uin, p)`), which doubles the deviation of the inlet flux instead of
   removing it. This affects the initial field and every step of a turbulent inlet.
3. **Initial time step of the turbulence generator:** `InitialConditions` receives
   `time_stepping%dt` as its dummy `dt` and also passes `time_stepping%dt` to the
   generator. This aliasing is non-conforming Fortran. With gfortran
   `dt = min(dt, time_stepping%dt)` then reads the storage before the new `dt` is
   written to it, so the generator uses the smaller of `hypot(dx,dy)/U_scale` and the
   "initial dummy value" `min(dx,dy,dz)/|Uinlet|`, or from `U_min` when `Uinlet` is not
   positive, else `dx`. ELMM has one module variable `Uinlet`, set in the order of the
   objects in `boundconds.conf`: by an `ic()` without `stg=(...)` (its `|Uinlet|`, 0 if it
   gives none), by an `ic()` with it (its own `Uinlet`, unless a turbulent-inlet `bc()`
   comes first), or by a generator's `stg=(...)`; it stays -1 when nothing sets it, and
   the generator's mean profile turns with its direction. This is our default (`--stg-dt aliased`). The value
   `time_stepping%dt` holds afterwards is also the step length the outputs at the start
   time see: it weighs the initial state into time averages whose window began before
   the start time, and the turbulent inlet's first generator step uses it. With
   `--stg-dt dtmin` the generator uses `dt_min` instead, as without the aliasing, and
   `time_stepping%dt` receives the final value of the intent(out) argument on return.
4. **`bound_Uin` with periodic z** copies planes `nz-1:nz` instead of `1:2` (ghosts
   only).
5. **Frame flags** carry over between consecutive `vtk_frame_domain` objects.
6. **Moisture flux of the top wall points:** `GetOutsideBoundariesWM_Pr` reuses one
   `WMPoint` template for all sides and sets the moisture flux of top points only for
   a constant-flux condition, so otherwise they keep the bottom value.
7. **Scalar wall points under buoyancy** call `WM_MO_FLUX`, which passes the cosine
   of the wall slope (1) in place of the gravitational acceleration. This only
   affects u* of those points, i.e. the `tflux.unf`/`mflux.unf` outputs.
8. **Surface outputs with profiles:** `OutTStep` runs `ComputeViscsWM` again when
   profiles are enabled, so u* of the scalar wall points (and the wall-cell
   viscosity the profiles see) come from the end-of-step velocity.
9. **`profiles.conf` `end=end`** is resolved before `time_stepping.conf` is read, so
   it takes the unset (zero) end time and disables that profile window.
10. **`mflux.unf`** is created when `store%tstar` is set (not `store%mstar`), also without
    moisture, but written when `store%mstar` is set, by appending to the file that must
    exist (`status="old"`). With `store%mstar` alone ELMM therefore stops at its first
    write into a fresh output directory and appends to an earlier run's file in a reused
    one. elmm-gpu creates the file then; the empty file without moisture is reproduced.
11. **Frozen scalar diffusivity:** `ComputeTDiff` runs only with buoyancy. Without
    `thermal.conf`, passive scalars diffuse for the whole run with the subgrid
    diffusivity computed from the initial velocity field.
12. **MTS model:** the subgrid energy compares U, V and W at their own staggered
    points with their filtered values (no interpolation to the cell centre), and the
    trace/3 is subtracted from every element of the strain tensor, not only from the
    diagonal.
13. **Scalar ghost cells (`CommonBase`):** on the eastern side a constant flux sets
    the second ghost layer twice (with twice the gradient) and never the third one; on
    the northern side it starts from the ghost cell's own old value. The latter is
    rejected, the former reproduced.
14. **`uu_prime_sgs` and friends:** `AddSubgridStresses` never writes the ghost layer
    0, so the cell-centred values of the first cell average with zero.
15. **Single-precision literals:** several `real(knd)` constants are initialised from
    default-real literals, so double-precision ELMM uses their float values:
    `eps = 1e-8` of the scalar flux limiter, `constPr_sgs = 0.6`, `Ck = 0.1`, the
    `1.22` of the logarithmic inlet profile, and `eps = 1e-3`, `1E-4`, `1E-5` of the
    Monin-Obukhov iteration.

16. **Obstacle tests:** the inside test with a tolerance checks the point shifted by
    `-eps` in y twice and never shifts it by `+eps` (`Polyhedron_Inside`).
17. **Wall-model points next to obstacles:** the domain-wall points are only created
    at plain fluid points (type 0), so points next to an obstacle (type -1) get no
    wall model on the domain wall, only on the obstacle.
18. **`GroundUstarUVW`** (`Retau.unf`) averages u* of *all* U and V wall-model points
    of the first level: also those on side walls and obstacles, including V points on
    y walls, whose wall stress is zero.
19. **Solid-cell viscosity:** the interpolated viscosities of solid cells next to the
    fluid are updated in place, one after another, and a few stencils read other such
    cells. elmm-gpu reproduces the order with dependency levels (at most 8; more are
    rejected at start-up).
20. **CD4 advection next to obstacles** switches to a 2nd-order form at fluid points
    next to a solid and is zero at solid points (not a quirk, but easy to miss).
21. **`sigma_stability`:** the stability correction is dead code (it tests whether a
    square root is negative), so the model is the sigma model with C = 1.04 and
    Pr_sgs = 0.5; `model_constant` sets a variable it does not read. Pr_sgs is only
    initialised with buoyancy and profiles, and without scalars the model writes into
    an unallocated diffusivity (ELMM then crashes at exit). elmm-gpu rejects the model
    with scalars unless buoyancy and profiles are on.
22. **Poisson solver:** PoisFFT has no solver for walls in x and z with periodic y, nor
    for walls in x and y with periodic z; ELMM stops with "Invalid combination of 3D
    BCs". elmm-gpu rejects both.
23. **Area factor of the scalar wall points:** `ComputeAreaFactor` divides by zero for
    a wall normal with |n_x| = |n_y| and n_z = 0 (a vertical wall at 45° to the grid).
    The infinite factor times a zero flux gives NaN in the temperature in the first
    step. elmm-gpu reproduces the arithmetic, so such a case fails in both codes.
24. **Duplicate scalar wall points** are removed after a sort that only orders them by
    cell and distance; which of two equally distant points survives depends on the
    sort being stable in practice.
25. **Scalar ghost cells on the northern side:** the zero-gradient mirror loops over
    `i = -1..ny+2` instead of `nx+2`, so with nx > ny some ghost cells are never
    updated, and with ny > nx it writes out of bounds. elmm-gpu rejects that condition
    unless nx = ny; a Neumann condition with a zero gradient is equivalent.
26. **Frame domains:** one with `n = 1` is never saved (division by `n - 1`), and one
    whose plane lies outside the domain is dropped. Behind schedule (a start time after
    the first frame times) ELMM saves one frame per step until it has caught up.
27. **First step with obstacles:** the first `IBMomentum` of a run is not followed by
    `BoundUVW`, so the first stage sees the ghost images of the forcing points from
    before it.
28. **Surface subgrid heat flux in the profiles:** `ReduceProfile` divides the surface
    value by the number of wall-model points in the first level, which is zero without
    a wall model on the bottom, so the first record of the subgrid temperature flux is
    NaN (0/0) in `proftempfl*.txt`. elmm-gpu writes the same.
29. **Corner ghost cells of scalars:** a constant-flux condition divides by the
    diffusivity of ghost columns that `BoundViscosity` never fills, so with zero
    molecular diffusivity some corner ghost cells become infinite. No stencil and no
    output reads those cells; elmm-gpu computes them the same way.

Elsewhere elmm-gpu stops with a message where ELMM would go on with NaN: a turbulence
generator whose Reynolds stresses or mean profile are not finite (`u_star` missing with
the constant profile, `z0` or `z_ref` not positive, a stress tensor that is not positive
definite). With side walls or obstacles, scalar wall points whose area factor is
infinite (quirk 23) are reported at start-up. An input profile (`temp_profile.conf`,
`pressure_gradient_profile.conf`, ...) with two rows at the same height, a jump, gives the
lower row's value exactly at that height, where ELMM's slope is infinite and its value
NaN. An area source that contains no cell centre is reported (it releases nothing, as in
ELMM).

Known differences:

- `out.vtk` written after a run of zero steps contains the wall-cell viscosity of ELMM's
  initial `ComputeViscsWM` only when profiles are enabled (it matches from the first
  step on).
- An averaging window of zero length at time zero (`timeavg1 = timeavg2 = 0` in
  `main.conf`): ELMM accumulates the initial state with the weight 0/0 and writes averages
  that are NaN everywhere; elmm-gpu writes no averages. A window of zero length at a
  positive time is rejected.
- An averaging window that ends at or before time zero (`timeavg2 <= 0`, `timeavg1 <=
  timeavg2`): ELMM averages, giving the initial state its weight when the window began
  before the start time, and writes the averages at the end; elmm-gpu does not average.
- When the step cap and a check of `clock_time_limit` fall on the same step, ELMM reports
  the clock time limit ("Maximum clock time exceeded.") and elmm-gpu the step cap; both
  stop after that step with the same outputs and exit status.

One quirk is *not* reproduced: without a `les.conf`, `get_les` returns before applying
its defaults, so the model selectors stay at -1. ELMM then creates wall-model points
but never computes their fluxes (uninitialised values replace the wall viscous flux).
elmm-gpu rejects a case without `les.conf`; use `subgrid_model(type=none)` for a
laminar run.
