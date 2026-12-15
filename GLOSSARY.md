# elmm-gpu

A GPU port of the time loop of ELMM. It accepts a subset of ELMM's cases and must reproduce the reference's results on them.

## Reference behaviour

**ELMM**:
The Fortran Extended Large-eddy Microscale Model: the reference whose results elmm-gpu reproduces.
_Avoid_: the original, the Fortran code

**Case**:
A directory of ELMM configuration files that describes one simulation.
_Avoid_: example, setup

**Effective configuration**:
Everything a **Case** runs with once ELMM's defaults, its derived values and the command-line overrides are applied.
_Avoid_: resolved config, run setup

**Supported subset**:
The configurations elmm-gpu accepts. Everything else is rejected at start-up with a message naming the feature.

**Quirk**:
An **ELMM** behaviour that looks accidental but is reproduced on purpose, so that results match the reference.
_Avoid_: bug compatibility

**Known difference**:
A behaviour in which elmm-gpu differs from **ELMM** on a configuration inside the **Supported subset**.
_Avoid_: divergence (that word means ∇·u, or a **Diverged run**)

## Time stepping

**Step**:
One advance of the solution by dt, made of three **Stages**.

**Stage**:
One of the three low-storage Runge–Kutta sub-steps of a **Step**.
_Avoid_: substep

**Initial state**:
The solution at the start time, before the first **Step**. Outputs are taken from it as from the end of a **Step**.

**Step clock**:
The rules that advance time after a **Step** and decide whether the run stops and which outputs are due.

**Diverged run**:
A run stopped because dt fell below dt_min from the third **Step** on.
_Avoid_: divergence

**Batch**:
A number of **Steps** the GPU runs before the host reads results back.

## Outputs

**Output pipeline**:
Everything that turns the solution at the end of a **Step**, or the **Initial state**, into output files.

**Time series**:
One record per **Step** (time, dt, friction velocity, fluxes, scalar sums), appended to the `.unf` files.

**Frame domain**:
A plane, a time range and a frame count from `frames.conf`, plus the quantities to save there.

**Frame**:
One saved slice of a **Frame domain** at one time.

**Averaging window**:
The time interval from `timeavg1` to `timeavg2` over which time averages and statistics are accumulated.

**Profile**:
A horizontally averaged vertical profile of the solution, either instantaneous or averaged over a window.
_Avoid_: profile for the kernel timings (`--profile`) or for height-dependent input tables

**Input profile**:
A height-dependent table read from a **Case**, such as `temp_profile.conf` or the pressure-gradient profile.

## Boundaries

**Turbulent inlet**:
A western boundary whose velocity comes from the **Synthetic turbulence generator**.

**Synthetic turbulence generator**:
ELMM's generator of time-correlated random fluctuations for the **Turbulent inlet** and the initial field.
_Avoid_: STG (in prose)
