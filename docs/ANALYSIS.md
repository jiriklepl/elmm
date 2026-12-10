# What ELMM executes for the `channel` case, and how it maps to the GPU

This note records what the Fortran code (`ref` = bitbucket.org/LadaF/elmm, `src/`)
actually does for `cases/channel`, which branches are live, and where each piece
lives in elmm-gpu. Routine names refer to the Fortran sources.

## Effective configuration

The configuration files plus the defaults in the code produce the following setup.

**Grid**
- 128×64×64 cells, domain 12×4×2, so dx = 0.09375, dy = 0.0625, dz = 0.03125.
- Uniform grid.
- Staggered extents (`initial.f90`):
  - `Unx = Prnx` (periodic East), `Vny = Prny`;
  - `Wnz = Prnz − 1 = 63`, because the top is a no-slip wall;
  - both walls lie on W faces (`zW(0)=0`, `zW(64)=2`).

**Boundary conditions**
- `Btype = [periodic×4, noslip, noslip]`.
- Pressure: periodic in x and y, staggered Neumann in z.
- No obstacles, so all type arrays (`Utype`, ...) are 0. There are no immersed
  boundary points, no nullified points, and the near-wall 2nd-order fallbacks of
  `CD4div*` and `Filter3ord` never trigger.

**Numerics**
- `advection_method = 4`: 4th-order `CD4divU/V/W` (Morinishi).
- `discretization_order` keeps its default of 2, because it can only be set on the
  command line or in `cmd.conf`. Diffusion, projection, SGS gradients and the Poisson
  operator are therefore 2nd order.
- `explicit_diffusion = .true.`, `Re = 70000`, so ν = 1/70000.
- Subgrid model: sigma (`C = 1.04`).
- `les.conf` sets `filtertype = 1`. This happens through the `wall_model` → `get_filter`
  bug, and as a side effect the SGS filter width becomes 2·Δ.
- `wallmodeltype = 1` (default when an SGS model is active), smooth wall because z0 = 0.
- `masssourc` is forced to 1. Without immersed-boundary points `Q ≡ 0`, which has no effect.

**Forcing**
- Mean pressure gradient `pr_gradient_x = −0.002`, applied as `U2 += −coef·dp/dx`.
- No Coriolis, sponges, buoyancy or scalars.

**Time stepping**
- Variable dt: `CFL = 0.5`.
- `dt_min = CFL/(30/dx)`, `dt_max = CFL/(1/dx)`.
- `end_time = 50`; the last dt is clipped to end exactly at 50.

**Outputs**
- Every step:
  - time series (`times.unf`, `Retau.unf` = mean wall u* over bottom U/V points);
  - two 2D frames per unit time (z = 0.25 → k = 9, y = 0 → j = 33);
  - time averages over [40, 50].
- At the end: `out.vtk`, `U/V/W.vtk`, `avg.vtk`, `U/V/Wavg.vtk`.

## One time step (`TMarchRK3`) and its GPU counterpart

```
TimeStepLength            max over cells of Σ max(|u_l|,|u_r|)/Δ  -> dt     [prologue, stage 1: CFL reduction]
for RK stage s = 1..3  (low-storage RK3, α=[4/15,1/15,1/6], β=[8/15,5/12,3/4], ρ=[0,-17/60,-5/12])
  SubgridStresses
    ComputeViscsWM          (result overwritten by SubgridModel; only updates      [omitted: no effect on dynamics]
                             scalar-point u*, not output for this case)
    SubgridModel (sigma)    ν = (C·2Δ)² D_σ(∇u) + ν_mol at cell centres           [prologue: sigma role]
    ComputeUVWFluxesWM      per U/V/W wall point: u* (log/buffer/viscous law,     [prologue: wall-model role]
                            Newton-like iteration from the stored u*), flux
    BoundViscosity          periodic x,y; copy in z                              [scatter in prologue]
  Convection
    U2 = ρ_s·dt·Ustar (s>1) [momentum]
    Ustar = CD4div(U)       4th-order divergence form, then BoundUVW             [prologue: advection role + scatter]
    FilterUstar             Filter3ord in x, y, z (in place, interior only ->     [filter_xy + z pass in momentum]
                            y/z passes see *unfiltered* ghosts)
    MomentumDiffusion       2nd order, ν interpolated to faces; at wall faces    [momentum]
                            the viscous flux is replaced by the wall-model flux
    U2 += β_s·dt·Ustar                                                            [momentum]
  OtherTerms                U2 += −coef·(dp/dx)_mean − coef·∇Pr ;  U2 += U        [momentum]
  BoundUVW, IBMomentum (no-op), IBMassSources (Q=0)                               [scatter in momentum]
  PressureCorrection(coef = 2·α_s·dt)
    PrePoisson              BoundUVW; RHS = div(U2)/coef                          [divergence]
    Poiss_PoisFFT           PoisFFT, FD2 eigenvalues, (P,P,P,P,NS,NS)             [poisson-solver]
    Bound_Phi
    PostPoisson             U2 −= coef·∇Φ; Pr += Φ; FixPressureToReference        [projection; reference lazily at output]
                            (top-layer mean); Bound_Pr
  U <-> U2 (exchange_alloc); BoundUVW(U)                                          [pointer swap, 2 graph instances]
time += dt; OutTStep                                                               [end_step, averages, frames]
```

Notes on details that matter for reproducing results:

**Ghost cells.** `BoundUVW` applies x, then y, then z rules:
- x rules cover j, k interior; y rules cover all i and interior k; z rules cover all i, j.
- For periodic and no-slip rules every ghost is a signed copy of one interior value,
  or zero on a wall face (`W(0)`, `W(Wnz+1)`). The composition is therefore order
  independent, which is what makes the scatter formulation exact.

**Filter.**
- The filter (weights −1/32, 0, 9/32, 1/2, 9/32, 0, −1/32) runs in place in x, then
  y, then z, over interior points only.
- The y pass therefore reads x-filtered interior values but unfiltered ghost rows,
  and the z pass reads unfiltered ghost planes. elmm-gpu reproduces this exactly.
- With no solid cells the weight normalisation q equals 1.

**Wall model.**
- At every RK stage, U and V points next to a wall solve for u*, starting from the u*
  stored at the previous evaluation (state that persists across steps).
- The flux replaces the viscous flux through the wall face. For W the face flux is
  removed and nothing is added, because the tangential stress has no z component.

**Pressure.**
- Only differences of Pr enter the momentum equation. The per-stage re-referencing
  (top-layer mean set to zero) is therefore a pure output convention.

**Initial conditions** (`InitBoundaryConditions` + `InitialConditions`):
1. The STG (`turbinlet.f90`, Xie & Castro) is initialised:
   - two sets of N(0,1) fields on a (y,z) plane with halos, drawn from per-OpenMP-thread
     xoroshiro128+/ziggurat streams (libgomp static schedule);
   - exponential filter kernels from `L_y` and `L_z`;
   - Cholesky factors of the prescribed Reynolds stress.
2. The generator is stepped once with `dt_min`.
3. 128 more steps are taken; step i fills the x-plane i of U, V, W (frozen turbulence).
   The step size is `hypot(dx,dy)/U_scale` (argument-aliasing quirk).
4. `BoundUVW`, then `PressureCorrection` with coef = 1. Pr is the projection potential,
   and velocity ghosts are not refreshed afterwards.
5. `SubgridModel` and `ComputeUVWFluxesWM` run on these stale ghosts and seed the
   wall-model u*. Frame 0 and the first time-series sample are written at t = 0.
6. `TMarchRK3`'s first call refreshes the ghosts.

## Where the time goes

**Fortran, 10 threads.** 55 ms/step, of which the Poisson solver is ~4 ms. The rest
is spread over:
- advection (3 components × 3 directions of tiled loops);
- the three-pass filter, each pass copying lines;
- diffusion with the wall-model fix-ups;
- the sigma model, with a 3×3 eigenvalue problem per cell;
- many full-array sweeps for boundary conditions and the RK combination.

**GPU.** The same work maps to 6 kernels plus the Poisson solve per stage:
- All boundary sweeps are folded into the producing kernels.
- The RK combination, pressure gradient and diffusion are folded into one momentum
  kernel.
- The whole step runs as a CUDA graph with no host synchronisation.
