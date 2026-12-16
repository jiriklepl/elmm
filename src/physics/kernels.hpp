#pragma once

// Host-callable launchers of all simulation kernels. Every kernel reads the
// device-resident StepState and returns immediately once the run has stopped,
// so complete time steps can be replayed as CUDA graphs without host checks.

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/state.hpp"

namespace elmm {

struct Vel {
  real* u = nullptr;
  real* v = nullptr;
  real* w = nullptr;
};
struct CVel {
  const real* u = nullptr;
  const real* v = nullptr;
  const real* w = nullptr;
  CVel() = default;
  CVel(const real* a, const real* b, const real* c) : u(a), v(b), w(c) {}
  // the conversion of a mutable view to a read-only one, like T* to const T*
  CVel(const Vel& x) : u(x.u), v(x.v), w(x.w) {}  // NOLINT(google-explicit-constructor,*-explicit-constructor)
};

struct PhysicsParams {
  real nu_mol = 0;
  int sgs = 0;       // SgsModel numbering: 0 none, 1 Smagorinsky, 2 sigma, 3 Vreman, 5 MTS
  real sgs_C = 0;    // sigma, Smagorinsky: (C * filter width)^2; Vreman: C * filter_ratio^2; MTS: C
  // MTS (SGS_MixedTimeScale): 1 / grid width, and per velocity component the index box
  // [lo, hi] per axis in which FilterTopHat_no_Utype filters (Uf = U outside of it)
  real mts_rec_width = 0;
  int mts_lo[3][3] = {}, mts_hi[3][3] = {};
  // with obstacles: point types of U, V, W for CD4div (0 fluid, -1 next to a solid, 1 solid)
  const signed char* adv_type[3] = {nullptr, nullptr, nullptr};
  int filter = 0;    // explicit filtering of the advection term (Filter3ord)
  int advection = 4; // advection_method: 0 none, 2 CD2 (skew), 4 CD4div, 5 CD2 divergence, 6 CD2 advective
  real coriolis = 0;
  real pr_grad_x = 0, pr_grad_y = 0;  // imposed mean pressure gradients (kinematic)
  const real* pr_grad_profile_x = nullptr;  // per level k (index k-1), replaces pr_grad_x when set
  const real* pr_grad_profile_y = nullptr;
  real wm_dist_uv_bottom = 0, wm_dist_uv_top = 0;  // distance of first U/V point from the wall
  real wm_z0_bottom = 0, wm_z0_top = 0;
  // y walls: distance of the first U/W point and of the first V point, roughness
  real wm_dist_uw_south = 0, wm_dist_uw_north = 0, wm_dist_v_south = 0, wm_dist_v_north = 0;
  real wm_z0_south = 0, wm_z0_north = 0;
  real wm_tflux_bottom = 0, wm_tflux_top = 0;  // surface temperature flux of the wall points (Monin-Obukhov)
  // buoyancy (BuoyancyForce): 0 none, 1 temperature, 2 virtual temperature with moisture
  int buoyancy = 0;
  real grav_acc = 0, temperature_ref = 0;
  // scalar transport
  int n_scalars = 0;   // temperature and/or moisture fields carried
  int scalar_wall = 0; // update u* of the scalar wall points (surface outputs, profiles)
  real diff_mol = 0;   // molecular diffusivity (nu / Prandtl)
  real pr_sgs = real(
      0.6f);  // subgrid Prandtl number: constPr_sgs (a single-precision literal), 0.5 for sigma_stability
};

// Wall-model state on the z walls, planes of nx*ny values.
// ustar: 0 = U bottom, 1 = U top, 2 = V bottom, 3 = V top (momentum points),
//        4 = scalar points bottom, 5 = top (WMPoints, used by the surface outputs).
// flux:  0..3 as ustar (wall stress added to the momentum tendency).
// On the y walls (planes of nx*nz values, indexed (i, k)):
// ustar_y: 0 = U south, 1 = U north, 2 = V south, 3 = V north, 4 = W south, 5 = W north;
// flux_y:  the same for U and W (V's wall flux is zero).
struct WallModel {
  real* ustar = nullptr;
  real* flux = nullptr;
  int nxy = 0;
  real* ustar_y = nullptr;
  real* flux_y = nullptr;
  int nxz = 0;
};

// Boundary condition of a scalar on one side (CommonBase in scalarboundaries.f90).
struct ScalarSide {
  int type = 0;       // 3 periodic, 4 Dirichlet, 5 Neumann, 6 constant flux, otherwise zero-gradient mirror
  real value = 0;     // side value / gradient / flux
  real d[3] = {0, 0, 0};  // distances of the 3 ghost layers from the first interior point (Neumann, flux)
  // constant flux: second ghost = g1 - f2 * (interior - g1); CommonBase uses f2 = 2 on the
  // eastern side (it assigns the second ghost twice and leaves the third one unchanged)
  real flux_f2 = 1;
  real wall_flux = 0; // flux into the first cell from wall-model points (already divided by dz), 0 = none
  bool wall_points = false;  // wall-model points on this side (adds div(U) * scalar, DivergenceWM)
};

// Fixed properties of one transported scalar.
struct ScalarSpec {
  ScalarSide west, east, south, north, bottom, top;
  const real* area_source = nullptr;  // AreaSources: tendency of one cell per column (nx*ny), or nullptr
  const int* area_k = nullptr;        // level of that cell per column (the first fluid cell above the floor)
  const real* wall_flux = nullptr;    // general mode: surface flux * area factor per scalar wall point, or nullptr
  real* flux_profile = nullptr;       // sums of the advective z fluxes per level (stage 3), or nullptr
  real* flux_partial = nullptr;       // with flux_profile: scalar_flux_partial_size() values of scratch
  // Temperature and moisture behind a turbulent inlet with a Dirichlet western side: the
  // initial profile per level (TempIn, MoistIn) takes the place of the side value; or nullptr.
  const real* inlet_profile = nullptr;
};

// Transported scalars: temperature, moisture (if enabled), then the passive scalars.
struct ScalarFields {
  int n = 0;
  std::vector<ScalarSpec> spec;
  std::vector<real*> in;    // value at the stage start (ghosts filled by launch_scalar_bounds)
  std::vector<real*> out;   // value at the stage end (interior)
  std::vector<real*> tend;  // advection + diffusion tendency, kept between stages
  real* flux_profile = nullptr;  // all flux profiles (written in the last stage), or nullptr
  const real* tdiff = nullptr;   // turbulent diffusivity (1 ghost layer)
  // General mode (side walls or obstacles; nullptr otherwise): per cell, bits 0..5 = the
  // face towards -x, +x, -y, +y, -z, +z is open for diffusion, bit 6 = solid cell; and the
  // index of the cell's wall point (WMPoints) or -1.
  const unsigned char* mask = nullptr;
  const int* wall = nullptr;
};

// Time statistics of the passive scalars and the velocity fluctuations
// (outputs.f90 OutTStep / AddSubgridStresses / AddScalarFluxes).
struct StressStats {    // avg_UU_prime: dense fields, staggered like U, V, W or cell-centred
  real* uu = nullptr;  // <uu>, <vv>, <ww> (whole arrays, ghosts included)
  real* vv = nullptr;
  real* ww = nullptr;
  real* uv = nullptr;  // cell centres
  real* uw = nullptr;
  real* vw = nullptr;
  real* uu_sgs = nullptr;
  real* vv_sgs = nullptr;
  real* ww_sgs = nullptr;
  real* uv_sgs = nullptr;
  real* uw_sgs = nullptr;
  real* vw_sgs = nullptr;
  real* tke_sgs = nullptr;
  real tke_width = 0;  // Ck * filter width
};
struct ScalarStats {
  const real* s = nullptr;  // current value (with ghosts)
  real* avg = nullptr;      // <s> (whole array) or nullptr
  real* var = nullptr;      // <s^2> (whole array) or nullptr
  real* fl[3] = {nullptr, nullptr, nullptr};  // <flux> through the U, V, W faces (advective + diffusive) or nullptr
};

// ---- immersed boundaries (obstacles) ----------------------------------------
// A value set from a weighted sum of up to 6 values of the same field (n = 0: zero).
struct IBPointDev {
  int id, comp, i, j, k, n;  // Layout index, component (0..2; -1 for cell-centred), grid index
  int src[6];                // Layout indices of the stencil
  real coef[6];
};
// Wall-model point of a velocity component (WMPointUVW), on an obstacle or a domain wall.
// comp 3: a cell (scalar wall point, WMPoint): only u* is computed (ComputeViscsWM).
struct WallPointDev {
  int id, comp, dir, i, j, k;  // dir: 0..5 = -x, +x, -y, +y, -z, +z
  real dist[3];                // vector to the wall
  real z0;
  real tflux;                  // surface temperature flux (Monin-Obukhov law with buoyancy)
};
// Wall-model points of one velocity point: bit d of `mask` is set if pt[d] is valid.
struct WallRec {
  int mask;
  int pt[6];
};
// dependency levels of the scalar immersed-boundary points (EffectiveConfig::scalar_ib_level)
constexpr int kMaxScalarIbLevels = 8;

struct ObstacleDev {
  bool enabled = false;
  const IBPointDev* ib = nullptr;  // forcing points of U, V, W, then the nulled interior points
  int n_ib = 0, n_ib_all = 0;
  real* ib_val = nullptr;  // scratch: the gathered values of the forcing points
  const IBPointDev* scalfl = nullptr;  // viscosity of solid cells next to the fluid, by dependency level
  int n_scalfl_levels = 0;
  int scalfl_off[kMaxScalarIbLevels + 1] = {};
  const unsigned char* ib_faces =
      nullptr;  // per cell, mass sources: bits 0..5 = U(i-1), U(i), V(j-1), V(j), W(k-1), W(k)
  const WallPointDev* wall = nullptr;       // all wall-model points (replace the plane-based ones)
  int n_wall = 0;
  real* wall_ustar = nullptr;
  real* wall_flux = nullptr;
  const int* wall_map[3] = {nullptr, nullptr, nullptr};  // per component and point: index into wall_rec or -1
  const WallRec* wall_rec = nullptr;
  const int* ground = nullptr;  // U and V wall points in the first level (GroundUstarUVW)
  int n_ground = 0;
  const int* ground_pr = nullptr;  // scalar wall points in the first level (GroundUstar)
  int n_ground_pr = 0;
};

// A frame domain and its ring of slots. A slot holds `nvalues` planes in this order: p, the
// passive scalars (or their sum), temperature, moisture, then u, v, w interleaved.
struct FrameDesc {
  int direction = 3;  // 1 x, 2 y, 3 z (normal of the slice)
  int index = 0;      // cell index of the slice
  int capacity = 0;   // ring capacity (frames)
  int nvalues = 0;    // planes of a slot (values per point)
  int nscal = 0;      // passive-scalar planes: one per scalar, or one for their sum
  bool sum = false;   // the single passive-scalar plane is the sum of the scalars
  bool temperature = false, moisture = false;
  real* data = nullptr;     // capacity * nvalues * plane values
  double* times = nullptr;  // capacity

  [[nodiscard]] ELMM_HD static int values(int nscal, bool temperature, bool moisture) {
    return 4 + nscal + int(temperature) + int(moisture);
  }
  // first plane of each quantity in a slot
  [[nodiscard]] ELMM_HD int scalar_plane(int l) const { return 1 + (sum ? 0 : l); }
  [[nodiscard]] ELMM_HD int temperature_plane() const { return 1 + nscal; }
  [[nodiscard]] ELMM_HD int moisture_plane() const { return 1 + nscal + int(temperature); }
  [[nodiscard]] ELMM_HD int velocity_plane() const { return 1 + nscal + int(temperature) + int(moisture); }
};

struct FrameSet {
  int n = 0;
  FrameDesc f[kMaxFrameDomains];
  // Solid cells (Prtype > 0, nullptr without obstacles): ELMM saves zero velocity and zero
  // scalars there, and the reference temperature and moisture.
  const unsigned char* solid = nullptr;
  real temperature_ref = 0, moisture_ref = 0;
};

// ---- vertical profiles (vertical_profiles.f90, outputs.f90 BLProfiles,
// StressProfiles, FluxSGSProfiles): horizontal sums per level k = 0..nz+1 ----
enum ProfileQuantity : int {
  kProfU,
  kProfV,
  kProfUU,
  kProfVV,
  kProfWW,
  kProfUUsgs,
  kProfVVsgs,
  kProfWWsgs,
  kProfTKEsgs,
  kProfDissip,
  kProfTemp,
  kProfTT,
  kProfTempFl,
  kProfTempFlSgs,
  kProfTempFlVisc,
  kProfMoist,
  kProfMM,
  kProfMoistFl,
  kProfMoistFlSgs,
  kProfMoistFlVisc,
  kProfUW,
  kProfUWsgs,
  kProfVW,
  kProfVWsgs,
  kProfUZvisc,
  kProfVZvisc,
  kNumProfileQuantities
};

struct ProfileBuffers {
  int nlev = 0;                 // nz + 2 (levels 0..nz+1)
  real* cur = nullptr;          // [quantity][level] sums of the current step
  // The columns of a level are summed in `chunks` blocks (parallelism beyond nz + 2 blocks);
  // their sums go to `part` ([quantity][level][chunk]) and are added in a fixed order.
  int chunks = 1;
  real* part = nullptr;
  real* adv_flux = nullptr;     // [2][level] advective scalar fluxes (temperature, moisture) of the last stage
  real tke_width = 0;           // Ck * filter width (subgrid TKE estimate)
  // sums of the temperature and moisture fluxes of the bottom wall points (added one by one,
  // as in ELMM; constants of the run)
  real ground_tflux = 0, ground_mflux = 0;
  // time-averaged windows (average_profiles and running_average_profiles)
  int n_windows = 0;
  const double* win_start = nullptr;  // in `real` precision, as ELMM stores them
  const double* win_end = nullptr;
  real* win = nullptr;          // [window][quantity][level]
  // instantaneous profiles
  int inst_capacity = 0;
  real* inst_ring = nullptr;    // [slot][quantity][level]
};

// ---- time stepping control --------------------------------------------------
void launch_begin_step(StepState* st, cudaStream_t s);
// Advances time (if `advance`), decides outputs / stop conditions, records the
// time-series sample (wall-model u*) and the pressure reference for outputs.
// With obstacles, the ground u* comes from the general wall-model points (ob.ground).
void launch_end_step(const GridParams& gp, const real* pr, const WallModel& wm, StepState* st, TimeSeriesSample* ts,
                     int ts_capacity, const FrameSet& frames, bool advance, cudaStream_t s,
                     const ObstacleDev* ob = nullptr);

// ---- momentum ---------------------------------------------------------------
// Fused stage prologue: sigma viscosity (+ BoundViscosity), wall-model fluxes and,
// optionally, the 4th-order advection tendency (with ghosts) and the CFL-based
// time-step length (stage 1). All only need the stage-start velocity.
// Optional outputs of the prologue: the turbulent diffusivity of the scalars.
void launch_stage_prologue(const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv, real* nu, real* tdiff,
                           WallModel wm, bool advection, bool time_step, StepState* st, cudaStream_t s);
void launch_filter_xy(const GridParams& gp, CVel adv, Vel filtered, const StepState* st, cudaStream_t s);

struct MomentumArgs {
  CVel u;          // velocity at the stage start (with ghosts)
  const real* temperature = nullptr;  // at the stage start (buoyancy)
  const real* moisture = nullptr;
  CVel adv;        // advection tendency (with ghosts, for the z-filter halo)
  CVel adv_xy;     // xy-filtered advection tendency (interior)
  const real* nu = nullptr;  // viscosity (with 1 ghost layer)
  const real* pr = nullptr;  // pressure
  WallModel wm;
  const ObstacleDev* ob = nullptr;  // general wall-model points (obstacles), or nullptr
  Vel tend;        // in: tendency of the previous stage, out: tendency of this stage
  Vel u_new;       // out: new velocity (before projection), with ghosts
};
void launch_momentum(const GridParams& gp, const PhysicsParams& pp, const MomentumArgs& a, int stage,
                     const StepState* st, cudaStream_t s);

// ---- scalars (scalars.f90 ScalarRK3) ------------------------------------------
// Ghost cells of the stage-start scalars (BoundTemperature / BoundMoisture).
void launch_scalar_bounds(const GridParams& gp, const ScalarFields& sf, const StepState* st, cudaStream_t s);
// Advection (kappa scheme with flux limiter), diffusion, wall fluxes and the RK3 update.
// Scratch of one scalar's flux profile (ScalarSpec::flux_partial): levels times update blocks.
std::size_t scalar_flux_partial_size(const GridParams& gp);
void launch_scalar_update(const GridParams& gp, CVel u, const ScalarFields& sf, int stage, const StepState* st,
                          cudaStream_t s);
// Scalars inside solids after a stage (ScalarRK3): mode 0 sets the cells `ids` to the mean of
// their fluid neighbours (temperature; `mask` as in ScalarFields), mode 1 to `value` (moisture).
void launch_scalar_solids(const GridParams& gp, real* f, const unsigned char* mask, const int* ids, int n, int mode,
                          real value, const StepState* st, cudaStream_t s);

// ---- pressure ---------------------------------------------------------------
// stage 1..3: dt2 = 2*alpha(stage)*dt; stage 0: dt2 = 1 (initial projection)
// With `ib_faces`, the mass sources of the IB forcing points are subtracted (IBMassSources).
void launch_divergence(const GridParams& gp, CVel u, real* rhs, int stage, const StepState* st, cudaStream_t s,
                       const unsigned char* ib_faces = nullptr);
void launch_projection(const GridParams& gp, Vel u, real* pr, const real* phi, int stage, bool velocity_ghosts,
                       const StepState* st, cudaStream_t s);

// ---- surface outputs and profiles ---------------------------------------------
// ComputeViscsWM as OutTStep calls it (with profiles): u* of the scalar wall
// points from the end-of-step velocity and the wall-model viscosity of their
// cells (with `ghosts`, also BoundViscosity's copies, as in InitialConditions).
void launch_scalar_wall_points(const GridParams& gp, const PhysicsParams& pp, CVel u, real* nu, WallModel wm,
                               bool ghosts, const StepState* st, cudaStream_t s);
// Horizontal sums of the profile quantities of the current state.
void launch_profile_sums(const GridParams& gp, const PhysicsParams& pp, CVel u, const real* nu, const real* tdiff,
                         const real* temperature, const real* moisture, const ProfileBuffers& pb, const StepState* st,
                         cudaStream_t s);
// Profile TimeStep: time-averaged windows and the instantaneous-profile ring.
void launch_profile_accumulate(const ProfileBuffers& pb, const StepState* st, cudaStream_t s);

// ---- turbulent inlet and outflow ------------------------------------------------
// The synthetic turbulence generator of the western inlet on the device (turbinlet.f90).
struct InletDev {
  bool enabled = false;
  int ny = 0, nz = 0;          // cells of the inlet plane
  int big_ny = 0, big_nz = 0;  // half widths of the filter
  int nu_y = 0, nu_z = 0;      // U points of the plane (flux compatibility)
  int ring = 1;                // sets of normals in `random`; step n reads set n % ring
  const real* random = nullptr;  // ring * 3 * (ny + 2 big_ny) * (nz + 2 big_nz)
  const real* filter = nullptr;  // (2 big_ny + 1) * (2 big_nz + 1)
  const real* avg = nullptr;     // 3 * ny * nz: mean Uin, Vin, Win
  const real* tt = nullptr;      // 6 * nz: the transform tensor per level
  real* psi = nullptr;           // 3 * ny * nz: the time-correlated fields
  real* uin = nullptr;           // 3 * ny * nz: Uin, Vin, Win (GridParams::inlet points here)
  real* partial = nullptr;       // inlet_partial_size(ny, nz) block sums
  real compat = 0, t_lag = 1;
  // the set of normals of step q
  [[nodiscard]] ELMM_HD long slot(long q) const { return q % ring; }
};
int inlet_partial_size(int ny, int nz);
// One generator step (step_xc) with the length of the previous time step (st->dt before the
// first stage sets the new one).
void launch_inlet_step(const InletDev& in, const StepState* st, cudaStream_t s);
// PrePoisson's correct_mass_flux for the western and eastern sides: changes the ghost layers
// of U; the next launch_replicate_ghosts restores them. `partial`: inlet_partial_size values.
void launch_boundary_flux_correction(const GridParams& gp, Vel u, real* partial, bool west, bool east,
                                     const StepState* st, cudaStream_t s);

// ---- immersed boundaries ------------------------------------------------------
// NullInterior: zero at the solid points that are not forcing points, with the first ghost
// layer (the points after the first n_ib of ob.ib).
void launch_ib_null(const GridParams& gp, Vel u, const ObstacleDev& ob, const StepState* st, cudaStream_t s);
// IBMomentum (the first n_ib points of ob.ib): all values are gathered, then written. The
// stencils may read ghost cells, which must be complete (launch_replicate_ghosts). With
// `ghosts` the first ghost layer follows (BoundUVW); ELMM's first call of a run leaves it stale.
void launch_ib_apply(const GridParams& gp, Vel u, const ObstacleDev& ob, bool ghosts, const StepState* st,
                     cudaStream_t s);
// Viscosity of the scalar IB points (dynamics.f90, after BoundViscosity; no ghost images) and,
// with `tdiff`, their diffusivity from it (ComputeTDiff, which ELMM runs afterwards).
void launch_ib_viscosity(const GridParams& gp, const PhysicsParams& pp, real* nu, real* tdiff, const ObstacleDev& ob,
                         const StepState* st, cudaStream_t s);
// ComputeUVWFluxesWM for the general wall-model points.
void launch_wall_points(const GridParams& gp, const PhysicsParams& pp, CVel u, const ObstacleDev& ob,
                        const StepState* st, cudaStream_t s);

// ---- helpers ----------------------------------------------------------------
void launch_fill_velocity_ghosts(const GridParams& gp, Vel u, cudaStream_t s);
// Free-slip walls: copies the first ghost layer of the velocity-like fields
// outwards (store_with_ghosts writes one image per axis). No-op otherwise.
void launch_replicate_ghosts(const GridParams& gp, Vel u, const StepState* st, cudaStream_t s);
void launch_fill_scalar(real* f, long n, real value, cudaStream_t s);

// ---- outputs ----------------------------------------------------------------
// Scalars (temperature, moisture) and their averages are optional (nullptr).
void launch_accumulate_averages(const GridParams& gp, CVel u, const real* pr, const real* const scalars[2], Vel avg,
                                real* pr_avg, real* const scalar_avg[2], const StepState* st, cudaStream_t s);
void launch_frames(const GridParams& gp, CVel u, const real* pr, const real* temperature, const real* moisture,
                   const FrameSet& frames, const StepState* st, cudaStream_t s);
// Passive scalar `l` (0-based) of the triggered frames; call in the order of the scalars.
void launch_frame_scalar(const GridParams& gp, const real* scalar, int l, const FrameSet& frames, const StepState* st,
                         cudaStream_t s);
// avg_UU_prime: resolved second moments and the subgrid stresses (with the weight of the step).
void launch_accumulate_stresses(const GridParams& gp, CVel u, const real* nu, real nu_mol, const StressStats& ss,
                                const StepState* st, cudaStream_t s);
// Passive scalars: <s>, <s^2> and the mean fluxes (kappa-scheme advective + diffusive).
void launch_accumulate_scalar_stats(const GridParams& gp, CVel u, const real* tdiff, const ScalarStats& sc,
                                    const StepState* st, cudaStream_t s);
// scalsum_time: volume integral of each scalar into slot (ts_count - 1) of a ring
// [ts_capacity][n] (`partial` holds kScalarSumBlocks values per scalar).
constexpr int kScalarSumBlocks = 120;
void launch_scalar_sums(const GridParams& gp, const std::vector<const real*>& scalars, real* partial, real* ring,
                        int ts_capacity, const StepState* st, cudaStream_t s);

}  // namespace elmm
