#pragma once

// Host-side set-up of solid obstacles for the immersed boundary method
// (solidbodies.f90 FindInsideCells, immersedboundary.f90 FindNeighbouringCells,
// InitImBoundaries, GetSolidBodiesWM_UVW; wallmodels.f90 GetOutsideBoundariesWM_UVW;
// initial.f90 SetNullifiedPoints). Runs once at start-up, in `real` precision with
// the geometric queries in double precision through CGAL, as ELMM does.

#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"

namespace elmm {

// Direction numbering of ELMM (MINUSX .. PLUSZ = We .. To).
enum WallDir : int { kMinusX = 0, kPlusX, kMinusY, kPlusY, kMinusZ, kPlusZ };

// A value set from a weighted sum of up to 6 other values of the same field
// (TIBPoint_Interpolate); n == 0 sets 0.
struct InterpStencil {
  int i = 0, j = 0, k = 0;
  int n = 0;
  int pi[6] = {}, pj[6] = {}, pk[6] = {};
  real coef[6] = {};
};

// Wall-model point of a velocity component (WMPointUVW) on an obstacle or a domain wall.
struct WallPoint {
  int comp = 0, dir = 0;  // component 0..2, WallDir
  int i = 0, j = 0, k = 0;
  real dist[3] = {0, 0, 0};  // vector to the wall
  real z0 = 0;
  real tflux = 0;  // surface temperature flux (bottom and top walls)
};

// Wall-model point of a cell (WMPoint): scalar surface fluxes and the divergence
// correction of the scalars, u* for the surface outputs. One per cell at most.
struct ScalarWallPoint {
  int i = 0, j = 0, k = 0;
  real dist[3] = {0, 0, 0};  // vector to the wall
  real z0 = 0;
  real tflux = 0, mflux = 0;  // surface temperature and moisture flux
  real area_factor = 0;       // wall area / cell volume (ComputeAreaFactor)
};

struct ObstacleSetup {
  // cell types over the whole padded Layout: > 0 solid (body number), -1 fluid next to a
  // solid (27-neighbourhood), 0 fluid
  std::vector<int> Prtype, Utype, Vtype, Wtype;
  std::vector<InterpStencil> ib[3];     // forcing points of U, V, W (InitImBoundaries), list order
  std::vector<InterpStencil> nulled[3]; // interior solid points (NullInterior)
  std::vector<InterpStencil> scalfl;    // ScalFlIBPoints: viscosity of solid cells next to the fluid
  std::vector<WallPoint> wall;          // all wall-model points (obstacles, then domain walls)
  // WMPoints after RemoveDuplicateWMPoints (sorted by cell; the closest wall wins)
  std::vector<ScalarWallPoint> scalar_wall;
  // per cell of the Layout: bits 0..5 = the face towards -x, +x, -y, +y, -z, +z is open
  // for scalar diffusion (both cells fluid or both solid), bit 6 = the cell is solid.
  // Advection passes a face only between two fluid cells (Scflx/y/z_mask).
  std::vector<unsigned char> scalar_mask;
};

// Builds everything above for the obstacles and walls of `c` (also without obstacles).
ObstacleSetup build_obstacles(const Config& c, const HostGrid& g);

// Debugging aid: writes the stencils and wall points as text, one per line, in list order
// ("U|V|W|S i j k n 0 (pi pj pk coef)*", "P i j k dist(3) z0 tflux mflux area_factor",
// "M comp dir i j k dist(3) z0"), for comparison with a dump of the same lists from ELMM.
void dump_obstacles(const ObstacleSetup& s, const std::string& file);

}  // namespace elmm
