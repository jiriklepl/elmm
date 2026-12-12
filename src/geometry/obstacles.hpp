#pragma once

// Host-side set-up of solid obstacles for the immersed boundary method
// (solidbodies.f90 FindInsideCells, immersedboundary.f90 FindNeighbouringCells,
// InitImBoundaries, GetSolidBodiesWM_UVW; wallmodels.f90 GetOutsideBoundariesWM_UVW;
// initial.f90 SetNullifiedPoints). Runs once at start-up, in `real` precision with
// the geometric queries in double precision through CGAL, as ELMM does.

#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"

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
};

struct ObstacleSetup {
  // cell types over the whole padded Layout: > 0 solid (body number), -1 fluid next to a
  // solid (27-neighbourhood), 0 fluid
  std::vector<int> Prtype, Utype, Vtype, Wtype;
  std::vector<InterpStencil> ib[3];     // forcing points of U, V, W (InitImBoundaries), list order
  std::vector<InterpStencil> nulled[3]; // interior solid points (NullInterior)
  std::vector<InterpStencil> scalfl;    // ScalFlIBPoints: viscosity of solid cells next to the fluid
  std::vector<WallPoint> wall;          // all wall-model points (obstacles, then domain walls)
};

// Builds everything above for the obstacles of `c` (non-empty c.obstacles).
ObstacleSetup build_obstacles(const Config& c, const HostGrid& g);

}  // namespace elmm
