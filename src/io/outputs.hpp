#pragma once

// ELMM-compatible output files (outputs.f90, vtkframes.f90, frames_common.f90).

#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "physics/state.hpp"

namespace elmm {

struct HostField {  // full padded field in the common Layout
  std::vector<real> v;
  const Layout* L = nullptr;
  real operator()(int i, int j, int k) const { return v[static_cast<std::size_t>((*L)(i, j, k))]; }
};

// Time statistics of avg_UU_prime (host copies, already rescaled; the
// resolved moments are turned into fluctuations by write_averages).
struct StressFields {
  HostField uu, vv, ww, uv, uw, vw;                          // <uu> ... (staggered / cell-centred)
  HostField uu_sgs, vv_sgs, ww_sgs, uv_sgs, uw_sgs, vw_sgs;  // subgrid stresses
  HostField tke_sgs;
};

// Optional cell-centred fields of out.vtk / avg.vtk.
struct OutputScalars {
  const HostField* T = nullptr;     // temperature
  const HostField* Q = nullptr;     // moisture
  const HostField* visc = nullptr;  // viscosity (out.vtk only)
};

class OutputWriter {
 public:
  // `create_dir`: create the output directory (not wanted when nothing is written)
  OutputWriter(const Config& c, const HostGrid& g, std::string dir, bool create_dir = true);

  // out.vtk (p, temperature, moisture, ptype, div, visc, cell-centred u) and U.vtk / V.vtk / W.vtk
  void write_final_fields(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                          const OutputScalars& sc = {}) const;
  // avg.vtk (p, ptype, temperature, moisture, u, fluctuations) and Uavg/Vavg/Wavg.vtk, Urms.vtk ...
  // `stress` (avg_UU_prime) holds the second moments; they are converted to fluctuations in place.
  void write_averages(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                      const OutputScalars& sc = {}, StressFields* stress = nullptr) const;
  // scalars.vtk: the passive scalars (OutputScalars)
  void write_scalars(const std::vector<HostField>& S) const;
  // scalars_avg.vtk (OutputScalarStats): `avg` and `var` (<s^2>, turned into the variance in place)
  void write_scalar_stats(std::vector<HostField>& avg, std::vector<HostField>* var) const;
  // scalflu/v/w.vtk (OutputAvgFluxes): mean total fluxes fl[3 * scalar + component]; the advective
  // part of the mean fields is computed here from the averaged scalars and velocity
  void write_scalar_fluxes(const std::vector<HostField>& fl, const std::vector<HostField>& S_avg, const HostField& U,
                           const HostField& V, const HostField& W) const;
  // scalsumtime.unf (appended): [sample][scalar]
  void append_scalar_sums(const std::vector<real>& v) const;
  // frame-<label>-<n>.vtk from a slab buffer (p, [temperature], [moisture], then interleaved u)
  void write_frame(int domain, long number, const real* data) const;
  void write_frame_times(int domain, const std::vector<double>& times) const;
  // times.unf and Retau.unf (appended)
  void init_time_series() const;
  void append_time_series(const std::vector<TimeSeriesSample>& samples) const;

  [[nodiscard]] int frame_index(int domain) const { return frame_index_[domain]; }
  // fluxes of the bottom wall-model points (GroundTFlux, GroundMFlux)
  void set_ground_fluxes(real tflux, real mflux) {
    ground_tflux_ = tflux;
    ground_mflux_ = mflux;
  }
  // cell types of the obstacles (Prtype over the Layout) for the ptype fields
  void set_ptype(const std::vector<int>& prtype) {
    ptype_.L = &g_.p.L;
    ptype_.v.assign(prtype.begin(), prtype.end());
  }
  [[nodiscard]] bool tflux_series() const;
  [[nodiscard]] bool mflux_series() const;
  [[nodiscard]] int frame_plane_size(int domain) const;
  [[nodiscard]] int frame_scalars(int domain) const;  // passive-scalar planes: one each, or one for their sum

 private:
  struct CellBlock {
    const char* name = nullptr;
    const HostField* f = nullptr;  // nullptr: all zeros (ptype)
    int axis = -1;       // 0..2: staggered along this axis, written as (f(i) + f(i - e_axis)) / 2
  };
  // `after` are written after the velocity vectors
  void write_cell_vtk(const std::string& path, const std::vector<CellBlock>& scalars, const HostField* U,
                      const HostField* V, const HostField* W, const std::vector<CellBlock>& after = {}) const;
  [[nodiscard]] bool frame_temperature(int domain) const;
  [[nodiscard]] bool frame_moisture(int domain) const;
  void write_staggered(const std::string& path, const char* name, int comp, const HostField& F) const;

  const Config& c_;
  const HostGrid& g_;
  std::string dir_;
  std::vector<int> frame_index_;
  real ground_tflux_ = 0, ground_mflux_ = 0;
  HostField ptype_;  // empty: all cells are fluid
  [[nodiscard]] const HostField* ptype() const { return ptype_.v.empty() ? nullptr : &ptype_; }
};

}  // namespace elmm
