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

// Optional cell-centred fields of out.vtk / avg.vtk.
struct OutputScalars {
  const HostField* T = nullptr;     // temperature
  const HostField* Q = nullptr;     // moisture
  const HostField* visc = nullptr;  // viscosity (out.vtk only)
};

class OutputWriter {
 public:
  OutputWriter(const Config& c, const HostGrid& g, std::string dir);

  // out.vtk (p, temperature, moisture, ptype, div, visc, cell-centred u) and U.vtk / V.vtk / W.vtk
  void write_final_fields(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                          const OutputScalars& sc = {}) const;
  // avg.vtk (p, ptype, temperature, moisture, u) and Uavg/Vavg/Wavg.vtk
  void write_averages(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                      const OutputScalars& sc = {}) const;
  // frame-<label>-<n>.vtk from a slab buffer (p, [temperature], [moisture], then interleaved u)
  void write_frame(int domain, long number, const real* data) const;
  void write_frame_times(int domain, const std::vector<double>& times) const;
  // times.unf and Retau.unf (appended)
  void init_time_series() const;
  void append_time_series(const std::vector<TimeSeriesSample>& samples) const;

  int frame_index(int domain) const { return frame_index_[domain]; }
  // fluxes of the bottom wall-model points (GroundTFlux, GroundMFlux)
  void set_ground_fluxes(real tflux, real mflux) {
    ground_tflux_ = tflux;
    ground_mflux_ = mflux;
  }
  bool tflux_series() const;
  bool mflux_series() const;
  int frame_plane_size(int domain) const;

 private:
  struct CellBlock {
    const char* name;
    const HostField* f;  // nullptr: all zeros (ptype)
  };
  void write_cell_vtk(const std::string& path, const std::vector<CellBlock>& scalars, const HostField* U,
                      const HostField* V, const HostField* W) const;
  bool frame_temperature(int domain) const;
  bool frame_moisture(int domain) const;
  void write_staggered(const std::string& path, const char* name, int comp, const HostField& F) const;

  const Config& c_;
  const HostGrid& g_;
  std::string dir_;
  std::vector<int> frame_index_;
  real ground_tflux_ = 0, ground_mflux_ = 0;
};

}  // namespace elmm
