#include "io/outputs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

#include "io/vtk.hpp"

namespace elmm {

namespace {
std::vector<float> slice(const Coord1D& c, int from, int to) {
  std::vector<float> v;
  for (int i = from; i <= to; ++i) v.push_back(static_cast<float>(c(i)));
  return v;
}
}  // namespace

OutputWriter::OutputWriter(const Config& c, const HostGrid& g, std::string dir) : c_(c), g_(g), dir_(std::move(dir)) {
  if (!dir_.empty() && dir_.back() != '/') dir_ += '/';
  std::filesystem::create_directories(dir_);
  // GridCoords (boundaries.f90): cell containing the position, nint() rounds half away from zero
  for (const auto& f : c.frames) {
    const GridParams& p = g.p;
    int idx = 0;
    if (f.direction == 1)
      idx = std::clamp(int(std::lround((f.position - g.xU(0)) / p.dx + real(0.5))), 1, p.nx);
    else if (f.direction == 2)
      idx = std::clamp(int(std::lround((f.position - g.yV(0)) / p.dy + real(0.5))), 1, p.ny);
    else
      idx = std::clamp(int(std::lround((f.position - g.zW(0)) / p.dz + real(0.5))), 1, p.nz);
    frame_index_.push_back(idx);
  }
}

int OutputWriter::frame_plane_size(int d) const {
  const auto& f = c_.frames[d];
  const GridParams& p = g_.p;
  return f.direction == 1 ? p.ny * p.nz : (f.direction == 2 ? p.nx * p.nz : p.nx * p.ny);
}

void OutputWriter::write_cell_vtk(const std::string& path, const std::vector<CellBlock>& scalars, const HostField* U,
                                  const HostField* V, const HostField* W) const {
  const GridParams& p = g_.p;
  VtkFile f(path, slice(g_.xPr, 1, p.nx), slice(g_.yPr, 1, p.ny), slice(g_.zPr, 1, p.nz));
  const std::size_t n = std::size_t(p.nx) * p.ny * p.nz;
  std::vector<float> buf(n);
  for (const CellBlock& b : scalars) {
    std::size_t t = 0;
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) buf[t++] = b.f ? static_cast<float>((*b.f)(i, j, k)) : 0.0f;
    f.scalars(b.name, buf.data(), n);
  }
  if (U) {
    std::vector<float> uvw(3 * n);
    std::size_t t = 0;
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) {
          uvw[t++] = static_cast<float>(((*U)(i, j, k) + (*U)(i - 1, j, k)) / real(2));
          uvw[t++] = static_cast<float>(((*V)(i, j, k) + (*V)(i, j - 1, k)) / real(2));
          uvw[t++] = static_cast<float>(((*W)(i, j, k) + (*W)(i, j, k - 1)) / real(2));
        }
    f.vectors("u", uvw.data(), n);
  }
}

void OutputWriter::write_staggered(const std::string& path, const char* name, int comp, const HostField& F) const {
  const GridParams& p = g_.p;
  const int* n = comp == 0 ? p.Un : (comp == 1 ? p.Vn : p.Wn);
  const Coord1D& cx = comp == 0 ? g_.xU : g_.xPr;
  const Coord1D& cy = comp == 1 ? g_.yV : g_.yPr;
  const Coord1D& cz = comp == 2 ? g_.zW : g_.zPr;
  VtkFile f(path, slice(cx, 1, n[0]), slice(cy, 1, n[1]), slice(cz, 1, n[2]));
  std::vector<float> buf;
  buf.reserve(std::size_t(n[0]) * n[1] * n[2]);
  for (int k = 1; k <= n[2]; ++k)
    for (int j = 1; j <= n[1]; ++j)
      for (int i = 1; i <= n[0]; ++i) buf.push_back(static_cast<float>(F(i, j, k)));
  f.scalars(name, buf.data(), buf.size());
}

void OutputWriter::write_final_fields(const HostField& U, const HostField& V, const HostField& W,
                                      const HostField& Pr, const OutputScalars& sc) const {
  const auto& o = c_.out;
  if (o.out) {
    std::vector<CellBlock> blocks;
    if (o.out_Pr) blocks.push_back({"p", &Pr});
    if (c_.enable_buoyancy && o.out_temperature && sc.T) blocks.push_back({"temperature", sc.T});
    if (c_.enable_moisture && o.out_moisture && sc.Q) blocks.push_back({"moisture", sc.Q});
    if (o.out_Prtype) blocks.push_back({"ptype", nullptr});  // no solid bodies: all cells are fluid
    HostField div;
    if (o.out_divergence) {  // 2nd-order divergence of the final velocity
      const GridParams& p = g_.p;
      div.L = U.L;
      div.v.assign(U.v.size(), real(0));
      for (int k = 1; k <= p.nz; ++k)
        for (int j = 1; j <= p.ny; ++j)
          for (int i = 1; i <= p.nx; ++i)
            div.v[std::size_t((*U.L)(i, j, k))] = (U(i, j, k) - U(i - 1, j, k)) / p.dx +
                                                   (V(i, j, k) - V(i, j - 1, k)) / p.dy +
                                                   (W(i, j, k) - W(i, j, k - 1)) / p.dz;
      blocks.push_back({"div", &div});
    }
    if (o.out_viscosity && sc.visc) blocks.push_back({"visc", sc.visc});
    write_cell_vtk(dir_ + "out.vtk", blocks, o.out_U ? &U : nullptr, &V, &W);
  }
  if (o.U) write_staggered(dir_ + "U.vtk", "U", 0, U);
  if (o.V) write_staggered(dir_ + "V.vtk", "V", 1, V);
  if (o.W) write_staggered(dir_ + "W.vtk", "W", 2, W);
}

void OutputWriter::write_averages(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                                  const OutputScalars& sc) const {
  const auto& o = c_.out;
  if (o.avg) {
    std::vector<CellBlock> blocks;
    if (o.avg_Pr) blocks.push_back({"p", &Pr});
    if (o.avg_Prtype) blocks.push_back({"ptype", nullptr});
    if (c_.enable_buoyancy && o.avg_temperature && sc.T) blocks.push_back({"temperature", sc.T});
    if (c_.enable_moisture && o.avg_moisture && sc.Q) blocks.push_back({"moisture", sc.Q});
    write_cell_vtk(dir_ + "avg.vtk", blocks, (o.avg_U & 1) ? &U : nullptr, &V, &W);
  }
  if (o.avg_U & 2) {
    write_staggered(dir_ + "Uavg.vtk", "U", 0, U);
    write_staggered(dir_ + "Vavg.vtk", "V", 1, V);
    write_staggered(dir_ + "Wavg.vtk", "W", 2, W);
  }
}

bool OutputWriter::frame_temperature(int d) const { return c_.enable_buoyancy && c_.frames[d].flags.temperature; }
bool OutputWriter::frame_moisture(int d) const { return c_.enable_moisture && c_.frames[d].flags.moisture; }

void OutputWriter::write_frame(int d, long number, const real* data) const {
  const auto& fr = c_.frames[d];
  const GridParams& p = g_.p;
  const int idx = frame_index_[d];
  std::vector<float> x = fr.direction == 1 ? slice(g_.xPr, idx, idx) : slice(g_.xPr, 1, p.nx);
  std::vector<float> y = fr.direction == 2 ? slice(g_.yPr, idx, idx) : slice(g_.yPr, 1, p.ny);
  std::vector<float> z = fr.direction == 3 ? slice(g_.zPr, idx, idx) : slice(g_.zPr, 1, p.nz);
  const std::string path = dir_ + "frame-" + fr.label + "-" + std::to_string(number) + ".vtk";
  VtkFile f(path, x, y, z);
  const std::size_t np = std::size_t(frame_plane_size(d));
  const bool ft = frame_temperature(d), fq = frame_moisture(d);
  const std::size_t nv = 4 + std::size_t(ft) + std::size_t(fq);
  std::vector<float> buf(nv * np);
  for (std::size_t t = 0; t < nv * np; ++t) buf[t] = static_cast<float>(data[t]);
  const float* q = buf.data();
  if (fr.flags.Pr) f.scalars("p", q, np);
  q += np;
  if (ft) {
    f.scalars("temperature", q, np);
    q += np;
  }
  if (fq) {
    f.scalars("moisture", q, np);
    q += np;
  }
  if (fr.flags.U) f.vectors("u", q, np);
}

void OutputWriter::write_frame_times(int d, const std::vector<double>& times) const {
  const std::string path = dir_ + "frame-" + c_.frames[d].label + "-times.txt";
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  for (std::size_t i = 0; i < times.size(); ++i) std::fprintf(f, "%8zu  %12.5E\n", i, times[i]);
  std::fclose(f);
}

// Surface time series of ELMM (InitTimeSeries / OutputTimeSeries).
bool OutputWriter::tflux_series() const { return c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.out.tstar; }
bool OutputWriter::mflux_series() const {
  return c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.enable_moisture && c_.out.mstar;
}

void OutputWriter::init_time_series() const {
  auto create = [&](const char* name) {
    std::FILE* f = std::fopen((dir_ + name).c_str(), "wb");
    if (f) std::fclose(f);
  };
  create("times.unf");
  if (c_.wallmodeltype > 0 && c_.out.ustar) create("Retau.unf");
  if (tflux_series()) create("tflux.unf");
  // created when tstar is stored (ELMM checks store%tstar here), written only with moisture
  if (c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.out.mstar && c_.out.tstar) create("mflux.unf");
}

void OutputWriter::append_time_series(const std::vector<TimeSeriesSample>& samples) const {
  // ELMM writes these streams in its working precision (real(knd)).
  std::vector<real> t, r;
  for (const auto& s : samples) {
    t.push_back(static_cast<real>(s.time));
    const real us = s.ustar;
    r.push_back(c_.molecular_viscosity > 0 ? us / c_.molecular_viscosity : real(0));
    r.push_back(us);
  }
  auto append = [](const std::string& path, const std::vector<real>& v) {
    std::FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) throw std::runtime_error("cannot open " + path);
    if (!v.empty()) std::fwrite(v.data(), sizeof(real), v.size(), f);
    std::fclose(f);
  };
  append(dir_ + "times.unf", t);
  if (c_.wallmodeltype > 0 && c_.out.ustar) append(dir_ + "Retau.unf", r);
  // GroundTFlux / GroundMFlux are the constant fluxes of the bottom wall points
  auto surface = [&](const char* name, real flux) {
    std::vector<real> v;
    for (const auto& smp : samples) {
      v.push_back(flux);
      v.push_back(-flux / smp.ustar_pr);
    }
    append(dir_ + name, v);
  };
  if (tflux_series()) surface("tflux.unf", ground_tflux_);
  if (mflux_series()) surface("mflux.unf", ground_mflux_);
}

}  // namespace elmm
