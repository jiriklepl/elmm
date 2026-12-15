#include "io/outputs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/out_file.hpp"
#include "io/vtk.hpp"
#include "physics/kappa.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

namespace {
std::vector<float> slice(const Coord1D& c, int from, int to) {
  std::vector<float> v;
  for (int i = from; i <= to; ++i) v.push_back(static_cast<float>(c(i)));
  return v;
}
}  // namespace

OutputWriter::OutputWriter(const EffectiveConfig& e, std::string dir, bool create_dir)
    : c_(e.c), g_(e.grid), dir_(std::move(dir)), ground_(e.ground_mean) {
  if (!dir_.empty() && dir_.back() != '/') dir_ += '/';
  if (create_dir) std::filesystem::create_directories(dir_);
  if (!e.c.obstacles.empty()) {
    ptype_.L = &g_.p.L;
    ptype_.v.assign(e.obstacles.Prtype.begin(), e.obstacles.Prtype.end());
  }
  const HostGrid& g = g_;
  // GridCoords (boundaries.f90): cell containing the position, nint() rounds half away from zero
  for (const auto& f : c_.frames) {
    const GridParams& p = g.p;
    int idx = 0;
    if (f.direction == 1) idx = std::clamp(int(std::lround((f.position - g.xU(0)) / p.dx + real(0.5))), 1, p.nx);
    else if (f.direction == 2) idx = std::clamp(int(std::lround((f.position - g.yV(0)) / p.dy + real(0.5))), 1, p.ny);
    else idx = std::clamp(int(std::lround((f.position - g.zW(0)) / p.dz + real(0.5))), 1, p.nz);
    frame_index_.push_back(idx);
  }
}

int OutputWriter::frame_plane_size(int d) const {
  const auto& f = c_.frames[d];
  const GridParams& p = g_.p;
  return f.direction == 1 ? p.ny * p.nz : (f.direction == 2 ? p.nx * p.nz : p.nx * p.ny);
}

void OutputWriter::write_cell_vtk(const std::string& path, const std::vector<CellBlock>& scalars, const HostField* U,
                                  const HostField* V, const HostField* W, const std::vector<CellBlock>& after) const {
  const GridParams& p = g_.p;
  VtkFile f(path, slice(g_.xPr, 1, p.nx), slice(g_.yPr, 1, p.ny), slice(g_.zPr, 1, p.nz));
  const std::size_t n = std::size_t(p.nx) * p.ny * p.nz;
  std::vector<float> buf(n);
  const auto block = [&](const CellBlock& b) {
    std::size_t t = 0;
    const int di = b.axis == 0, dj = b.axis == 1, dk = b.axis == 2;
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) {
          real v = 0;
          if (b.f) v = b.axis < 0 ? (*b.f)(i, j, k) : ((*b.f)(i, j, k) + (*b.f)(i - di, j - dj, k - dk)) / real(2);
          buf[t++] = static_cast<float>(v);
        }
    f.scalars(b.name, buf.data(), n);
  };
  for (const CellBlock& b : scalars) block(b);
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
  for (const CellBlock& b : after) block(b);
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

void OutputWriter::write_final_fields(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                                      const OutputScalars& sc) const {
  const auto& o = c_.out;
  if (o.out) {
    std::vector<CellBlock> blocks;
    if (o.out_Pr) blocks.push_back({.name = "p", .f = &Pr});
    if (c_.enable_buoyancy && o.out_temperature && sc.T) blocks.push_back({.name = "temperature", .f = sc.T});
    if (c_.enable_moisture && o.out_moisture && sc.Q) blocks.push_back({.name = "moisture", .f = sc.Q});
    if (o.out_Prtype) blocks.push_back({.name = "ptype", .f = ptype()});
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
      blocks.push_back({.name = "div", .f = &div});
    }
    if (o.out_viscosity && sc.visc) blocks.push_back({.name = "visc", .f = sc.visc});
    write_cell_vtk(dir_ + "out.vtk", blocks, o.out_U ? &U : nullptr, &V, &W);
  }
  if (o.U) write_staggered(dir_ + "U.vtk", "U", 0, U);
  if (o.V) write_staggered(dir_ + "V.vtk", "V", 1, V);
  if (o.W) write_staggered(dir_ + "W.vtk", "W", 2, W);
}

void OutputWriter::write_averages(const HostField& U, const HostField& V, const HostField& W, const HostField& Pr,
                                  const OutputScalars& sc, StressFields* st) const {
  const auto& o = c_.out;
  const GridParams& p = g_.p;
  if (st) {  // OutputAvg: <uu> - <u>^2 (whole arrays), products of the cell-centred means
    for (std::size_t t = 0; t < st->uu.v.size(); ++t) {
      st->uu.v[t] = st->uu.v[t] - U.v[t] * U.v[t];
      st->vv.v[t] = st->vv.v[t] - V.v[t] * V.v[t];
      st->ww.v[t] = st->ww.v[t] - W.v[t] * W.v[t];
    }
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) {
          const auto id = std::size_t(g_.p.L(i, j, k));
          const real su = U(i - 1, j, k) + U(i, j, k), sv = V(i, j - 1, k) + V(i, j, k),
                     sw = W(i, j, k - 1) + W(i, j, k);
          st->uv.v[id] = st->uv.v[id] - su * sv / real(4);
          st->uw.v[id] = st->uw.v[id] - su * sw / real(4);
          st->vw.v[id] = st->vw.v[id] - sv * sw / real(4);
        }
  }
  if (o.avg) {
    std::vector<CellBlock> blocks, after;
    if (o.avg_Pr) blocks.push_back({.name = "p", .f = &Pr});
    if (o.avg_Prtype) blocks.push_back({.name = "ptype", .f = ptype()});
    if (c_.enable_buoyancy && o.avg_temperature && sc.T) blocks.push_back({.name = "temperature", .f = sc.T});
    if (c_.enable_moisture && o.avg_moisture && sc.Q) blocks.push_back({.name = "moisture", .f = sc.Q});
    if (st && (o.avg_UU_prime & 1)) {
      after = {{.name = "uu_prime", .f = &st->uu, .axis = 0},
               {.name = "vv_prime", .f = &st->vv, .axis = 1},
               {.name = "ww_prime", .f = &st->ww, .axis = 2},
               {.name = "uu_prime_sgs", .f = &st->uu_sgs, .axis = 0},
               {.name = "vv_prime_sgs", .f = &st->vv_sgs, .axis = 1},
               {.name = "ww_prime_sgs", .f = &st->ww_sgs, .axis = 2},
               {.name = "tke_sgs", .f = &st->tke_sgs},
               {.name = "uv_prime", .f = &st->uv},
               {.name = "uw_prime", .f = &st->uw},
               {.name = "vw_prime", .f = &st->vw},
               {.name = "uv_prime_sgs", .f = &st->uv_sgs},
               {.name = "uw_prime_sgs", .f = &st->uw_sgs},
               {.name = "vw_prime_sgs", .f = &st->vw_sgs}};
    }
    write_cell_vtk(dir_ + "avg.vtk", blocks, (o.avg_U & 1) ? &U : nullptr, &V, &W, after);
  }
  if (o.avg_U & 2) {
    write_staggered(dir_ + "Uavg.vtk", "U", 0, U);
    write_staggered(dir_ + "Vavg.vtk", "V", 1, V);
    write_staggered(dir_ + "Wavg.vtk", "W", 2, W);
  }
  if (st && (o.avg_UU_prime & 2)) {
    write_staggered(dir_ + "Urms.vtk", "U", 0, st->uu);
    write_staggered(dir_ + "Vrms.vtk", "V", 1, st->vv);
    write_staggered(dir_ + "Wrms.vtk", "W", 2, st->ww);
    write_staggered(dir_ + "Urms_sgs.vtk", "U", 0, st->uu_sgs);
    write_staggered(dir_ + "Vrms_sgs.vtk", "V", 1, st->vv_sgs);
    write_staggered(dir_ + "Wrms_sgs.vtk", "W", 2, st->ww_sgs);
  }
}

namespace {
std::string scalar_name(const char* prefix, std::size_t l, const char* suffix = "") {
  char b[8];
  std::snprintf(b, sizeof b, "%02d", int(l + 1) % 100);  // write(scalname(7:8),"(I2.2)") l
  return std::string(prefix) + b + suffix;
}
}  // namespace

void OutputWriter::write_scalars(const std::vector<HostField>& S) const {
  const GridParams& p = g_.p;
  VtkFile f(dir_ + "scalars.vtk", slice(g_.xPr, 1, p.nx), slice(g_.yPr, 1, p.ny), slice(g_.zPr, 1, p.nz));
  std::vector<float> buf;
  for (std::size_t l = 0; l < S.size(); ++l) {
    buf.clear();
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) buf.push_back(static_cast<float>(S[l](i, j, k)));
    f.scalars(scalar_name("scalar", l), buf.data(), buf.size());
  }
}

void OutputWriter::write_scalar_stats(std::vector<HostField>& avg, std::vector<HostField>* var) const {
  const GridParams& p = g_.p;
  if (var)
    for (std::size_t l = 0; l < var->size(); ++l)
      for (std::size_t t = 0; t < avg[l].v.size(); ++t) (*var)[l].v[t] = (*var)[l].v[t] - avg[l].v[t] * avg[l].v[t];
  VtkFile f(dir_ + "scalars_avg.vtk", slice(g_.xPr, 1, p.nx), slice(g_.yPr, 1, p.ny), slice(g_.zPr, 1, p.nz));
  std::vector<float> buf;
  const auto aux = [&](const std::vector<HostField>& S, const char* suffix) {
    for (std::size_t l = 0; l < S.size(); ++l) {
      buf.clear();
      for (int k = 1; k <= p.nz; ++k)
        for (int j = 1; j <= p.ny; ++j)
          for (int i = 1; i <= p.nx; ++i) buf.push_back(static_cast<float>(S[l](i, j, k)));
      f.scalars(scalar_name("scalar", l, suffix), buf.data(), buf.size());
    }
  };
  aux(avg, "_avg");
  if (var) aux(*var, "_variance");
}

void OutputWriter::write_scalar_fluxes(const std::vector<HostField>& fl, const std::vector<HostField>& S_avg,
                                       const HostField& U, const HostField& V, const HostField& W) const {
  const GridParams& p = g_.p;
  const std::size_t ns = S_avg.size();
  const HostField* vel[3] = {&U, &V, &W};
  const char* files[3] = {"scalflu.vtk", "scalflv.vtk", "scalflw.vtk"};
  for (int c = 0; c < 3; ++c) {
    const int* n = c == 0 ? p.Un : (c == 1 ? p.Vn : p.Wn);
    const Coord1D& cx = c == 0 ? g_.xU : g_.xPr;
    const Coord1D& cy = c == 1 ? g_.yV : g_.yPr;
    const Coord1D& cz = c == 2 ? g_.zW : g_.zPr;
    VtkFile f(dir_ + files[c], slice(cx, 1, n[0]), slice(cy, 1, n[1]), slice(cz, 1, n[2]));
    const int di = c == 0, dj = c == 1, dk = c == 2;
    std::vector<std::vector<float>> avg(ns), adv(ns), trb(ns);
    for (std::size_t l = 0; l < ns; ++l) {
      const HostField& S = S_avg[l];
      const HostField& F = fl[3 * l + std::size_t(c)];
      for (int k = 1; k <= n[2]; ++k)
        for (int j = 1; j <= n[1]; ++j)
          for (int i = 1; i <= n[0]; ++i) {
            // AddScalarAdvVector of the mean fields with weight 1
            const real a = kappa_flux((*vel[c])(i, j, k), S(i - di, j - dj, k - dk), S(i, j, k),
                                      S(i + di, j + dj, k + dk), S(i + 2 * di, j + 2 * dj, k + 2 * dk));
            avg[l].push_back(static_cast<float>(F(i, j, k)));
            adv[l].push_back(static_cast<float>(a));
            trb[l].push_back(static_cast<float>(F(i, j, k) - a));
          }
    }
    for (std::size_t l = 0; l < ns; ++l) f.scalars(scalar_name("scalfl-avg-", l), avg[l].data(), avg[l].size());
    for (std::size_t l = 0; l < ns; ++l) f.scalars(scalar_name("scalfl-adv-", l), adv[l].data(), adv[l].size());
    for (std::size_t l = 0; l < ns; ++l) f.scalars(scalar_name("scalfl-trb-", l), trb[l].data(), trb[l].size());
  }
}

void OutputWriter::append_scalar_sums(const std::vector<real>& v) const {
  if (c_.num_scalars <= 0 || !c_.out.scalsum_time) return;
  OutFile f(dir_ + "scalsumtime.unf", "ab");
  f.write(v.data(), v.size() * sizeof(real));
}

FrameDesc OutputWriter::frame_layout(int d) const {
  const FrameFlags& fl = c_.frames[d].flags;
  FrameDesc fd;
  fd.direction = c_.frames[d].direction;
  fd.index = frame_index_[d];
  // passive scalars one by one, or one plane for their sum
  fd.nscal = fl.scalars == 1 ? c_.num_scalars : (fl.sumscalars == 1 && c_.num_scalars > 0 ? 1 : 0);
  fd.sum = fl.scalars != 1;
  fd.temperature = c_.enable_buoyancy && fl.temperature;
  fd.moisture = c_.enable_moisture && fl.moisture;
  fd.nvalues = FrameDesc::values(fd.nscal, fd.temperature, fd.moisture);
  return fd;
}

void OutputWriter::write_frame(int d, long number, const real* data) const {
  const auto& fr = c_.frames[d];
  const GridParams& p = g_.p;
  const int idx = frame_index_[d];
  const std::vector<float> x = fr.direction == 1 ? slice(g_.xPr, idx, idx) : slice(g_.xPr, 1, p.nx);
  const std::vector<float> y = fr.direction == 2 ? slice(g_.yPr, idx, idx) : slice(g_.yPr, 1, p.ny);
  const std::vector<float> z = fr.direction == 3 ? slice(g_.zPr, idx, idx) : slice(g_.zPr, 1, p.nz);
  const std::string path = dir_ + "frame-" + fr.label + "-" + std::to_string(number) + ".vtk";
  VtkFile f(path, x, y, z);
  const auto np = std::size_t(frame_plane_size(d));
  const FrameDesc fd = frame_layout(d);
  std::vector<float> buf(std::size_t(fd.nvalues) * np);
  for (std::size_t t = 0; t < buf.size(); ++t) buf[t] = static_cast<float>(data[t]);
  const auto plane = [&](int k) { return buf.data() + std::size_t(k) * np; };
  if (fr.flags.Pr) f.scalars("p", plane(0), np);
  for (int l = 0; l < fd.nscal; ++l) {
    char name[16] = "scalar";
    if (!fd.sum) std::snprintf(name, sizeof name, "scalar%02d", (l + 1) % 100);
    f.scalars(name, plane(fd.scalar_plane(l)), np);
  }
  if (fd.temperature) f.scalars("temperature", plane(fd.temperature_plane()), np);
  if (fd.moisture) f.scalars("moisture", plane(fd.moisture_plane()), np);
  if (fr.flags.U) f.vectors("u", plane(fd.velocity_plane()), np);
}

void OutputWriter::write_frame_times(int d, const std::vector<double>& times) const {
  const std::string path = dir_ + "frame-" + c_.frames[d].label + "-times.txt";
  OutFile f(path, "w");
  for (std::size_t i = 0; i < times.size(); ++i) f.print("{:8}  {:12.5E}\n", i, times[i]);
}

// Surface time series of ELMM (InitTimeSeries / OutputTimeSeries).
bool OutputWriter::tflux_series() const { return c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.out.tstar; }
bool OutputWriter::mflux_series() const {
  return c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.enable_moisture && c_.out.mstar;
}

void OutputWriter::init_time_series() const {
  const auto create = [&](const char* name) {
    const OutFile created(dir_ + name, "wb");  // empty
  };
  create("times.unf");
  if (c_.num_scalars > 0 && c_.out.scalsum_time) create("scalsumtime.unf");
  if (c_.wallmodeltype > 0 && c_.out.ustar) create("Retau.unf");
  if (tflux_series()) create("tflux.unf");
  // ELMM creates mflux.unf when store%tstar is set (README, quirk 10), even without moisture, but
  // writes it with store%mstar. Every stream that receives samples starts empty, so that a reused
  // output directory keeps none of an earlier run's.
  if (mflux_series() || (c_.wallmodeltype > 0 && c_.enable_buoyancy && c_.out.mstar && c_.out.tstar))
    create("mflux.unf");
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
    OutFile f(path, "ab");
    f.write(v.data(), v.size() * sizeof(real));
  };
  append(dir_ + "times.unf", t);
  if (c_.wallmodeltype > 0 && c_.out.ustar) append(dir_ + "Retau.unf", r);
  // GroundTFlux / GroundMFlux are the constant fluxes of the bottom wall points
  const auto surface = [&](const char* name, real flux) {
    std::vector<real> v;
    for (const auto& smp : samples) {
      v.push_back(flux);
      v.push_back(-flux / smp.ustar_pr);
    }
    append(dir_ + name, v);
  };
  if (tflux_series()) surface("tflux.unf", ground_.tflux);
  if (mflux_series()) surface("mflux.unf", ground_.mflux);
}

}  // namespace elmm
