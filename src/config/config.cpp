#include "config/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/conf_parser.hpp"
#include "core/launch_limits.hpp"
#include "core/precision.hpp"

namespace elmm {

namespace {

using conf::downcase;
using conf::FieldReader;
using conf::parse_int;
using conf::parse_logical;
using conf::parse_real;
using conf::split_list;
using conf::TreeField;
using conf::TreeObject;

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("Unsupported configuration: " + what + " (see README.md, 'Supported configuration subset')");
}

std::string path_in(const std::string& dir, const std::string& f) { return dir + "/" + f; }

// A number of the configuration in the working precision. Finite numbers that overflow it,
// or underflow it to zero or a subnormal value (e.g. 1e40 or 1e-44 in single precision), are
// rejected rather than turned into infinities or zeros.
real working(double v) {
  const real r = static_cast<real>(v);
  if (std::isfinite(v) && (!std::isfinite(r) || (v != 0 && !std::isnormal(r))))
    throw std::runtime_error(std::format("the number {} is out of the range of the working precision ({})", v,
                                         sizeof(real) == sizeof(float) ? "single" : "double"));
  return r;
}

real parse_working(const std::string& s) { return working(parse_real(s)); }

// A field whose value must be an object, name=(...); nullptr if absent. ELMM stops on any
// other value (get_object_field_values: "Error, wrong field type"), so this throws.
const TreeObject* object_field(FieldReader& r, const char* name, const std::string& file) {
  const TreeField* f = r.read(name);
  if (!f) return nullptr;
  if (!f->is_object())
    throw std::runtime_error(std::string("the field '") + name + "' of " + r.object().name + "() in " + file +
                             " must be an object: " + name + "=(...)");
  return &f->nested.front();
}

std::array<real, 3> read_vec3(const std::string& v) {
  auto items = split_list(v);
  std::array<real, 3> r{0, 0, 0};
  for (std::size_t i = 0; i < items.size() && i < 3; ++i) r[i] = parse_working(items[i]);
  return r;
}

int side_index(const std::string& s0) {
  const std::string s = downcase(s0);
  if (s.empty()) throw std::runtime_error("empty side name");
  switch (s[0]) {
    case 'w': return West;
    case 'e': return East;
    case 's': return South;
    case 'n': return North;
    case 'b': return Bottom;
    case 't': return Top;
    default: throw std::runtime_error("unknown side '" + s0 + "'");
  }
}

BcType bc_type_from(const std::string& s0) {
  const std::string s = downcase(s0);
  if (s == "periodic") return BcType::Periodic;
  if (s == "noslip") return BcType::Noslip;
  if (s == "freeslip") return BcType::Freeslip;
  if (s == "dirichlet") return BcType::Dirichlet;
  if (s == "neumann") return BcType::Neumann;
  if (s == "turbulent_inlet") return BcType::TurbulentInlet;
  if (s == "from_file") return BcType::InletFromFile;
  if (s == "inlet_no_backflow") return BcType::InletNoBackflow;
  if (s == "outlet_no_backflow") return BcType::OutletNoBackflow;
  throw std::runtime_error("unknown boundary condition type '" + s0 + "'");
}

// ELMM's module variables Uinlet and Uinlet_vec, which get_ic and get_stg_properties set in the
// order of the objects in boundconds.conf. The turbulence generator and InitialConditions'
// dummy time step use the final value (README quirk 3).
struct ModuleUinlet {
  real value = -1;
  std::array<real, 3> vec{0, 0, 0};
};

void read_stg(const TreeObject& o, StgConfig& g, int side, ModuleUinlet& uinlet, const std::string& file) {
  g.enabled = true;
  conf::read_fields(o, file, [&](FieldReader& r) {
    std::string profile = "constant";
    r.read("profile", [&](auto& f) { profile = f.value; });
    // ELMM compares case-sensitively; anything unknown falls back to constant.
    if (profile == "log" || profile == "logarithmic") g.profile = 2;
    else if (profile == "pow" || profile == "power" || profile == "power law" || profile == "power_law") g.profile = 3;
    else if (profile == "file" || profile == "from file" || profile == "from_file") g.profile = 4;
    else g.profile = 1;
    r.read("method", [&](auto& f) {
      const auto m = downcase(f.value);
      if (m != "xc" && m != "xiecastro" && m != "default") unsupported("stg method '" + f.value + "'");
    });
    r.read("u_star", [&](auto& f) { g.u_star = parse_working(f.value); });
    r.read("stress_gradeint", [&](auto& f) { g.stress_gradient = parse_working(f.value); });
    r.read("u_ref", [&](auto& f) { g.U_ref = parse_working(f.value); });
    r.read("z_ref", [&](auto& f) { g.z_ref = parse_working(f.value); });
    r.read("z0", [&](auto& f) { g.z0 = parse_working(f.value); });
    r.read("exponent", [&](auto& f) { g.power_exponent = parse_working(f.value); });
    r.read("T_Lag", [&](auto& f) { g.T_lag = parse_working(f.value); });
    r.read("L_y", [&](auto& f) { g.L_y = parse_working(f.value); });
    r.read("L_z", [&](auto& f) { g.L_z = parse_working(f.value); });
    std::array<real, 6> stress{0, 0, 0, 0, 0, 0};
    r.read("stress", [&](auto& f) {
      auto items = split_list(f.value);
      for (std::size_t i = 0; i < items.size() && i < 6; ++i) stress[i] = parse_working(items[i]);
    });
    real uu = 0, vv = 0, ww = 0, uv = 0, uw = 0, vw = 0;
    r.read("uu", [&](auto& f) { uu = parse_working(f.value); });
    r.read("vv", [&](auto& f) { vv = parse_working(f.value); });
    r.read("ww", [&](auto& f) { ww = parse_working(f.value); });
    r.read("uv", [&](auto& f) { uv = parse_working(f.value); });
    r.read("uw", [&](auto& f) { uw = parse_working(f.value); });
    r.read("vw", [&](auto& f) { vw = parse_working(f.value); });
    if (uu > 0 && vv > 0 && ww > 0) g.stress = {uu, vv, ww, uv, uw, vw};
    else if (stress[0] > 0 && stress[1] > 0 && stress[2] > 0) g.stress = stress;
    else if (g.profile != 4) throw std::runtime_error("stg: Reynolds stress must be given (stress=[...] or uu,vv,ww)");

    std::array<real, 3> u_vec{0, 0, 0};
    r.read("Uinlet", [&](auto& f) { u_vec = read_vec3(f.value); });
    const real un = std::sqrt(u_vec[0] * u_vec[0] + u_vec[1] * u_vec[1] + u_vec[2] * u_vec[2]);
    if (un > 0) {
      // get_stg_properties stops on a second definition (ic() and its stg=(...), or two stg=(...))
      if (uinlet.value > 0) throw std::runtime_error("multiple definitions of Uinlet in " + file + " (ELMM stops)");
      uinlet.vec = u_vec;
      uinlet.value = un;
      if (side <= 0)
        side = std::abs(u_vec[0]) >= std::abs(u_vec[1]) ? (u_vec[0] >= 0 ? West + 1 : East + 1)
                                                        : (u_vec[1] >= 0 ? South + 1 : North + 1);
    } else if (uinlet.value < 0 && g.profile == 1) {
      throw std::runtime_error("stg: the constant profile needs Uinlet, in stg=(...) or ic(...), in " + file +
                               " (ELMM stops)");
    }
    // side uses ELMM numbering 1..6 here (0 = unknown -> +x)
    g.direction = (side == 3 || side == 4) ? 2 : 1;
    // read by ELMM without effect here: stress_type is unused, the inlet plane belongs to the
    // xcdf method and the profile files to profile=file (both rejected). ELMM still converts
    // the numbers and stops on a malformed one.
    r.read("stress_type", [](auto& f) { (void)parse_int(f.value); });
    r.read("inlet_plane_i", [](auto& f) { (void)parse_int(f.value); });
    r.read("inlet_plane_x", [](auto& f) { (void)parse_real(f.value); });
    for (const char* k : {"mean_profile", "turbulence_profile"}) r.ignore(k);
  });
  if (g.T_lag <= 0) throw std::runtime_error("stg: T_Lag must be positive");
  if (g.L_y <= 0 || g.L_z <= 0) throw std::runtime_error("stg: L_y and L_z must be positive");
}

void read_boundconds(Config& c, const std::string& file) {
  for (auto& b : c.btype) b = BcType::None;
  ModuleUinlet uinlet;
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    conf::read_fields(o, file, [&](FieldReader& r) {
      const std::string name = downcase(o.name);
      if (name == "bc") {
        std::vector<int> sides;
        r.read("side", [&](auto& f) { sides.push_back(side_index(f.value)); });
        r.read("sides", [&](auto& f) {
          for (const auto& s : split_list(f.value)) sides.push_back(side_index(s));
        });
        if (sides.empty()) throw std::runtime_error("bc() without side(s) in " + file);
        BcType t = BcType::None;
        r.read("type", [&](auto& f) { t = bc_type_from(f.value); });
        real z0 = 0;
        r.read("z0", [&](auto& f) { z0 = parse_working(f.value); });
        for (const int s : sides) {
          c.btype[s] = t;
          if (z0 > 0) c.z0_side[s] = z0;
        }
        // ELMM reads stg=(...) on every side but uses it only for the turbulent inlet
        if (const auto* stg = object_field(r, "stg", file); stg && t == BcType::TurbulentInlet) {
          if (sides.size() > 1)
            throw std::runtime_error("multiple sides selected for the turbulent inlet boundary condition in " + file);
          read_stg(*stg, c.stg, sides[0] + 1, uinlet, file);  // get_stg_properties
        }
        if (r.read("u")) unsupported("bc(u=...)");
      } else if (name == "ic") {
        std::array<real, 3> u_conf{0, 0, 0};
        r.read("Uinlet", [&](auto& f) { u_conf = read_vec3(f.value); });
        const real un = std::sqrt(u_conf[0] * u_conf[0] + u_conf[1] * u_conf[1] + u_conf[2] * u_conf[2]);
        if (const auto* stg = object_field(r, "stg", file)) {
          int side = 0;  // a side with the turbulent inlet condition, if there is one
          for (int s = West; s <= North; ++s)
            if (side == 0 && c.btype[s] == BcType::TurbulentInlet) side = s + 1;
          if (side == 0 && un > 0) {
            side = std::abs(u_conf[0]) >= std::abs(u_conf[1]) ? 1 : 3;
            if (uinlet.value < 0) uinlet = {.value = un, .vec = u_conf};
          }
          read_stg(*stg, c.stg, side, uinlet, file);
          c.inlet_type = InletType::Turbulent;
          r.ignore("inlet_type");  // get_ic: ignored with stg=(...)
        } else {
          // get_ic: only the magnitude of Uinlet is used by the non-turbulent profiles
          std::string type;
          r.read("inlet_type", [&](auto& f) { type = downcase(f.value); });
          if (type.empty() || type == "constant") c.inlet_type = InletType::Constant;
          else if (type == "zero") c.inlet_type = InletType::Zero;
          else if (type == "shear") c.inlet_type = InletType::Shear;
          else if (type == "parabolic") c.inlet_type = InletType::Parabolic;
          else if (type == "geostrophic") c.inlet_type = InletType::Geostrophic;
          else if (type == "turbulent") unsupported("ic(inlet_type=turbulent) without stg=(...)");
          else if (type == "from_file") unsupported("ic(inlet_type=from_file)");
          else throw std::runtime_error(std::string("unknown inlet_type '").append(type).append("' in ").append(file));
          if (uinlet.value < 0) uinlet = {.value = un, .vec = u_conf};
        }
      } else {
        unsupported("object '" + o.name + "' in boundconds.conf");
      }
    });
  }
  for (int s = 0; s < 6; ++s)
    if (c.btype[s] == BcType::None) throw std::runtime_error("boundary condition missing for a side in " + file);
  // the inlet profiles and the generator read the final value
  c.Uinlet = uinlet.value;
  c.stg.Uinlet = uinlet.value;
  c.stg.Uinlet_vec = uinlet.vec;
}

void read_les(Config& c, const std::string& file) {
  int sgs = -1, filter = -1, wm = -1;
  // ELMM's get_les returns before applying its defaults when the file is missing,
  // leaving all three selectors at -1: wall-model points are then created but
  // their fluxes never computed (uninitialised). Require the file instead.
  if (!conf::file_exists(file))
    unsupported(
        "missing les.conf (ELMM's behaviour without it is undefined; "
        "use subgrid_model(type=none) for a laminar run)");
  {
    for (const TreeObject& o : conf::parse_tree_file(file)) {
      conf::read_fields(o, file, [&](FieldReader& r) {
        const std::string name = downcase(o.name);
        if (name == "subgrid_model") {
          static const char* names[] = {"none", "smagorinsky", "sigma", "vreman", "sigma_stability", "mts", "wale"};
          r.read("type", [&](auto& f) {
            const std::string t = downcase(f.value);
            int model = -1;
            for (int i = 0; i < 7; ++i)
              if (t == names[i]) model = i;
            if (model < 0) throw std::runtime_error("unknown subgrid model '" + f.value + "'");
            sgs = model;
          });
          r.read("model_constant", [&](auto& f) {
            const real cm = parse_working(f.value);
            if (cm > 0 && sgs == 2) c.C_sigma = cm;
            if (cm > 0 && sgs == 1) c.C_smagorinsky = cm;
            if (cm > 0 && sgs == 3) c.C_vreman = cm;
            if (cm > 0 && sgs == 5) c.C_mts = cm;
            if (cm > 0 && sgs == 6) c.C_wale = cm;
            // sgs == 4: get_les stores it in C_sigma, which sigma_stability does not use (it keeps
            // 1.04; README quirk 21)
          });
        } else if (name == "filter" || name == "wall_model") {
          // NOTE: ELMM (initial.f90, get_les) dispatches *both* filter() and
          // wall_model() objects to get_filter, so wall_model(type=default) enables
          // the explicit filter and the wall model type keeps its default. We
          // reproduce this to stay bit-compatible with the reference (README quirk 1).
          r.read("type", [&](auto& f) {
            const std::string t = downcase(f.value);
            if (t == "none") filter = 0;
            else if (t == "default") filter = 1;
            else throw std::runtime_error("unknown filter/wall model type '" + f.value + "'");
          });
        } else {
          throw std::runtime_error("unknown object '" + o.name + "' in " + file);
        }
      });
    }
  }
  if (sgs == -1) sgs = 0;
  if (filter == -1) filter = 0;
  if (wm == -1) wm = sgs > 0 ? 1 : 0;
  c.sgs = static_cast<SgsModel>(sgs);
  c.filtertype = filter;
  c.wallmodeltype = wm;
}

// clock_time_limit (get_time_stepping): a number followed by the unit s, m, h, d or w
double parse_clock_time(const std::string& value) {
  const std::string v = downcase(conf::trim(value));
  if (v.empty()) return std::numeric_limits<double>::infinity();  // ELMM: no limit
  double unit = 0;
  switch (v.back()) {
    case 's': unit = 1; break;
    case 'm': unit = 60; break;
    case 'h': unit = 3600; break;
    case 'd': unit = 86400; break;
    case 'w': unit = 604800; break;
    default: throw std::runtime_error("time_stepping: clock_time_limit requires units: s, m, h, d or w");
  }
  const double x = parse_real(v.substr(0, v.size() - 1));
  if (x < 0) throw std::runtime_error("time_stepping: clock_time_limit must not be negative");
  return x * unit;
}

void read_time_stepping(Config& c, const std::string& file) {
  auto& t = c.ts;
  bool constant = false;
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    if (o.name != "time_stepping") continue;
    conf::read_fields(o, file, [&](FieldReader& r) {
      r.read("max_number_of_time_steps", [&](auto& f) { t.max_steps = parse_int(f.value); });
      r.read("variable_time_steps", [&](auto& f) { t.variable = parse_logical(f.value); });
      r.read("constant_time_steps", [&](auto& f) { constant = parse_logical(f.value); });
      r.read("dt", [&](auto& f) { t.dt_constant = parse_working(f.value); });
      r.read("dt_max", [&](auto& f) { t.dt_max = parse_working(f.value); });
      r.read("dt_min", [&](auto& f) { t.dt_min = parse_working(f.value); });
      r.read("CFL", [&](auto& f) { t.CFL = parse_working(f.value); });
      r.read("CFL_max", [&](auto& f) { t.CFL_max = parse_working(f.value); });
      r.read("start_time", [&](auto& f) { t.start_time = parse_working(f.value); });
      r.read("end_time", [&](auto& f) { t.end_time = parse_working(f.value); });
      r.read("U_scaling", [&](auto& f) { t.U_scaling = read_vec3(f.value); });
      r.read("U_max", [&](auto& f) { t.U_max = read_vec3(f.value); });
      r.read("U_min", [&](auto& f) { t.U_min = read_vec3(f.value); });
      r.read("clock_time_limit", [&](auto& f) { t.clock_time_limit = parse_clock_time(f.value); });
      r.read("check_period", [&](auto& f) { t.check_period = parse_int(f.value); });
      // ELMM sets both itself for constant time steps (not supported) and does not use them with variable ones
      for (const char* k : {"enable_U_scaling", "enable_CFL_check"})
        r.read(k, [](auto& f) { (void)parse_logical(f.value); });
    });
  }
  if (t.check_period < 1) throw std::runtime_error("time_stepping: check_period must be positive");
  // initial.f90 get_time_stepping/init
  if (t.dt_constant > 0) constant = true;
  if (constant) t.variable = false;
  if (t.variable) {
    for (int i = 0; i < 3; ++i) {
      t.U_max[i] = std::abs(t.U_max[i]);
      t.U_min[i] = std::abs(t.U_min[i]);
    }
    // ELMM requires U_max also when dt_min is given, although its message says otherwise
    if (std::max({t.U_max[0], t.U_max[1], t.U_max[2]}) <= 0)
      throw std::runtime_error("time_stepping: U_max must have a nonzero component (ELMM requires it)");
    if (t.dt_max <= 0 && std::max({t.U_min[0], t.U_min[1], t.U_min[2]}) <= 0)
      throw std::runtime_error("time_stepping: dt_max or U_min must be set");
    if (t.CFL <= 0) throw std::runtime_error("time_stepping: CFL must be positive");
    // dt_min and dt_max, unless given, follow from the grid: EffectiveConfig::derive
  } else {
    for (auto& u : t.U_scaling) u = std::abs(u);
    if (t.dt_constant <= 0 && std::max({t.U_scaling[0], t.U_scaling[1], t.U_scaling[2]}) > 0) {
      if (t.CFL <= 0) throw std::runtime_error("time_stepping: CFL must be positive with U_scaling");
      const real dx = c.lx / real(c.nx), dy = c.ly / real(c.ny), dz = c.lz / real(c.nz);
      t.dt_constant = t.CFL / (t.U_scaling[0] / dx + t.U_scaling[1] / dy + t.U_scaling[2] / dz);
    } else if (t.dt_constant <= 0) {
      throw std::runtime_error("time_stepping: dt or U_scaling must be positive");
    }
    t.enable_CFL_check = t.CFL_max > 0;
  }
}

void read_frames(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  FrameFlags flags;  // like ELMM, flags carry over between consecutive domains (README quirk 5)
  int ivtk = 0;
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    const std::string name = downcase(o.name);
    if (name != "vtk_frame_domain") {
      unsupported("frame object '" + o.name + "'");
    }
    FrameDomainConfig d;
    ++ivtk;
    real interval = 0;
    std::string direction;
    int dimension = 0;
    conf::read_fields(o, file, [&](FieldReader& r) {
      r.read("label", [&](auto& f) { d.label = f.value; });
      r.read("direction", [&](auto& f) { direction = f.value; });
      r.read("dimension", [&](auto& f) { dimension = int(parse_int(f.value)); });
      r.read("position", [&](auto& f) { d.position = parse_working(f.value); });
      r.read("start", [&](auto& f) { d.start = parse_working(f.value); });
      r.read("end", [&](auto& f) { d.end = parse_working(f.value); });
      r.read("n", [&](auto& f) { d.nframes = parse_int(f.value); });
      r.read("interval", [&](auto& f) { interval = parse_working(f.value); });
      if (r.read("bbox")) unsupported("vtk_frame_domain bbox");
      r.ignore("distributed");  // parallel I/O only
      if (const auto* fl = object_field(r, "flags", file)) {
        conf::read_fields(*fl, file, [&](FieldReader& fr) {
          fr.read("U", [&](auto& f) { flags.U = int(parse_int(f.value)); });
          fr.read("Pr", [&](auto& f) { flags.Pr = int(parse_int(f.value)); });
          fr.read("vorticity", [&](auto& f) { flags.vorticity = int(parse_int(f.value)); });
          fr.read("lambda2", [&](auto& f) { flags.lambda2 = int(parse_int(f.value)); });
          fr.read("temperature", [&](auto& f) { flags.temperature = int(parse_int(f.value)); });
          fr.read("moisture", [&](auto& f) { flags.moisture = int(parse_int(f.value)); });
          fr.read("scalars", [&](auto& f) { flags.scalars = int(parse_int(f.value)); });
          fr.read("sumscalars", [&](auto& f) { flags.sumscalars = int(parse_int(f.value)); });
          fr.ignore("liquid_water");  // nothing to save without liquid water
          for (const char* k : {"temperature_flux", "moisture_flux", "scalar_flux"})
            fr.read(k, [&](auto& f) {
              if (parse_int(f.value) != 0) unsupported(std::string("frame flag ") + k);
            });
        });
      }
    });
    if (flags.vorticity || flags.lambda2) unsupported("vorticity/lambda2 frames");
    d.flags = flags;
    if (d.label.empty()) d.label = std::string(1, char('a' + ivtk - 1));
    if (d.label.find('/') != std::string::npos)
      throw std::runtime_error("vtk_frame_domain: the label '" + d.label +
                               "' is part of file names and must not contain '/'");
    if (dimension == 0) dimension = 2;
    if (dimension != 2) unsupported("3D vtk_frame_domain");
    d.dimension = dimension;
    const std::string dl = downcase(direction);
    if (!dl.empty() && dl[0] == 'x') d.direction = 1;
    else if (!dl.empty() && dl[0] == 'y') d.direction = 2;
    else if (!dl.empty() && dl[0] == 'z') d.direction = 3;
    else if (!dl.empty()) d.direction = int(parse_int(dl));
    else throw std::runtime_error("vtk_frame_domain: direction required for 2D frames");
    if (d.direction < 1 || d.direction > 3)
      throw std::runtime_error("vtk_frame_domain: direction must be x, y, z or 1, 2, 3");
    if (d.nframes == 0 && interval > 0) {
      d.nframes = long((d.end - d.start) / interval) + 1;  // in the working precision, as ELMM
      d.end = d.start + interval * real(d.nframes - 1);
    }
    // TFrameDomain InDomain: a plane outside the domain is not saved at all (README quirk 26)
    const real lo = d.direction == 1 ? c.x0 : (d.direction == 2 ? c.y0 : c.z0);
    const real hi = lo + (d.direction == 1 ? c.lx : (d.direction == 2 ? c.ly : c.lz));
    if (!(d.position >= lo && d.position <= hi)) {
      std::printf(" frame domain '%s' lies outside the domain, it is not saved\n", d.label.c_str());
      continue;
    }
    c.frames.push_back(d);
  }
  // the label names a domain's files (frame-<label>-<n>.vtk, frame-<label>-times.txt)
  for (std::size_t i = 0; i < c.frames.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (c.frames[i].label == c.frames[j].label)
        throw std::runtime_error("vtk_frame_domain: two frame domains have the label '" + c.frames[i].label +
                                 "', which names their output files, in " + file);
}

void read_output(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  conf::NamelistReader nml(conf::parse_namelist_file(file, "output"));
  const auto get = [&](const char* key, int& dst) {
    nml.read(key, [&](const std::string& v) { dst = int(parse_int(v)); });
  };
  get("store%u", c.out.U);
  get("store%v", c.out.V);
  get("store%w", c.out.W);
  get("store%out", c.out.out);
  get("store%avg", c.out.avg);
  get("store%out_u", c.out.out_U);
  get("store%out_pr", c.out.out_Pr);
  get("store%out_prtype", c.out.out_Prtype);
  get("store%out_viscosity", c.out.out_viscosity);
  get("store%out_divergence", c.out.out_divergence);
  get("store%avg_u", c.out.avg_U);
  get("store%avg_pr", c.out.avg_Pr);
  get("store%avg_prtype", c.out.avg_Prtype);
  get("store%avg_uu_prime", c.out.avg_UU_prime);
  get("store%ustar", c.out.ustar);
  get("store%tstar", c.out.tstar);
  get("store%mstar", c.out.mstar);
  get("store%out_temperature", c.out.out_temperature);
  get("store%out_moisture", c.out.out_moisture);
  get("store%avg_temperature", c.out.avg_temperature);
  get("store%avg_moisture", c.out.avg_moisture);
  get("store%scalars", c.out.scalars);
  get("store%scalars_avg", c.out.scalars_avg);
  get("store%scalars_variance", c.out.scalars_variance);
  get("store%avg_flux_scalar", c.out.avg_flux_scalar);
  get("store%scalsum_time", c.out.scalsum_time);
  // switches of outputs that are not ported: accepted only when off
  for (const char* key : {"store%scalars_max", "store%scalars_intermitency", "store%avg_flux_scalar_sgs",
                          "store%scaltotsum_time", "store%avg_vorticity", "store%out_vorticity", "store%out_lambda2",
                          "store%deposition", "store%tke", "store%dissip", "store%probes_fluxes", "store%u_interp",
                          "store%v_interp", "store%w_interp", "store%delta_time"}) {
    int v = 0;
    get(key, v);
    if (v != 0) unsupported(std::string(key) + " = " + std::to_string(v));
  }
  // used only by store%scalars_intermitency, which is rejected
  nml.read("store%scalars_intermitency_threshold", [](const std::string& v) { (void)parse_real(v); });
  // display%... only selects what ELMM prints to the terminal
  for (const char* key : {"display%delta", "display%ustar", "display%tstar", "display%mstar"})
    nml.read(key, [](const std::string& v) { (void)parse_int(v); });
  // the namelist holds the members of ELMM's store and display (outputs.f90), and ELMM stops
  // reading output.conf at any other name (read_namelist_output)
  if (const auto unread = nml.unread(); !unread.empty())
    throw std::runtime_error("'" + unread.front() + "' in " + file +
                             " is not a member of ELMM's namelist &output (store%..., display%...)");
  // OutputScalarStats writes the variance only into scalars_avg.vtk, which needs the mean
  if (c.out.scalars_variance && !c.out.scalars_avg) {
    std::fprintf(stderr, "Warning: store%%scalars_variance is ignored without store%%scalars_avg (as in ELMM).\n");
    c.out.scalars_variance = 0;
  }
  // AllocateOutputs: the separate fluctuation files need the mean velocity
  if (c.out.avg_U == 0 && c.out.avg_UU_prime > 1) c.out.avg_U = 1;
}

void read_scalar_sides(conf::GetFile& g, ScalarFieldConfig& sc);

// obstacles.conf (get_obstacles)
void read_obstacles(Config& c, const std::string& dir, const std::string& file) {
  if (!conf::file_exists(file)) return;
  const auto objs = conf::parse_tree_file(file);
  if (objs.empty()) throw std::runtime_error("Error, no content in " + file);
  for (const TreeObject& o : objs) {
    conf::read_fields(o, file, [&](FieldReader& r) {
      const std::string n = downcase(o.name);
      if (n == "obstacles_bbox") {
        // init_bbox: only values that differ from the "unset" sentinels are taken
        const char* keys[6] = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
        for (int s = 0; s < 6; ++s) r.read(keys[s], [&](auto& f) { c.obstacles_bbox[s] = parse_working(f.value); });
      } else if (n == "obstacle_file") {
        ObstacleConfig ob;
        r.read("file", [&](auto& f) { ob.file = f.value; });
        if (ob.file.empty()) throw std::runtime_error("Error interpretting obstacle_file fields in " + file);
        if (ob.file[0] != '/') ob.file = path_in(dir, ob.file);  // ELMM opens it from the case directory
        if (!conf::file_exists(ob.file))
          throw std::runtime_error("Error, file " + ob.file +
                                   " does not exist when interpretting obstacle_file fields in " + file);
        c.obstacles.push_back(ob);
      } else if (n == "plane") {
        unsupported("plane obstacles in obstacles.conf");
      } else {
        throw std::runtime_error("Error, unknown object type '" + o.name + "' in file '" + file + "'.");
      }
    });
  }
}

// scalars.conf (ReadConfiguration): passive scalars and their boundary conditions.
void read_passive_scalars(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  conf::GetFile g(file);
  c.num_scalars = int(g.next_int());
  const long deposition = g.next_int(), settling = g.next_int();
  (void)g.next_int();   // partdistrib: particle categories, used only by deposition and settling
  (void)g.next_real();  // totalscalsource: used only by the legacy point sources
  (void)g.next_int();   // scalsourcetype: selects whether particle properties follow
  if (c.num_scalars > 0 && deposition != 0) unsupported("scalar deposition (scalars.conf)");
  if (c.num_scalars > 0 && settling != 0) unsupported("gravitational settling of scalars (scalars.conf)");
  read_scalar_sides(g, c.passive);
  c.passive.enabled = c.num_scalars > 0;
  c.num_scalars = std::max(c.num_scalars, 0);
  // the outputs name the scalars with two digits, scalar01..scalar99 (ELMM's I2.2)
  if (c.num_scalars > 99) unsupported("more than 99 passive scalars");
}

// area_sources.conf (get_area_sources): read only when there are scalars. ELMM compares the
// field names here without regard to case, unlike the other tree-structured files, so this
// reader matches them itself instead of through a FieldReader.
void read_area_sources(Config& c, const std::string& file) {
  if (c.num_scalars == 0 || !conf::file_exists(file)) return;
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    if (downcase(o.name) != "area_source")
      throw std::runtime_error("Unknown object type " + downcase(o.name) + " in " + file);
    if (o.fields.empty()) throw std::runtime_error("No fields in the AreaSource object in " + file);
    AreaSourceConfig a;
    bool shape = false;
    for (const TreeField& f : o.fields) {
      const std::string n = downcase(f.name);
      if (n == "scalar_number") {
        a.scalar = int(parse_int(f.value));
      } else if (n == "flux") {
        a.flux = parse_working(f.value);
      } else if (n == "geometric_shape") {
        if (!f.is_object()) throw std::runtime_error("Invalid geometric shape for area source in " + file);
        const TreeObject& s = f.nested[0];
        if (downcase(s.name) != "circle")
          throw std::runtime_error("Invalid geometric shape for area source in " + file +
                                   " (supported variants: Circle), received: " + s.name);
        for (const TreeField& sf : s.fields) {
          const std::string sn = downcase(sf.name);
          if (sn == "xc") a.xc = parse_working(sf.value);
          else if (sn == "yc") a.yc = parse_working(sf.value);
          else if (sn == "r") a.r = parse_working(sf.value);
          else throw std::runtime_error("unknown field '" + sf.name + "' in " + s.name + "() in " + file);
        }
        shape = true;
      } else {
        throw std::runtime_error("unknown field '" + f.name + "' in " + o.name + "() in " + file);
      }
    }
    if (!shape) throw std::runtime_error("area_source without geometric_shape in " + file);
    if (a.scalar < 1 || a.scalar > c.num_scalars)
      throw std::runtime_error("area_source scalar_number out of range in " + file);
    c.area_sources.push_back(a);
  }
}

// thermal.conf / moisture.conf share one layout after their leading parameters.
void read_scalar_sides(conf::GetFile& g, ScalarFieldConfig& sc) {
  for (int s = 0; s < 6; ++s) sc.btype[s] = int(g.next_int());
  for (int s = 0; s < 6; ++s) sc.side[s] = working(g.next_real());
}

// temp_profile.conf / moist_profile.conf
void read_scalar_profile(const std::string& file, ScalarProfileConfig& p) {
  if (!conf::file_exists(file)) return;  // ELMM: no randomisation, no sections
  conf::GetFile g(file);
  p.randomize = g.next_logical();
  p.randomize_top = working(g.next_real());
  p.randomize_amplitude = working(g.next_real());
  const long n = std::max(0L, g.next_int());
  for (long i = 0; i < n; ++i) {
    ScalarProfileSection s;
    s.top = working(g.next_real());
    s.jump = working(g.next_real());
    s.gradient = working(g.next_real());
    p.sections.push_back(s);
  }
}

// pressure_gradient_profile.conf / geostrophic_wind_profile.conf (get_pressure_gradient,
// get_geostrophic_wind): rows of three reals up to the first line that does not hold them.
// An absent file is no table; ELMM stops on a present file without such a row.
std::vector<std::array<real, 3>> read_three_columns(const std::string& file) {
  std::vector<std::array<real, 3>> rows;
  if (!conf::file_exists(file)) return rows;
  std::ifstream f(file);
  if (!f) throw std::runtime_error("cannot open " + file);
  const auto row = [](std::string line, std::array<real, 3>& r) {
    for (char& ch : line)
      if (ch == ',') ch = ' ';
    std::istringstream is(line);
    std::string a, b, d;
    if (!(is >> a >> b >> d)) return false;
    double v[3] = {};
    try {
      v[0] = parse_real(a);
      v[1] = parse_real(b);
      v[2] = parse_real(d);
    } catch (const std::exception&) {
      return false;
    }
    r = {working(v[0]), working(v[1]), working(v[2])};  // a number out of range is an error, not the end
    return true;
  };
  std::string line;
  long n = 0;
  bool ended = false;
  for (std::array<real, 3> r{}; std::getline(f, line);) {
    ++n;
    if (!row(line, r)) {
      ended = true;
      break;
    }
    rows.push_back(r);
  }
  if (rows.empty()) throw std::runtime_error(file + ": no rows of three numbers (ELMM stops: profile empty)");
  if (ended) {  // like ELMM, ignore the rest, but say so if anything follows
    const long end = n;
    bool more = !conf::trim(line).empty();
    while (!more && std::getline(f, line)) more = !conf::trim(line).empty();
    if (more)
      std::fprintf(stderr, "Warning: %s: line %ld does not hold three numbers; the table ends above it (as in ELMM)\n",
                   file.c_str(), end);
  }
  return rows;
}

// cmd.conf: the first line holds namelist-style assignments (the ELMM command line).
void read_cmd(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  std::ifstream f(file);
  std::string line;
  std::getline(f, line);
  static const std::regex assign(R"(([A-Za-z_][A-Za-z_0-9%]*)\s*=\s*("[^"]*"|'[^']*'|[^,\s]+))");
  for (auto it = std::sregex_iterator(line.begin(), line.end(), assign); it != std::sregex_iterator(); ++it) {
    const std::string key = downcase((*it)[1].str()), value = (*it)[2].str();
    if (key == "enable_top_sponge" || key == "enable_top_sponge_scalar") {
      // Accepted without effect: ELMM's top sponge acts above top_sponge_bottom,
      // which no configuration file can set (it stays at huge()).
      (void)parse_logical(value);
    } else if (key == "windangle") {
      c.windangle = parse_working(value);
    } else if (key == "tilesize" || key == "debugparam" || key == "debuglevel") {
      // no effect on the results
    } else if (key == "discretization_order") {
      c.discretization_order = int(parse_int(value));
    } else if (key == "explicit_diffusion" || key == "explicit_scalar_diffusion") {
      if (!parse_logical(value)) unsupported("implicit diffusion (" + key + "=F)");
    } else if (key == "enable_liquid" || key == "enable_correct_divergence_scalar" || key == "enable_fixed_flow_rate" ||
               key == "set_u_bulk" || key == "enable_in_sponge_x" || key == "enable_out_sponge_x" ||
               key == "enable_out_sponge_y") {
      if (parse_logical(value)) unsupported("cmd.conf option " + key);
    } else {
      unsupported("cmd.conf option " + key);
    }
  }
}

void read_pressure_solution(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    if (downcase(o.name) != "pressure_solution") continue;
    conf::read_fields(o, file, [&](FieldReader& r) {
      r.read("bottom_pressure", [&](auto& f) { c.bottom_pressure = parse_working(f.value); });
      static const char* side_names[6] = {"west", "east", "south", "north", "bottom", "top"};
      for (int s = 0; s < 6; ++s)
        r.read(std::string("correct_mass_flux_") + side_names[s],
               [&](auto& f) { c.correct_mass_flux[std::size_t(s)] = parse_logical(f.value); });
      r.read("correct_mass_flux", [&](auto& f) {
        const auto items = split_list(f.value);
        for (std::size_t s = 0; s < items.size() && s < 6; ++s) c.correct_mass_flux[s] = parse_logical(items[s]);
      });
      // the checks and reports only print
      for (const char* k : {"check_divergence", "check_mass_flux", "report_mass_flux", "report_total_mass_flux"})
        r.read(k, [](auto& f) { (void)parse_logical(f.value); });
    });
  }
}

void read_profiles(Config& c, const std::string& file) {
  if (!conf::file_exists(file)) return;
  auto& p = c.profiles;
  // get_profiles: "end" is a number or the word "end". ELMM reads profiles.conf
  // before time_stepping.conf, so "end" takes the still unset (zero) end time (README quirk 9).
  const auto end_time = [&](FieldReader& r, real& end) {
    const auto* f = r.read("end");
    if (!f) throw std::runtime_error("profiles.conf: " + r.object().name + "() needs end=");
    end = downcase(f->value) == "end" ? real(0) : parse_working(f->value);
  };
  for (const TreeObject& o : conf::parse_tree_file(file)) {
    const std::string name = downcase(o.name);
    if (name != "average_profiles" && name != "instantaneous_profiles" && name != "running_average_profiles")
      continue;  // ELMM only looks the three objects up by name
    conf::read_fields(o, file, [&](FieldReader& r) {
      if (name == "average_profiles") {
        r.read("start", [&](auto& f) { p.average_start = parse_working(f.value); });
        end_time(r, p.average_end);
      } else if (name == "instantaneous_profiles") {
        r.read("start", [&](auto& f) { p.instant_start = parse_working(f.value); });
        r.read("interval", [&](auto& f) { p.instant_interval = parse_working(f.value); });
        end_time(r, p.instant_end);
      } else if (name == "running_average_profiles") {
        r.read("start", [&](auto& f) { p.running_start = parse_working(f.value); });
        r.read("interval", [&](auto& f) { p.running_interval = parse_working(f.value); });
        end_time(r, p.running_end);
      }
    });
    p.enabled = true;
  }
}
}  // namespace

Config Config::load(const std::string& dir) {
  Config c;
  c.case_dir = dir;

  for (const char* f :
       {"forcing.conf", "probes.conf", "stagframes.conf", "inlet.conf", "line_sources.conf", "point_sources.conf",
        "buoyant_scalars.conf", "scalar_removal_zones.conf", "xgrid.txt", "ygrid.txt", "zgrid.txt"})
    if (conf::file_exists(path_in(dir, f))) unsupported(std::string("presence of ") + f);

  read_cmd(c, path_in(dir, "cmd.conf"));

  {  // main.conf
    conf::GetFile g(path_in(dir, "main.conf"));
    c.advection_method = int(g.next_int());
    c.limiter_type = int(g.next_int());
    c.limiter_parameter = working(g.next_real());
    (void)g.next_int();  // masssourc: forced to 1 by ELMM (no effect without immersed boundaries)
    c.steady = int(g.next_int());
    c.task_type = int(g.next_int());
    c.initcondsfromfile = int(g.next_int());
    c.timeavg1 = working(g.next_real());
    c.timeavg2 = working(g.next_real());
    // ELMM divides by timeavg2 - timeavg1 (NaN averages for an empty window)
    if (c.timeavg2 > 0 && c.timeavg2 == c.timeavg1)
      throw std::runtime_error("main.conf: the averaging window is empty (end time = start time)");
    c.Re = working(g.next_real());
  }
  c.molecular_viscosity = c.Re > 0 ? real(1) / c.Re : real(0);

  {  // grid.conf
    conf::GetFile g(path_in(dir, "grid.conf"));
    if (g.next_logical() || g.next_logical() || g.next_logical()) unsupported("grids read from files");
    c.x0 = working(g.next_real());
    c.y0 = working(g.next_real());
    c.z0 = working(g.next_real());
    c.lx = working(g.next_real());
    c.ly = working(g.next_real());
    c.lz = working(g.next_real());
    long n[3];
    for (long& v : n) v = g.next_int();
    for (const long a : n)
      if (a < 1 || a > (1L << 20)) throw std::runtime_error("grid.conf: cell count out of range");
    c.nx = int(n[0]);
    c.ny = int(n[1]);
    c.nz = int(n[2]);
    if (!(c.lx > 0 && c.ly > 0 && c.lz > 0)) throw std::runtime_error("grid.conf: the domain size must be positive");
    for (const real d : {c.lx / real(c.nx), c.ly / real(c.ny), c.lz / real(c.nz)})
      if (!std::isnormal(d))
        throw std::runtime_error("grid.conf: a cell size is zero or subnormal in the working precision");
    if (!std::isfinite(c.x0 + c.lx) || !std::isfinite(c.y0 + c.ly) || !std::isfinite(c.z0 + c.lz))
      throw std::runtime_error("grid.conf: the domain reaches beyond the range of the working precision");
  }

  if (conf::file_exists(path_in(dir, "large_scale.conf"))) {
    conf::GetFile g(path_in(dir, "large_scale.conf"));
    c.coriolis = working(g.next_real());
    c.pr_gradient_x = working(g.next_real());
    c.pr_gradient_y = working(g.next_real());
    c.subsidence_gradient = working(g.next_real());
  }

  read_les(c, path_in(dir, "les.conf"));
  read_boundconds(c, path_in(dir, "boundconds.conf"));

  if (conf::file_exists(path_in(dir, "thermal.conf"))) {
    conf::GetFile g(path_in(dir, "thermal.conf"));
    c.enable_buoyancy = g.next_logical();
    c.Prandtl = working(g.next_real());
    c.grav_acc = working(g.next_real());
    c.temperature_ref = working(g.next_real());
    read_scalar_sides(g, c.temperature);
    if (c.enable_buoyancy && !(c.temperature_ref > 0))
      throw std::runtime_error("thermal.conf: the reference temperature must be positive (buoyancy divides by it)");
  }
  c.temperature.enabled = c.enable_buoyancy;
  if (c.enable_buoyancy) read_scalar_profile(path_in(dir, "temp_profile.conf"), c.temperature.profile);
  else c.temperature.btype.fill(0);

  if (conf::file_exists(path_in(dir, "moisture.conf"))) {
    conf::GetFile g(path_in(dir, "moisture.conf"));
    c.enable_moisture = g.next_logical();
    c.moisture_ref = working(g.next_real());
    read_scalar_sides(g, c.moisture);
  }
  c.moisture.enabled = c.enable_moisture;
  if (c.enable_moisture) read_scalar_profile(path_in(dir, "moist_profile.conf"), c.moisture.profile);
  else c.moisture.btype.fill(0);
  c.molecular_diffusivity = c.molecular_viscosity / c.Prandtl;

  read_obstacles(c, dir, path_in(dir, "obstacles.conf"));
  read_passive_scalars(c, path_in(dir, "scalars.conf"));
  read_area_sources(c, path_in(dir, "area_sources.conf"));

  read_time_stepping(c, path_in(dir, "time_stepping.conf"));
  read_frames(c, path_in(dir, "frames.conf"));
  read_output(c, path_in(dir, "output.conf"));
  if (c.num_scalars < 1) c.out.scalars = c.out.scalars_avg = c.out.scalsum_time = 0;
  read_pressure_solution(c, path_in(dir, "pressure_solution.conf"));
  read_profiles(c, path_in(dir, "profiles.conf"));
  c.pr_gradient_profile = read_three_columns(path_in(dir, "pressure_gradient_profile.conf"));
  c.geostrophic_profile = read_three_columns(path_in(dir, "geostrophic_wind_profile.conf"));

  // ---- validation of the supported subset ---------------------------------
  if (c.discretization_order != 2) unsupported("discretization_order != 2");
  if (c.advection_method != 0 && c.advection_method != 2 && c.advection_method != 4 && c.advection_method != 5 &&
      c.advection_method != 6)
    unsupported("advection_method other than 0, 2, 4, 5 or 6");
  if (c.steady != 0) unsupported("steady simulations");
  if (c.task_type != 0) unsupported("task_type != 0");
  if (c.initcondsfromfile != 0) unsupported("initial conditions from files");
  // SGS_Sigma_stability sets the scalar diffusivity with a subgrid Prandtl number that it only
  // initialises with buoyancy and profiles
  if (c.sgs == SgsModel::SigmaStability && c.has_scalars() && !(c.enable_buoyancy && c.profiles.enabled))
    unsupported(
        "subgrid_model(type=sigma_stability) with scalars but without buoyancy and profiles "
        "(ELMM's scalar diffusivity is undefined there)");
  if (c.subsidence_gradient != 0) unsupported("subsidence");
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const BcType a = c.btype[2 * axis], b = c.btype[2 * axis + 1];
    const auto wall = [](BcType t) { return t == BcType::Noslip || t == BcType::Freeslip; };
    if (a == BcType::Periodic && b == BcType::Periodic) continue;
    if ((a == BcType::Periodic) != (b == BcType::Periodic))
      throw std::runtime_error("Both boundary conditions of a direction must be periodic or not periodic.");
    // the one open pair: a turbulent inlet in the west and a Neumann outflow in the east
    if (axis == 0 && a == BcType::TurbulentInlet && b == BcType::Neumann) continue;
    if (!wall(a) || !wall(b))
      unsupported(
          "boundary conditions other than periodic, noslip, freeslip, and turbulent_inlet (west) with "
          "neumann (east)");
  }
  if (c.btype[West] == BcType::TurbulentInlet) {
    c.inlet_type = InletType::Turbulent;  // initial.f90: Btype(We)==BC_TURBULENT_INLET sets the inlet type
    if (!c.stg.enabled) throw std::runtime_error("The turbulent inlet needs stg=(...) in its bc() or in ic().");
    if (c.stg.direction != 1) unsupported("a turbulence generator that does not point in +x with the turbulent inlet");
    if (c.filtertype != 0) unsupported("the explicit filter with a turbulent inlet");
  }
  for (int s = 0; s < 6; ++s) {
    // get_pressure_solution: no correction on no-slip and periodic sides. On a free-slip side
    // it does nothing (no normal velocity, so the net flux it spreads is zero).
    if (c.btype[s] == BcType::Noslip || c.btype[s] == BcType::Periodic || c.btype[s] == BcType::Freeslip)
      c.correct_mass_flux[std::size_t(s)] = false;
    if (c.correct_mass_flux[std::size_t(s)] && s > East)
      unsupported("pressure_solution(correct_mass_flux) on the south, north, bottom or top side");
  }
  {  // PoisFFT (and its port) has no solver for these two combinations; ELMM stops there as well
    const bool px = c.btype[West] == BcType::Periodic, py = c.btype[South] == BcType::Periodic,
               pz = c.btype[Bottom] == BcType::Periodic;
    if (!px && py && !pz) unsupported("walls in x and z with periodic y (no Poisson solver for it, as in ELMM)");
    if (!px && !py && pz) unsupported("walls in x and y with periodic z (no Poisson solver for it, as in ELMM)");
  }
  // the profiles are only ported for walls in z
  if ((c.btype[West] != BcType::Periodic || c.btype[South] != BcType::Periodic) && c.profiles.enabled)
    unsupported("vertical profiles with walls in x or y");
  // ELMM stops with this message at the first smooth wall-model point (ComputeViscsWM,
  // ComputeUVWFluxesWM): on any no-slip side without roughness, and on every obstacle (their
  // surfaces are smooth).
  if (c.wallmodeltype > 0 && c.molecular_viscosity <= 0) {
    for (int s = West; s <= Top; ++s)
      if (c.btype[s] == BcType::Noslip && c.z0_side[s] <= 0)
        throw std::runtime_error("The wall model requires positive viscosity or roughness length.");
    if (!c.obstacles.empty())
      throw std::runtime_error(
          "The wall model requires positive viscosity or roughness length (obstacle surfaces "
          "are smooth).");
  }
  if (c.has_scalars() && !(c.Prandtl > 0))
    throw std::runtime_error("thermal.conf: the Prandtl number must be positive");
  if (c.stg.enabled && c.stg.profile == 4) unsupported("profiles of the turbulence generator read from files");
  if (c.geostrophic_profile.size() > 1 && c.pr_gradient_profile.size() > 1)
    unsupported("both pressure_gradient_profile.conf and geostrophic_wind_profile.conf with profiles");
  if (c.inlet_type == InletType::Geostrophic && c.geostrophic_profile.size() < 2)
    unsupported("ic(inlet_type=geostrophic) without a geostrophic_wind_profile.conf of at least two rows");
  if (!c.ts.variable) unsupported("constant time steps");
  if (c.enable_moisture && !c.enable_buoyancy) unsupported("moisture without buoyancy (thermal.conf)");
  for (const ScalarFieldConfig* sc : {&c.temperature, &c.moisture, &c.passive}) {
    if (!sc->enabled) continue;
    const char* what = sc == &c.temperature ? "temperature" : (sc == &c.moisture ? "moisture" : "passive scalars");
    for (int s = West; s <= North; ++s)
      if (sc->btype[s] < 0 || sc->btype[s] > int(BcType::ConstFlux))
        unsupported(std::string(what) + " boundary type " + std::to_string(sc->btype[s]) + " in x or y");
    // CommonBase updates the northern constant-flux ghost cell from its own old value (README quirk 13)
    if (sc->btype[North] == int(BcType::ConstFlux))
      unsupported(std::string(what) +
                  " constant-flux condition on the northern side (ELMM's ghost-cell update "
                  "there depends on the previous ghost value)");
    // ... and its zero-gradient mirror there loops over i = -1..ny+2 instead of nx+2 (README quirk 25)
    if (const int t = sc->btype[North]; c.nx != c.ny && (t < int(BcType::Periodic) || t > int(BcType::ConstFlux)))
      unsupported(std::string(what) +
                  " zero-gradient (mirror) condition on the northern side with nx /= ny (ELMM's "
                  "ghost-cell loop there has the wrong index range; type 5 with a zero gradient "
                  "is equivalent)");
    if (c.btype[Bottom] == BcType::Periodic)
      unsupported(std::string(what) + " with periodic z boundaries (ELMM's ghost-cell copies are inconsistent there)");
    for (int s = Bottom; s <= Top; ++s) {
      if (sc->btype[s] == int(BcType::Periodic)) unsupported(std::string(what) + " periodic in z between walls");
      if (sc->btype[s] == 9) unsupported(std::string(what) + " automatic-flux boundary");
      // On no-slip sides the wall model takes over flux and Dirichlet conditions.
      if (c.btype[s] == BcType::Noslip && c.wallmodeltype > 0 && sc->btype[s] == int(BcType::Dirichlet))
        unsupported(std::string(what) +
                    " Dirichlet condition on a wall with the wall model (prescribed surface values)");
    }
  }
  if (c.num_scalars > 0 && c.profiles.enabled) unsupported("vertical profiles (profiles.conf) with passive scalars");
  if (!c.obstacles.empty()) {
    // the profiles' solid-cell masks are not ported
    if (c.profiles.enabled) unsupported("vertical profiles with obstacles");
    if (c.filtertype != 0) unsupported("the explicit filter with obstacles");
  }
  // OutputAvgFluxes reads Scalar_avg and U_avg, which ELMM allocates only when they are stored
  if (c.num_scalars > 0 && c.averaging() && c.out.avg_flux_scalar && (!c.out.scalars_avg || c.out.avg_U == 0))
    unsupported("store%avg_flux_scalar without store%scalars_avg and store%avg_U");
  if (c.nx < 8 || c.ny < 8 || c.nz < 8) unsupported("grids smaller than 8 cells in any direction");
  // CUDA launches at most 65535 blocks along y and z (core/launch_limits.hpp)
  if (c.ny > kMaxNy) unsupported(std::format("more than {} cells in y", kMaxNy));
  if (c.nz > kMaxNz) unsupported(std::format("more than {} cells in z", kMaxNz));
  return c;
}

void Config::print_summary() const {
  static const char* bcn[] = {"none", "noslip",          "freeslip",  "periodic", "dirichlet", "neumann",
                              "?",    "turbulent_inlet", "from_file", "?",        "inlet_nb",  "outlet_nb"};
  static const char* sides[] = {"W", "E", "S", "N", "B", "T"};
  std::printf(" Re= %g  nu= %g\n", double(Re), double(molecular_viscosity));
  std::printf(" grid %d x %d x %d, origin (%g, %g, %g), size (%g, %g, %g)\n", nx, ny, nz, double(x0), double(y0),
              double(z0), double(lx), double(ly), double(lz));
  std::printf(" dxmin %g dymin %g dzmin %g\n", double(lx / nx), double(ly / ny), double(lz / nz));
  std::printf(" Coriolis_parameter= %g  pr_gradient_x= %g  pr_gradient_y= %g\n", double(coriolis),
              double(pr_gradient_x), double(pr_gradient_y));
  std::printf(" Boundaries:");
  for (int s = 0; s < 6; ++s) std::printf(" %s %s", sides[s], bcn[int(btype[s])]);
  std::printf("\n subgrid model %d, filter %d, wall model %d, advection %d, discretization order %d\n", int(sgs),
              filtertype, wallmodeltype, advection_method, discretization_order);
}

}  // namespace elmm
