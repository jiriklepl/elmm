// elmm-gpu: GPU (CUDA) reimplementation of the ELMM LES model.
//
// Usage:  elmm-gpu [--case DIR] [--output DIR] [options]
// The case directory holds ELMM configuration files (main.conf, grid.conf, ...).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cxxopts.hpp>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <utility>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "geometry/obstacles.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"
#include "solver/simulation.hpp"

int main(int argc, char** argv) {
  try {
    cxxopts::Options options("elmm-gpu", "GPU reimplementation of the ELMM large-eddy simulation model");
    // clang-format off
    options.add_options()
      ("c,case", "case directory with ELMM *.conf files", cxxopts::value<std::string>()->default_value("."))
      ("o,output", "output directory (default: <case>/output/)", cxxopts::value<std::string>())
      ("b,batch", "time steps per host synchronisation", cxxopts::value<int>()->default_value("64"))
      ("max-steps", "override the maximum number of time steps", cxxopts::value<long>())
      ("end-time", "override the end time", cxxopts::value<double>())
      ("rng-threads", "emulate the random streams of an ELMM run with this many OpenMP threads",
         cxxopts::value<int>()->default_value("1"))
      ("stg-dt", "time step of the initial turbulence generator and the one InitialConditions leaves: "
                 "'aliased' (ELMM/gfortran) or 'dtmin' (README, ELMM quirk 3)",
         cxxopts::value<std::string>()->default_value("aliased"))
      ("no-graphs", "launch kernels individually instead of CUDA graphs")
      ("no-output", "do not write output files")
      ("profile", "time every kernel on the device and print a table (slows the time loop down)")
      ("dump-obstacles", "debugging: write the immersed-boundary stencils and wall-model points to FILE and exit",
         cxxopts::value<std::string>())
      ("q,quiet", "do not print per-step lines")
      ("d,device", "CUDA device index", cxxopts::value<int>()->default_value("0"))
      ("h,help", "print help");
    // clang-format on

    const auto args = options.parse(argc, argv);
    if (args.contains("help")) {
      std::puts(options.help().c_str());
      return 0;
    }
    elmm::cuda_check(cudaSetDevice(args["device"].as<int>()));
    {
      cudaDeviceProp prop{};
      elmm::cuda_check(cudaGetDeviceProperties(&prop, args["device"].as<int>()));
      std::printf(" Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    }

    const std::string case_dir = args["case"].as<std::string>();
    elmm::RunOptions opt;
    opt.output_dir = args.contains("output") ? args["output"].as<std::string>()
                                             : (std::filesystem::path(case_dir) / "output").string() + "/";
    opt.batch = args["batch"].as<int>();
    if (opt.batch < 1) throw std::runtime_error("--batch must be at least 1");
    if (args.contains("max-steps")) {
      opt.max_steps = args["max-steps"].as<long>();
      if (opt.max_steps < 0) throw std::runtime_error("--max-steps must not be negative");
    }
    if (args.contains("end-time")) {
      opt.end_time = args["end-time"].as<double>();
      if (!std::isfinite(opt.end_time) || opt.end_time < 0)
        throw std::runtime_error("--end-time must be a non-negative number");
    }
    opt.rng_threads = args["rng-threads"].as<int>();
    if (opt.rng_threads < 1) throw std::runtime_error("--rng-threads must be at least 1");
    const std::string stg_dt = args["stg-dt"].as<std::string>();
    if (stg_dt != "aliased" && stg_dt != "dtmin") throw std::runtime_error("--stg-dt must be 'aliased' or 'dtmin'");
    opt.stg_dt_aliased = stg_dt == "aliased";
    opt.use_graphs = !args.contains("no-graphs");
    opt.write_outputs = !args.contains("no-output");
    opt.profile = args.contains("profile");
    opt.quiet = args.contains("quiet");

    std::printf(" Reading parameters...\n");
    elmm::Config cfg = elmm::Config::load(case_dir);
    if (args.contains("dump-obstacles")) {
      // a debugging aid, also for cases the solver rejects: the obstacle set-up of the parsed
      // case, with the wall-model points of the domain walls
      cfg.print_summary();
      elmm::dump_obstacles(elmm::build_obstacles(cfg, elmm::HostGrid::make(cfg)),
                           args["dump-obstacles"].as<std::string>());
      return 0;
    }
    elmm::EffectiveConfig effective = elmm::EffectiveConfig::derive(std::move(cfg), opt);
    effective.print_summary();

    elmm::Simulation sim(std::move(effective), opt);
    std::printf(" Setting up initial conditions...\n");
    sim.initialize();
    std::printf(" Computing...\n");
    sim.run();
    std::printf(" Saving results...\n");
    sim.finalize();
    const auto& s = sim.stats();
    std::printf(" Initialization wall clock time: %.2f s\n", s.init_seconds);
    std::printf(" Total wall clock time for time steps: %.6f s (%ld steps, %.1f us/step)\n", s.wall_seconds, s.steps,
                s.steps ? 1e6 * s.wall_seconds / double(s.steps) : 0.0);
    sim.print_profile();
    return s.status == elmm::kDiverged ? 2 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "Error: unknown exception\n");
    return 1;
  }
}
