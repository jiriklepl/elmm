# Core library (everything except main) so tests can link against it.
add_library(elmm_core STATIC
  config/conf_parser.cpp
  config/config.cpp
  init/rng.cpp
  init/stg.cpp
  init/initial_conditions.cpp
  io/vtk.cpp
  io/outputs.cpp
  io/profiles.cpp
  physics/poisson.cpp
  physics/momentum_kernels.cu
  physics/pressure_kernels.cu
  physics/step_kernels.cu
  physics/scalar_kernels.cu
  physics/stats_kernels.cu
  physics/profile_kernels.cu
  solver/simulation.cpp
)
target_include_directories(elmm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(elmm_core PUBLIC elmm_flags CUDA::cudart PRIVATE poisson-solver)
# Host code reproduces ELMM's float arithmetic order (no FMA contraction on the CPU side).
target_compile_options(elmm_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
set_target_properties(elmm_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

add_executable(elmm-gpu main.cpp)
target_link_libraries(elmm-gpu PRIVATE elmm_core cxxopts::cxxopts)
