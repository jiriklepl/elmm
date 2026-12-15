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
  physics/ibm_kernels.cu
  physics/inlet_kernels.cu
  physics/profile_kernels.cu
  geometry/obstacles.cpp
  solver/effective_config.cpp
  solver/forcing.cpp
  solver/output_pipeline.cpp
  solver/rk3_step.cpp
  solver/simulation.cpp
  solver/turbulent_inlet.cpp
)
target_include_directories(elmm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(elmm_core PUBLIC elmm_flags CUDA::cudart PRIVATE poisson-solver)
# Host code reproduces ELMM's float arithmetic order (no FMA contraction on the CPU side).
target_compile_options(elmm_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
set_target_properties(elmm_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

# The only translation unit that includes CGAL (ELMM's cgal_polyhedra.cc is built
# with -frounding-math as CGAL requires); without CGAL a stub rejects OFF obstacles.
if(ELMM_WITH_CGAL)
  add_library(elmm_cgal STATIC geometry/polyhedron_cgal.cpp)
  target_include_directories(elmm_cgal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${cgal_SOURCE_DIR}/include)
  target_link_libraries(elmm_cgal PRIVATE Boost::headers elmm_flags)
  target_compile_options(elmm_cgal PRIVATE -frounding-math -Wno-unused-parameter)
  set_target_properties(elmm_cgal PROPERTIES POSITION_INDEPENDENT_CODE ON)
else()
  add_library(elmm_cgal STATIC geometry/polyhedron_stub.cpp)
  target_include_directories(elmm_cgal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(elmm_cgal PRIVATE elmm_flags)
endif()
find_package(Threads REQUIRED)
target_link_libraries(elmm_core PRIVATE elmm_cgal Threads::Threads)

add_executable(elmm-gpu main.cpp)
target_link_libraries(elmm-gpu PRIVATE elmm_core cxxopts::cxxopts)
