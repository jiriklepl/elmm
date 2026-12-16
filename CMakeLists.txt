cmake_minimum_required(VERSION 4.0)  # poisson-solver requires 4.0
# Targets: 86 = RTX 3060 Ti (development), 120 = RTX PRO 6000 Blackwell (production).
# Must be set before project(), which otherwise picks the compiler default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;120" CACHE STRING "CUDA architectures")
endif()

project(elmm_gpu VERSION 0.1 LANGUAGES CXX CUDA)

# ----------------------------------------------------------------------------
# Global options
# ----------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ELMM_DOUBLE_PRECISION "Use double precision (default: single, as the ELMM release build)" OFF)
option(ELMM_BUILD_TESTS "Build unit tests (Catch2)" ON)
option(ELMM_LINEINFO "Add -lineinfo to CUDA code (profiling)" ON)
option(ELMM_FAST_MATH "Compile CUDA code with --use_fast_math (FTZ, approximate div/sqrt/transcendentals)" OFF)
option(ELMM_WITH_CGAL "Polyhedral obstacles from OFF files (obstacles.conf), using CGAL as ELMM does" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

# ----------------------------------------------------------------------------
# Dependencies
# ----------------------------------------------------------------------------
include(FetchContent)

# Dependencies are pinned by commit (tags can move).
FetchContent_Declare(cxxopts
  GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
  GIT_TAG 44380e5a44706ab7347f400698c703eb2a196202)  # v3.3.1

# GPU Poisson solver (port of PoisFFT). A local checkout can be used with
#   -DFETCHCONTENT_SOURCE_DIR_POISSON_SOLVER=/path/to/poisson-solver
FetchContent_Declare(poisson_solver
  GIT_REPOSITORY https://github.com/jiriklepl/poisson-solver.git
  GIT_TAG 110b0c6703337dafa3dfa49d1f9190adc602d64c)

set(POISSON_SOLVER_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(POISSON_SOLVER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(POISSON_SOLVER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(POISSON_SOLVER_USE_MPI OFF CACHE BOOL "" FORCE)
set(POISSON_SOLVER_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(cxxopts poisson_solver)

# CGAL (header-only) for the geometry queries of polyhedral obstacles, as in ELMM's
# cgal_polyhedra.cc. A local copy can be used with -DFETCHCONTENT_SOURCE_DIR_CGAL=<dir>.
if(ELMM_WITH_CGAL)
  find_package(Boost REQUIRED)
  FetchContent_Declare(cgal
    URL https://github.com/CGAL/cgal/releases/download/v6.0.1/CGAL-6.0.1-library.tar.xz
    URL_HASH SHA256=c752737f91d1af71fa96038f0e37945ce82a5f1fffb6200172cfcdd77755a356
    SOURCE_SUBDIR do-not-configure)  # headers only
  FetchContent_MakeAvailable(cgal)
endif()

if(ELMM_BUILD_TESTS)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG fa43b77429ba76c462b1898d6cd2f2d7a9416b14)  # v3.7.1
  FetchContent_MakeAvailable(Catch2)
endif()

# ----------------------------------------------------------------------------
# Common compile settings
# ----------------------------------------------------------------------------
add_library(elmm_flags INTERFACE)
target_compile_options(elmm_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda -Xcompiler=-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${ELMM_LINEINFO}>>:-lineinfo>)
if(ELMM_DOUBLE_PRECISION)
  target_compile_definitions(elmm_flags INTERFACE ELMM_DOUBLE_PRECISION=1)
endif()
if(ELMM_FAST_MATH)
  target_compile_options(elmm_flags INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
endif()

add_subdirectory(src)

# tools/golden.py preloads it into elmm-gpu to count the nodes of the CUDA graphs
add_library(elmm_graph_nodes SHARED tools/graph_nodes.cpp)
target_link_libraries(elmm_graph_nodes PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(elmm_graph_nodes PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
if(ELMM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
