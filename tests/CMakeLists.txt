add_executable(elmm_tests
  test_parsers.cpp
  test_config.cpp
  test_rng.cpp
  test_kernels.cu
  test_simulation.cpp
  test_outputs.cpp
)
target_link_libraries(elmm_tests PRIVATE elmm_core Catch2::Catch2WithMain)
target_compile_definitions(elmm_tests PRIVATE ELMM_CASES_DIR="${PROJECT_SOURCE_DIR}/cases")
if(ELMM_WITH_CGAL)
  target_compile_definitions(elmm_tests PRIVATE ELMM_WITH_CGAL=1)
endif()

include(Catch)
catch_discover_tests(elmm_tests)
