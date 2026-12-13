# lokinfer megakernels (docs/megakernels/): hand-written persistent decode kernels, built only with
# -DLOKINFER_BUILD_MEGAKERNELS=ON. An OBJECT library: every object links into the consumer, so the kernels' static
# registrations (registerKernel at load time) survive (a static library would drop them as unreferenced).
set(LOKINFER_MK_METALLIB ${PROJECT_BINARY_DIR}/megakernels.metallib PARENT_SCOPE)
set(_lk_mk_metallib ${PROJECT_BINARY_DIR}/megakernels.metallib)
loki_add_metallib(lokinfer_megakernels_metallib OUTPUT ${_lk_mk_metallib}
  SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke/mk_smoke.metal ${CMAKE_CURRENT_SOURCE_DIR}/llama3_1b/mk_llama3_1b.metal)

add_library(lokinfer_megakernels OBJECT
  common/mk_pipeline.cpp
  smoke/mk_smoke.cpp
  llama3_1b/mk_llama3_1b.cpp)
target_link_libraries(lokinfer_megakernels PUBLIC lokinfer_runtime)
target_compile_options(lokinfer_megakernels PRIVATE ${LOKI_CORE_FLAGS})
add_dependencies(lokinfer_megakernels lokinfer_megakernels_metallib)

# Catch2 checks, added to lokinfer_unit_tests and LokiHost by the top-level CMakeLists
set(LOKINFER_MK_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mk_unit.cpp PARENT_SCOPE)
