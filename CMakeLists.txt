cmake_minimum_required(VERSION 3.28)
# The release version lives in VERSION (pyproject.toml repeats it: checked below); git tags are v<VERSION>.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" LOKINFER_VERSION LIMIT_COUNT 1)
# re-run configure when VERSION changes (a bump left lokinfer.__version__ stale in incremental builds, 2026-11-14)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
project(lokinfer VERSION ${LOKINFER_VERSION} LANGUAGES C CXX OBJCXX)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _lk_pyproject)
if(NOT _lk_pyproject MATCHES "\nversion = \"${LOKINFER_VERSION}\"")
  message(FATAL_ERROR "pyproject.toml version differs from VERSION (${LOKINFER_VERSION})")
endif()
set(CMAKE_OBJCXX_STANDARD 20)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 27.0)
endif()

option(LOKINFER_BUILD_TESTS "Build unit tests" ON)
option(LOKINFER_BUILD_BENCH "Build kernel benchmarks" OFF)
option(LOKINFER_BUILD_PYTHON "Build the nanobind extension" OFF)
# Hand-written persistent decode megakernels (megakernels/, docs/megakernels/): experimental, off by default. ON links
# them into the Python module and LokiHost and builds megakernels.metallib next to lokinfer.metallib.
option(LOKINFER_BUILD_MEGAKERNELS "Build the experimental megakernels (megakernels/)" OFF)
# lokinfer's own dev targets: tools, bench library, the iOS test host (LokiHost). Off when lokinfer is a dependency
# (FetchContent / add_subdirectory): a consumer builds only the libraries and lokinfer.metallib.
option(LOKINFER_BUILD_DEV_TOOLS "Build tools, bench lib and the iOS test host" ${PROJECT_IS_TOP_LEVEL})
# Optional layers an embedding app may not need (each on by default): the text pipeline (LLM chat / generation), the
# speech front end (speech-to-text, needs text) and the remote server (needs text). Kokoro alone needs none of them.
option(LOKINFER_BUILD_TEXT "Build lokinfer_text (text LLM pipeline)" ON)
option(LOKINFER_BUILD_SPEECH "Build lokinfer_speech (speech-to-text; needs LOKINFER_BUILD_TEXT)" ON)
option(LOKINFER_BUILD_REMOTE "Build lokinfer_remote (remote device server; needs LOKINFER_BUILD_TEXT and LOKINFER_BUILD_SPEECH)" ON)
foreach(_lk_need SPEECH REMOTE)
  if(LOKINFER_BUILD_${_lk_need} AND NOT LOKINFER_BUILD_TEXT)
    message(FATAL_ERROR "LOKINFER_BUILD_${_lk_need}=ON needs LOKINFER_BUILD_TEXT=ON")
  endif()
endforeach()
if((LOKINFER_BUILD_DEV_TOOLS OR LOKINFER_BUILD_PYTHON) AND NOT (LOKINFER_BUILD_TEXT AND LOKINFER_BUILD_SPEECH AND LOKINFER_BUILD_REMOTE))
  message(FATAL_ERROR "LOKINFER_BUILD_DEV_TOOLS / LOKINFER_BUILD_PYTHON need LOKINFER_BUILD_TEXT, _SPEECH and _REMOTE")
endif()

include(cmake/Deps.cmake)
include(cmake/LokiMetal.cmake)

# Core libraries are exception-free (design-decisions.md); only the Python
# binding layer uses exceptions.
set(LOKI_CORE_FLAGS -Wall -Wextra -fno-exceptions)

add_library(lokinfer_ir STATIC
  src/ir/binary.cpp
  src/ir/dim.cpp
  src/ir/ir.cpp
  src/ir/text.cpp
  src/ir/types.cpp
  src/ir/verify.cpp
  src/ir/verify_devices.cpp
)
target_include_directories(lokinfer_ir PUBLIC include)
target_compile_definitions(lokinfer_ir PUBLIC LOKINFER_VERSION="${PROJECT_VERSION}")  # visible to every consumer
target_compile_options(lokinfer_ir PRIVATE ${LOKI_CORE_FLAGS})

add_library(lokinfer_compiler STATIC
  src/compiler/analysis.cpp
  src/compiler/bufferize.cpp
  src/compiler/dce.cpp
  src/compiler/hoist_init.cpp
  src/compiler/internalize.cpp
  src/compiler/memplan.cpp
  src/compiler/passes.cpp
  src/compiler/plan_memory.cpp
)
target_link_libraries(lokinfer_compiler PUBLIC lokinfer_ir)
target_compile_options(lokinfer_compiler PRIVATE ${LOKI_CORE_FLAGS})

# Kernel metallib (one per platform). LOKINFER_MODELS: "all", or the models an embedding app runs (e.g. "kokoro"):
# the metallib then holds only their kernels (models/kernels.cmake), 1.8 MB instead of 28 MB for Kokoro alone. A
# kernel left out fails with a clear error naming LOKINFER_MODELS, never a fallback.
set(LOKINFER_MODELS "all" CACHE STRING "Models whose GPU kernels the metallib holds: all, or a list (e.g. kokoro)")
include(models/kernels.cmake)
set(_lk_all_kernels elementwise gemm transpose kokoro_lc kokoro_tok vision gemm_steel winograd f16_basic
    f16_fused f16_tensor f16_gemm_own f16_attn_own gemma4_basic gemma4moe_basic qwen38_basic qwen38_opt wav2vec2_basic wav2vec2_opt mn5_basic mn5_opt)
if(LOKINFER_MODELS STREQUAL "all")
  set(_lk_kernels ${_lk_all_kernels})
else()
  set(_lk_kernels)
  foreach(m IN LISTS LOKINFER_MODELS)
    if(NOT DEFINED LOKINFER_KERNELS_${m})
      message(FATAL_ERROR "LOKINFER_MODELS: no kernel list for '${m}' in models/kernels.cmake (use all, or add one)")
    endif()
    list(APPEND _lk_kernels ${LOKINFER_KERNELS_${m}})
  endforeach()
  list(REMOVE_DUPLICATES _lk_kernels)
  message(STATUS "lokinfer: LOKINFER_MODELS=${LOKINFER_MODELS}, kernels: ${_lk_kernels}")
endif()
list(TRANSFORM _lk_kernels PREPEND kernels/gpu/)
list(TRANSFORM _lk_kernels APPEND .metal)
if(NOT LOKINFER_MODELS STREQUAL "all")
  # One empty marker kernel per selected model: the runtime reads them to name LOKINFER_MODELS in a missing-kernel error.
  set(_lk_marker "// Generated (CMakeLists.txt): the models this metallib was built for.\n#include <metal_stdlib>\n")
  foreach(m IN LISTS LOKINFER_MODELS)
    string(APPEND _lk_marker "kernel void lk_build_model_${m}() {}\n")
  endforeach()
  file(CONFIGURE OUTPUT ${PROJECT_BINARY_DIR}/lokinfer_models.metal CONTENT "${_lk_marker}")
  list(APPEND _lk_kernels ${PROJECT_BINARY_DIR}/lokinfer_models.metal)
endif()
set(LOKINFER_METALLIB ${PROJECT_BINARY_DIR}/lokinfer.metallib)
loki_add_metallib(lokinfer_metallib OUTPUT ${LOKINFER_METALLIB} SOURCES ${_lk_kernels})

add_library(lokinfer_runtime STATIC
  src/runtime/executable.cpp
  src/runtime/options.cpp
  src/runtime/tune_rule.cpp
  src/runtime/gpu.cpp
  src/runtime/gpu_replay.cpp
  src/runtime/registry.cpp
  src/runtime/bake_init.cpp
  src/runtime/thread_pool.cpp
  kernels/cpu/elementwise.cpp
  kernels/cpu/gemm.cpp
  kernels/cpu/kokoro_conv.cpp
  kernels/cpu/kokoro_conv_fused.cpp
  kernels/cpu/kokoro_lstm.cpp
  kernels/cpu/kokoro_misc.cpp
  kernels/cpu/kokoro_norm.cpp
  kernels/cpu/kokoro_signal.cpp
  kernels/cpu/sme2_conv.cpp
  kernels/cpu/sme2_gemm.cpp
  kernels/cpu/conv2d.cpp
  kernels/cpu/decode.cpp
  kernels/cpu/f16_basic.cpp
  kernels/cpu/f16_fused.cpp
  kernels/cpu/f16_sme2.cpp
  kernels/gpu/dispatch.cpp
  kernels/gpu/kokoro_lc.cpp
  kernels/gpu/mps.mm
  kernels/gpu/transformer_gpu.cpp
  kernels/gpu/winograd.cpp
  kernels/gpu/f16_gpu.cpp
  kernels/gpu/gemma4_gpu.cpp
  kernels/gpu/gemma4moe_gpu.cpp
  kernels/gpu/qwen38_gpu.cpp
  kernels/gpu/wav2vec2_gpu.cpp
  kernels/gpu/mn5_gpu.cpp
)
set_source_files_properties(kernels/gpu/mps.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
# SME2 streaming kernels (A19 / M4+; runtime-checked). No +sve: non-streaming SVE doesn't exist on Apple CPUs.
set_source_files_properties(kernels/cpu/sme2_conv.cpp kernels/cpu/sme2_gemm.cpp kernels/cpu/f16_sme2.cpp PROPERTIES COMPILE_OPTIONS -march=armv8.6-a+sme2)
target_link_libraries(lokinfer_runtime PUBLIC lokinfer_compiler metal_cpp "-framework Accelerate" "-framework MetalPerformanceShaders")
target_compile_options(lokinfer_runtime PRIVATE ${LOKI_CORE_FLAGS})
target_compile_definitions(lokinfer_runtime PRIVATE LOKINFER_DEFAULT_METALLIB="${LOKINFER_METALLIB}")
add_dependencies(lokinfer_runtime lokinfer_metallib)

if(LOKINFER_BUILD_SPEECH)
# Phase 3 model package (models/qwen3_asr/package, written by models/qwen3_asr/export.py), embedded so the
# speech-to-text binary can rebuild a model folder from the Hugging Face checkpoint on its own (F7).
set(LOKINFER_QWEN3ASR_PACKAGE_FILES package.json encoder.gpu.skel generate.gpu.skel decode.gpu.skel prefill_tok.gpu.skel encoder.cpu.skel generate.cpu.skel enc_pos.f16 chat_template.jinja e2e_options.json)
set(LOKINFER_QWEN3ASR_PACKAGE_DEPS "")
foreach(f ${LOKINFER_QWEN3ASR_PACKAGE_FILES})
  list(APPEND LOKINFER_QWEN3ASR_PACKAGE_DEPS ${PROJECT_SOURCE_DIR}/models/qwen3_asr/package/${f})
endforeach()
string(REPLACE ";" "\\;" _pkg_files_arg "${LOKINFER_QWEN3ASR_PACKAGE_FILES}")
add_custom_command(
  OUTPUT ${PROJECT_BINARY_DIR}/qwen3asr_package.cpp
  COMMAND ${CMAKE_COMMAND} -DDIR=${PROJECT_SOURCE_DIR}/models/qwen3_asr/package "-DFILES=${_pkg_files_arg}"
          -DOUT=${PROJECT_BINARY_DIR}/qwen3asr_package.cpp -DNAME=qwen3asrPackageFile
          -P ${PROJECT_SOURCE_DIR}/cmake/embed_files.cmake
  DEPENDS ${LOKINFER_QWEN3ASR_PACKAGE_DEPS} ${PROJECT_SOURCE_DIR}/cmake/embed_files.cmake
  COMMENT "Embedding the Qwen3-ASR model package")
endif()

if(LOKINFER_BUILD_TEXT)
# Text layer (the E2E text pipeline: docs/impl-notes/llama3-e2e-plan.md): tokens <-> text, chat templates, generation.
add_library(lokinfer_text STATIC
  src/text/json.cpp
  src/text/tokenizer.cpp
  src/text/tokenizer_encode.cpp
  src/text/tokenizer_convert.cpp
  src/text/jinja.cpp
  src/text/jinja_parse.cpp
  src/text/jinja_eval.cpp
  src/text/pipeline.cpp
  src/text/runners/moe_stream.cpp
  src/text/sampler.cpp
  src/text/stop.cpp
  src/text/reasoning.cpp
  src/text/output_parser.cpp
  src/text/options.cpp
  src/text/postprocess.cpp
  # media input (S2-S3, docs/impl-notes/qwen3-asr-e2e-plan.md): the audio front end the pipeline runs for audio models
  src/audio/wav.cpp
  src/audio/decode.cpp
  src/audio/resample.cpp
  src/audio/mel.cpp
  src/audio/spec.cpp
  src/audio/split.cpp
)
target_include_directories(lokinfer_text PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(lokinfer_text PUBLIC lokinfer_runtime "-framework Accelerate" "-framework AudioToolbox" "-framework CoreFoundation")
target_compile_options(lokinfer_text PRIVATE ${LOKI_CORE_FLAGS})
# lokinfer-server's core (docs/impl-notes/lokinfer-server-s2.md): OpenAI mapping, the engine scheduler (slots, queue,
# cancellation) and the mock model; the HTTP shell is tools/lokinfer_server.cpp.
add_library(lokinfer_server_core STATIC
  src/server/openai.cpp
  src/server/engine.cpp
  src/server/mock.cpp
  src/server/text_engine.cpp
)
target_include_directories(lokinfer_server_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(lokinfer_server_core PUBLIC lokinfer_text)
target_compile_options(lokinfer_server_core PRIVATE ${LOKI_CORE_FLAGS})
endif()

if(LOKINFER_BUILD_SPEECH)
# Speech front end (phase 3: docs/impl-notes/phase3-plan.md): audio -> features -> text (uses the text layer).
add_library(lokinfer_speech STATIC
  src/speech/speech_to_text.cpp
  src/speech/wav2vec2.cpp
  src/speech/streaming.cpp
  src/speech/model_store.cpp
  src/speech/download.mm
  ${PROJECT_BINARY_DIR}/qwen3asr_package.cpp
)
target_include_directories(lokinfer_speech PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(lokinfer_speech PUBLIC lokinfer_text lokinfer_runtime "-framework Accelerate" "-framework CoreFoundation" "-framework Foundation")
set_source_files_properties(src/speech/download.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_compile_options(lokinfer_speech PRIVATE ${LOKI_CORE_FLAGS})
# C API for apps (Swift: apps/voice-dictation through a SwiftPM C target; docs/voice-dictation.md).
add_library(lokinfer_capi STATIC src/capi/stt_c.cpp)
target_include_directories(lokinfer_capi PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(lokinfer_capi PUBLIC lokinfer_speech)
target_compile_options(lokinfer_capi PRIVATE ${LOKI_CORE_FLAGS})
endif()

if(LOKINFER_BUILD_MEGAKERNELS)
  add_subdirectory(megakernels)
endif()

if(LOKINFER_BUILD_PYTHON)
  find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
  if(NOT COMMAND nanobind_add_module)
    include(${nanobind_SOURCE_DIR}/cmake/nanobind-config.cmake)
  endif()
  nanobind_add_module(_lokinfer NB_STATIC python/ext/module.cpp python/ext/text.cpp python/ext/text_template.cpp python/ext/speech.cpp)
  target_link_libraries(_lokinfer PRIVATE lokinfer_runtime lokinfer_text lokinfer_speech)
  install(TARGETS _lokinfer LIBRARY DESTINATION lokinfer)
  install(FILES ${LOKINFER_METALLIB} DESTINATION lokinfer)
  if(LOKINFER_BUILD_MEGAKERNELS)
    target_link_libraries(_lokinfer PRIVATE lokinfer_megakernels)
    install(FILES ${LOKINFER_MK_METALLIB} DESTINATION lokinfer)
  endif()
endif()

if(LOKINFER_BUILD_REMOTE)
add_library(lokinfer_remote STATIC src/remote/server.cpp)
target_link_libraries(lokinfer_remote PUBLIC lokinfer_speech lokinfer_text lokinfer_runtime)
target_compile_options(lokinfer_remote PRIVATE ${LOKI_CORE_FLAGS})
endif()

if(NOT LOKINFER_BUILD_DEV_TOOLS)
  return()  # a dependency: libraries + lokinfer.metallib only (unit tests need the dev targets too)
endif()

# M2 conv-proof benchmarks shared by the Mac CLI and the iOS host (`--bench conv`).
set(LOKINFER_BENCH_METALLIB ${PROJECT_BINARY_DIR}/bench.metallib)
loki_add_metallib(lokinfer_bench_metallib OUTPUT ${LOKINFER_BENCH_METALLIB}
  SOURCES bench/kernels/conv1d_gpu.metal)
add_library(lokinfer_bench_lib STATIC bench/kernels/conv_bench.cpp bench/kernels/amx_bench.cpp)
target_link_libraries(lokinfer_bench_lib PUBLIC lokinfer_runtime)
add_dependencies(lokinfer_bench_lib lokinfer_bench_metallib)

set(LOKINFER_SERVER_TEST_SOURCES
  tests/unit/test_text_output_parser.cpp
  tests/unit/test_server_openai.cpp
  tests/unit/test_server_engine.cpp
)
set(LOKINFER_UNIT_TEST_SOURCES
  tests/unit/test_binary.cpp
  tests/unit/test_compiler.cpp
  tests/unit/test_dim.cpp
  tests/unit/test_remote_fuzz.cpp
  tests/unit/test_runtime.cpp
  tests/unit/test_sme2_conv.cpp
  tests/unit/test_sme2_gemm.cpp
  tests/unit/test_text.cpp
  tests/unit/test_text_jinja.cpp
  tests/unit/test_text_reasoning.cpp
  tests/unit/test_text_kv_ring.cpp
  ${LOKINFER_SERVER_TEST_SOURCES}
  tests/unit/test_audio.cpp
  tests/unit/test_speech.cpp
  tests/unit/test_capi_stt.cpp
)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
  # iOS: only the test host app (Catch2 suite + remote executor), signed by
  # the Xcode generator. See docs/impl-notes/research-infra.md §4.
  # Signing: -D values, else $LOKINFER_TEAM / $LOKINFER_BUNDLE_ID, else the git-ignored lokinfer.local.json
  # (ios_team_id / ios_bundle_id; template lokinfer.local.example.json).
  set(_lk_team "$ENV{LOKINFER_TEAM}")
  set(_lk_bundle "$ENV{LOKINFER_BUNDLE_ID}")
  if(EXISTS "${PROJECT_SOURCE_DIR}/lokinfer.local.json")
    file(READ "${PROJECT_SOURCE_DIR}/lokinfer.local.json" _lk_local)
    if(NOT _lk_team)
      string(JSON _lk_team ERROR_VARIABLE _lk_err GET "${_lk_local}" ios_team_id)
    endif()
    if(NOT _lk_bundle)
      string(JSON _lk_bundle ERROR_VARIABLE _lk_err GET "${_lk_local}" ios_bundle_id)
    endif()
  endif()
  if(NOT _lk_bundle OR _lk_bundle MATCHES "-NOTFOUND$")
    set(_lk_bundle "com.example.lokinfer.testhost")
  endif()
  if(_lk_team MATCHES "-NOTFOUND$")
    set(_lk_team "")
  endif()
  set(LOKINFER_TEAM "${_lk_team}" CACHE STRING "Apple development team (lokinfer.local.json ios_team_id)")
  set(LOKINFER_HOST_BUNDLE_ID "${_lk_bundle}" CACHE STRING "LokiHost bundle id (lokinfer.local.json ios_bundle_id)")
  if(NOT LOKINFER_TEAM)
    message(WARNING "LOKINFER_TEAM is not set: LokiHost can't be signed (set ios_team_id in lokinfer.local.json)")
  endif()
  set_source_files_properties(${LOKINFER_METALLIB} ${LOKINFER_BENCH_METALLIB} PROPERTIES GENERATED TRUE
    MACOSX_PACKAGE_LOCATION Resources)
  add_executable(LokiHost MACOSX_BUNDLE ios/TestHost/main.mm ios/TestHost/build_id.mm bench/kernels/persistent_probe.mm bench/kernels/mk_ladder_probe.mm bench/kernels/launch_probe.mm bench/kernels/stream_probe.mm ${LOKINFER_UNIT_TEST_SOURCES} ${LOKINFER_METALLIB}
    ${LOKINFER_BENCH_METALLIB})
  add_dependencies(LokiHost lokinfer_metallib lokinfer_bench_metallib)
  target_link_libraries(LokiHost PRIVATE lokinfer_remote lokinfer_capi lokinfer_speech lokinfer_bench_lib Catch2::Catch2 "-framework UIKit")
  target_compile_options(LokiHost PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  if(LOKINFER_BUILD_MEGAKERNELS)  # the megakernel ops + megakernels.metallib in Resources (next to lokinfer.metallib)
    set_source_files_properties(${LOKINFER_MK_METALLIB} PROPERTIES GENERATED TRUE MACOSX_PACKAGE_LOCATION Resources)
    target_sources(LokiHost PRIVATE ${LOKINFER_MK_METALLIB})
    add_dependencies(LokiHost lokinfer_megakernels_metallib)
    target_sources(LokiHost PRIVATE ${LOKINFER_MK_TEST_SOURCES})
    target_link_libraries(LokiHost PRIVATE lokinfer_megakernels)
  endif()
  set_target_properties(LokiHost PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST ${PROJECT_SOURCE_DIR}/ios/TestHost/Info.plist.in
    MACOSX_BUNDLE_GUI_IDENTIFIER ${LOKINFER_HOST_BUNDLE_ID}
    MACOSX_BUNDLE_BUNDLE_NAME LokiHost
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER ${LOKINFER_HOST_BUNDLE_ID}
    XCODE_ATTRIBUTE_DEVELOPMENT_TEAM ${LOKINFER_TEAM}
    XCODE_ATTRIBUTE_CODE_SIGN_STYLE Automatic
    XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY "Apple Development"
    XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS ${PROJECT_SOURCE_DIR}/ios/TestHost/LokiHost.entitlements
    XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET 27.0)
  return()
endif()

add_executable(lokinfer-opt tools/lokinfer_opt.cpp)
target_link_libraries(lokinfer-opt PRIVATE lokinfer_compiler)
add_executable(lokinfer-wav2vec2 tools/lokinfer_wav2vec2.cpp)
target_link_libraries(lokinfer-wav2vec2 PRIVATE lokinfer_speech)
add_executable(speech-to-text tools/speech_to_text.cpp)
target_link_libraries(speech-to-text PRIVATE lokinfer_speech)
add_executable(lokinfer-transcribe tools/lokinfer_transcribe.cpp tools/mic_capture.mm)
target_link_libraries(lokinfer-transcribe PRIVATE lokinfer_speech "-framework AVFoundation")
set_source_files_properties(tools/mic_capture.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
# --mic: the Info.plist in __TEXT,__info_plist carries NSMicrophoneUsageDescription (TCC asks through the terminal)
target_link_options(lokinfer-transcribe PRIVATE -sectcreate __TEXT __info_plist
  ${PROJECT_SOURCE_DIR}/tools/lokinfer_transcribe-Info.plist)
add_executable(lokinfer-decode tools/lokinfer_decode.cpp)
target_link_libraries(lokinfer-decode PRIVATE lokinfer_text)
target_compile_options(lokinfer-decode PRIVATE ${LOKI_CORE_FLAGS})
add_executable(lokinfer-chat tools/lokinfer_chat.cpp)
target_link_libraries(lokinfer-chat PRIVATE lokinfer_text edit)
target_compile_options(lokinfer-chat PRIVATE ${LOKI_CORE_FLAGS})
add_executable(lokinfer-serve tools/lokinfer_serve.cpp)
target_link_libraries(lokinfer-serve PRIVATE lokinfer_remote)
# The OpenAI-compatible chat server (docs/impl-notes/lokinfer-server-s2.md). Not lokinfer-serve (the remote executor
# above). Exceptions on: cpp-httplib uses them; the engine and parsers (lokinfer_server_core) stay exception-free.
add_executable(lokinfer-server tools/lokinfer_server.cpp)
target_link_libraries(lokinfer-server PRIVATE lokinfer_server_core lk_httplib)
target_compile_options(lokinfer-server PRIVATE -Wall -Wextra)
# SSE latency / throughput client for the server perf targets (docs/impl-notes/lokinfer-server-s2.md)
add_executable(lokinfer-server-bench bench/server/sse_bench.cpp)
target_link_libraries(lokinfer-server-bench PRIVATE lokinfer_server_core)
add_executable(lokinfer-bench-conv tools/lokinfer_bench_conv.cpp)
target_link_libraries(lokinfer-bench-conv PRIVATE lokinfer_bench_lib)
target_compile_definitions(lokinfer-bench-conv PRIVATE LOKINFER_BENCH_METALLIB_PATH="${LOKINFER_BENCH_METALLIB}")

if(LOKINFER_BUILD_BENCH)
  add_executable(lokinfer_bench_runtime bench/runtime_overhead.cpp)
  target_link_libraries(lokinfer_bench_runtime PRIVATE lokinfer_runtime benchmark::benchmark)
  add_executable(lokinfer_bench_kernels bench/kernels/kernel_gbench.cpp)
  target_link_libraries(lokinfer_bench_kernels PRIVATE lokinfer_runtime benchmark::benchmark)
  add_executable(lokinfer_bench_conv1d_cpu bench/kernels/conv1d_cpu.cpp)
  target_link_libraries(lokinfer_bench_conv1d_cpu PRIVATE lokinfer_runtime benchmark::benchmark)
  add_executable(lokinfer_bench_conv1d_gpu bench/kernels/conv1d_gpu.cpp)
  target_link_libraries(lokinfer_bench_conv1d_gpu PRIVATE lokinfer_runtime)
  add_dependencies(lokinfer_bench_conv1d_gpu lokinfer_bench_metallib)
endif()

if(LOKINFER_BUILD_TESTS)
  enable_testing()
  add_executable(lokinfer_unit_tests ${LOKINFER_UNIT_TEST_SOURCES})
  target_link_libraries(lokinfer_unit_tests PRIVATE lokinfer_runtime lokinfer_remote lokinfer_capi lokinfer_speech lokinfer_server_core Catch2::Catch2WithMain)
  if(LOKINFER_BUILD_MEGAKERNELS)
    target_sources(lokinfer_unit_tests PRIVATE ${LOKINFER_MK_TEST_SOURCES})
    target_link_libraries(lokinfer_unit_tests PRIVATE lokinfer_megakernels)
    add_dependencies(lokinfer_unit_tests lokinfer_megakernels_metallib)
  endif()
  include(Catch)
  catch_discover_tests(lokinfer_unit_tests)
  # lokinfer-server's unit tests alone (output parser, OpenAI mapping, engine scheduler, mock model): a small target
  # for fast iteration; the same files are also in lokinfer_unit_tests.
  add_executable(lokinfer_server_tests ${LOKINFER_SERVER_TEST_SOURCES})
  target_link_libraries(lokinfer_server_tests PRIVATE lokinfer_server_core Catch2::Catch2WithMain)
endif()
