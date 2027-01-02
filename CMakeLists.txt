cmake_minimum_required(VERSION 3.18.0)

# TinyCoder Inference Engine for NVIDIA GPUs (Turing / Ampere / Ada / Hopper / Blackwell)
# ---------------------------------------------------------------------------
# Standalone C++/CUDA inference core used by the TinyCoder VS Code extension.
# This repository contains ONLY the engine: src/cpp/core (C++/CUDA), include/
# (public engine headers), unit_tests/, benchmarks/ and the build plumbing.
# The N-API bridge (src/cpp/bridge) lives in the extension repository
# (https://github.com/mgorshkov/tinycoder) and consumes this project's tinycoder_core static library
# via FetchContent.
#
# Standalone build (static lib + tests + bench):
#   cmake -B build -DCMAKE_BUILD_TYPE=Release [-DENABLE_CUDA=OFF] [-DBUILD_TESTS=...]
#   cmake --build build --config Release
#   ctest --test-dir build            # when BUILD_TESTS=ON
# ---------------------------------------------------------------------------
project(tinycoder_inference VERSION 1.1.2 DESCRIPTION "High-Performant local inference engine" LANGUAGES CXX)
enable_testing()

# The version every tool prints with --version.  A build-wide definition (not
# just the core's) so the standalone CUDA probes that do not link tinycoder_core
# still compile TinyCoderVersion.hpp.
add_compile_definitions(TINYCODER_VERSION="${PROJECT_VERSION}")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---- Target architecture ----
# The CPU SIMD kernels (AVX2 / AVX-512 / AMX) are x86-only. On aarch64
# (e.g. Jetson Orin) the engine builds and runs with its scalar
# CPU path; the model work happens on the GPU. Detect that here, before the
# shared Config.cmake turns the ENABLE_* options into -mavx2/-mavx512f/-mamx-*
# compile options -- GCC on ARM rejects those flags outright.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
    set(TINYCODER_ARCH_X86 ON)
else()
    set(TINYCODER_ARCH_X86 OFF)
endif()

# ---- Options ----
# CUDA defaults to ON when nvcc is present: a plain `cmake -B build` on a GPU box
# should produce the offload build, and a CPU-only default was a trap -- it built
# a `tinycoder_bench` that answers `--gpu` with "unknown option: --gpu", which
# reads like a typo rather than a build choice.  -DENABLE_CUDA=OFF still forces
# the CPU build, and a box without nvcc falls back to it automatically.
include(CheckLanguage)
# NVIDIA's toolkit is not on PATH in a non-interactive ssh session (a stock
# Jetson Orin: /usr/local/cuda/bin), so check_language(CUDA) reported "no nvcc",
# ENABLE_CUDA silently defaulted OFF and the build came out CPU-only --
# discovered only from "no GPU. RAM path" at run time.  Look where NVIDIA
# installs it, and say clearly when CUDA is off for that reason.
if(NOT CMAKE_CUDA_COMPILER)
    # Prefer an nvcc that is actually on PATH: the distro wrapper at
    # /usr/bin/nvcc and a newer /usr/local/cuda can coexist, and forcing the
    # latter compiles against its headers while the linker can still pick the
    # distro's older libcudart.  A mismatched cudaDeviceProp layout made
    # tinycoder_bench print "1 SMs" for a 68-SM card.
    find_program(TINYCODER_NVCC_ON_PATH nvcc)
    if(NOT TINYCODER_NVCC_ON_PATH)
        foreach(_tc_nvcc IN ITEMS
                "/usr/local/cuda/bin/nvcc"
                "/usr/local/cuda-12.9/bin/nvcc"
                "/usr/local/cuda-12.6/bin/nvcc"
                "/opt/nvidia/cuda/bin/nvcc")
            if(EXISTS "${_tc_nvcc}")
                set(CMAKE_CUDA_COMPILER "${_tc_nvcc}" CACHE FILEPATH
                    "nvcc discovered outside PATH" FORCE)
                message(STATUS "tinycoder: nvcc not on PATH; using ${_tc_nvcc}")
                break()
            endif()
        endforeach()
    endif()
endif()
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(TINYCODER_CUDA_DEFAULT ON)
else()
    set(TINYCODER_CUDA_DEFAULT OFF)
    message(STATUS "tinycoder: no nvcc found (looked on PATH and /usr/local/cuda); "
                   "ENABLE_CUDA defaults OFF, so this will be a CPU-only build")
endif()
option(ENABLE_CUDA "Enable CUDA GPU acceleration (default: ON when nvcc is available)"
        ${TINYCODER_CUDA_DEFAULT})
# Both SIMD defaults follow the BUILD HOST, from /proc/cpuinfo.  A default build
# has to run where it was built, and it also has to be the configuration the
# benchmarks describe.  Both defaults have been wrong in opposite directions:
#   * ENABLE_AVX512 used to default ON unconditionally, so `cmake -B build` on a
#     Broadwell-class Xeon (the reference box: E5-2686 v4, AVX2 but no AVX-512)
#     produced a binary that died with SIGILL at startup -- including
#     `tinycoder_bench --gpu`, which looked like a GPU problem.
#   * ENABLE_AVX2 used to default OFF, so that same default build compiled
#     src/cpp/core/simd/avx2/SIMDMatMulVecAVX2.cpp into an empty TU (its body is one __AVX2__ guard) and
#     ran scalar matvec: correct, but several times slower on the CPU path, and
#     not the configuration any published row was measured with.
# -DENABLE_AVX2=... / -DENABLE_AVX512=... still force either way, for a
# cross-build or a container whose /proc/cpuinfo describes a different machine.
set(TINYCODER_HOST_AVX2 OFF)
set(TINYCODER_HOST_AVX512 OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" TINYCODER_CPUINFO LIMIT 131072)
    string(FIND "${TINYCODER_CPUINFO}" "avx2" TINYCODER_AVX2_FOUND)
    if(NOT TINYCODER_AVX2_FOUND EQUAL -1)
        set(TINYCODER_HOST_AVX2 ON)
    endif()
    string(FIND "${TINYCODER_CPUINFO}" "avx512f" TINYCODER_AVX512_FOUND)
    if(NOT TINYCODER_AVX512_FOUND EQUAL -1)
        set(TINYCODER_HOST_AVX512 ON)
    endif()
endif()
option(ENABLE_AVX2 "Enable AVX2 optimizations (default: ON when the host CPU has it)"
        ${TINYCODER_HOST_AVX2})
option(ENABLE_AVX512 "Enable AVX-512 optimizations (default: ON when the host CPU has it)"
        ${TINYCODER_HOST_AVX512})
# AVX-512 sub-features (Ice Lake+ only; OPT-IN because the runtime dispatch
# cannot protect code compiled with these flags — a CPU without them will
# SIGILL). ENABLE_AVX512 alone enables only the base set (F/DQ/BW/VL) which
# runs on all AVX-512 CPUs including Cascade Lake.
option(ENABLE_AVX512_VBMI "Enable AVX-512 VBMI (byte permutes; Ice Lake+) optimizations" OFF)
option(ENABLE_AVX512_VBMI2 "Enable AVX-512 VBMI2 (byte compress/expand; Ice Lake+) optimizations" OFF)
option(ENABLE_AMX "Enable AMX (Advanced Matrix Extensions) optimizations" OFF)
if(NOT TINYCODER_ARCH_X86)
    foreach(_tinycoder_x86_option
            ENABLE_AVX2 ENABLE_AVX512 ENABLE_AVX512_VBMI ENABLE_AVX512_VBMI2 ENABLE_AMX)
        if(${_tinycoder_x86_option})
            message(STATUS "tinycoder: ${_tinycoder_x86_option}=ON ignored on "
                           "${CMAKE_SYSTEM_PROCESSOR} (x86-only SIMD)")
        endif()
        set(${_tinycoder_x86_option} OFF)
    endforeach()
    unset(_tinycoder_x86_option)
endif()
option(ENABLE_OPENMP "Enable OpenMP parallelization" ON)
option(BUILD_SHARED_LIBS "Build shared library" OFF)
option(TINYCODER_FFN_STEAL "Fused FFN kernel uses chunked work-stealing scheduling" ON)
# CPU affinity for worker threads.
option(TINYCODER_AFFINITY "Pin worker threads to distinct logical CPUs" ON)
# Fused FFN act->Q8_K quantize scheduling.
option(TINYCODER_COOP_QUANTIZE "Fused FFN act quantize uses cooperative last-arriver scheduling" ON)
# Work-stealing chunk size (in tiles) for the fused FFN kernel. 8-12 at 4
# threads reduces that overhead.
set(TINYCODER_STEAL_CHUNK "4" CACHE STRING "Fused FFN work-stealing chunk size (tiles)")
option(BUILD_TESTS "Build unit tests and benchmarks" ON)

# ---- PIC ----
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- Fetch shared cmake configuration ----
include(FetchContent)

# Only fetch when a parent scope (e.g. the TinyCoder extension repo consuming
# this project via FetchContent) has not already made it available.
set(TINYCODER_CMAKE_GIT_TAG
    "445cfa1e52c2c0e4c6eedafa3e569206d7d0bcf8"
    CACHE STRING "Pinned revision of the shared mgorshkov/cmake configuration")
set(TINYCODER_CMAKE_SOURCE_DIR ""
    CACHE PATH "Local mgorshkov/cmake checkout (offline builds)")
if(TINYCODER_CMAKE_SOURCE_DIR)
    if(NOT EXISTS "${TINYCODER_CMAKE_SOURCE_DIR}/Config.cmake")
        message(FATAL_ERROR "TINYCODER_CMAKE_SOURCE_DIR does not contain Config.cmake: ${TINYCODER_CMAKE_SOURCE_DIR}")
    endif()
    set(cmake_SOURCE_DIR "${TINYCODER_CMAKE_SOURCE_DIR}")
endif()
if(NOT cmake_SOURCE_DIR)
    FetchContent_Declare(
        cmake
        GIT_REPOSITORY https://github.com/mgorshkov/cmake.git
        GIT_TAG ${TINYCODER_CMAKE_GIT_TAG}
    )
    FetchContent_MakeAvailable(cmake)
endif()

# The shared Config.cmake hard-codes `set(CMAKE_CUDA_ARCHITECTURES 75 80 86)`,
# which shadows a -DCMAKE_CUDA_ARCHITECTURES=... from the command line (normal
# variables win over cache variables). That silently ignored a native-arch
# request such as -DCMAKE_CUDA_ARCHITECTURES=87 on Jetson Orin. Remember the
# user's value here and restore it below.
set(TINYCODER_USER_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
# Remember the request across a compiler change.  CMake re-detects the CUDA
# compiler, clears the compiler-dependent cache entries, and the value captured
# above is then empty -- so a tree that was configured for sm_100 with CUDA 13.2
# and re-configured with the 12.4 nvcc on PATH silently built a Turing-only
# binary while still printing "architectures from the command line: 100".
# (Reproduced 2026-12-03.)
# Remember the request across a restart.  Changing CMAKE_CUDA_COMPILER makes
# CMake delete the cache and re-run the configure, and the value captured above
# is then empty -- so a tree configured for sm_100 with CUDA 13.2 and then
# re-configured with the 12.4 nvcc silently built a Turing-only binary while the
# transcript still said "architectures from the command line: 100".
# (Reproduced 2026-12-03.)  The note lives in the build tree, which survives the
# restart; it is written below, after filtering, and only when this invocation
# carried a request that filtering changed.
set(TINYCODER_ARCH_REQUEST_FILE "${CMAKE_BINARY_DIR}/tc-arch-request.txt")
if(NOT TINYCODER_USER_CUDA_ARCHITECTURES AND EXISTS "${TINYCODER_ARCH_REQUEST_FILE}")
    file(READ "${TINYCODER_ARCH_REQUEST_FILE}" _tc_remembered)
    string(STRIP "${_tc_remembered}" _tc_remembered)
    if(_tc_remembered)
        set(TINYCODER_USER_CUDA_ARCHITECTURES "${_tc_remembered}")
        message(STATUS "tinycoder: restoring the requested CUDA architectures "
                       "'${_tc_remembered}' (CMake reset the cache for a compiler "
                       "change)")
    endif()
    unset(_tc_remembered)
endif()

# ---- Architecture targets this toolkit can actually produce -----------------
# CMake's own "is the CUDA compiler working" test compiles a probe with the
# requested -gencode list, so a target the toolkit does not know fails there and
# the whole configure dies with "The CUDA compiler ... is broken" -- which says
# nothing about the real cause.  A tester with a B200 and CUDA 12.4 passing
# -DCMAKE_CUDA_ARCHITECTURES=100 must be told "sm_100 needs CUDA >= 12.8",
# at configure time, and then get a build for the targets that do exist.
#
# The probe is one empty kernel per arch, cached in the build tree, because the
# same question is asked on every reconfigure.
set(TINYCODER_ARCH_MIN_TOOLKIT
    "60=8.0" "61=8.0" "70=9.0" "75=10.0" "80=11.0" "86=11.1"
    "89=11.8" "90=11.8" "100=12.8" "103=12.9" "107=13.4" "110=13.0"
    "120=12.8" "121=12.9")

function(tc_arch_targetable arch out_var)
    # Keywords ("native", "all", "all-major") and suffixed targets ("86-real",
    # "100a") are left to CMake: it resolves them itself, and the suffixed ones
    # are opt-in and expected to be exact.
    if(NOT arch MATCHES "^[0-9]+$")
        set(${out_var} TRUE PARENT_SCOPE)
        return()
    endif()
    # Keyed on the compiler as well as the arch: the same build tree can be
    # re-configured with a different toolkit, and a cached "no" from the old one
    # would make the new toolkit report that it cannot target its own arch
    # (reproduced 2026-12-03: 13.2 claiming it cannot target sm_100).
    string(MD5 _compiler_key "${CMAKE_CUDA_COMPILER}")
    set(_cache "TINYCODER_ARCH_PROBE_${arch}_${_compiler_key}")
    if(DEFINED ${_cache})
        set(${out_var} "${${_cache}}" PARENT_SCOPE)
        return()
    endif()
    set(_dir "${CMAKE_BINARY_DIR}/tc-arch-probe")
    file(MAKE_DIRECTORY "${_dir}")
    set(_src "${_dir}/probe_${arch}.cu")
    set(_cubin "${_dir}/probe_${arch}.cubin")
    file(WRITE "${_src}" "__global__ void tc_arch_probe() {}\n")
    execute_process(
        COMMAND "${CMAKE_CUDA_COMPILER}" -arch=sm_${arch} -cubin -o "${_cubin}" "${_src}"
        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if(_rc EQUAL 0)
        set(_ok TRUE)
    else()
        set(_ok FALSE)
    endif()
    set(${_cache} "${_ok}" CACHE INTERNAL "nvcc can target sm_${arch}")
    set(${out_var} "${_ok}" PARENT_SCOPE)
endfunction()

function(tc_arch_min_toolkit arch out_var)
    set(_v "")
    foreach(_e IN LISTS TINYCODER_ARCH_MIN_TOOLKIT)
        if(_e MATCHES "^${arch}=(.*)$")
            set(_v "${CMAKE_MATCH_1}")
            break()
        endif()
    endforeach()
    set(${out_var} "${_v}" PARENT_SCOPE)
endfunction()

# Filter the user's list BEFORE enable_language(CUDA) runs.
if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER AND TINYCODER_USER_CUDA_ARCHITECTURES)
    set(_tc_kept "")
    set(_tc_dropped "")
    foreach(_a IN LISTS TINYCODER_USER_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "[-].*$" "" _n "${_a}")
        if(_n MATCHES "^[0-9]+$" AND _n LESS 75)
            continue()               # the >= sm_75 rule below warns about these
        endif()
        tc_arch_targetable("${_a}" _ok)
        if(_ok)
            list(APPEND _tc_kept "${_a}")
        else()
            list(APPEND _tc_dropped "${_a}")
        endif()
    endforeach()
    if(_tc_dropped)
        string(REPLACE ";" ", " _dropped_text "${_tc_dropped}")
        # enable_language() has not run yet, so CMAKE_CUDA_COMPILER_VERSION is
        # empty here; ask nvcc instead of printing "this toolkit ()".
        execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --version
                        OUTPUT_VARIABLE _nvcc_version_text
                        ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
        string(REGEX MATCH "release [0-9]+\\.[0-9]+" _nvcc_release
               "${_nvcc_version_text}")
        string(REPLACE "release " "" _nvcc_ver "${_nvcc_release}")
        if(NOT _nvcc_ver)
            set(_nvcc_ver "unknown version")
        endif()
        set(_advice "")
        foreach(_d IN LISTS _tc_dropped)
            tc_arch_min_toolkit("${_d}" _min)
            if(_min)
                if(_advice STREQUAL "")
                    set(_advice "sm_${_d} needs CUDA >= ${_min}")
                else()
                    string(APPEND _advice "; sm_${_d} needs CUDA >= ${_min}")
                endif()
            endif()
        endforeach()
        if(_advice STREQUAL "")
            set(_advice "no release notes entry for those targets")
        endif()
        message(WARNING
            "tinycoder: nvcc ${_nvcc_ver} cannot target ${_dropped_text}; dropped "
            "from the kernel list (${_advice}). Use a newer toolkit for native SASS "
            "on those cards, or pass -DCMAKE_CUDA_ARCHITECTURES=<targets this "
            "toolkit supports>.")
        unset(_nvcc_version_text)
        unset(_nvcc_release)
        unset(_nvcc_ver)
    endif()
    if(NOT _tc_kept)
        message(FATAL_ERROR
            "tinycoder: none of the requested CUDA architectures "
            "('${TINYCODER_USER_CUDA_ARCHITECTURES}') can be produced by this "
            "toolkit (${CMAKE_CUDA_COMPILER_VERSION}). Remove the stale cache "
            "entry or pass -DCMAKE_CUDA_ARCHITECTURES=75;80;86.")
    endif()
    # Keep the unfiltered request: it is what a later reconfigure with a newer
    # toolkit should retry.  (A later -D that filtering does not change is not
    # recorded; the note can only grow the list, and every entry in it is
    # re-probed before use.)
    if(NOT "${_tc_kept}" STREQUAL "${TINYCODER_USER_CUDA_ARCHITECTURES}")
        file(WRITE "${TINYCODER_ARCH_REQUEST_FILE}"
             "${TINYCODER_USER_CUDA_ARCHITECTURES}")
    endif()
    # The cache entry is what enable_language() reads, and it can be stale in a
    # different way from the variable above: after a restored request the cache
    # still holds the *old* (already filtered) list, so compare against it too,
    # not only against the requested one.  Without this a restored 75;100 built
    # sm_75 while the summary printed 75;100.
    if(NOT "${_tc_kept}" STREQUAL "${CMAKE_CUDA_ARCHITECTURES}")
        set(CMAKE_CUDA_ARCHITECTURES "${_tc_kept}" CACHE STRING
            "CUDA architectures to build for" FORCE)
    endif()
    set(TINYCODER_USER_CUDA_ARCHITECTURES "${_tc_kept}")
    unset(_tc_kept)
    unset(_tc_dropped)
    unset(_dropped_text)
    unset(_advice)
endif()

# Apply global cmake options (compiler checks, CUDA setup, OpenMP, etc.)
include(${cmake_SOURCE_DIR}/Config.cmake)

if(ENABLE_CUDA AND TINYCODER_USER_CUDA_ARCHITECTURES)
    # The engine needs sm_75+: the int8 tensor-core GEMM (mma.s8.m8n8k16), the
    # decode GEMV builtins (__dp4a is sm_61+) and int8GemmAvailable()'s runtime
    # check all assume it.  A stale cache from an older configure can still
    # carry something like 52; honouring it produces a wall of "identifier
    # __dp4a is undefined" errors from nvcc, so drop unsupported entries and
    # fall back to the shared config's list when none survive.
    set(_tc_default_archs "${CMAKE_CUDA_ARCHITECTURES}")
    set(_tc_user_archs "")
    set(_tc_arch_kw FALSE)
    foreach(_a IN LISTS TINYCODER_USER_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "[-].*$" "" _n "${_a}")
        if(_n MATCHES "^[0-9]+$")
            if(_n GREATER_EQUAL 75)
                list(APPEND _tc_user_archs "${_a}")
            endif()
        else()
            # "native" / "all" / "all-major": CMake resolves these itself, so
            # keep the original list rather than filtering it.
            set(_tc_arch_kw TRUE)
        endif()
    endforeach()
    if(_tc_arch_kw)
        set(_tc_user_archs "${TINYCODER_USER_CUDA_ARCHITECTURES}")
    endif()
    if(_tc_user_archs)
        set(CMAKE_CUDA_ARCHITECTURES "${_tc_user_archs}")
        if(NOT "${_tc_user_archs}" STREQUAL "${TINYCODER_USER_CUDA_ARCHITECTURES}")
            message(WARNING "tinycoder: dropped CUDA architectures below sm_75 from "
                            "'${TINYCODER_USER_CUDA_ARCHITECTURES}' (the engine requires "
                            "sm_75+); using '${CMAKE_CUDA_ARCHITECTURES}'")
        else()
            message(STATUS "tinycoder: CUDA architectures from the command line: "
                           "${CMAKE_CUDA_ARCHITECTURES}")
        endif()
    else()
        message(WARNING "tinycoder: CMAKE_CUDA_ARCHITECTURES="
                        "'${TINYCODER_USER_CUDA_ARCHITECTURES}' has no architecture "
                        ">= sm_75, which this engine requires; using "
                        "'${_tc_default_archs}' (delete the stale cache entry or pass "
                        "-DCMAKE_CUDA_ARCHITECTURES=75;80;86)")
    endif()
    unset(_tc_user_archs)
    unset(_tc_default_archs)
endif()

# Optional native architecture for the GPU in this build machine.  The shared
# config ships a portable list (75;80;86) so one binary runs on Turing/Ampere;
# on an Ada (89) or Blackwell (120) box that list has no native SASS, so every
# launch depends on the driver JIT-ing the embedded PTX -- and when the driver
# rejects that PTX (issue #16, sm_120 under WSL), no kernel runs at all.
# scripts/build.sh detects the visible GPU and passes this; a CMake user can
# pass -DTINYCODER_NATIVE_ARCH=120 directly.  It is appended to whatever list
# was resolved above, never replaces it.
set(TINYCODER_NATIVE_ARCH "" CACHE STRING
    "Append this compute capability (e.g. 89 or 120) to CMAKE_CUDA_ARCHITECTURES")
if(ENABLE_CUDA AND TINYCODER_NATIVE_ARCH)
    string(REGEX REPLACE "[-].*$" "" _tc_native "${TINYCODER_NATIVE_ARCH}")
    tc_arch_targetable("${_tc_native}" _tc_native_ok)
    if(_tc_native MATCHES "^[0-9]+$" AND _tc_native GREATER_EQUAL 75 AND _tc_native_ok)
        list(FIND CMAKE_CUDA_ARCHITECTURES "${_tc_native}" _tc_native_idx)
        if(_tc_native_idx EQUAL -1)
            list(APPEND CMAKE_CUDA_ARCHITECTURES "${_tc_native}")
            message(STATUS "tinycoder: appended native arch sm_${_tc_native} "
                           "for this build machine")
        else()
            message(STATUS "tinycoder: native arch sm_${_tc_native} already in "
                           "the CUDA architecture list")
        endif()
    else()
        tc_arch_min_toolkit("${_tc_native}" _tc_native_min)
        message(WARNING "tinycoder: TINYCODER_NATIVE_ARCH='${TINYCODER_NATIVE_ARCH}' "
                        "is not a compute capability >= 75 this toolkit can target"
                        "${_tc_native_min}; ignored (sm_${_tc_native} needs CUDA >= "
                        "${_tc_native_min})")
        unset(_tc_native_min)
    endif()
    unset(_tc_native)
    unset(_tc_native_idx)
endif()

# The shared Config.cmake requests CUDA C++20 unconditionally. CMake only knows
# the CUDA20 dialect from 3.26 on; on older CMake (Ubuntu 22.04 ships 3.22, the
# JetPack 6 default) the target dies with:
#   Target "tinycoder_core" requires the language dialect "CUDA20" ...
#   CMake does not know the compile flags to use to enable it.
# None of the .cu sources need C++20, so fall back to CUDA C++17 there instead
# of requiring a CMake upgrade on the device. Newer CMake keeps 20.
if(ENABLE_CUDA AND CMAKE_VERSION VERSION_LESS 3.26)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "tinycoder: CMake ${CMAKE_VERSION} has no CUDA20 dialect; "
                   "using CUDA C++17 (nvcc ${CMAKE_CUDA_COMPILER_VERSION})")
endif()

# ---- Core engine library ----
# All engine sources live in src/cpp/core and are compiled exactly once into a
# static library (tinycoder_core). The extension addon and the unit tests link
# against it, so the engine sources are never duplicated across targets.
# NOTE: CMAKE_CURRENT_SOURCE_DIR is used (not CMAKE_SOURCE_DIR) so this
# project also configures correctly when consumed via FetchContent.
file(GLOB TINYCODER_CORE_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/mulmat/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx512/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/amx/*.cpp
)

# CUDA source files (only compiled when CUDA is enabled).
# GPU support: the shared cmake Config.cmake sets CMAKE_CUDA_ARCHITECTURES to
# 75 80 86 (RTX 20xx/30xx native SASS + forward-compatible PTX for newer GPUs),
# so the engine runs on Turing / Ampere / Ada / Hopper / Blackwell and newer
# NVIDIA GPUs.  Override
# per build for fully native code on other targets, e.g.
#   -DCMAKE_CUDA_ARCHITECTURES=89     # Ada (RTX 40xx) native SASS
#   -DCMAKE_CUDA_ARCHITECTURES=120    # Blackwell (RTX 50xx) native SASS
if(ENABLE_CUDA)
    file(GLOB_RECURSE TINYCODER_CUDA_SOURCES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/cuda/*.cu
    )
    list(APPEND TINYCODER_CORE_SOURCES ${TINYCODER_CUDA_SOURCES})
    # Deepseek2GpuStub.cpp is the no-CUDA fallback for the deepseek2 GPU GEMV; the
    # real definitions live in cuda/deepseek2/Deepseek2Gpu.cu, so drop the stub
    # when CUDA is on to avoid duplicate symbols.  Same for the GLM-5.3-Flash
    # backend stub (cuda/glm5/Glm5Gpu.cu).
    list(REMOVE_ITEM TINYCODER_CORE_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/Deepseek2GpuStub.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/Glm5GpuStub.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/Gemma4GpuStub.cpp)
    # The CUDA runtime needs explicit cuBLAS (already found below) plus the
    # shared library path for nvcc device-linking.
    #
    # -lineinfo gives line numbers in profiler traces.  It is not free: nvcc
    # keeps every translation unit's PTX text in the cubin to map SASS back to
    # source, so a fatbin built with it is roughly 2-3x larger.  Measured on this
    # tree with 2077 kernels and arches 75;80;86, one arch's cubin is 164 MB and
    # 90 MB of that is the `.nv_debug_ptx_txt` sections.  Neither the SASS nor
    # its speed changes (-O3 code is identical), so it is OFF by default and
    # opt-in for profiling, where ncu needs the source lines:
    #   cmake -B build -DTINYCODER_LINEINFO=ON
    #
    # Debug builds are excluded regardless: the shared cmake Config.cmake
    # already adds --device-debug (-G), and nvcc warns that -G overrides
    # -lineinfo for every .cu TU.
    option(TINYCODER_LINEINFO
        "CUDA -lineinfo: profiler source lines, but each cubin keeps its TU's PTX text (2-3x larger fatbin)" OFF)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug" AND TINYCODER_LINEINFO)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
        message(STATUS "tinycoder: CUDA -lineinfo enabled (TINYCODER_LINEINFO=ON): "
                       "ncu source lines at 2-3x fatbin size")
    endif()
    # Benign nvlink noise: CMake's separable-compilation device-link step
    # passes host-only static archives (-ldl/-lrt/-lpthread) to nvlink, which
    # cannot use them and prints "Skipping incompatible ... when searching for
    # -l..." for every (arch, target).  They are a toolchain artifact, not code
    # warnings, and cannot be removed from the link line without breaking the
    # host link.  nvcc forwards -Xnvlink options to nvlink only during the
    # -dlink stage (ignored at plain compile), so carrying -Xnvlink -w in
    # CMAKE_CUDA_FLAGS suppresses the nvlink warnings while device-link
    # ERRORS still fail the build.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xnvlink -w")
endif()

set(TINYCODER_HEADERS
    include/AlignedVector.hpp
    include/ChatTemplateRenderer.hpp
    include/ContextPlan.hpp
    include/CpuFeatures.hpp
    include/EXL3Codec.hpp
    include/EXL3Kernels.hpp
    include/EXL3Loader.hpp
    include/GGMLDequantize.hpp
    include/GGUFLoader.hpp
    include/GPUCompute.hpp
    # Public GPUCompute.hpp includes GPUComputeQwen4.hpp inside its class body;
    # it must be installed beside the other headers or a USE_CUDA client build
    # against the installed package fails.
    include/GPUComputeQwen4.hpp
    include/Glm5Engine.hpp
    # GPUComputeInternal.hpp is a PRIVATE implementation detail of the CUDA
    # engine (kernels/helpers shared by the split GPUCompute*.cu translation
    # units).  It is intentionally NOT listed here so it is not installed as a
    # public header.
    include/IModelLoader.hpp
    include/Int8Pack.hpp
    include/IQ3XXS.hpp
    include/LMHead.hpp
    include/LMHeadCUDA.hpp
    include/MemHints.hpp
    include/Model.hpp
    include/ModelConfig.hpp
    include/ModelInternal.hpp
    include/PrismHadamard.hpp
    include/SafetensorsReader.hpp
    include/SIMDMatMulVec.hpp
    include/SIMDMatMulVecInternal.hpp
    include/SpeculativeDecode.hpp
    include/ThreadPool.hpp
    include/TinyArray.hpp
    include/TinyCoderVersion.hpp
    include/Tokenizer.hpp
    # gpu/Qwen4Head.hpp is reached by <tinycoder/Model.hpp> and must keep its
    # gpu/ subdirectory under include/tinycoder; it is installed separately
    # below rather than flattened into include/tinycoder/.
    include/gpu/Qwen4Head.hpp
)

# ---- SIMD compile flags for the SIMD mat-vec kernels ----
# The scalar implementations and runtime dispatch live in SIMDMatMulVec.cpp,
# which is compiled WITHOUT SIMD ISA extensions. The AVX2 and AVX-512 kernels
# live in their own translation units (src/cpp/core/simd/avx2/SIMDMatMulVecAVX2*.cpp /
# src/cpp/core/simd/avx512/SIMDMatMulVecAVX512.cpp) so that per-file flags can enable the required ISA
# without forcing AVX/AVX-512/AMX code generation onto the rest of the codebase.
# Each kernel file uses #ifdef guards so it compiles to an empty TU when the
# corresponding ISA is disabled.
set(SIMD_MATMUL_AVX2_FLAGS "")
if(ENABLE_AVX2)
    set(SIMD_MATMUL_AVX2_FLAGS "${SIMD_MATMUL_AVX2_FLAGS} -mavx2 -mfma -mf16c")
endif()
if(TINYCODER_FFN_STEAL)
    # Lever 1 A/B: route the fused gate+up+down FFN through the chunked
    # work-stealing scheduler (parallelForSteal2) instead of the static slabs.
    set(SIMD_MATMUL_AVX2_FLAGS "${SIMD_MATMUL_AVX2_FLAGS} -DTINYCODER_USE_FFN_STEAL")
    # Work-stealing chunk size (tiles) for both phases of the fused FFN.
    set(SIMD_MATMUL_AVX2_FLAGS "${SIMD_MATMUL_AVX2_FLAGS} -DTINYCODER_STEAL_CHUNK=${TINYCODER_STEAL_CHUNK}")
endif()
if(TINYCODER_COOP_QUANTIZE)
    set(SIMD_MATMUL_AVX2_FLAGS "${SIMD_MATMUL_AVX2_FLAGS} -DTINYCODER_USE_COOP_QUANTIZE")
endif()
if(SIMD_MATMUL_AVX2_FLAGS)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2Batch.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2BatchK.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2BatchKQ5K.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2Ffn.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2Grouped.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx2/SIMDMatMulVecAVX2X8.cpp
        PROPERTIES
        COMPILE_FLAGS "${SIMD_MATMUL_AVX2_FLAGS}"
    )
endif()

# The sampling pipeline (temperature/top-K/top-P softmax filtering + the
# cumulative-scan draw) runs a full-vocab pass a few times per token; give it
# the same AVX2/FMA flags as the SIMD kernel TU (guarded by __AVX2__/__FMA__
# inside the source, so it degrades to scalar otherwise).
set(SAMPLING_AVX2_FLAGS "")
if(ENABLE_AVX2)
    set(SAMPLING_AVX2_FLAGS "${SAMPLING_AVX2_FLAGS} -mavx2 -mfma")
endif()
if(SAMPLING_AVX2_FLAGS)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/ModelSampling.cpp
        PROPERTIES
        COMPILE_FLAGS "${SAMPLING_AVX2_FLAGS}"
    )
endif()

# AVX-512 kernels TU. The base flags (-mavx512f -mavx512bw -mfma) cover all
# intrinsics used here (the _mm512_maddubs_epi16/_mm512_madd_epi16 byte/word
# kernels need -mavx512bw) and run on any AVX-512 CPU including Cascade Lake.
# VBMI/VBMI2 are NOT added here automatically: enabling them would let the
# compiler emit vpermi2b/vpermt2b that Cascade Lake cannot execute (SIGILL).
# Projects that KNOW their target supports Ice Lake+ can opt in by enabling
# ENABLE_AVX512_VBMI / ENABLE_AVX512_VBMI2, which also emits the -mavx512vbmi
# / -mavx512vbmi2 flags for this TU.
set(SIMD_MATMUL_AVX512_FLAGS "")
if(ENABLE_AVX512)
    set(SIMD_MATMUL_AVX512_FLAGS "${SIMD_MATMUL_AVX512_FLAGS} -mavx512f -mavx512bw -mf16c -mfma")
endif()
if(ENABLE_AVX512 AND ENABLE_AVX512_VBMI)
    set(SIMD_MATMUL_AVX512_FLAGS "${SIMD_MATMUL_AVX512_FLAGS} -mavx512vbmi")
endif()
if(ENABLE_AVX512 AND ENABLE_AVX512_VBMI2)
    set(SIMD_MATMUL_AVX512_FLAGS "${SIMD_MATMUL_AVX512_FLAGS} -mavx512vbmi2")
endif()
if(SIMD_MATMUL_AVX512_FLAGS)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/simd/avx512/SIMDMatMulVecAVX512.cpp
        PROPERTIES
        COMPILE_FLAGS "${SIMD_MATMUL_AVX512_FLAGS}"
    )
endif()

# Build the engine core once; tests and the extension addon both link this
# target.
add_library(tinycoder_core STATIC ${TINYCODER_CORE_SOURCES})

target_include_directories(tinycoder_core
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# The engine uses std::thread (ThreadPool) directly.
find_package(Threads REQUIRED)
target_link_libraries(tinycoder_core
    PUBLIC
    Threads::Threads
)

set_target_properties(tinycoder_core PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# Compile-time configuration for the thread pool + fused FFN:
#   TINYCODER_AFFINITY    - 1 pins workers to distinct physical cores, 0 lets
#                           the OS schedule on all logical CPUs (default; faster
#                           at low thread counts on memory-bound generation).
#   TINYCODER_STEAL_CHUNK - work-stealing chunk size (tiles) for the fused FFN.
target_compile_definitions(tinycoder_core PRIVATE
    TINYCODER_AFFINITY=$<IF:$<BOOL:${TINYCODER_AFFINITY}>,1,0>
    TINYCODER_STEAL_CHUNK=${TINYCODER_STEAL_CHUNK}
)
# CUDA configuration for the core library
if(ENABLE_CUDA)
    target_compile_definitions(tinycoder_core PUBLIC USE_CUDA)
    # The kernel self-test names the architectures this binary carries, so a
    # failed launch can say "device sm_120, binary sm_75,80,86,89" instead of
    # just returning cudaErrorNoKernelImageForDevice.  Normalize the CMake list
    # ("75;80-real;86") to a comma string ("75,80,86").
    set(TINYCODER_CUDA_ARCHS_TEXT "")
    foreach(_tc_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "[-].*$" "" _tc_arch_num "${_tc_arch}")
        if(_tc_arch_num MATCHES "^[0-9]+$")
            if(TINYCODER_CUDA_ARCHS_TEXT STREQUAL "")
                set(TINYCODER_CUDA_ARCHS_TEXT "${_tc_arch_num}")
            else()
                string(APPEND TINYCODER_CUDA_ARCHS_TEXT ",${_tc_arch_num}")
            endif()
        endif()
    endforeach()
    if(NOT TINYCODER_CUDA_ARCHS_TEXT STREQUAL "")
        # PUBLIC: the bench's --print-caps line and the receipt need to say which
        # architectures this binary carries, not just the self-test.
        target_compile_definitions(tinycoder_core PUBLIC
            TINYCODER_CUDA_ARCHS="${TINYCODER_CUDA_ARCHS_TEXT}")
    endif()
    set_target_properties(tinycoder_core PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
    )
    # ---- CUDA runtime + cuBLAS from the toolkit that nvcc actually belongs to ----
    # find_library(cublas) with no hints only works when CUDA came from the
    # distro package (Ubuntu: headers in /usr/include, libs in /usr/lib).
    # On a machine whose CUDA is NVIDIA's own (Jetson Orin: /usr/local/cuda/include
    # and /usr/local/cuda/lib64) it found nothing, printed one warning and built
    # a binary with no LM-head acceleration -- and the C++ translation units that
    # include cuda_runtime.h (ContextPlan.cpp and friends) did not even see the
    # headers, because nothing added the toolkit include directory.
    # FindCUDAToolkit solves all three at once: its imported targets carry the
    # include directories and the link line for the toolkit nvcc was found in.
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # A build directory configured once against one toolkit keeps
        # FindCUDAToolkit's per-library find_library results in the cache
        # (CUDA_CUDART, CUDA_cudart_LIBRARY, CUDA_cublas_LIBRARY, ...).  Point
        # CMAKE_CUDA_COMPILER at a newer toolkit and the imported targets can
        # still carry the old runtime, so the binary links libcudart 12 against
        # CUDA 13 headers.  The cudaDeviceProp layout mismatch then made
        # --print-caps report "1 SMs" for an 82-SM card.  Reject a cached
        # library whose SONAME major.minor is not the selected toolkit's.
        foreach(_tc_cuda_lib_var IN ITEMS
                CUDA_CUDART
                CUDA_cudart_LIBRARY
                CUDA_cublas_LIBRARY
                CUDA_cublasLt_LIBRARY)
            if(DEFINED ${_tc_cuda_lib_var} AND NOT "${${_tc_cuda_lib_var}}" STREQUAL "")
                get_filename_component(_tc_cuda_lib_real "${${_tc_cuda_lib_var}}" REALPATH)
                get_filename_component(_tc_cuda_lib_name "${_tc_cuda_lib_real}" NAME)
                set(_tc_cuda_lib_version "")
                if(_tc_cuda_lib_name MATCHES "\\.so\\.([0-9]+)\\.([0-9]+)")
                    set(_tc_cuda_lib_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
                elseif(_tc_cuda_lib_name MATCHES "\\.so\\.([0-9]+)")
                    set(_tc_cuda_lib_version "${CMAKE_MATCH_1}")
                endif()
                if(_tc_cuda_lib_version)
                    set(_tc_cuda_toolkit_version
                        "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
                    if(_tc_cuda_lib_version MATCHES "^[0-9]+$")
                        set(_tc_cuda_toolkit_version "${CUDAToolkit_VERSION_MAJOR}")
                    endif()
                    if(NOT _tc_cuda_lib_version STREQUAL _tc_cuda_toolkit_version)
                        message(FATAL_ERROR
                            "${_tc_cuda_lib_var}=${${_tc_cuda_lib_var}} is CUDA "
                            "${_tc_cuda_lib_version}, but CUDAToolkit "
                            "${CUDAToolkit_VERSION} (nvcc ${CMAKE_CUDA_COMPILER}) "
                            "is selected.  A runtime and headers from different "
                            "CUDA versions misread cudaDeviceProp (an 82-SM card "
                            "reported 1 SM).  This is a stale CMake cache: delete "
                            "the build directory, or re-run cmake with "
                            "-U${_tc_cuda_lib_var} (and set -DCUDAToolkit_ROOT "
                            "to the toolkit in use if the compiler search found "
                            "the wrong one).")
                    endif()
                endif()
            endif()
        endforeach()
        target_link_libraries(tinycoder_core PRIVATE CUDA::cudart)
        target_include_directories(tinycoder_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(tinycoder_core PRIVATE CUDA::cublas)
        target_compile_definitions(tinycoder_core PRIVATE USE_CUBLAS)
        message(STATUS "CUDAToolkit ${CUDAToolkit_VERSION} found at "
                       "${CUDAToolkit_LIBRARY_ROOT} (cudart + cuBLAS from the toolkit)")
        # cublasLt is used for the EXL3 prefill GEMM: cublasGemmEx's default tile
        # quantises badly on this model's shapes (1.25x slower on ffn_down).
        if(TARGET CUDA::cublasLt)
            target_link_libraries(tinycoder_core PRIVATE CUDA::cublasLt)
            message(STATUS "cuBLASLt from CUDAToolkit (EXL3 prefill GEMM)")
        else()
            message(WARNING "CUDAToolkit has no cublasLt - EXL3 prefill GEMM uses cublasGemmEx")
        endif()
    else()
        # Last-resort legacy path (very old CMake / hand-built CUDA).  Try the
        # usual NVIDIA layout before giving up.
        find_library(CUBLAS_LIBRARY cublas
            HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../lib64
                  /usr/local/cuda/lib64)
        find_library(CUBLASLT_LIBRARY cublasLt
            HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../lib64
                  /usr/local/cuda/lib64)
        if(CUBLAS_LIBRARY)
            target_link_libraries(tinycoder_core PRIVATE ${CUBLAS_LIBRARY})
            target_compile_definitions(tinycoder_core PRIVATE USE_CUBLAS)
            message(STATUS "cuBLAS found (legacy lookup): ${CUBLAS_LIBRARY}")
            if(CUBLASLT_LIBRARY)
                target_link_libraries(tinycoder_core PRIVATE ${CUBLASLT_LIBRARY})
                message(STATUS "cuBLASLt found (legacy lookup): ${CUBLASLT_LIBRARY}")
            endif()
        else()
            # Never again a silent no-acceleration build: the old code only
            # warned, which is how the Jetson report got a CUDA binary whose LM
            # head ran on the CPU.
            message(FATAL_ERROR
                "cuBLAS not found: add CUDAToolkit to CMAKE_PREFIX_PATH "
                "(-DCMAKE_PREFIX_PATH=/usr/local/cuda) or configure with "
                "-DENABLE_CUDA=OFF for a CPU-only build.  Allowing the build to "
                "continue would silently disable LM-head acceleration.")
        endif()
    endif()
endif()

# ---- Qwen4-35B-A3B (qwen4exp) loader gate ----
# Loads the real checkpoint through Model::load and asserts the resolved
# geometry (41 blocks / 2048 hidden / 256 experts / recurrent mask / hc / PLE).
# It runs no forward pass: the loader milestone's gate is "912 of 912 tensors
# bound", and a not-yet-implemented forward would only turn the gate into a
# segfault.  Built through CMake so it inherits the same -D defines as
# tinycoder_core; compiling it by hand without -DUSE_CUDA changed Model's
# layout and corrupted the stack after a successful load.
add_executable(muse_vision_probe tools/muse_vision_probe.cpp)
target_link_libraries(muse_vision_probe PRIVATE tinycoder_core)
set_target_properties(muse_vision_probe PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    target_link_libraries(muse_vision_probe PRIVATE CUDA::cudart)
endif()

add_executable(muse_vision_dump tools/muse_vision_dump.cpp)
target_link_libraries(muse_vision_dump PRIVATE tinycoder_core)
set_target_properties(muse_vision_dump PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    target_link_libraries(muse_vision_dump PRIVATE CUDA::cudart)
endif()

add_executable(qwen4_load_probe tools/qwen4_load_probe.cpp)
target_link_libraries(qwen4_load_probe PRIVATE tinycoder_core)
set_target_properties(qwen4_load_probe PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    target_link_libraries(qwen4_load_probe PRIVATE CUDA::cudart)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(qwen4_load_probe PRIVATE OpenMP::OpenMP_CXX)
endif()

# Qwen4-35B-A3B device-GEMV parity: stages this checkpoint's real matrices
# through launchQGemv and compares against the CPU GEMV, one quant type at a
# time.  First GPU milestone for qwen4exp; GAP lines are types with no device
# dispatcher yet (BF16 today), not passes.
if(ENABLE_CUDA)
    add_executable(qwen4_gpu_gemv_parity tools/qwen4_gpu_gemv_parity.cpp)
    target_link_libraries(qwen4_gpu_gemv_parity PRIVATE tinycoder_core)
    set_target_properties(qwen4_gpu_gemv_parity PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(qwen4_gpu_gemv_parity PRIVATE CUDA::cudart)

    add_executable(qwen4_batch_route_parity tools/qwen4_batch_route_parity.cpp)
    target_link_libraries(qwen4_batch_route_parity PRIVATE tinycoder_core)
    set_target_properties(qwen4_batch_route_parity PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_link_libraries(qwen4_batch_route_parity PRIVATE CUDA::cudart)
endif()

# ---- GLM-5.3-Flash reference CPU path ----
# `tools/glm5_forward_probe.cpp` is the verified glm5-next CPU forward (see
# MODELS.md).  It is a normal engine binary so the gate does not have to
# reconstruct a g++ line with the right CUDA/OpenMP link settings.
add_executable(tinycoder_glm5 tools/glm5_forward_probe.cpp)
target_link_libraries(tinycoder_glm5 PRIVATE tinycoder_core)
set_target_properties(tinycoder_glm5 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(tinycoder_glm5 PRIVATE CUDA::cudart)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(tinycoder_glm5 PRIVATE OpenMP::OpenMP_CXX)
endif()

# Same path driven through Model::load/Model::generate (integration gate).
add_executable(cpu_gemm_cold_bench tools/cpu_gemm_cold_bench.cpp)
# Bit-exactness gate for the vectorised Q8_K activation quantiser: must report
# 0 mismatched blocks against the scalar reference on adversarial data.
add_executable(cpu_q8k_quantize_parity tools/cpu/q8k_quantize_parity.cpp)
target_link_libraries(cpu_q8k_quantize_parity PRIVATE tinycoder_core)
target_link_libraries(cpu_gemm_cold_bench PRIVATE tinycoder_core)
set_target_properties(cpu_gemm_cold_bench PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

add_executable(tinycoder_glm5_model tools/glm5_model_probe.cpp)
target_link_libraries(tinycoder_glm5_model PRIVATE tinycoder_core)
set_target_properties(tinycoder_glm5_model PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    target_link_libraries(tinycoder_glm5_model PRIVATE CUDA::cudart)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(tinycoder_glm5_model PRIVATE OpenMP::OpenMP_CXX)
endif()

# CUDA-backend parity probe: runs the CPU reference and the GPU backend on the
# same checkpoint and reports top-5 + max |dlogit|.  The GPU path is opt-in, so
# this tool is the only place that compares the two.
add_executable(tinycoder_glm5_gpu tools/glm5_gpu_probe.cpp)
target_link_libraries(tinycoder_glm5_gpu PRIVATE tinycoder_core)
set_target_properties(tinycoder_glm5_gpu PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
if(ENABLE_CUDA)
    target_link_libraries(tinycoder_glm5_gpu PRIVATE CUDA::cudart)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(tinycoder_glm5_gpu PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---- Unit Tests (Google Test) + benchmarks ----
if(BUILD_TESTS)
    add_subdirectory(unit_tests)
    # reference-benchmark parity warm generation benchmark (benchmarks/BenchMain.cpp).
    # Kept intentionally OUT of unit_tests/: it is a measurement harness, not a
    # parity/correctness test - it would add a gtest-incompatible generate loop.
    add_subdirectory(benchmarks)
endif()

# ---- Install ----
install(TARGETS tinycoder_core ARCHIVE DESTINATION lib)
# Everything except the gpu/ header installs flat under include/tinycoder.
set(TINYCODER_FLAT_HEADERS ${TINYCODER_HEADERS})
list(FILTER TINYCODER_FLAT_HEADERS EXCLUDE REGEX "/gpu/")
install(FILES ${TINYCODER_FLAT_HEADERS} DESTINATION include/tinycoder)
install(FILES include/gpu/Qwen4Head.hpp DESTINATION include/tinycoder/gpu)

# ---- Print configuration summary ----
message(STATUS "")
message(STATUS "TinyCoder Inference Engine for NVIDIA GPUs (Turing / Ampere / Ada / Hopper / Blackwell) Build Configuration:")
message(STATUS "  AVX2:          ${ENABLE_AVX2}")
message(STATUS "  AVX-512:       ${ENABLE_AVX512}")
message(STATUS "  AVX-512 VBMI:  ${ENABLE_AVX512_VBMI}")
message(STATUS "  AVX-512 VBMI2: ${ENABLE_AVX512_VBMI2}")
message(STATUS "  AMX:           ${ENABLE_AMX}")
message(STATUS "  OpenMP:        ${ENABLE_OPENMP}")
if(ENABLE_CUDA)
    message(STATUS "  CUDA:          ON (${CMAKE_CUDA_COMPILER})")
elseif(CMAKE_CUDA_COMPILER)
    message(STATUS "  CUDA:          OFF by request (-DENABLE_CUDA=OFF; nvcc is available)")
else()
    message(STATUS "  CUDA:          OFF (no nvcc found)")
endif()
message(STATUS "  Tests:         ${BUILD_TESTS}")
message(STATUS "  C++ Standard:  ${CMAKE_CXX_STANDARD}")
message(STATUS "  Architecture:  ${CMAKE_SYSTEM_PROCESSOR} "
               "(${CMAKE_SIZEOF_VOID_P}-byte, x86 SIMD: ${TINYCODER_ARCH_X86})")
if(ENABLE_CUDA)
    message(STATUS "  CUDA archs:    ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "  CUDA standard: ${CMAKE_CUDA_STANDARD}")
endif()
message(STATUS "  Output:        ${CMAKE_BINARY_DIR}/libtinycoder_core.a")
message(STATUS "")
