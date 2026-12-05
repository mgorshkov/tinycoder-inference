cmake_minimum_required(VERSION 3.18.0)

# TinyCoder Inference Engine for NVIDIA GPUs (Turing / Ampere / Ada)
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
project(tinycoder_inference VERSION 1.0.9 DESCRIPTION "High-Performant local inference engine" LANGUAGES CXX)
enable_testing()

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
#     SIMDMatMulVecAVX2.cpp into an empty TU (its body is one __AVX2__ guard) and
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
if(NOT cmake_SOURCE_DIR)
    FetchContent_Declare(
        cmake
        GIT_REPOSITORY https://github.com/mgorshkov/cmake.git
        GIT_TAG main
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(cmake)
endif()

# The shared Config.cmake hard-codes `set(CMAKE_CUDA_ARCHITECTURES 75 80 86)`,
# which shadows a -DCMAKE_CUDA_ARCHITECTURES=... from the command line (normal
# variables win over cache variables). That silently ignored a native-arch
# request such as -DCMAKE_CUDA_ARCHITECTURES=87 on Jetson Orin. Remember the
# user's value here and restore it below.
set(TINYCODER_USER_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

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
    if(_tc_native MATCHES "^[0-9]+$" AND _tc_native GREATER_EQUAL 75)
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
        message(WARNING "tinycoder: TINYCODER_NATIVE_ARCH='${TINYCODER_NATIVE_ARCH}' "
                        "is not a compute capability >= 75; ignored")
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
)

# CUDA source files (only compiled when CUDA is enabled).
# GPU support: the shared cmake Config.cmake sets CMAKE_CUDA_ARCHITECTURES to
# 75 80 86 (RTX 20xx/30xx native SASS + forward-compatible PTX for newer GPUs),
# so the engine runs on Turing / Ampere / Ada and newer NVIDIA GPUs.  Override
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
    # when CUDA is on to avoid duplicate symbols.
    list(REMOVE_ITEM TINYCODER_CORE_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/Deepseek2GpuStub.cpp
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
    include/CpuFeatures.hpp
    include/EXL3Codec.hpp
    include/EXL3Kernels.hpp
    include/EXL3Loader.hpp
    include/GGMLDequantize.hpp
    include/GGUFLoader.hpp
    include/GPUCompute.hpp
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
    include/SafetensorsReader.hpp
    include/SIMDMatMulVec.hpp
    include/SIMDMatMulVecInternal.hpp
    include/ThreadPool.hpp
    include/TinyArray.hpp
    include/Tokenizer.hpp
)

# ---- SIMD compile flags for the SIMD mat-vec kernels ----
# The scalar implementations and runtime dispatch live in SIMDMatMulVec.cpp,
# which is compiled WITHOUT SIMD ISA extensions. The AVX2 and AVX-512 kernels
# live in their own translation units (SIMDMatMulVecAVX2.cpp /
# SIMDMatMulVecAVX512.cpp) so that per-file flags can enable the required ISA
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
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/SIMDMatMulVecAVX2.cpp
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
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/core/SIMDMatMulVecAVX512.cpp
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
        target_compile_definitions(tinycoder_core PRIVATE
            TINYCODER_CUDA_ARCHS="${TINYCODER_CUDA_ARCHS_TEXT}")
    endif()
    set_target_properties(tinycoder_core PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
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
install(FILES ${TINYCODER_HEADERS} DESTINATION include/tinycoder)

# ---- Print configuration summary ----
message(STATUS "")
message(STATUS "TinyCoder Inference Engine for NVIDIA GPUs (Turing / Ampere / Ada) Build Configuration:")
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
