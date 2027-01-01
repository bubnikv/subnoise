# The DeepCW narrow fused kernel alone, as a shared library with a C interface (dcwn_capi.cpp), without
# the rest of SDRIAK's engine (no SDR++ core, no FFTW, no ONNX Runtime). Built by engine/kernel/build.sh.
cmake_minimum_required(VERSION 3.18...3.28)
project(dcwn CXX)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(E ${CMAKE_CURRENT_SOURCE_DIR}/../src/engine)
add_library(dcwn SHARED ${E}/dcwn_capi.cpp ${E}/deepcw_narrow_fused.cpp ${E}/skim_sha256.cpp
            ${E}/deepcw_narrow_kernel_generic.cpp ${E}/deepcw_narrow_kernel_avx2.cpp
            ${E}/deepcw_narrow_kernel_sse.cpp ${E}/deepcw_narrow_kernel_neon.cpp ${E}/deepcw_narrow_kernel_vnni.cpp)
target_include_directories(dcwn PRIVATE ${E})
target_compile_options(dcwn PRIVATE -O3)
# as engine/CMakeLists.txt: the AVX2 unit with -mavx2 -mfma (checked at run time), the front end without
# FMA contraction (it reproduces ONNX Runtime's rounding bit for bit)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i[3-6]86)$")
    set_source_files_properties(${E}/deepcw_narrow_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    # the int8 encoder (set_int8) on AVX-VNNI, in its own unit (checked at run time)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-mavxvnni DCWN_HAVE_AVXVNNI)
    if (DCWN_HAVE_AVXVNNI)
        set_source_files_properties(${E}/deepcw_narrow_kernel_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnni")
    endif ()
endif ()
set_source_files_properties(${E}/deepcw_narrow_fused.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
