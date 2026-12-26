# csim — subnoise's HF CW simulator in C++, as the Python module subnoise._csim (nanobind).
# Build: csim/build.sh (from any directory).
cmake_minimum_required(VERSION 3.18...3.28)
project(csim CXX)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

find_path(FFTW3_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW3F_LIBRARY fftw3f REQUIRED)

nanobind_add_module(_csim NB_STATIC src/bindings.cpp src/sim.cpp src/fft.cpp src/text.cpp src/text_broad.cpp src/sampler.cpp
                    src/stream.cpp src/noise.cpp)
find_package(Threads REQUIRED)
target_link_libraries(_csim PRIVATE Threads::Threads)
target_include_directories(_csim PRIVATE src ${FFTW3_INCLUDE_DIR})
target_link_libraries(_csim PRIVATE ${FFTW3F_LIBRARY})
# -O3, the build machine's ISA (the simulator only runs on the training machine)
target_compile_options(_csim PRIVATE -O3 -march=native -fopenmp-simd -Wall -Wextra -Wno-unused-parameter)
