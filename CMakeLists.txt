# elmd -- experimental language model: Track 1 core + Track 2 learner + baselines.
# CPU-only by default. CUDA kernels are added automatically when a CUDA compiler is found (ELMD_CUDA=AUTO),
# forced with -DELMD_CUDA=ON, or disabled with -DELMD_CUDA=OFF. The CUDA code is UNTESTED.
cmake_minimum_required(VERSION 3.20)
project(elmd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(ELMD_CUDA AUTO CACHE STRING "Build CUDA kernels: AUTO, ON or OFF")
option(ELMD_NATIVE "Optimise for the build machine's CPU (-march=native / /arch:AVX2)" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /Zc:__cplusplus /EHsc /utf-8 /wd4244 /wd4267)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
  if(ELMD_NATIVE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
  endif()
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
  if(ELMD_NATIVE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  endif()
endif()

find_package(OpenMP)  # optional: everything still builds and runs single-threaded without it

set(ELMD_SOURCES
  src/nn/nn.cpp
  src/models/core_model.cpp
  src/models/core_plug.cpp
  src/models/baselines.cpp
  src/learner/learner.cpp
  src/learner/csr.cpp
  src/data/data.cpp
  src/data/recall.cpp
  src/train/evals.cpp)

function(elmd_lib name real)
  add_library(${name} STATIC ${ELMD_SOURCES})
  target_include_directories(${name} PUBLIC src/include)
  target_compile_definitions(${name} PUBLIC ELMD_REAL=${real})
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${name} PUBLIC OpenMP::OpenMP_CXX)
  endif()
endfunction()

elmd_lib(elmd_lib float)
elmd_lib(elmd_lib_f64 double)  # double precision copy, used only by the gradient check

add_executable(elmd_train src/train/train_main.cpp)
target_link_libraries(elmd_train PRIVATE elmd_lib)

add_executable(elmd_unit_tests src/tests/unit_tests.cpp)
target_link_libraries(elmd_unit_tests PRIVATE elmd_lib)

add_executable(elmd_gradcheck src/tests/gradcheck.cpp)
target_link_libraries(elmd_gradcheck PRIVATE elmd_lib_f64)

add_executable(puppet_contract_test src/tests/puppet_contract_test.cpp)
target_include_directories(puppet_contract_test PRIVATE src/include)

enable_testing()
add_test(NAME contract COMMAND puppet_contract_test)
add_test(NAME unit COMMAND elmd_unit_tests)
add_test(NAME gradcheck COMMAND elmd_gradcheck)

# ---- optional CUDA ----
set(_want_cuda OFF)
if(ELMD_CUDA STREQUAL "ON")
  set(_want_cuda ON)
elseif(ELMD_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    set(_want_cuda ON)
  endif()
endif()
if(_want_cuda)
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)  # RTX 5070 (Blackwell, sm_120); needs CUDA 12.8+
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  add_library(elmd_cuda STATIC src/cuda/core_scan.cu)
  target_include_directories(elmd_cuda PUBLIC src/include)
  find_package(CUDAToolkit REQUIRED)
  add_executable(elmd_cuda_test src/tests/cuda_scan_test.cpp)
  target_link_libraries(elmd_cuda_test PRIVATE elmd_cuda CUDA::cudart)
  add_test(NAME cuda_scan COMMAND elmd_cuda_test)
  message(STATUS "elmd: CUDA kernels ENABLED (untested code)")
else()
  message(STATUS "elmd: CPU-only build (no CUDA compiler found or ELMD_CUDA=OFF)")
endif()
