cmake_minimum_required(VERSION 3.20)
project(strict_polygon_barrier LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)

find_path(GMP_INCLUDE_DIR gmpxx.h REQUIRED)
find_library(GMPXX_LIBRARY gmpxx REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
find_path(MPFR_INCLUDE_DIR mpfr.h REQUIRED)
find_library(MPFR_LIBRARY mpfr REQUIRED)

add_library(strict_barrier STATIC
  cpp/src/json_sha256.cpp
  cpp/src/exact_geom.cpp
  cpp/src/open_barrier.cpp
  cpp/src/closed_barrier.cpp
  cpp/src/finishing.cpp
)

target_include_directories(strict_barrier
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
    ${GMP_INCLUDE_DIR}
    ${MPFR_INCLUDE_DIR}
)

target_compile_options(strict_barrier PRIVATE
  -O3
  -march=native
  -Wall
  -Wextra
)

target_link_libraries(strict_barrier
  PUBLIC
    OpenMP::OpenMP_CXX
    ${MPFR_LIBRARY}
    ${GMPXX_LIBRARY}
    ${GMP_LIBRARY}
)

add_executable(rsa_ladder_prefill cpp/src/rsa_ladder_prefill.cpp)
target_link_libraries(rsa_ladder_prefill PRIVATE strict_barrier)
target_compile_options(rsa_ladder_prefill PRIVATE -O3 -march=native -fno-fast-math)

add_executable(strict_barrier_cli cpp/src/cli_main.cpp)
target_link_libraries(strict_barrier_cli PRIVATE strict_barrier)
target_compile_options(strict_barrier_cli PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(strict_barrier_tests cpp/tests/test_cpp.cpp)
target_link_libraries(strict_barrier_tests PRIVATE strict_barrier)
target_compile_options(strict_barrier_tests PRIVATE -O3 -march=native -Wall -Wextra)

enable_testing()
add_test(NAME strict_barrier_cpp_tests COMMAND strict_barrier_tests
         WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
