# Builds the parts that need no GPU on a machine gufo itself does not support,
# such as a Mac, against the headers and sources of a gufo checkout:
#
#   cmake -S dev -B build/dev -G Ninja -DGUFO_SOURCE_DIR=<gufo checkout>
#   cmake --build build/dev && ctest --test-dir build/dev
#
# The HIP kernels run through an emulation on the CPU, which checks their logic
# and nothing else. No test here loads a model. The product build is
# extension.cmake, inside gufo.
cmake_minimum_required(VERSION 3.27)
project(heartmula_dev LANGUAGES CXX)
set(GUFO_SOURCE_DIR "" CACHE PATH "gufo checkout")
if(NOT EXISTS "${GUFO_SOURCE_DIR}/include/gufo/ext/registry.hpp")
  message(FATAL_ERROR "set GUFO_SOURCE_DIR to a gufo checkout")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()
find_package(Threads REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(CARGO cargo REQUIRED)

# gufo reads JSON and safetensors in Rust.
configure_file(rust/Cargo.toml.in rust/Cargo.toml @ONLY)
file(WRITE "${CMAKE_BINARY_DIR}/rust/src/lib.rs"
  "pub use gufo_gguf; pub use gufo_json; pub use gufo_safetensors;\n")
set(rust_library "${CMAKE_BINARY_DIR}/rust/target/release/libgufo_host_dev.a")
add_custom_command(OUTPUT "${rust_library}"
  COMMAND "${CARGO}" build --release --quiet
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/rust"
  DEPENDS "${CMAKE_BINARY_DIR}/rust/Cargo.toml")
add_custom_target(rust_formats DEPENDS "${rust_library}")

file(GLOB format_includes "${GUFO_SOURCE_DIR}/src/formats/*/include")
add_library(gufo_host STATIC
  "${GUFO_SOURCE_DIR}/src/formats/json/cpp/json.cpp"
  "${GUFO_SOURCE_DIR}/src/formats/safetensors/cpp/safetensors.cpp"
  "${GUFO_SOURCE_DIR}/src/platform/os/mapped_file.cpp")
add_dependencies(gufo_host rust_formats)
if(APPLE)
  set_source_files_properties("${GUFO_SOURCE_DIR}/src/platform/os/mapped_file.cpp"
    PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/darwin_compat.hpp")
endif()
target_include_directories(gufo_host PUBLIC
  "${GUFO_SOURCE_DIR}" "${GUFO_SOURCE_DIR}/include" ${format_includes})
target_link_libraries(gufo_host PUBLIC "${rust_library}" ICU::uc Threads::Threads)

set(root "${CMAKE_CURRENT_SOURCE_DIR}/..")
add_library(model STATIC
  ${root}/checkpoint.cpp
  ${root}/codec.cpp
  ${root}/config.cpp
  ${root}/language_model.cpp
  ${root}/protocol.cpp
  ${root}/sampler.cpp
  ${root}/tokenizer.cpp
  ${root}/tests/support/cpu_ops.cpp)
target_include_directories(model PUBLIC ${root})
target_link_libraries(model PUBLIC gufo_host)
target_compile_options(model PRIVATE -Wall -Wextra)
if(APPLE)
  target_compile_definitions(model PRIVATE ACCELERATE_NEW_LAPACK
    "HEARTMULA_CBLAS=<Accelerate/Accelerate.h>")
  target_link_libraries(model PUBLIC "-framework Accelerate")
endif()

add_executable(cpu_test ${root}/tests/cpu_test.cpp)
target_link_libraries(cpu_test PRIVATE model)
add_test(NAME cpu COMMAND cpu_test)

set(kernels "${CMAKE_BINARY_DIR}/kernels_emulated.cpp")
add_custom_command(OUTPUT "${kernels}"
  COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/hip_emulation/translate.py
    ${root}/hip/kernels.hip "${kernels}"
  DEPENDS ${root}/hip/kernels.hip hip_emulation/translate.py)
add_executable(ops_test
  ${root}/tests/hip_ops_test.cpp
  ${root}/hip/hip_ops.cpp
  "${kernels}"
  hip_emulation/emulation.cpp)
target_include_directories(ops_test PRIVATE hip_emulation)
target_compile_options(ops_test PRIVATE -Wno-deprecated-declarations)
target_link_libraries(ops_test PRIVATE model)
add_test(NAME ops COMMAND ops_test)
