cmake_minimum_required(VERSION 3.24)
project(m1_llm LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# llama.cpp supplies the GGUF header parser and the tokenizer. Its compute
# backends are switched off: this project does the math.
set(BUILD_SHARED_LIBS OFF)
foreach(option GGML_CPU GGML_METAL GGML_BLAS GGML_ACCELERATE GGML_OPENMP GGML_CCACHE
               LLAMA_BUILD_IS_DEV LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS
               LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP)
  set(${option} OFF)
endforeach()

include(FetchContent)
FetchContent_Declare(llama_cpp
  URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/44d50873b56b568c28ef2ad8d6445069feaa9fbd
  URL_HASH SHA256=c4ff42917031c3e4b8c7ca1ce3895283aaf24e18c6985d64d7006ef9a7f5cae4)
FetchContent_MakeAvailable(llama_cpp)

add_library(backend STATIC src/backend_scalar.cpp)
add_executable(m1-llm src/main.cpp src/engine.cpp src/model.cpp src/gguf_file.cpp
                      src/tokenizer.cpp)
target_link_libraries(m1-llm PRIVATE backend llama)

enable_testing()
add_executable(test_backend tests/test_backend.cpp)
target_link_libraries(test_backend PRIVATE backend)
add_test(NAME backend COMMAND test_backend)

foreach(target backend m1-llm test_backend)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()
