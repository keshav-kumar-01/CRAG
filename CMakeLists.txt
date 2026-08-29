cmake_minimum_required(VERSION 3.14)
project(CRAGProject C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 11)

# Paths to dependencies
set(LLAMA_DIR "${CMAKE_SOURCE_DIR}/third_party/llama.cpp")
set(SQLITE_DIR "${CMAKE_SOURCE_DIR}/third_party/sqlite-amalgamation-3460000")

# Tell compiler where header files are (.h)
include_directories(
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include
    ${SQLITE_DIR}
)

# Tell linker where compiled libraries are
link_directories(
    ${LLAMA_DIR}/build/src/Release
    ${LLAMA_DIR}/build/ggml/src/Release
    ${LLAMA_DIR}/build/common/Release
)

# Compile main.c and sqlite3.c together
add_executable(main src/main.c ${SQLITE_DIR}/sqlite3.c)

# Link the AI engine
target_link_libraries(main 
    llama 
    ggml 
    ggml-cpu 
    ggml-base
)