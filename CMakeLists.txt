cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(torch_webgpu LANGUAGES CXX)
endif()

if(NOT EMSCRIPTEN OR NOT CMAKE_SIZEOF_VOID_P EQUAL 4)
    message(FATAL_ERROR "The CMake target requires Emscripten wasm32. Use the Python build for native Dawn.")
endif()

set(TORCH_WEBGPU_TORCH_TARGET torch_python CACHE STRING "Target providing Wasm Torch headers and libraries")
set(TORCH_WEBGPU_PYTHON_TARGET Python3::Python CACHE STRING "Target providing Wasm CPython headers and library")
foreach(dependency IN ITEMS "${TORCH_WEBGPU_TORCH_TARGET}" "${TORCH_WEBGPU_PYTHON_TARGET}")
    if(NOT TARGET "${dependency}")
        message(FATAL_ERROR "The Wasm backend requires the host target ${dependency}")
    endif()
endforeach()

file(GLOB_RECURSE backend_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/ops/*.cpp")
add_library(torch_webgpu_wasm_archive STATIC ${backend_sources}
    wasm/webgpu-proxy.cpp
    wasm/webgpu-python.cpp)
set_target_properties(torch_webgpu_wasm_archive PROPERTIES CXX_SCAN_FOR_MODULES OFF POSITION_INDEPENDENT_CODE ON)
target_compile_features(torch_webgpu_wasm_archive PRIVATE cxx_std_20)
target_compile_definitions(torch_webgpu_wasm_archive PRIVATE TORCH_WEBGPU_TORCH_2_7)
target_compile_options(torch_webgpu_wasm_archive PRIVATE -pthread -fexceptions --use-port=emdawnwebgpu -fno-strict-aliasing)
target_include_directories(torch_webgpu_wasm_archive PRIVATE csrc wasm/include)
target_link_libraries(torch_webgpu_wasm_archive PRIVATE
    "${TORCH_WEBGPU_TORCH_TARGET}" "${TORCH_WEBGPU_PYTHON_TARGET}")

add_library(torch_webgpu_wasm INTERFACE)
add_library(torch_webgpu::wasm ALIAS torch_webgpu_wasm)
target_include_directories(torch_webgpu_wasm INTERFACE wasm/include)
target_compile_options(torch_webgpu_wasm INTERFACE -pthread -fexceptions)
target_link_libraries(torch_webgpu_wasm INTERFACE "$<LINK_LIBRARY:WHOLE_ARCHIVE,torch_webgpu_wasm_archive>")
target_link_options(torch_webgpu_wasm INTERFACE -pthread -fexceptions --use-port=emdawnwebgpu
    "LINKER:--wrap=wgpuInstanceWaitAny" "LINKER:--wrap=wgpuQueueWriteBuffer"
    "SHELL:--js-library \"${CMAKE_CURRENT_SOURCE_DIR}/wasm/webgpu-upload.js\"")
set_property(TARGET torch_webgpu_wasm APPEND PROPERTY INTERFACE_LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/wasm/webgpu-upload.js")

set(proxy_list "${CMAKE_CURRENT_SOURCE_DIR}/wasm/webgpu-proxy.inc")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${proxy_list}")
file(STRINGS "${proxy_list}" proxies REGEX "^TORCH_WEBGPU_PROXY")
foreach(proxy IN LISTS proxies)
    if(NOT proxy MATCHES " (wgpu[A-Za-z0-9_]+),$")
        message(FATAL_ERROR "Could not read the WebGPU symbol in ${proxy}")
    endif()
    target_link_options(torch_webgpu_wasm INTERFACE "LINKER:--wrap=${CMAKE_MATCH_1}")
endforeach()

option(TORCH_WEBGPU_BUILD_BROWSER_TEST "Build the embedded Python browser test" OFF)
if(TORCH_WEBGPU_BUILD_BROWSER_TEST)
    add_subdirectory(wasm/tests)
endif()
