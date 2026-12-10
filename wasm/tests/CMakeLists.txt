set(TORCH_WEBGPU_TEST_PYTHON_ROOT "" CACHE PATH "Staged Wasm CPython runtime with the Torch Python package")
if(NOT EXISTS "${TORCH_WEBGPU_TEST_PYTHON_ROOT}/lib/python3.11/site-packages/torch/__init__.py")
    message(FATAL_ERROR "Set TORCH_WEBGPU_TEST_PYTHON_ROOT to the staged Wasm CPython runtime")
endif()

add_executable(torch_webgpu_browser_test main.cpp)
set_target_properties(torch_webgpu_browser_test PROPERTIES SUFFIX ".html")
target_link_libraries(torch_webgpu_browser_test PRIVATE torch_webgpu::wasm "${TORCH_WEBGPU_PYTHON_TARGET}")
target_link_options(torch_webgpu_browser_test PRIVATE
    -sPTHREAD_POOL_SIZE=8 -sINITIAL_MEMORY=64MB -sALLOW_MEMORY_GROWTH
    "SHELL:--preload-file \"${TORCH_WEBGPU_TEST_PYTHON_ROOT}/lib/python3.11@/python/lib/python3.11\""
    "SHELL:--preload-file \"${CMAKE_CURRENT_SOURCE_DIR}/training.py@/training.py\"")
set_property(TARGET torch_webgpu_browser_test APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/training.py")
