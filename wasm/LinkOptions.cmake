function(torch_webgpu_link_options target js_root)
    target_link_options(${target} INTERFACE -pthread -fexceptions --use-port=emdawnwebgpu
        "LINKER:--wrap=wgpuInstanceWaitAny" "LINKER:--wrap=wgpuQueueWriteBuffer"
        "SHELL:--js-library \"${js_root}/webgpu-requests.js\""
        "SHELL:--js-library \"${js_root}/webgpu-upload.js\"")
    set_property(TARGET ${target} APPEND PROPERTY INTERFACE_LINK_DEPENDS
        "${js_root}/webgpu-requests.js" "${js_root}/webgpu-upload.js")

    set(proxy_list "${js_root}/webgpu-proxy.inc")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${proxy_list}")
    file(STRINGS "${proxy_list}" proxies REGEX "^TORCH_WEBGPU_PROXY")
    foreach(proxy IN LISTS proxies)
        if(NOT proxy MATCHES " (wgpu[A-Za-z0-9_]+),$")
            message(FATAL_ERROR "Could not read the WebGPU symbol in ${proxy}")
        endif()
        target_link_options(${target} INTERFACE "LINKER:--wrap=${CMAKE_MATCH_1}")
    endforeach()

endfunction()
