target_sources(_cluster_legals PRIVATE
    cluster_legals_gpu_kernel.cu
    utils_gpu_interface.cu
)
target_include_directories(_cluster_legals PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_compile_definitions(_cluster_legals PRIVATE ENABLE_GPU=1)
target_link_libraries(_cluster_legals PRIVATE CUDA::cublas)
set_target_properties(_cluster_legals PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)
if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set_property(TARGET _cluster_legals PROPERTY CUDA_ARCHITECTURES native)
else()
    set_property(TARGET _cluster_legals PROPERTY CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
