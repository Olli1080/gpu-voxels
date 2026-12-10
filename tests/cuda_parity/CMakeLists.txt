# CUDA side of the parity checks (only with GVL_BACKEND_CUDA). The programs print results that tests/vulkan/test_cuda_parity.cpp compares against
# (golden files in golden/). Run them by hand; they are not CTest cases (they need a CUDA device and are only used to record the golden files).
add_executable(cuda_collisions_dump cuda_collisions_dump.cu)
target_link_libraries(cuda_collisions_dump PRIVATE gpu_voxels)
target_compile_features(cuda_collisions_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_collisions_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_collisions_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_ops_dump cuda_ops_dump.cu)
target_link_libraries(cuda_ops_dump PRIVATE gpu_voxels)
target_compile_features(cuda_ops_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_ops_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_ops_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_octree_dump cuda_octree_dump.cu)
target_link_libraries(cuda_octree_dump PRIVATE gpu_voxels)
target_compile_features(cuda_octree_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_octree_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_octree_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_height_dump cuda_height_dump.cu)
target_link_libraries(cuda_height_dump PRIVATE gpu_voxels)
target_compile_features(cuda_height_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_height_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_height_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_sensor_dump cuda_sensor_dump.cu)
target_link_libraries(cuda_sensor_dump PRIVATE gpu_voxels)
target_compile_features(cuda_sensor_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_sensor_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_sensor_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_distance_dump cuda_distance_dump.cu)
target_link_libraries(cuda_distance_dump PRIVATE gpu_voxels)
target_compile_features(cuda_distance_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_distance_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_distance_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_counting_dump cuda_counting_dump.cu)
target_link_libraries(cuda_counting_dump PRIVATE gpu_voxels)
target_compile_features(cuda_counting_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_counting_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_counting_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

add_executable(cuda_rebuild_dump cuda_rebuild_dump.cu)
target_link_libraries(cuda_rebuild_dump PRIVATE gpu_voxels)
target_compile_features(cuda_rebuild_dump PRIVATE cxx_std_20)
set_property(TARGET cuda_rebuild_dump PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET cuda_rebuild_dump PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})
