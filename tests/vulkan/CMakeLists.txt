# Vulkan backend tests. They need a Vulkan 1.3 device and, by default, the Khronos validation layer (Vulkan SDK).
# Environment: GVL_ALLOW_NO_VALIDATION=1 permits running without the validation layer,
#              GVL_VULKAN_DEVICE=<index> selects a physical device.
gvl_add_test(test_vulkan
  SOURCES
    vulkan_fixture.cpp
    test_context.cpp
    test_cuda_parity.cpp
    test_cuda_parity_ops.cpp
    test_cuda_parity_small.cpp
    test_cuda_parity_cloud.cpp
    test_cuda_parity_jfa.cpp
    test_cuda_parity_visible.cpp
    test_cuda_parity_octree_edge.cpp
    test_cuda_parity_concurrent.cpp
    test_jump_flood.cpp
    test_meta_cloud_names.cpp
    test_small_functions.cpp
    test_cuda_parity_octree.cpp
    test_cuda_parity_height.cpp
    test_cuda_parity_sensor.cpp
    test_cuda_parity_distance.cpp
    test_cuda_parity_counting.cpp
    test_cuda_parity_rebuild.cpp
    test_cuda_parity_robot.cpp
    test_bit_voxel_map.cpp
    test_clone_dilate_match.cpp
    test_bit_shift_window.cpp
    test_buffer.cpp
    test_device_address.cpp
    test_device_address_faults.cpp
    test_dispatch.cpp
    test_distance_voxel_map.cpp
    test_distance_pba.cpp
    test_gpu_voxels.cpp
    test_gpu_voxels_robots.cpp
    test_gpu_voxels_merge.cpp
    test_gpu_voxels_primitives.cpp
    test_gpu_voxels_disk.cpp
    test_gpu_voxels_examples.cpp
    test_kinematic_chain.cpp
    test_list_map_collisions.cpp
    test_log.cpp
    test_meta_point_cloud.cpp
    test_octree_build.cpp
    test_octree_chunks.cpp
    test_octree_facade.cpp
    test_octree_garbage.cpp
    test_octree_insert.cpp
    test_octree_insert_levels.cpp
    test_octree_insert_sort.cpp
    test_octree_rebuild.cpp
    test_octree_sensor.cpp
    test_octree_timings.cpp
    test_point_cloud_file.cpp
    test_octree_balancer.cpp
    test_octree_checkpoint.cpp
    test_octree_collision.cpp
    test_octree_tree_collision.cpp
    test_morton.cpp
    test_primitives.cpp
    test_size_limits.cpp
    test_prob_sensor.cpp
    test_prob_voxel_map.cpp
    test_voxel_list.cpp
    test_voxel_list_ops.cpp
    test_voxel_index.cpp
    test_height_map.cpp
    test_depth_image.cpp
  LIBS gpu_voxels_vulkan
  DEFINITIONS
    "GVL_TEST_SHADER_DIR=\"${CMAKE_CURRENT_BINARY_DIR}/shaders\""
    "GVL_TEST_MODEL_DIR=\"${CMAKE_SOURCE_DIR}/packages/gpu_voxels/models\""
    "GVL_TEST_PARITY_DIR=\"${CMAKE_SOURCE_DIR}/tests/cuda_parity/golden\"")

if(GVL_WITH_KINECT)
  target_sources(test_vulkan PRIVATE test_kinect_v2.cpp)
endif()

gvl_add_shaders(test_vulkan
  OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders"
  INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/packages/gpu_voxels/gpu_voxels/vulkan/shaders"
  SOURCES
    shaders/add_one.comp
    shaders/bda_chase.comp
    shaders/bda_read.comp
    shaders/bda_write.comp
    shaders/morton_check.comp
    shaders/scale_copy.comp
    shaders/int64_mix.comp)

# Viewer core (cube extraction, renderer, offscreen images, scene, style file): no window system, needs only gpu_voxels_vulkan_view.
if(GVL_VULKAN_VIEW)
  gvl_add_test(test_vulkan_view
    SOURCES test_viewer.cpp
    LIBS gpu_voxels_vulkan_view)
endif()

# Window of the in-process viewer (GLFW, hidden windows): skipped at run time without a window system.
if(GVL_VULKAN_VIEWER)
  gvl_add_test(test_vulkan_viewer_window
    SOURCES test_viewer_window.cpp
    LIBS gpu_voxels_vulkan_viewer)
endif()

# K45 reproducer: plain Vulkan, no gpu_voxels code (many tiny atomicAdd submissions into a multi-MB buffer, CPU histogram as the oracle).
# A tool, not a GoogleTest case (it fails on purpose on the Intel UHD): run build/.../k45_repro.exe, see tests/vulkan/k45_repro/k45_repro.cpp.
add_executable(k45_repro k45_repro/k45_repro.cpp)
target_compile_features(k45_repro PRIVATE cxx_std_20)
target_link_libraries(k45_repro PRIVATE Vulkan::Vulkan)
target_compile_definitions(k45_repro PRIVATE "K45_SHADER_PATH=\"${CMAKE_CURRENT_BINARY_DIR}/shaders/k45_stress.comp.spv\"")
gvl_add_shaders(k45_repro
  OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders"
  SOURCES k45_repro/k45_stress.comp)
