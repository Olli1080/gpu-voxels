# gpu_voxels unit tests (GoogleTest). Use gvl_add_test() from cmake/Tests.cmake for every test target.
include("${CMAKE_CURRENT_LIST_DIR}/test_categories.cmake")

# Backend-independent tests: always built.
gvl_add_test(test_build_config
  SOURCES smoke/test_build_config.cpp
  DEFINITIONS
    GVL_TEST_EXPECT_CUDA=$<BOOL:${GVL_BACKEND_CUDA}>
    GVL_TEST_EXPECT_VULKAN=$<BOOL:${GVL_BACKEND_VULKAN}>)

# The stream logging of the CUDA backend (the replacement of icl_core_logging): levels, stream names, line format.
if(GVL_BACKEND_CUDA)
  gvl_add_test(test_logging
    SOURCES smoke/test_logging.cpp
    LIBS gpu_voxels_logging)
endif()

# Host Morton code and the CPU octree reference (no GPU needed; the reference is the oracle of the octree tests).
gvl_add_test(test_octree_reference
  SOURCES octree/test_octree_reference.cpp octree/test_octree_dynamic_reference.cpp octree/test_octree_dynamic_reference_prob.cpp octree/test_octree_dynamic_reference_levels.cpp)
target_include_directories(test_octree_reference PRIVATE
  "${CMAKE_SOURCE_DIR}/packages/gpu_voxels/gpu_voxels/vulkan/include")

# Backend tests, guarded by the backend option.
if(GVL_BACKEND_VULKAN)
  add_subdirectory(vulkan)
endif()
if(GVL_BACKEND_CUDA)
  add_subdirectory(cuda_parity)
  if(GVL_WITH_PCL)
    # the .pcd reader of the CUDA helpers (PCL), on the model files
    gvl_add_test(test_cuda_pcd_reader
      SOURCES smoke/test_cuda_pcd_reader.cpp
      LIBS gpu_voxels_helpers
      DEFINITIONS "GVL_TEST_MODEL_DIR=\"${CMAKE_SOURCE_DIR}/packages/gpu_voxels/models\"")
  endif()
endif()
