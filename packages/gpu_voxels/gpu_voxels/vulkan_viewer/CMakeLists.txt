# Window part of the in-process Vulkan viewer (GLFW) and the gvl_viewer program. The viewer core (extraction of cubes, renderer, offscreen target, orbit
# camera, scene, style file) is gpu_voxels_vulkan_view and needs no window system. No separate viewer process, no Boost.Interprocess.
project(gpu_voxels_vulkan_viewer
  LANGUAGES CXX
)
add_library(${PROJECT_NAME})

set(INCLUDE_DIR include/gpu_voxels/vulkan_viewer)

target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_sources(${PROJECT_NAME}
  PRIVATE
    src/ViewerWindow.cpp
  PUBLIC FILE_SET HEADERS
  BASE_DIRS ${INCLUDE_DIR}
  FILES
    ${INCLUDE_DIR}/ViewerWindow.h
)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
    gpu_voxels_vulkan_view
  PRIVATE
    glfw
    GPUOpen::VulkanMemoryAllocator
)

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_20)

# The program: a window (or --png: an offscreen image) with a demo scene or a point cloud file.
add_executable(gvl_viewer src/viewer_main.cpp)
target_link_libraries(gvl_viewer PRIVATE ${PROJECT_NAME})
target_compile_features(gvl_viewer PRIVATE cxx_std_20)

# The live Kinect v2 demo (the Vulkan version of DistanceKinectDemo): needs the Kinect device class (option GVL_WITH_KINECT).
set(GVL_KINECT_DEMO_TARGETS "")
if(GVL_WITH_KINECT)
  add_executable(gvl_kinect_demo src/kinect_demo_main.cpp)
  target_link_libraries(gvl_kinect_demo PRIVATE ${PROJECT_NAME})
  target_compile_features(gvl_kinect_demo PRIVATE cxx_std_20)
  set(GVL_KINECT_DEMO_TARGETS gvl_kinect_demo)
endif()

install(
  TARGETS
    ${PROJECT_NAME}
    gvl_viewer
    ${GVL_KINECT_DEMO_TARGETS}
  EXPORT
    gpu_voxels-targets
  LIBRARY
    DESTINATION lib
  RUNTIME
    DESTINATION bin
  FILE_SET HEADERS
    DESTINATION ${INCLUDE_DIR}
)
