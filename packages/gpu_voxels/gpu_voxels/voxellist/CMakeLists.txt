project(gpu_voxels_voxellist
  LANGUAGES CXX CUDA
)

# K5: voxelmap and voxellist depend on each other (list x map collisions and merges on one side, maps that merge and collide with lists on the other), so they are ONE
# library now: the sources and headers of the lists are added to the target gpu_voxels_voxelmap. gpu_voxels_voxellist stays as an interface target that links it, so
# every `target_link_libraries(... gpu_voxels_voxellist)` keeps working. The octree library sits above both (it needs maps and lists, they do not need it).

set(INCLUDE_DIR include/gpu_voxels/voxellist)
set(VOXELLIST_DIR ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(gpu_voxels_voxelmap PUBLIC
    $<BUILD_INTERFACE:${VOXELLIST_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_sources(gpu_voxels_voxelmap
  PRIVATE
    ${VOXELLIST_DIR}/src/AbstractVoxelList.cu
    ${VOXELLIST_DIR}/src/BitVoxelList.cu
    ${VOXELLIST_DIR}/src/CountingVoxelList.cu
    ${VOXELLIST_DIR}/src/TemplateVoxelList.cu
    ${VOXELLIST_DIR}/src/VoxelList.cu
    ${VOXELLIST_DIR}/src/VoxelListOperations.cu
  PUBLIC FILE_SET voxellist_headers TYPE HEADERS
  BASE_DIRS ${VOXELLIST_DIR}/${INCLUDE_DIR}
  FILES
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/AbstractVoxelList.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/BitVoxelList.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/BitVoxelList.hpp
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/CountingVoxelList.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/TemplateVoxelList.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/TemplateVoxelList.hpp
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/VoxelList.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/kernels/VoxelListOperations.h
    ${VOXELLIST_DIR}/${INCLUDE_DIR}/kernels/VoxelListOperations.hpp
)

add_library(${PROJECT_NAME} INTERFACE)
target_link_libraries(${PROJECT_NAME} INTERFACE gpu_voxels_voxelmap)

# the file set voxellist_headers is installed by the install() of gpu_voxels_voxelmap
install(
  TARGETS
    ${PROJECT_NAME}
  EXPORT
    gpu_voxels-targets
)

#add_subdirectory(tests)
