project(gpu_voxels_logging
  LANGUAGES CXX
)
add_library(${PROJECT_NAME})

set(INCLUDE_DIR include/gpu_voxels/logging)

#generate_export_header(${PROJECT_NAME} 
#  EXPORT_MACRO_NAME
#    ICL_CORE_IMPORT_EXPORT
#  EXPORT_FILE_NAME
#    "${CMAKE_CURRENT_SOURCE_DIR}/${INCLUDE_DIR}/ImportExport.h"
#)

target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_sources(${PROJECT_NAME}
  PRIVATE    
    src/logging.cpp
    src/logging_gpu_voxels.cpp
    src/logging_gpu_voxels_helpers.cpp
    src/logging_cuda.cpp
    src/logging_voxelmap.cpp
    src/logging_voxellist.cpp
    src/logging_primitive_array.cpp
    src/logging_robot.cpp
    src/logging_octree.cpp
  PUBLIC FILE_SET HEADERS 
  BASE_DIRS ${INCLUDE_DIR}
  FILES
    ${INCLUDE_DIR}/logging.h
    ${INCLUDE_DIR}/perf_mon.h
    ${INCLUDE_DIR}/logging_gpu_voxels.h
    ${INCLUDE_DIR}/logging_gpu_voxels_helpers.h
    ${INCLUDE_DIR}/logging_cuda.h
    ${INCLUDE_DIR}/logging_voxelmap.h
    ${INCLUDE_DIR}/logging_voxellist.h
    ${INCLUDE_DIR}/logging_primitive_array.h
    ${INCLUDE_DIR}/logging_robot.h
    ${INCLUDE_DIR}/logging_octree.h
#    ${INCLUDE_DIR}/ImportExport.h
)

# spdlog (found in cmake/FindDependencies.cmake) is only used inside logging.cpp; the headers (also used from .cu files) do not include it
target_link_libraries(${PROJECT_NAME}
  PRIVATE
    spdlog::spdlog
)

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_20)
#target_compile_definitions(${PROJECT_NAME} PUBLIC _IC_BUILDER_GPU_VOXELS_LOGGING_)
target_compile_options(${PROJECT_NAME} INTERFACE
    # If using CUDA w/ NVCC...
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Wno-deprecated-gpu-targets>
  )
set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_ARCHITECTURES ${GVL_CUDA_ARCHITECTURES})

install(
  TARGETS 
    ${PROJECT_NAME}
  EXPORT
    gpu_voxels-targets
  LIBRARY
    DESTINATION lib
  FILE_SET HEADERS
    DESTINATION ${INCLUDE_DIR}
)

#add_subdirectory(tests)
