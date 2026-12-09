# GPU-Voxels overlay port: the Olli1080 fork of libfreenect2 at a pinned commit (the upstream OpenKinect port and the fork's own overlay port
# differ: the fork's own one builds from a checkout and turns on OpenGL, OpenCL, OpenNI2, audio and Vulkan by default). Only the CPU depth
# pipeline is built here; GPU-Voxels needs depth frames and the factory IR parameters, nothing else.
vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO Olli1080/libfreenect2
    REF c4966d7b614723e65298c4e61e4bf70a24f93ef6
    SHA512 981eebe549d20c73327652780c8544ca5e027d3a7268514d745a05363fa71c829cedae470756d6d579502779dfbc4b9993f7c3db51f89606e9330392510f47ea
    HEAD_REF master
)

vcpkg_find_acquire_program(PKGCONFIG)

if (NOT VCPKG_BUILD_TYPE OR VCPKG_BUILD_TYPE STREQUAL "debug")
    set(path_suffix "/debug")
endif()
if (NOT VCPKG_BUILD_TYPE OR VCPKG_BUILD_TYPE STREQUAL "release")
    set(path_suffix "")
endif()
vcpkg_backup_env_variables(VARS PKG_CONFIG_PATH)
vcpkg_host_path_list(PREPEND ENV{PKG_CONFIG_PATH} "${CURRENT_INSTALLED_DIR}${path_suffix}/lib/pkgconfig")

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    OPTIONS
        "-DPKG_CONFIG_EXECUTABLE=${PKGCONFIG}"
        -DENABLE_CUDA=OFF
        -DENABLE_VAAPI=OFF
        -DENABLE_OPENGL=OFF
        -DENABLE_OPENCL=OFF
        -DENABLE_AUDIO=OFF
        -DENABLE_VULKAN=OFF
        -DBUILD_OPENNI2_DRIVER=OFF
        -DBUILD_PYTHON_BINDINGS=OFF
        -DBUILD_EXAMPLES=OFF
        -DBUILD_STREAMER_RECORDER=OFF
        -DBUILD_PCL_EXAMPLE=OFF
        -DBUILD_ONNX_EXAMPLES=OFF
        -DDOWNLOAD_ONNX_MODELS=OFF
)
vcpkg_restore_env_variables(VARS PKG_CONFIG_PATH)

vcpkg_cmake_install()

vcpkg_cmake_config_fixup(PACKAGE_NAME freenect2 CONFIG_PATH lib/cmake/freenect2)

vcpkg_copy_pdbs()

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/GPL2" "${SOURCE_PATH}/APACHE20")

vcpkg_fixup_pkgconfig()
