// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  A Kinect v2 (Kinect for Windows v2) as a source of depth frames and point clouds, through the Olli1080 fork of libfreenect2.
 *
 * Only built with the CMake option GVL_WITH_KINECT (define GVL_WITH_KINECT, vcpkg feature "kinect", package freenect2); the class replaces the
 * removed CUDA class helpers/Kinect (PCL OpenNI2, Kinect v1). The frames go through DepthCamera (DepthImage.h): this class only moves bytes from
 * the device. No libfreenect2 header is included here. Details: Agent/knowledge_base/architecture/vulkan_depth_image.md.
 */
#ifndef GPU_VOXELS_VULKAN_KINECT_V2_H_INCLUDED
#define GPU_VOXELS_VULKAN_KINECT_V2_H_INCLUDED

#ifdef GVL_WITH_KINECT

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/DepthImage.h>
#include <gpu_voxels/vulkan/vulkan_common.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// One opened Kinect v2 that streams depth frames (no colour, no infrared consumer). Not copyable; the destructor stops and closes the device.
	class KinectV2
	{
	public:
		struct Options
		{
			/// Serial number of the device to open; empty: the first one found.
			std::string serial_number;
		};

		/// Number of Kinect v2 devices libusb finds (0 without a device or without the WinUSB driver of libfreenect2 on Windows).
		[[nodiscard]] static int device_count();
		/// Serial numbers of all devices found, in the order of the enumeration.
		[[nodiscard]] static std::vector<std::string> serial_numbers();

		/// Opens the device and starts the depth stream; the factory intrinsics of the device are read after the start (DepthCamera).
		/// \throws VulkanError if no device (or none with this serial number) is found, it cannot be opened or the stream does not start
		explicit KinectV2(const Options& options = {});
		~KinectV2();
		KinectV2(KinectV2&&) noexcept;
		KinectV2& operator=(KinectV2&&) noexcept;
		KinectV2(const KinectV2&) = delete;
		KinectV2& operator=(const KinectV2&) = delete;

		[[nodiscard]] const std::string& serial_number() const;
		/// Depth camera with the factory intrinsics of this device.
		[[nodiscard]] const DepthCamera& camera() const;

		/// Waits up to `timeout_ms` for the next depth frame and copies its 512 x 424 values (millimetres, row major; 0, NaN and negative values are invalid).
		/// \return false on a timeout
		/// \throws VulkanError if the frame is not 512 x 424 floats
		[[nodiscard]] bool next_depth_frame(std::vector<float>& raw_depth_mm, int timeout_ms = 1000);
		/// next_depth_frame() and camera().point_cloud(): empty optional on a timeout.
		[[nodiscard]] std::optional<std::vector<Point3f>> next_point_cloud(int timeout_ms = 1000, bool drop_invalid = false);

	private:
		struct Impl;
		std::unique_ptr<Impl> impl_;
	};
}

#endif // GVL_WITH_KINECT
#endif
