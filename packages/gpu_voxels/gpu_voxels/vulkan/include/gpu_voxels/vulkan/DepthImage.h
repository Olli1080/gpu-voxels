// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Depth images of a Kinect v2 style camera as point clouds (host code, no device and no libfreenect2 needed).
 *
 * Replaces the sensor side of the removed CUDA class helpers/Kinect (PCL OpenNI2 grabber, Kinect v1) for the Kinect v2: the depth part of
 * libfreenect2's Registration (undistortDepth, getPointXYZ), re-implemented from its documented formulas so that frames from any source (the
 * libfreenect2 device, a recording, a simulation) can be turned into the points the maps insert. Differences and checks:
 * Agent/knowledge_base/architecture/vulkan_depth_image.md.
 */
#ifndef GPU_VOXELS_VULKAN_DEPTH_IMAGE_H_INCLUDED
#define GPU_VOXELS_VULKAN_DEPTH_IMAGE_H_INCLUDED

#include <cstdint>
#include <span>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_common.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// Intrinsics of a depth camera, the fields of libfreenect2::Freenect2Device::IrCameraParams (pixels; radial k1..k3, tangential p1, p2).
	/// A Kinect v2 stores factory values, a device reports them with getIrCameraParams().
	struct DepthCameraParams
	{
		float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
		float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
		float p1 = 0.0f, p2 = 0.0f;
	};

	inline constexpr uint32_t kKinectV2DepthWidth = 512;
	inline constexpr uint32_t kKinectV2DepthHeight = 424;

	/// Depth frames of one camera: lens distortion table and back projection.
	class DepthCamera
	{
	public:
		/// \throws VulkanError for an image with a zero side or more than 2^26 pixels, or a focal length that is not finite and non-zero, or an
		///         intrinsic parameter that is not finite
		explicit DepthCamera(const DepthCameraParams& params, uint32_t width = kKinectV2DepthWidth, uint32_t height = kKinectV2DepthHeight);

		[[nodiscard]] uint32_t width() const { return width_; }
		[[nodiscard]] uint32_t height() const { return height_; }
		[[nodiscard]] const DepthCameraParams& params() const { return params_; }

		/// For every pixel of the undistorted image (row major) the index of the raw pixel it reads, or -1 when the distorted position lies outside
		/// the image (libfreenect2 distort_map: the position distort(x, y) in float arithmetic, rounded with `(int)(p + 0.5f)`).
		[[nodiscard]] const std::vector<int32_t>& distortion_map() const { return distortion_map_; }

		/// libfreenect2 Registration::undistortDepth: `out[i] = raw[map[i]]`, 0 where the map is -1; nearest neighbour, values (also 0, NaN,
		/// negative) are copied unchanged. Millimetres in and out. \throws VulkanError if `raw_depth_mm` is not width * height values
		[[nodiscard]] std::vector<float> undistort(std::span<const float> raw_depth_mm) const;

		/// libfreenect2 Registration::getPointXYZ for every pixel (row major, r * width + c) of an undistorted image in millimetres: with
		/// z = depth / 1000, x = (c + 0.5 - cx) / fx * z, y = (r + 0.5 - cy) / fy * z (x to the right, y down, z forward, metres). A value that
		/// is not finite or has z <= 0.001 gives (NaN, NaN, NaN), which the maps count as outside; with `drop_invalid` those points are left out
		/// of the result instead. \throws VulkanError if the image has another size
		[[nodiscard]] std::vector<Point3f> to_points(std::span<const float> undistorted_depth_mm, bool drop_invalid = false) const;

		/// undistort() followed by to_points().
		[[nodiscard]] std::vector<Point3f> point_cloud(std::span<const float> raw_depth_mm, bool drop_invalid = false) const;

	private:
		DepthCameraParams params_;
		uint32_t width_, height_;
		std::vector<int32_t> distortion_map_;
	};
}

#endif
