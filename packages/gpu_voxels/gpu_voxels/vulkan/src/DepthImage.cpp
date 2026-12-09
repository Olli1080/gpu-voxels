// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

#include <gpu_voxels/vulkan/DepthImage.h>

#include <cmath>
#include <limits>
#include <string>

namespace gpu_voxels::vulkan
{
	namespace
	{
		constexpr uint64_t kMaxPixels = uint64_t(1) << 26;

		/// libfreenect2 roundPosition: (int)(p + 0.5f), -1 for a value that is not in (-1e6, 1e6) (NaN included).
		int round_position(float p)
		{
			p += 0.5f;
			return (p > -1e6f && p < 1e6f) ? static_cast<int>(p) : -1;
		}
	}

	DepthCamera::DepthCamera(const DepthCameraParams& params, uint32_t width, uint32_t height) : params_(params), width_(width), height_(height)
	{
		if (width == 0 || height == 0 || uint64_t(width) * height > kMaxPixels)
			throw VulkanError("DepthCamera: the image needs at least one pixel and at most 2^26");
		const float all[] = { params.fx, params.fy, params.cx, params.cy, params.k1, params.k2, params.k3, params.p1, params.p2 };
		for (const float v : all)
			if (!std::isfinite(v))
				throw VulkanError("DepthCamera: the intrinsic parameters must be finite");
		if (params.fx == 0.0f || params.fy == 0.0f)
			throw VulkanError("DepthCamera: the focal lengths must not be zero");

		// Registration::distort, in float like the library; p1 and p2 are crossed between x and y as there.
		const float fx = params.fx, fy = params.fy, cx = params.cx, cy = params.cy;
		distortion_map_.resize(size_t(width) * height);
		size_t i = 0;
		for (uint32_t y = 0; y < height; ++y)
			for (uint32_t x = 0; x < width; ++x, ++i)
			{
				const float dx = (static_cast<float>(x) - cx) / fx;
				const float dy = (static_cast<float>(y) - cy) / fy;
				const float r2 = dx * dx + dy * dy;
				const float kr = 1.0f + ((params.k3 * r2 + params.k2) * r2 + params.k1) * r2;
				const float mx = fx * (dx * kr + params.p2 * (r2 + 2.0f * dx * dx) + params.p1 * (2.0f * dx * dy)) + cx;
				const float my = fy * (dy * kr + params.p1 * (r2 + 2.0f * dy * dy) + params.p2 * (2.0f * dx * dy)) + cy;
				const int ix = round_position(mx), iy = round_position(my);
				distortion_map_[i] = (ix < 0 || ix >= static_cast<int>(width) || iy < 0 || iy >= static_cast<int>(height)) ? -1 : iy * static_cast<int>(width) + ix;
			}
	}

	std::vector<float> DepthCamera::undistort(std::span<const float> raw_depth_mm) const
	{
		if (raw_depth_mm.size() != distortion_map_.size())
			throw VulkanError("DepthCamera::undistort: expected " + std::to_string(distortion_map_.size()) + " depth values, got " + std::to_string(raw_depth_mm.size()));
		std::vector<float> out(raw_depth_mm.size());
		for (size_t i = 0; i < out.size(); ++i)
			out[i] = distortion_map_[i] < 0 ? 0.0f : raw_depth_mm[static_cast<size_t>(distortion_map_[i])];
		return out;
	}

	std::vector<Point3f> DepthCamera::to_points(std::span<const float> undistorted_depth_mm, bool drop_invalid) const
	{
		if (undistorted_depth_mm.size() != distortion_map_.size())
			throw VulkanError("DepthCamera::to_points: expected " + std::to_string(distortion_map_.size()) + " depth values, got " + std::to_string(undistorted_depth_mm.size()));
		const float bad = std::numeric_limits<float>::quiet_NaN();
		const float cx(params_.cx), cy(params_.cy);
		const float fx(1 / params_.fx), fy(1 / params_.fy);
		std::vector<Point3f> points;
		points.reserve(undistorted_depth_mm.size());
		for (uint32_t r = 0; r < height_; ++r)
			for (uint32_t c = 0; c < width_; ++c)
			{
				const float depth = undistorted_depth_mm[size_t(r) * width_ + c] / 1000.0f; // millimetres to metres
				if (!std::isfinite(depth) || depth <= 0.001)
				{
					if (!drop_invalid)
						points.push_back({ bad, bad, bad });
					continue;
				}
				// The library computes these in double (c + 0.5 is a double) and stores float.
				points.push_back({ static_cast<float>((c + 0.5 - cx) * fx * depth), static_cast<float>((r + 0.5 - cy) * fy * depth), depth });
			}
		return points;
	}

	std::vector<Point3f> DepthCamera::point_cloud(std::span<const float> raw_depth_mm, bool drop_invalid) const
	{
		return to_points(undistort(raw_depth_mm), drop_invalid);
	}
}
