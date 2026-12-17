// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

#include <gpu_voxels/vulkan/PointCloudOps.h>

#include <cmath>

namespace gpu_voxels::vulkan
{
	namespace
	{
		Point3f transformed(const Matrix4f& m, const Point3f& p)
		{
			// the device code of CUDA: result = t; result += R * p, contracted by nvcc to t + fma(a, x, fma(b, y, c * z)) per row
			const auto row = [&](int r) {
				return m(r, 3) + std::fma(m(r, 0), p.x, std::fma(m(r, 1), p.y, m(r, 2) * p.z));
			};
			return { row(0), row(1), row(2) };
		}
	}

	std::vector<Point3f> transform_points(std::span<const Point3f> points, const Matrix4f& transformation)
	{
		std::vector<Point3f> out(points.size());
		for (std::size_t i = 0; i < points.size(); ++i)
			out[i] = transformed(transformation, points[i]);
		return out;
	}

	void transform_points_in_place(std::span<Point3f> points, const Matrix4f& transformation)
	{
		for (Point3f& p : points)
			p = transformed(transformation, p);
	}

	std::vector<Point3f> scale_points(std::span<const Point3f> points, const Point3f& scaling)
	{
		std::vector<Point3f> out(points.size());
		for (std::size_t i = 0; i < points.size(); ++i)
			out[i] = { scaling.x * points[i].x, scaling.y * points[i].y, scaling.z * points[i].z };
		return out;
	}

	void scale_points_in_place(std::span<Point3f> points, const Point3f& scaling)
	{
		for (Point3f& p : points)
			p = { scaling.x * p.x, scaling.y * p.y, scaling.z * p.z };
	}
}
