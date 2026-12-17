// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Host operations on a plain point cloud (CUDA PointCloud::transform / scale, 2026-12-17).
 *
 * The Vulkan library has no PointCloud class (decision Q7: a cloud is a std::vector<Point3f>), so the operations of the CUDA class are free
 * functions. They work on the host: the CUDA class runs one thrust::transform on the device, whose result is the same bit for bit
 * (verified: tests/cuda_parity/cuda_cloud_dump.cu; nvcc fuses the multiplications, `p' = t + fma(a, x, fma(b, y, c * z))`, so the host
 * does the same with std::fma). Only the upper 3 x 4 block of the matrix is used (as in CUDA, the last row is ignored).
 */
#ifndef GPU_VOXELS_VULKAN_POINT_CLOUD_OPS_H_INCLUDED
#define GPU_VOXELS_VULKAN_POINT_CLOUD_OPS_H_INCLUDED

#include <span>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// p' = R * p + t for every point (CUDA PointCloud::transform / transformSelf); an empty cloud gives an empty cloud.
	[[nodiscard]] std::vector<Point3f> transform_points(std::span<const Point3f> points, const Matrix4f& transformation);
	void transform_points_in_place(std::span<Point3f> points, const Matrix4f& transformation);

	/// p' = (sx * x, sy * y, sz * z) (CUDA PointCloud::scale / scaleSelf)
	[[nodiscard]] std::vector<Point3f> scale_points(std::span<const Point3f> points, const Point3f& scaling);
	void scale_points_in_place(std::span<Point3f> points, const Point3f& scaling);
}

#endif
