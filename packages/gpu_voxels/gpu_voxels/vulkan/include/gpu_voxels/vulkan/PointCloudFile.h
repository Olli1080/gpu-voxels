// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Host point cloud readers (.xyz, .pcd, .binvox) and the box of voxels for insertBoxIntoMap (slice S7-2).
 *
 * Counterparts of file_handling::PointcloudFileHandler (XyzFileReader, PcdFileReader, BinvoxFileReader) and
 * geometry_generation::createBoxOfPoints. No CUDA or thrust; .pcd files are read with PCL (option GVL_WITH_PCL, like the CUDA reader); differences are listed in
 * Agent/knowledge_base/architecture/vulkan_gpu_voxels_files.md.
 */
#ifndef GPU_VOXELS_VULKAN_POINT_CLOUD_FILE_H_INCLUDED
#define GPU_VOXELS_VULKAN_POINT_CLOUD_FILE_H_INCLUDED

#include <cstdint>
#include <filesystem>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_common.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// A file that cannot be opened, has an unknown extension or is malformed (CUDA: logs and returns false). Derived from
	/// VulkanError; GpuVoxels::insert_point_cloud_from_file turns exactly this one into `false`.
	class PointCloudFileError : public VulkanError
	{
	public:
		using VulkanError::VulkanError;
	};

	/// Plain text, one point per line: the first three numbers of the line. Empty lines and lines that do not start with three
	/// numbers (comments, a header like "x y z") are skipped, further columns (normals, colours) are ignored (CUDA reads every
	/// triple of a line as a point, so a line with six numbers gives two points).
	[[nodiscard]] std::vector<Point3f> read_xyz_file(const std::filesystem::path& file);

	/// Point cloud data (.pcd) read by PCL (pcl::io::loadPCDFile<pcl::PointXYZ>, as the CUDA reader does): every format PCL reads, all
	/// points including NaN ones of organised clouds. \throws PointCloudFileError if the file is missing or PCL cannot read it, and always in
	/// a build without GVL_WITH_PCL (the macro _BUILD_GVL_WITH_PCL_SUPPORT_ is then not defined).
	[[nodiscard]] std::vector<Point3f> read_pcd_file(const std::filesystem::path& file);

	/// Binvox (any version of the header with dim / translate / scale / data, run length coded): one point per filled voxel,
	/// `scale / width * index + translate` per axis, x outermost, then z, then y (as CUDA). A file whose data ends before the
	/// volume is filled or has a run beyond it is an error (CUDA: the first is silently accepted).
	[[nodiscard]] std::vector<Point3f> read_binvox_file(const std::filesystem::path& file);

	/// Reader by extension (.xyz, .pcd, .binvox, case insensitive). \throws PointCloudFileError for any other extension
	[[nodiscard]] std::vector<Point3f> read_point_cloud_file(const std::filesystem::path& file);

	/// Moves the cloud so that its minimum on every axis is 0 (CUDA shiftPointCloudToZero). Points that are not finite are
	/// left alone and do not take part in the minimum; an empty cloud stays empty (CUDA: undefined).
	void shift_point_cloud_to_zero(std::vector<Point3f>& points);

	struct PointCloudLoadOptions
	{
		bool shift_to_zero = false;
		Point3f offset{ 0.0f, 0.0f, 0.0f };
		float scaling = 1.0f;
	};

	/// CUDA PointcloudFileHandler::loadPointCloud: reads `model_path / file` (an absolute `file` replaces `model_path`), shifts to
	/// zero if asked, then `p = scaling * p + offset` (so the offset is added after the shift and the scaling).
	[[nodiscard]] std::vector<Point3f> load_point_cloud(const std::filesystem::path& file, const std::filesystem::path& model_path = {},
		const PointCloudLoadOptions& options = {});

	/// Voxel coordinates of a box (CUDA createBoxOfPoints with a voxel side length).
	struct BoxVoxels
	{
		std::vector<Coord3ui> coordinates; ///< x outermost, z innermost; only voxels below `limit` on every axis
		uint64_t total = 0;                ///< voxels of the box before clipping to the limit
	};

	/// Most coordinates one call generates (after clipping to the limit).
	inline constexpr uint64_t kMaxBoxVoxels = uint64_t(1) << 26;

	/// The voxels from floor(max(min, 0) / side) to ceil(max / side) INCLUSIVE on every axis (the upper corner voxel is included
	/// even when max is a multiple of the side), stepping round(spacing / side) voxels (at least 1; CUDA hangs for 0) in float
	/// arithmetic like CUDA. Voxels at or beyond `limit` are not generated (and counted in `total` only).
	/// \throws VulkanError for a side length or spacing that is not positive and finite, a corner that is not finite or has a
	///         voxel coordinate beyond +-2^31, a box that is empty (voxel minimum above maximum; CUDA throws std::exception), or
	///         more than kMaxBoxVoxels voxels inside the limit
	[[nodiscard]] BoxVoxels box_voxel_coordinates(Point3f min, Point3f max, float spacing, float voxel_side_length, Dim3ui limit);

	/// Most points one load_height_map call returns.
	inline constexpr uint64_t kMaxHeightMapPoints = uint64_t(1) << 26;

	struct HeightMapOptions
	{
		uint64_t bottom_start_height = 0;  ///< first grey level (height step) that can give a point
		uint64_t ceiling_end_height = 255; ///< last grey level that can give a point
		float meter_per_pixel = 1.0f;      ///< x and y size of a pixel
		float meter_per_greyshade = 1.0f;  ///< z size of one grey level
		Point3f metric_offset{ 0.0f, 0.0f, 0.0f };
	};

	/// CUDA file_handling::HeightMapLoader (the helper only; the Vulkan class takes the points like any other cloud). Reads 8 bit greyscale images
	/// (every format stb_image decodes, no alpha channel) `model_path / bottom_map` and `model_path / ceiling_map` (an empty name means no such map) and
	/// returns, for every pixel (x, y) and every height h in [bottom_start_height, ceiling_end_height] with `bottom value >= h` or `ceiling value <= h`, the
	/// point ((0.5 + x) * meter_per_pixel, (0.5 + height - y) * meter_per_pixel, (0.5 + h) * meter_per_greyshade) + metric_offset (row 0 of the image is
	/// the top, so y grows upwards). Order as in CUDA: h outermost, then x, then y. Without any map the result is empty. Differences: a map that cannot be
	/// read, is not greyscale or differs in size from the bottom map is an error (CUDA logs and goes on without it, and reads uninitialised sizes when only
	/// the ceiling map is given; here the ceiling map alone is fine), and more than kMaxHeightMapPoints points are refused.
	/// \throws PointCloudFileError for a map that cannot be used, VulkanError for scales or an offset that are not finite or for too many points
	[[nodiscard]] std::vector<Point3f> load_height_map(const std::filesystem::path& bottom_map, const std::filesystem::path& ceiling_map,
		const std::filesystem::path& model_path, const HeightMapOptions& options = {});
}

#endif
