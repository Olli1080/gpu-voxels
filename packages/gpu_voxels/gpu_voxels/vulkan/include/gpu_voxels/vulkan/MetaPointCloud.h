// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Several point clouds ("sub clouds", e.g. robot links) in one device buffer, with GPU transformation.
 *
 * Counterpart of the CUDA MetaPointCloud: the accumulated points live in one buffer, sub cloud i occupies
 * [offset(i), offset(i) + size(i)). Points are stored as packed floats (x, y, z), stride 12 bytes.
 * Differences to CUDA: no host mirror (download on demand); size mismatches between source and target of a
 * transformation throw VulkanError instead of logging an error and silently doing nothing. Sub clouds can have names (CUDA getCloudName /
 * getCloudNumber / hasCloud, since 2026-12-17); an unknown name in update_cloud(name, ...) throws (CUDA: logs an error and changes nothing).
 */
#ifndef GPU_VOXELS_VULKAN_META_POINT_CLOUD_H_INCLUDED
#define GPU_VOXELS_VULKAN_META_POINT_CLOUD_H_INCLUDED

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/Context.h>
#include <gpu_voxels/vulkan/DeviceBuffer.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// Transformation of one sub cloud.
	struct SubCloudTransform
	{
		uint16_t cloud;
		Matrix4f transform;
	};

	class MetaPointCloud
	{
	public:
		/// One sub cloud per entry of `clouds` (empty sub clouds are allowed).
		MetaPointCloud(Context& context, std::span<const std::vector<Point3f>> clouds);
		/// Sub clouds of the given sizes, all points initialised to (0, 0, 0).
		MetaPointCloud(Context& context, std::span<const uint32_t> cloud_sizes);
		/// As above, sub cloud i has the name names[i] (CUDA: constructor from files with names; every entry is stored, also an empty one).
		/// \throws VulkanError if names.size() != clouds.size() (CUDA logs an error and gives no names)
		MetaPointCloud(Context& context, std::span<const std::vector<Point3f>> clouds, std::span<const std::string> names);
		/// One sub cloud per file (CUDA constructor from files: `model_path / file`, see load_point_cloud), named by `names` unless that is empty.
		/// \throws PointCloudFileError for a file that cannot be read; VulkanError if `names` is not empty and has another size than `files`
		[[nodiscard]] static MetaPointCloud from_files(Context& context, std::span<const std::string> files, const std::filesystem::path& model_path,
			std::span<const std::string> names = {});

		MetaPointCloud(MetaPointCloud&&) noexcept = default;
		MetaPointCloud& operator=(MetaPointCloud&&) noexcept = default;
		MetaPointCloud(const MetaPointCloud&) = delete;
		MetaPointCloud& operator=(const MetaPointCloud&) = delete;

		/// A cloud with the same sub cloud sizes and names and zero points (target for transformations).
		[[nodiscard]] MetaPointCloud make_like() const;
		/// Deep copy: sizes, names and points (CUDA copy constructor / operator=, which are deleted here).
		[[nodiscard]] MetaPointCloud clone() const;
		/// Same sub cloud sizes and the same points (floats compared with ==, like CUDA); the names are not compared (as in CUDA). Differs from
		/// CUDA operator==, which only compares the number of sub clouds, the accumulated size and the points: {2, 3} equals {3, 2} there.
		[[nodiscard]] bool equals(const MetaPointCloud& other) const;

		[[nodiscard]] uint32_t num_clouds() const { return static_cast<uint32_t>(offsets_.size()) - 1; }
		[[nodiscard]] uint32_t cloud_size(uint32_t cloud) const { return offsets_.at(cloud + 1) - offsets_.at(cloud); }
		[[nodiscard]] uint32_t cloud_offset(uint32_t cloud) const { return offsets_.at(cloud); }
		[[nodiscard]] uint32_t accumulated_size() const { return offsets_.back(); }
		[[nodiscard]] bool empty() const { return accumulated_size() == 0; }
		/// num_clouds() + 1 ascending offsets; the last entry is the accumulated size.
		[[nodiscard]] const std::vector<uint32_t>& offsets() const { return offsets_; }
		/// Device buffer with the packed points (at least 12 bytes even if the cloud is empty).
		[[nodiscard]] const DeviceBuffer& points() const { return *points_; }
		[[nodiscard]] DeviceBuffer& points() { return *points_; }
		[[nodiscard]] Context& context() const { return *context_; }

		/// Replace the points of one sub cloud (CUDA updatePointCloud). The number of points may change: the buffer is then replaced, the other
		/// sub clouds keep their points (copied on the GPU) and the device address of points() changes. A failed allocation changes nothing.
		void update_cloud(uint32_t cloud, std::span<const Point3f> points);
		/// Replaces the points of the first sub cloud with this name (CUDA updatePointCloud(name, ...)). \throws VulkanError for an unknown name
		void update_cloud(const std::string& name, std::span<const Point3f> points);
		/// Appends a sub cloud (CUDA addCloud), reallocating like update_cloud. An empty name gives a cloud without a name (as in CUDA);
		/// a name that exists already is allowed (lookups find the first one). \return index of the new sub cloud
		uint32_t add_cloud(std::span<const Point3f> points, const std::string& name = {});
		/// Appends one sub cloud per file (CUDA addClouds, which replaced all clouds before K58 was fixed). All files are read first: if one fails
		/// (PointCloudFileError) nothing is added. \return index of the first new sub cloud
		uint32_t add_clouds(std::span<const std::string> files, const std::filesystem::path& model_path);

		/// Name of a sub cloud; empty if it has none or does not exist (CUDA getCloudName logs an error then).
		[[nodiscard]] std::string cloud_name(uint32_t cloud) const;
		/// All names by index (only named sub clouds).
		[[nodiscard]] const std::map<uint32_t, std::string>& cloud_names() const { return names_; }
		/// Index of the first (lowest) sub cloud with this name (CUDA getCloudNumber).
		[[nodiscard]] std::optional<uint32_t> cloud_number(const std::string& name) const;
		[[nodiscard]] bool has_cloud(const std::string& name) const { return cloud_number(name).has_value(); }
		[[nodiscard]] std::vector<Point3f> download() const;
		[[nodiscard]] std::vector<Point3f> download_cloud(uint32_t cloud) const;

		/// All sub clouds, p' = R * p + t. `out` must have identical sub cloud sizes.
		void transform(const Matrix4f& transformation, MetaPointCloud& out) const;
		void transform_sub_cloud(uint16_t cloud, const Matrix4f& transformation, MetaPointCloud& out) const;
		/// Several sub clouds with individual transformations in one GPU dispatch; other sub clouds of `out` are untouched.
		void transform_sub_clouds(std::span<const SubCloudTransform> transformations, MetaPointCloud& out) const;
		void transform_self(const Matrix4f& transformation);
		void transform_self_sub_cloud(uint16_t cloud, const Matrix4f& transformation);

		/// Pipelines shared by all MetaPointClouds of a context (internal).
		struct Kernels;

	private:
		void check_compatible(const MetaPointCloud& out) const;
		void check_cloud(uint32_t cloud) const;
		[[nodiscard]] std::vector<uint32_t> cloud_sizes() const;
		/// New buffer for sub clouds of these sizes; sub clouds that exist before and after with the same size keep their points.
		void reallocate(std::span<const uint32_t> sizes);

		Context* context_;
		std::vector<uint32_t> offsets_;
		std::map<uint32_t, std::string> names_;
		std::unique_ptr<DeviceBuffer> points_;
		std::shared_ptr<Kernels> kernels_;
	};
}

#endif
