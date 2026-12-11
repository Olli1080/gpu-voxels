// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

#include <gpu_voxels/vulkan/GeometryGeneration.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <gpu_voxels/vulkan/vulkan_common.h>

namespace gpu_voxels::vulkan::geometry_generation
{
	namespace
	{
		constexpr double kMaxPoints = 268435456.0; // 2^28 points: more is an error, not an attempt to allocate it

		void check_spacing(float spacing, const char* what)
		{
			if (!(spacing > 0.0f) || !std::isfinite(spacing))
				throw VulkanError(std::string(what) + ": the spacing must be positive and finite");
		}

		/// The values start, start + spacing, start + spacing + spacing, ... (a float that is incremented, like CUDA Range<float>) while <= end.
		std::vector<float> float_range(float start, float end, float spacing, const char* what)
		{
			check_spacing(spacing, what);
			if (!std::isfinite(start) || !std::isfinite(end))
				throw VulkanError(std::string(what) + ": the bounds must be finite");
			if (start > end)
				throw VulkanError(std::string(what) + ": invalid range (lower bound above upper bound)");
			if ((static_cast<double>(end) - start) / spacing > kMaxPoints)
				throw VulkanError(std::string(what) + ": too many points");
			std::vector<float> values;
			for (float current = start; current <= end;)
			{
				values.push_back(current);
				const float next = current + spacing;
				if (next == current)
					throw VulkanError(std::string(what) + ": the spacing is too small for the coordinate (endless loop in CUDA)");
				current = next;
			}
			return values;
		}

		std::vector<uint32_t> uint_range(uint32_t start, uint32_t end, uint32_t spacing, const char* what)
		{
			if (spacing == 0)
				throw VulkanError(std::string(what) + ": the step is less than half a voxel (zero voxels)");
			if (start > end)
				throw VulkanError(std::string(what) + ": invalid range (lower bound above upper bound)");
			if (static_cast<double>(end - start) / spacing > kMaxPoints)
				throw VulkanError(std::string(what) + ": too many points");
			std::vector<uint32_t> values;
			for (uint64_t current = start; current <= end; current += spacing)
				values.push_back(static_cast<uint32_t>(current));
			return values;
		}

		void check_product(std::size_t x, std::size_t y, std::size_t z, const char* what)
		{
			if (static_cast<double>(x) * static_cast<double>(y) * static_cast<double>(z) > kMaxPoints)
				throw VulkanError(std::string(what) + ": too many points");
		}

		/// Negative values become 0 (the conversion of a negative float to unsigned is undefined in CUDA), too large ones are clamped.
		uint32_t to_unsigned(float value)
		{
			if (!(value > 0.0f))
				return 0;
			return value >= 4294967040.0f ? 4294967040u : static_cast<uint32_t>(value);
		}

		uint32_t round_step(float delta, float voxel_side_length)
		{
			return to_unsigned(std::round(delta / voxel_side_length));
		}

		void check_side(float voxel_side_length, const char* what)
		{
			if (!(voxel_side_length > 0.0f) || !std::isfinite(voxel_side_length))
				throw VulkanError(std::string(what) + ": the voxel side length must be positive and finite");
		}

		/// Eigen's Vector3f::norm() for the distance of two points: sqrt(squaredNorm), summed x^2 + (y^2 + z^2) as Eigen's unrolled reduction does.
		float norm3(float x, float y, float z)
		{
			return std::sqrt(x * x + (y * y + z * z));
		}

		/// R = Rz(yaw) * Ry(pitch) * Rx(roll), the matrix of the quaternion yaw * pitch * roll (CUDA createFromRPY).
		struct Rotation
		{
			float m[9];
			explicit Rotation(Point3f rpy)
			{
				const float sr = std::sin(rpy.x), cr = std::cos(rpy.x), sp = std::sin(rpy.y), cp = std::cos(rpy.y), sy = std::sin(rpy.z), cy = std::cos(rpy.z);
				const float r[9] = { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr };
				std::copy(r, r + 9, m);
			}
			[[nodiscard]] Point3f apply(Point3f p, Point3f t) const
			{
				return { m[0] * p.x + m[1] * p.y + m[2] * p.z + t.x, m[3] * p.x + m[4] * p.y + m[5] * p.z + t.y, m[6] * p.x + m[7] * p.y + m[8] * p.z + t.z };
			}
		};

		void check_box_params(const OrientedBoxParams& params)
		{
			for (const float d : { params.dim.x, params.dim.y, params.dim.z })
				if (!(d >= 0.0f) || !std::isfinite(d))
					throw VulkanError("oriented box: the half side lengths must be >= 0 and finite");
		}
	}

	std::vector<Point3f> create_oriented_box_edges(const OrientedBoxParams& params, float spacing)
	{
		check_box_params(params);
		const auto xs = float_range(-params.dim.x, params.dim.x, spacing, "create_oriented_box_edges");
		const auto ys = float_range(-params.dim.y, params.dim.y, spacing, "create_oriented_box_edges");
		const auto zs = float_range(-params.dim.z, params.dim.z, spacing, "create_oriented_box_edges");
		const Point3f d = params.dim;
		std::vector<Point3f> cloud;
		cloud.reserve(4 * (xs.size() + ys.size() + zs.size()));
		for (const float x : xs)
		{
			cloud.push_back({ x, d.y, d.z });
			cloud.push_back({ x, d.y, -d.z });
			cloud.push_back({ x, -d.y, d.z });
			cloud.push_back({ x, -d.y, -d.z });
		}
		for (const float y : ys)
		{
			cloud.push_back({ d.x, y, d.z });
			cloud.push_back({ d.x, y, -d.z });
			cloud.push_back({ -d.x, y, d.z });
			cloud.push_back({ -d.x, y, -d.z });
		}
		for (const float z : zs)
		{
			cloud.push_back({ d.x, d.y, z });
			cloud.push_back({ d.x, -d.y, z });
			cloud.push_back({ -d.x, d.y, z });
			cloud.push_back({ -d.x, -d.y, z });
		}
		const Rotation rotation(params.rot);
		for (Point3f& p : cloud)
			p = rotation.apply(p, params.center);
		return cloud;
	}

	std::vector<Point3f> create_oriented_box(const OrientedBoxParams& params, float spacing)
	{
		check_box_params(params);
		const auto xs = float_range(-params.dim.x, params.dim.x, spacing, "create_oriented_box");
		const auto ys = float_range(-params.dim.y, params.dim.y, spacing, "create_oriented_box");
		const auto zs = float_range(-params.dim.z, params.dim.z, spacing, "create_oriented_box");
		check_product(xs.size(), ys.size(), zs.size(), "create_oriented_box");
		const Rotation rotation(params.rot);
		std::vector<Point3f> cloud;
		cloud.reserve(xs.size() * ys.size() * zs.size());
		for (const float x : xs)
			for (const float y : ys)
				for (const float z : zs)
					cloud.push_back(rotation.apply({ x, y, z }, params.center));
		return cloud;
	}

	std::vector<Point3f> create_box_of_points(Point3f min, Point3f max, float delta)
	{
		const auto xs = float_range(min.x, max.x, delta, "create_box_of_points");
		const auto ys = float_range(min.y, max.y, delta, "create_box_of_points");
		const auto zs = float_range(min.z, max.z, delta, "create_box_of_points");
		check_product(xs.size(), ys.size(), zs.size(), "create_box_of_points");
		std::vector<Point3f> cloud;
		cloud.reserve(xs.size() * ys.size() * zs.size());
		for (const float x : xs)
			for (const float y : ys)
				for (const float z : zs)
					cloud.push_back({ x, y, z });
		return cloud;
	}

	std::vector<Coord3ui> create_box_of_points(Point3f min, Point3f max, float delta, float voxel_side_length)
	{
		check_side(voxel_side_length, "create_box_of_points");
		const auto floor_axis = [&](float v) { return to_unsigned(std::floor(std::max(v, 0.0f) / voxel_side_length)); };
		const auto ceil_axis = [&](float v) { return to_unsigned(std::ceil(v / voxel_side_length)); };
		const uint32_t d = round_step(delta, voxel_side_length);
		const auto xs = uint_range(floor_axis(min.x), ceil_axis(max.x), d, "create_box_of_points");
		const auto ys = uint_range(floor_axis(min.y), ceil_axis(max.y), d, "create_box_of_points");
		const auto zs = uint_range(floor_axis(min.z), ceil_axis(max.z), d, "create_box_of_points");
		check_product(xs.size(), ys.size(), zs.size(), "create_box_of_points");
		std::vector<Coord3ui> coordinates;
		coordinates.reserve(xs.size() * ys.size() * zs.size());
		for (const uint32_t x : xs)
			for (const uint32_t y : ys)
				for (const uint32_t z : zs)
					coordinates.push_back({ x, y, z });
		return coordinates;
	}

	std::vector<Point3f> create_sphere_of_points(Point3f center, float radius, float delta)
	{
		const auto xs = float_range(center.x - radius, center.x + radius, delta, "create_sphere_of_points");
		const auto ys = float_range(center.y - radius, center.y + radius, delta, "create_sphere_of_points");
		const auto zs = float_range(center.z - radius, center.z + radius, delta, "create_sphere_of_points");
		check_product(xs.size(), ys.size(), zs.size(), "create_sphere_of_points");
		std::vector<Point3f> cloud;
		for (const float x : xs)
			for (const float y : ys)
				for (const float z : zs)
					if (norm3(center.x - x, center.y - y, center.z - z) <= radius)
						cloud.push_back({ x, y, z });
		return cloud;
	}

	std::vector<Coord3ui> create_sphere_of_points(Point3f center, float radius, float delta, float voxel_side_length)
	{
		check_side(voxel_side_length, "create_sphere_of_points");
		std::vector<Coord3ui> coordinates;
		for (const Point3f& p : create_sphere_of_points(center, radius, delta))
			coordinates.push_back({ to_unsigned(std::round(p.x / voxel_side_length)), to_unsigned(std::round(p.y / voxel_side_length)),
				to_unsigned(std::round(p.z / voxel_side_length)) });
		return coordinates;
	}

	std::vector<Point3f> create_cylinder_of_points(Point3f center, float radius, float length_along_z, float delta)
	{
		const float half = length_along_z / 2.f;
		const auto xs = float_range(center.x - radius, center.x + radius, delta, "create_cylinder_of_points");
		const auto ys = float_range(center.y - radius, center.y + radius, delta, "create_cylinder_of_points");
		const auto zs = float_range(center.z - half, center.z + half, delta, "create_cylinder_of_points");
		check_product(xs.size(), ys.size(), zs.size(), "create_cylinder_of_points");
		std::vector<Point3f> cloud;
		for (const float x : xs)
			for (const float y : ys)
				for (const float z : zs)
					if (std::sqrt((center.x - x) * (center.x - x) + (center.y - y) * (center.y - y)) <= radius)
						cloud.push_back({ x, y, z });
		return cloud;
	}

	std::vector<Coord3ui> create_cylinder_of_points(Point3f center, float radius, float length_along_z, float delta, float voxel_side_length)
	{
		check_side(voxel_side_length, "create_cylinder_of_points");
		const float rx = radius / voxel_side_length, rz = length_along_z / voxel_side_length / 2.f;
		const float cx = center.x / voxel_side_length, cy = center.y / voxel_side_length, cz = center.z / voxel_side_length;
		const uint32_t d = round_step(delta, voxel_side_length);
		const auto xs = uint_range(to_unsigned(std::floor(cx - rx)), to_unsigned(std::ceil(cx + rx)), d, "create_cylinder_of_points");
		const auto ys = uint_range(to_unsigned(std::floor(cy - rx)), to_unsigned(std::ceil(cy + rx)), d, "create_cylinder_of_points");
		const auto zs = uint_range(to_unsigned(std::floor(cz - rz)), to_unsigned(std::ceil(cz + rz)), d, "create_cylinder_of_points");
		check_product(xs.size(), ys.size(), zs.size(), "create_cylinder_of_points");
		const float centre_x = static_cast<float>(to_unsigned(std::round(cx))), centre_y = static_cast<float>(to_unsigned(std::round(cy)));
		std::vector<Coord3ui> coordinates;
		for (const uint32_t x : xs)
			for (const uint32_t y : ys)
			{
				const float dx = static_cast<float>(x) - centre_x, dy = static_cast<float>(y) - centre_y;
				if (std::sqrt(dx * dx + dy * dy) > rx)
					continue;
				for (const uint32_t z : zs)
					coordinates.push_back({ x, y, z });
			}
		return coordinates;
	}

	std::vector<Point3f> create_equidistant_points_in_box(std::size_t max_nr_points, Coord3ui max_coords, float side_length)
	{
		std::vector<Point3f> points;
		uint32_t num_points = 0;
		for (uint32_t i = 0; i < (max_coords.x - 1) / 2; i++)
			for (uint32_t j = 0; j < (max_coords.y - 1) / 2; j++)
				for (uint32_t k = 0; k < (max_coords.z - 1) / 2; k++)
				{
					if (num_points >= max_nr_points)
						return points;
					points.push_back({ i * 2 * side_length + side_length / 2.f, j * 2 * side_length + side_length / 2.f, k * 2 * side_length + side_length / 2.f });
					++num_points;
				}
		return points;
	}

	Checkerboard create_non_overlapping_3d_checkerboard(std::size_t max_nr_points, Coord3ui max_coords, float side_length)
	{
		Checkerboard board;
		uint32_t num_points = 0;
		for (uint32_t i = 0; i < (max_coords.x - 1) / 2; i++)
			for (uint32_t j = 0; j < (max_coords.y - 1) / 2; j++)
				for (uint32_t k = 0; k < (max_coords.z - 1) / 2; k++)
				{
					if (num_points >= max_nr_points)
						return board;
					board.black.push_back({ i * 2 * side_length + side_length / 2.f, j * 2 * side_length + side_length / 2.f, k * 2 * side_length + side_length / 2.f });
					board.white.push_back({ (i * 2 + 1) * side_length + side_length / 2.f, (j * 2 + 1) * side_length + side_length / 2.f,
						(k * 2 + 1) * side_length + side_length / 2.f });
					num_points++;
				}
		return board;
	}
}
