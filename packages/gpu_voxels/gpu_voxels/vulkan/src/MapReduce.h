// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

// Host side helpers shared by the maps and lists: the erosion keep table and the centre of mass from coordinate sums.
#ifndef GPU_VOXELS_VULKAN_MAP_REDUCE_H_INCLUDED
#define GPU_VOXELS_VULKAN_MAP_REDUCE_H_INCLUDED

#include <cstdint>
#include <optional>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan::detail
{
	/// CUDA kernelErode keeps a voxel unless float(occupied) / total < erode_threshold. kmin[total] = the smallest occupied count that keeps it
	/// (total + 1 if none does), for total = 0 .. 26. With total = 0 CUDA divides 0 / 0 = NaN, which is never smaller: the voxel is kept.
	[[nodiscard]] inline std::vector<uint32_t> erode_keep_table(float erode_threshold)
	{
		std::vector<uint32_t> kmin(27);
		for (uint32_t total = 0; total <= 26; ++total)
		{
			uint32_t k = 0;
			while (k <= total && static_cast<float>(k) / total < erode_threshold)
				++k;
			kmin[total] = k;
		}
		return kmin;
	}

	/// CUDA getCenterOfMass: (sum of the voxel coordinates as float * voxel side length) / count, per axis. Empty: nothing (CUDA: NaN for maps,
	/// an uninitialised vector for lists).
	[[nodiscard]] inline std::optional<Point3f> center_of_mass_from_sums(uint64_t count, uint64_t sum_x, uint64_t sum_y, uint64_t sum_z, float voxel_side_length)
	{
		if (count == 0)
			return std::nullopt;
		const auto axis = [&](uint64_t sum) { return (static_cast<float>(sum) * voxel_side_length) / static_cast<float>(count); };
		return Point3f{ axis(sum_x), axis(sum_y), axis(sum_z) };
	}
}

#endif
