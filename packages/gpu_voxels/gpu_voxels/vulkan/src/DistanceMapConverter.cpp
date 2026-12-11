// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

#include <gpu_voxels/vulkan/DistanceMapConverter.h>

#include <vector>

#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/vulkan_common.h>
#include <gpu_voxels/vulkan/VoxelList.h>

namespace gpu_voxels::vulkan::distance_map_converter
{
	std::size_t extract_given_distances(const DistanceVoxelMap& dist_map, int8_t min_dist, int8_t max_dist, BitVoxelList& result)
	{
		if (&result.context() != &dist_map.context())
			throw VulkanError("extract_given_distances: the list belongs to another context");
		if (!(result.reference_dimensions() == dist_map.dimensions()) || result.voxel_side_length() != dist_map.voxel_side_length())
			throw VulkanError("extract_given_distances: the list has other reference dimensions or voxel side length than the map");

		const std::vector<int8_t> distances = dist_map.extract_distances(0);
		const Dim3ui dims = dist_map.dimensions();
		std::vector<uint32_t> ids;
		std::vector<Coord3ui> coordinates;
		std::vector<uint32_t> payload;
		for (std::size_t i = 0; i < distances.size(); ++i)
		{
			if (distances[i] < min_dist || distances[i] > max_dist)
				continue;
			ids.push_back(static_cast<uint32_t>(i));
			coordinates.push_back({ static_cast<uint32_t>(i % dims.x), static_cast<uint32_t>((i / dims.x) % dims.y), static_cast<uint32_t>(i / (static_cast<std::size_t>(dims.x) * dims.y)) });

			// CUDA transform_to_bitvoxel: `uint16_t free_space = distance` (a negative distance would wrap; extract_distances gives 0 .. 127)
			uint32_t bits[8] = {}; // BitVoxelMap::kWordsPerVoxel
			const auto set_bit = [&](uint32_t bit) { bits[bit / 32] |= 1u << (bit % 32); };
			uint16_t free_space = static_cast<uint16_t>(distances[i]);
			free_space = static_cast<uint16_t>(free_space + eBVM_SWEPT_VOLUME_START);
			set_bit(eBVM_OCCUPIED);
			if (free_space > eBVM_SWEPT_VOLUME_END + 1)
			{
				set_bit(eBVM_UNDEFINED);
				free_space = eBVM_SWEPT_VOLUME_END + 1;
			}
			for (uint32_t sv_id = eBVM_SWEPT_VOLUME_START; sv_id < free_space; ++sv_id)
				set_bit(sv_id);
			payload.insert(payload.end(), std::begin(bits), std::end(bits));
		}
		result.assign_entries(ids, coordinates, payload);
		return ids.size();
	}
}
