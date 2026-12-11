// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  CUDA helpers_highlevel/DistanceMapConverter.h: the free space of a distance map as a bit voxel list.
 */
#ifndef GPU_VOXELS_VULKAN_DISTANCE_MAP_CONVERTER_H_INCLUDED
#define GPU_VOXELS_VULKAN_DISTANCE_MAP_CONVERTER_H_INCLUDED

#include <cstddef>
#include <cstdint>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	class DistanceVoxelMap;
	class BitVoxelList;
}

namespace gpu_voxels::vulkan::distance_map_converter
{
	/// CUDA distance_map_converter::extract_given_distances: takes the free space distances of `dist_map` (extract_distances with a robot radius of 0: the
	/// distance to the nearest obstacle in voxels, truncated, at most 127) and puts every voxel whose distance lies in [min_dist, max_dist] into `result`,
	/// replacing its entries (ids ascending). The bit vector of an entry has eBVM_OCCUPIED and the swept volume bits eBVM_SWEPT_VOLUME_START ... that many bits
	/// (distance d: d bits, none for 0); a distance beyond the 251 bits would also set eBVM_UNDEFINED (not reachable with int8 distances).
	/// The distances must have been computed (DistanceVoxelMap::compute_distances) before.
	/// \return the number of voxels that were put into the list
	/// \throws VulkanError if `result` belongs to another context or has other reference dimensions or voxel side length than the map
	std::size_t extract_given_distances(const DistanceVoxelMap& dist_map, int8_t min_dist, int8_t max_dist, BitVoxelList& result);
}

#endif
