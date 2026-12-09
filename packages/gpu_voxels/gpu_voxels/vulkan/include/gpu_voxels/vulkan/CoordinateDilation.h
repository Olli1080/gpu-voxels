// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Host side 3x3x3 dilation of voxel coordinates, the input step of insert_dilated_coordinate_list().
 *
 * CUDA kernelInsertDilatedCoordinateTuples visits, for every coordinate inside the map, the 27 voxels of its 3x3x3
 * neighbourhood (structuring element size 1) and inserts the meaning into those that lie inside the map. The Vulkan maps
 * do the same: the neighbourhoods are expanded here (in chunks) and handed to insert_coordinate_list(). A voxel that lies
 * in the neighbourhood of several coordinates is therefore inserted once per coordinate, as in CUDA (where concurrent
 * updates of a probabilistic voxel may additionally get lost, K42).
 */
#ifndef GPU_VOXELS_VULKAN_COORDINATE_DILATION_H_INCLUDED
#define GPU_VOXELS_VULKAN_COORDINATE_DILATION_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// Centres per expansion chunk (27 coordinates of 12 bytes each, so about 42 MB per chunk).
	inline constexpr std::size_t kDilationChunkCentres = std::size_t{ 1 } << 17;

	/// Appends the neighbourhood (x, y, z outer to inner, offsets -1 .. 1) inside `dimensions` of every centre that lies inside
	/// `dimensions` to `out`. Centres outside are skipped. \return the number of centres outside `dimensions`.
	inline uint32_t dilate_coordinates(Dim3ui dimensions, std::span<const Coord3ui> centres, std::vector<Coord3ui>& out)
	{
		uint32_t outside = 0;
		for (const Coord3ui& c : centres)
		{
			if (c.x >= dimensions.x || c.y >= dimensions.y || c.z >= dimensions.z)
			{
				++outside;
				continue;
			}
			for (int32_t dx = -1; dx <= 1; ++dx)
				for (int32_t dy = -1; dy <= 1; ++dy)
					for (int32_t dz = -1; dz <= 1; ++dz)
					{
						const int64_t x = static_cast<int64_t>(c.x) + dx;
						const int64_t y = static_cast<int64_t>(c.y) + dy;
						const int64_t z = static_cast<int64_t>(c.z) + dz;
						if (x >= 0 && y >= 0 && z >= 0 && x < dimensions.x && y < dimensions.y && z < dimensions.z)
							out.push_back({ static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z) });
					}
		}
		return outside;
	}
}

#endif
