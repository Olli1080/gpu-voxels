// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Linear voxel index of a three-dimensional offset (CUDA voxelmap::getVoxelIndexSigned); legacy test case `offset` of testing_voxelmap.cu.
 */
#ifndef GPU_VOXELS_VULKAN_VOXEL_INDEX_H_INCLUDED
#define GPU_VOXELS_VULKAN_VOXEL_INDEX_H_INCLUDED

#include <cstdint>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	/// Offset of the linear voxel index that a three-dimensional offset stands for (CUDA voxelmap::getVoxelIndexSigned(dimensions, offset)):
	/// z * dim_x * dim_y + y * dim_x + x. Added to the linear index of a voxel it gives the index of the shifted voxel ONLY while the shifted
	/// voxel lies inside the map on every axis; at a border the sum wraps into the next row or slice (K40), so the Vulkan list and map
	/// collisions shift per axis and do not use this value. 64 bit (CUDA: int32_t, which overflows beyond 2^31 voxels).
	[[nodiscard]] constexpr int64_t voxel_index_signed(Dim3ui dimensions, Offset3i offset) noexcept
	{
		return int64_t(offset.z) * int64_t(dimensions.x) * int64_t(dimensions.y) + int64_t(offset.y) * int64_t(dimensions.x) + int64_t(offset.x);
	}
}

#endif
