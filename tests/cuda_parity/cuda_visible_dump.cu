// CUDA parity, scenario 18: voxelmap::extract_visual_voxels (CullHiddenVoxels) of a BitVectorVoxelMap (inputs: parity_visible_inputs.h).
// The output is stored in tests/cuda_parity/golden/visible_cuda.txt and compared by tests/vulkan/test_cuda_parity_visible.cpp.
// Usage: cuda_visible_dump > visible_cuda.txt
#include <array>
#include <cstdio>
#include <memory>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/voxelmap/VoxelMap.h>
#include <gpu_voxels/voxelmap/kernels/VoxelMapOperations.h>

#include "parity_visible_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(32, 32, 32, 1.0f);

	for (const VisibleCase& c : visible_cases())
	{
		const Vector3ui dims(c.dims[0], c.dims[1], c.dims[2]);
		voxelmap::BitVectorVoxelMap map(dims, 1.0f, MT_BITVECTOR_VOXELMAP);
		map.clearMap();
		// one insert per meaning: the voxel centre is inside the voxel (side length 1)
		for (uint32_t meaning = 0; meaning < 256; ++meaning)
		{
			std::vector<Vector3f> points;
			for (const VisibleVoxel& v : c.voxels)
				if (v.meaning == meaning)
					points.emplace_back(v.x + 0.5f, v.y + 0.5f, v.z + 0.5f);
			if (!points.empty())
				map.insertPointCloud(points, BitVoxelMeaning(meaning));
		}
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		const std::vector<Vector3ui> result = voxelmap::extract_visual_voxels(map.getDeviceData(), dims);
		std::vector<std::array<uint32_t, 3>> coordinates;
		for (const Vector3ui& v : result)
			coordinates.push_back({ v.x(), v.y(), v.z() });
		std::printf("%s\n", visible_line(c.name, coordinates).c_str());
	}
	return 0;
}
