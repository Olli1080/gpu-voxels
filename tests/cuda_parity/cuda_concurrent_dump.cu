// CUDA side of scenario 20: ProbVoxelMap updates from many threads at the same time (K24 / K42, fixed in CUDA on 2026-12-18 with atomic updates and the
// loop limit num_points). One line per case of parity_concurrent_inputs.h, golden: tests/cuda_parity/golden/concurrent_cuda.txt; the file of the version
// before the fix is golden/concurrent_cuda_unfixed.txt. Vulkan side: tests/vulkan/test_cuda_parity_concurrent.cpp.
#include <cstdio>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/PointCloud.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>

#include "parity_concurrent_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kDim, kDim, kDim, 1.0f);

	for (const ConcurrentCase& c : concurrent_cases())
	{
		gvl->delMap("conc");
		gvl->addMap(MT_PROBAB_VOXELMAP, "conc");
		auto* map = gvl->getMap("conc")->as<voxelmap::ProbVoxelMap>();
		std::vector<Vector3f> points;
		for (const auto& p : c.points)
			points.emplace_back(p[0], p[1], p[2]);
		if (c.sensor)
		{
			PointCloud cloud(points);
			map->insertSensorData<BIT_VECTOR_LENGTH>(cloud, Vector3f(c.pose[0], c.pose[1], c.pose[2]), c.raycast, false, BitVoxelMeaning(0), nullptr);
		}
		else
		{
			map->insertPointCloud(points, BitVoxelMeaning(c.meaning));
		}
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		const size_t n = static_cast<size_t>(kDim) * kDim * kDim;
		std::vector<ProbabilisticVoxel> host(n);
		HANDLE_CUDA_ERROR(cudaMemcpy(host.data(), map->getDeviceDataPtr(), n * sizeof(ProbabilisticVoxel), cudaMemcpyDeviceToHost));
		std::vector<int> values;
		for (const ProbabilisticVoxel& v : host)
			values.push_back(static_cast<int>(v.getOccupancy()));
		std::printf("%s\n", prob_line("conc " + c.name, values).c_str());
	}
	return 0;
}
