// CUDA parity, scenario 10: file_handling::HeightMapLoader (inputs: parity_height_inputs.h). The output is stored in tests/cuda_parity/golden/height_cuda.txt and
// compared by tests/vulkan/test_cuda_parity_height.cpp.
// Usage: cuda_height_dump <directory for the temporary images> > height_cuda.txt
#include <array>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <vector>

#include <gpu_voxels/helpers/HeightMapLoader.h>
#include <gpu_voxels/helpers/PointCloud.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>

#include "parity_height_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	const std::filesystem::path dir = argc > 1 ? argv[1] : "height_images";
	write_height_images(dir);
	for (const HeightCase& c : height_cases())
	{
		PointCloud cloud;
		file_handling::HeightMapLoader(c.bottom, c.ceiling, dir, c.start, c.end, c.per_pixel, c.per_grey, Vector3f(c.offset[0], c.offset[1], c.offset[2]), cloud);
		const thrust::host_vector<Vector3f> points = cloud.getPoints();
		std::vector<std::array<float, 3>> out;
		for (const Vector3f& p : points)
			out.push_back({ p.x(), p.y(), p.z() });
		std::printf("%s\n", height_line(c.name, out).c_str());
	}
	return 0;
}
