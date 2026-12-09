// CUDA parity, scenario 10: load_height_map against file_handling::HeightMapLoader. The lines were printed by tests/cuda_parity/cuda_height_dump.cu
// (golden/height_cuda.txt, the same images and calls from tests/cuda_parity/parity_height_inputs.h). The helper is host code on both sides (no device needed).
#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/PointCloudFile.h>

#include "../cuda_parity/parity_height_inputs.h"

using namespace gpu_voxels::vulkan;

TEST(CudaParityHeightMap, SameCloudsAsCuda)
{
	const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("gvl_parity_height_" + std::to_string(std::random_device{}()));
	gvl_parity::write_height_images(dir);

	std::vector<std::string> golden;
	std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "height_cuda.txt");
	for (std::string text; std::getline(in, text);)
	{
		if (!text.empty() && text.back() == '\r')
			text.pop_back();
		if (text.rfind("height ", 0) == 0)
			golden.push_back(text);
	}

	const auto cases = gvl_parity::height_cases();
	ASSERT_EQ(golden.size(), cases.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
	for (std::size_t i = 0; i < cases.size(); ++i)
	{
		const auto& c = cases[i];
		HeightMapOptions options;
		options.bottom_start_height = c.start;
		options.ceiling_end_height = c.end;
		options.meter_per_pixel = c.per_pixel;
		options.meter_per_greyshade = c.per_grey;
		options.metric_offset = { c.offset[0], c.offset[1], c.offset[2] };
		std::vector<std::array<float, 3>> points;
		for (const Point3f& p : load_height_map(c.bottom, c.ceiling, dir, options))
			points.push_back({ p.x, p.y, p.z });
		EXPECT_EQ(gvl_parity::height_line(c.name, points), golden[i]);
	}
	std::filesystem::remove_all(dir);
}
