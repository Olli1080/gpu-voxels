// CUDA parity, scenario 20 (2026-12-18): ProbVoxelMap updates from many threads at the same time (K24 / K42). CUDA used a plain read-modify-write (all but
// one update of a voxel lost, different results from run to run) and stopped the sensor loop at min(voxels, points); both were fixed in CUDA on 2026-12-18
// (atomic updates, loop limit num_points). golden/concurrent_cuda.txt is the fixed CUDA (five runs identical), golden/concurrent_cuda_unfixed.txt the
// version before the fix. The cases are chosen so that every order of the updates gives the same result (tests/cuda_parity/parity_concurrent_inputs.h).
#include "vulkan_fixture.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include "../cuda_parity/parity_concurrent_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> concurrent_lines(const char* file)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / file);
		std::vector<std::string> lines;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			if (text.rfind("prob conc ", 0) == 0)
				lines.push_back(text);
		}
		return lines;
	}

	std::vector<std::string> vulkan_lines(GpuVoxels& gvl, UpdateMode mode)
	{
		std::vector<std::string> lines;
		for (const gvl_parity::ConcurrentCase& c : gvl_parity::concurrent_cases())
		{
			gvl.del_map("conc");
			gvl.add_map(MT_PROBAB_VOXELMAP, "conc");
			ProbVoxelMap& map = *gvl.get_map("conc")->as<ProbVoxelMap>();
			UpdateOptions options;
			options.mode = mode;
			std::vector<Point3f> points;
			for (const auto& p : c.points)
				points.push_back({ p[0], p[1], p[2] });
			if (c.sensor)
				map.insert_sensor_data(points, { c.pose[0], c.pose[1], c.pose[2] }, c.raycast, nullptr, 0, options);
			else
				map.insert_point_cloud(points, static_cast<uint8_t>(c.meaning), options);
			std::vector<int> values;
			for (const int8_t v : map.download_occupancy())
				values.push_back(v);
			lines.push_back(gvl_parity::prob_line("conc " + c.name, values));
		}
		return lines;
	}
}

TEST_F(VulkanTest, CudaParityProbMapConcurrentUpdates)
{
	const std::vector<std::string> cuda = concurrent_lines("concurrent_cuda.txt");
	ASSERT_EQ(cuda.size(), gvl_parity::concurrent_cases().size()) << "golden file missing: " << GVL_TEST_PARITY_DIR;

	GpuVoxels gvl(ctx());
	gvl.initialize({ gvl_parity::kDim, gvl_parity::kDim, gvl_parity::kDim }, 1.0f);
	for (const UpdateMode mode : { UpdateMode::Accumulate, UpdateMode::Atomic, UpdateMode::Sequential })
	{
		const std::vector<std::string> mine = vulkan_lines(gvl, mode);
		ASSERT_EQ(mine.size(), cuda.size());
		for (std::size_t i = 0; i < mine.size(); ++i)
			EXPECT_EQ(mine[i], cuda[i]) << "mode " << static_cast<int>(mode);
	}
}

// The CUDA before the fix: the same inputs lose updates (a voxel hit 1000 times ended at -20, five hits at 72) and the sensor loop stops at the number of
// voxels. The golden file is one run; the results differ from run to run, so only the lines that were always wrong are pinned.
TEST_F(VulkanTest, CudaParityProbMapConcurrentUpdatesUnfixedCudaLostUpdates)
{
	const std::vector<std::string> unfixed = concurrent_lines("concurrent_cuda_unfixed.txt");
	const std::vector<std::string> fixed = concurrent_lines("concurrent_cuda.txt");
	ASSERT_EQ(unfixed.size(), fixed.size());
	ASSERT_GE(unfixed.size(), 4u);
	EXPECT_NE(unfixed[1].find("values=72:1"), std::string::npos) << unfixed[1];   // 5 x +72 gave 72
	EXPECT_NE(fixed[1].find("values=127:1"), std::string::npos) << fixed[1];
	EXPECT_NE(unfixed[3].find("values=72:4096"), std::string::npos) << unfixed[3]; // 904 voxels hit twice gave 72
	EXPECT_NE(fixed[3].find("values=72:3192,127:904"), std::string::npos) << fixed[3];
}
