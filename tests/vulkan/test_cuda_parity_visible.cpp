// CUDA parity, scenario 18 (2026-12-18): BitVoxelMap::extract_visual_voxels against voxelmap::extract_visual_voxels (CullHiddenVoxels). The lines were printed by
// tests/cuda_parity/cuda_visible_dump.cu (the same inputs from tests/cuda_parity/parity_visible_inputs.h) into golden/visible_cuda.txt.
#include "vulkan_fixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>

#include "../cuda_parity/parity_visible_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_golden()
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "visible_cuda.txt");
		std::vector<std::string> lines;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			if (!text.empty())
				lines.push_back(text);
		}
		return lines;
	}

	/// The map of a case: every voxel gets its meaning (one insert per voxel keeps the inputs of both sides identical).
	std::unique_ptr<BitVoxelMap> make_map(Context& ctx, const gvl_parity::VisibleCase& c)
	{
		auto map = std::make_unique<BitVoxelMap>(ctx, Dim3ui{ c.dims[0], c.dims[1], c.dims[2] }, 1.0f);
		for (uint32_t meaning = 0; meaning < 256; ++meaning)
		{
			std::vector<Coord3ui> coordinates;
			for (const auto& v : c.voxels)
				if (v.meaning == meaning)
					coordinates.push_back({ v.x, v.y, v.z });
			if (!coordinates.empty())
				map->insert_coordinate_list(coordinates, static_cast<uint8_t>(meaning));
		}
		return map;
	}

	std::vector<std::array<uint32_t, 3>> as_arrays(const std::vector<Coord3ui>& in)
	{
		std::vector<std::array<uint32_t, 3>> out;
		for (const auto& c : in)
			out.push_back({ c.x, c.y, c.z });
		return out;
	}
}

TEST_F(VulkanTest, CudaParityExtractVisualVoxels)
{
	const auto cuda = read_golden();
	const auto cases = gvl_parity::visible_cases();
	ASSERT_EQ(cuda.size(), cases.size());
	std::size_t different = 0;
	for (std::size_t i = 0; i < cases.size(); ++i)
	{
		const auto map = make_map(ctx(), cases[i]);
		const std::string mine = gvl_parity::visible_line(cases[i].name, as_arrays(map->extract_visual_voxels()));
		if (mine != cuda[i] && different++ < 30)
			ADD_FAILURE() << "case " << cases[i].name << "\n  CUDA:   " << cuda[i] << "\n  Vulkan: " << mine;
	}
	EXPECT_EQ(different, 0u);
}

TEST_F(VulkanTest, ExtractVisualVoxelsReturnsTheCoordinatesInAscendingOrder)
{
	// A 4x4x4 solid map: only the inner 2x2x2 block (1 .. 2 per axis) is enclosed, so 64 - 8 voxels are returned.
	BitVoxelMap map(ctx(), { 4, 4, 4 }, 1.0f);
	std::vector<Coord3ui> all;
	for (uint32_t z = 0; z < 4; ++z)
		for (uint32_t y = 0; y < 4; ++y)
			for (uint32_t x = 0; x < 4; ++x)
				all.push_back({ x, y, z });
	map.insert_coordinate_list(all, 5);
	const auto visible = map.extract_visual_voxels();
	ASSERT_EQ(visible.size(), 56u);
	for (std::size_t i = 1; i < visible.size(); ++i)
		EXPECT_LT(BitVoxelMap::voxel_index({ 4, 4, 4 }, visible[i - 1]), BitVoxelMap::voxel_index({ 4, 4, 4 }, visible[i]));
	for (const auto& c : visible)
		EXPECT_FALSE(c.x >= 1 && c.x <= 2 && c.y >= 1 && c.y <= 2 && c.z >= 1 && c.z <= 2);
}

TEST_F(VulkanTest, ExtractVisualVoxelsOfAnEmptyMapIsEmpty)
{
	BitVoxelMap map(ctx(), { 5, 6, 7 }, 1.0f);
	EXPECT_TRUE(map.extract_visual_voxels().empty());
}
