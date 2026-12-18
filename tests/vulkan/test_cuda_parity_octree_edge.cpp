// CUDA parity, scenario 19 (2026-12-18): octree collisions at the edge of the tree grid (K31) and with an empty tree (K33). The lines were printed by
// tests/cuda_parity/cuda_octree_edge_dump.cu (one process per case) into golden/octree_edge_cuda.txt, after both bugs were fixed in CUDA; the file of the
// version before the fix is golden/octree_edge_cuda_unfixed.txt (wrapped probes counted as collisions, tree against an empty tree lost the CUDA context).
#include "vulkan_fixture.h"

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/Octree.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::map<std::string, uint64_t> read_golden(const char* file)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / file);
		std::map<std::string, uint64_t> counts;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			// "edge <case> count=<n>"
			const std::size_t space = text.find(' ', 5);
			if (text.rfind("edge ", 0) != 0 || space == std::string::npos)
				continue;
			counts[text.substr(5, space - 5)] = std::stoull(text.substr(space + 7));
		}
		return counts;
	}

	std::vector<Point3f> cell(float x, float y, float z) { return { { x + 0.5f, y + 0.5f, z + 0.5f } }; }

	constexpr float kEdge = 16383.0f; // the last cell of a tree with 2^14 cells per axis
	constexpr uint8_t kOccupied = 1;  // eBVM_OCCUPIED

	struct Edge : VulkanTest
	{
		std::unique_ptr<Octree> tree_with(const std::vector<Point3f>& points)
		{
			auto tree = std::make_unique<Octree>(ctx(), OctreeKind::Deterministic, 1.0f);
			if (!points.empty())
				tree->insert_point_cloud(points, kOccupied);
			return tree;
		}
	};

	OctreeCollisionOptions at(int x, int y, int z)
	{
		OctreeCollisionOptions options;
		options.offset_x = x;
		options.offset_y = y;
		options.offset_z = z;
		return options;
	}
}

TEST_F(Edge, CudaParityOctreeEdgeCases)
{
	const auto cuda = read_golden("octree_edge_cuda.txt");
	ASSERT_EQ(cuda.size(), 25u) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;

	GpuVoxels gvl(ctx());
	gvl.initialize(Dim3ui{ 32, 32, 32 }, 1.0f);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "origin_map"), nullptr);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "last_map"), nullptr);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "origin_list"), nullptr);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "last_list"), nullptr);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "origin_prob"), nullptr);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "last_prob"), nullptr);
	for (const char* name : { "origin_map", "origin_list", "origin_prob" })
		ASSERT_TRUE(gvl.insert_point_cloud_into_map(cell(0, 0, 0), name, kOccupied));
	for (const char* name : { "last_map", "last_list", "last_prob" })
		ASSERT_TRUE(gvl.insert_point_cloud_into_map(cell(31, 31, 31), name, kOccupied));
	const auto& origin_map = *gvl.get_map("origin_map")->as<BitVoxelMap>();
	const auto& last_map = *gvl.get_map("last_map")->as<BitVoxelMap>();
	const auto& origin_list = *gvl.get_map("origin_list")->as<BitVoxelList>();
	const auto& last_list = *gvl.get_map("last_list")->as<BitVoxelList>();
	const auto& origin_prob = *gvl.get_map("origin_prob")->as<ProbVoxelMap>();
	const auto& last_prob = *gvl.get_map("last_prob")->as<ProbVoxelMap>();

	std::map<std::string, uint64_t> mine;
	mine["ok_map"] = tree_with(cell(5, 0, 0))->collide_with(origin_map, at(5, 0, 0)).collisions;
	mine["ok_list"] = tree_with(cell(5, 0, 0))->collide_with(origin_list, at(5, 0, 0)).collisions;
	mine["ok_prob"] = tree_with(cell(5, 0, 0))->collide_with(origin_prob, at(5, 0, 0)).collisions;
	mine["neg_map"] = tree_with(cell(kEdge, 0, 0))->collide_with(origin_map, at(-1, 0, 0)).collisions;
	mine["neg_list"] = tree_with(cell(kEdge, 0, 0))->collide_with(origin_list, at(-1, 0, 0)).collisions;
	mine["neg_prob"] = tree_with(cell(kEdge, 0, 0))->collide_with(origin_prob, at(-1, 0, 0)).collisions;
	mine["neg_y_map"] = tree_with(cell(0, kEdge, 0))->collide_with(origin_map, at(0, -1, 0)).collisions;
	mine["neg_z_map"] = tree_with(cell(0, 0, kEdge))->collide_with(origin_map, at(0, 0, -1)).collisions;
	mine["pos_map"] = tree_with(cell(0, 31, 31))->collide_with(last_map, at(16384 - 31, 0, 0)).collisions;
	mine["pos_list"] = tree_with(cell(0, 31, 31))->collide_with(last_list, at(16384 - 31, 0, 0)).collisions;
	mine["pos_prob"] = tree_with(cell(0, 31, 31))->collide_with(last_prob, at(16384 - 31, 0, 0)).collisions;
	mine["pos_y_map"] = tree_with(cell(31, 0, 31))->collide_with(last_map, at(0, 16384 - 31, 0)).collisions;
	mine["pos_z_map"] = tree_with(cell(31, 31, 0))->collide_with(last_map, at(0, 0, 16384 - 31)).collisions;
	mine["far_map_far"] = tree_with(cell(kEdge, 31, 31))->collide_with(last_map, at(16383 - 31, 0, 0)).collisions;
	mine["far_list_far"] = tree_with(cell(kEdge, 31, 31))->collide_with(last_list, at(16383 - 31, 0, 0)).collisions;

	auto data = tree_with(cell(3, 4, 5));
	auto empty = tree_with({});
	auto empty2 = tree_with({});
	auto cleared = tree_with(cell(1, 1, 1));
	cleared->clear();
	mine["empty_vs_tree"] = empty->collide_with(*data);
	mine["tree_vs_empty"] = data->collide_with(*empty);
	mine["empty_vs_empty"] = empty->collide_with(*empty2);
	mine["empty_map"] = empty->collide_with(origin_map).collisions;
	mine["empty_list"] = empty->collide_with(origin_list).collisions;
	mine["empty_prob"] = empty->collide_with(origin_prob).collisions;
	OctreeCollisionOptions coarse;
	coarse.min_level = 2;
	mine["empty_resolution_map"] = empty->collide_with(origin_map, coarse).collisions;
	OctreeTreeCollisionOptions coarse_trees;
	coarse_trees.min_level = 2;
	mine["empty_resolution_tree"] = empty->collide_with(*data, coarse_trees);
	OctreeCollisionOptions types;
	types.compute_voxel_flags = true;
	mine["empty_types_map"] = empty->collide_with(origin_map, types).collisions;
	mine["cleared_vs_tree"] = cleared->collide_with(*data);

	EXPECT_EQ(mine.size(), cuda.size());
	for (const auto& [name, count] : cuda)
	{
		const auto it = mine.find(name);
		ASSERT_NE(it, mine.end()) << name;
		EXPECT_EQ(it->second, count) << "case " << name << ": CUDA " << count << ", Vulkan " << it->second;
	}
}
