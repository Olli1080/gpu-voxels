// CUDA parity, scenario 9: the Vulkan Octree against the CUDA octree (GvlNTreeDet): extraction of nodes after several inserts and the collision queries with a
// bit map, a probabilistic map, a bit list, a Morton list and a second tree. The lines were printed by tests/cuda_parity/cuda_octree_dump.cu
// (golden/octree_cuda.txt, the same inputs from tests/cuda_parity/parity_octree_inputs.h). A difference is a real finding: the test reports every differing line.
#include "vulkan_fixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/Morton.h>
#include <gpu_voxels/vulkan/Octree.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_octree_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& name, const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / name);
		std::vector<std::string> lines;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			if (text.rfind(prefix, 0) == 0)
				lines.push_back(text);
		}
		return lines;
	}

	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan)
	{
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
			if (vulkan[i] != cuda[i] && different++ < 20)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		EXPECT_EQ(different, 0u);
	}

	std::vector<Point3f> to_points(const gvl_parity::PointSet& set)
	{
		std::vector<Point3f> points;
		for (const auto& p : set.points)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	void insert(GpuVoxels& gvl, const char* map, const std::vector<gvl_parity::PointSet>& sets)
	{
		for (const auto& set : sets)
			ASSERT_TRUE(gvl.insert_point_cloud_into_map(to_points(set), map, static_cast<uint8_t>(set.meaning)));
	}

	void fill(Octree& tree, const std::vector<gvl_parity::PointSet>& sets)
	{
		for (const auto& set : sets)
			tree.insert_point_cloud(to_points(set), static_cast<uint8_t>(set.meaning));
	}

	/// The cubes of an extraction as the CUDA dump prints them (side in voxels, corner position in voxels).
	std::vector<gvl_parity::OctCube> cubes_of(const Octree& tree, const std::vector<uint8_t>& selection, uint32_t min_level)
	{
		OctreeExtractOptions options;
		options.min_level = min_level;
		options.status_selection = selection;
		std::vector<gvl_parity::OctCube> out;
		for (const OctreeCube& cube : tree.extract(options))
		{
			const auto c = morton::decode60(cube.id << (3u * cube.level));
			out.push_back({ 1u << cube.level, c.x, c.y, c.z });
		}
		return out;
	}

	std::vector<int> bits_of(const BitVector256& vector)
	{
		std::vector<int> bits;
		for (int b = 0; b < 256; ++b)
			if ((vector[b / 32] >> (b % 32)) & 1u)
				bits.push_back(b);
		return bits;
	}

	OctreeCollisionOptions options_for(const std::array<int, 3>& offset, bool types)
	{
		OctreeCollisionOptions options;
		options.offset_x = offset[0];
		options.offset_y = offset[1];
		options.offset_z = offset[2];
		options.compute_voxel_flags = types;
		return options;
	}

	constexpr Dim3ui kDims{ gvl_parity::kOctDim, gvl_parity::kOctDim, gvl_parity::kOctDim };
}

// Scenario 9a: extraction after each insert into the same tree
TEST_F(VulkanTest, CudaParityOctreeExtract)
{
	std::vector<uint8_t> occupied(256, 0), all(256, 1);
	for (int s = 0; s < 256; ++s)
		occupied[s] = (s & 4) ? 1 : 0;
	Octree tree(ctx(), OctreeKind::Deterministic, 1.0f);
	std::vector<std::string> mine;
	int stage = 0;
	for (const auto& set : gvl_parity::octree_insert_calls())
	{
		tree.insert_point_cloud(to_points(set), static_cast<uint8_t>(set.meaning));
		for (const uint32_t level : { 0u, 2u })
		{
			mine.push_back(gvl_parity::octcubes_line("stage=" + std::to_string(stage) + " sel=occupied min=" + std::to_string(level), cubes_of(tree, occupied, level)));
			mine.push_back(gvl_parity::octcubes_line("stage=" + std::to_string(stage) + " sel=all min=" + std::to_string(level), cubes_of(tree, all, level)));
		}
		++stage;
	}
	compare(read_lines("octree_cuda.txt", "octree "), mine);
}

// Scenario 9b: collision queries with a fresh tree for every call
TEST_F(VulkanTest, CudaParityOctreeCollisions)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "bits"), nullptr);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "probs"), nullptr);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "list"), nullptr);
	insert(gvl, "bits", gvl_parity::octree_probe_sets(false));
	insert(gvl, "probs", gvl_parity::octree_probe_sets(true));
	insert(gvl, "list", gvl_parity::octree_probe_sets(false));
	const BitVoxelMap& bits = *gvl.get_map("bits")->as<BitVoxelMap>();
	const ProbVoxelMap& probs = *gvl.get_map("probs")->as<ProbVoxelMap>();
	const BitVoxelList& list = *gvl.get_map("list")->as<BitVoxelList>();

	std::vector<std::string> mine;
	for (const auto& o : gvl_parity::octree_offsets())
	{
		const auto fresh = [&]() { auto tree = std::make_unique<Octree>(ctx(), OctreeKind::Deterministic, 1.0f); fill(*tree, gvl_parity::octree_collision_tree(0)); return tree; };
		mine.push_back(gvl_parity::octcoll_line("bitmap", o, fresh()->collide_with(bits, options_for(o, false)).collisions, {}));
		{
			const auto result = fresh()->collide_with(bits, options_for(o, true));
			mine.push_back(gvl_parity::octcoll_line("bitmap_types", o, result.collisions, bits_of(result.voxel_flags)));
		}
		mine.push_back(gvl_parity::octcoll_line("probmap", o, fresh()->collide_with(probs, options_for(o, false)).collisions, {}));
		mine.push_back(gvl_parity::octcoll_line("bitlist", o, fresh()->collide_with(list, options_for(o, false)).collisions, {}));
		{
			const auto result = fresh()->collide_with(list, options_for(o, true));
			mine.push_back(gvl_parity::octcoll_line("bitlist_types", o, result.collisions, bits_of(result.voxel_flags)));
		}
	}
	{
		Octree tree(ctx(), OctreeKind::Deterministic, 1.0f), other(ctx(), OctreeKind::Deterministic, 1.0f);
		fill(tree, gvl_parity::octree_collision_tree(0));
		fill(other, gvl_parity::octree_collision_tree(1));
		mine.push_back(gvl_parity::octcoll_line("tree", { 0, 0, 0 }, tree.collide_with(other), {}));
	}
	{
		Octree tree(ctx(), OctreeKind::Deterministic, 1.0f);
		fill(tree, gvl_parity::octree_collision_tree(0));
		std::vector<uint64_t> ids;
		std::vector<BitVector256> flags;
		for (const auto& set : gvl_parity::octree_probe_sets(false))
			for (const auto& p : set.points)
			{
				ids.push_back(morton::code60(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2])));
				BitVector256 flag{};
				flag[set.meaning / 32] |= 1u << (set.meaning % 32);
				flags.push_back(flag);
			}
		mine.push_back(gvl_parity::octcoll_line("morton", { 0, 0, 0 }, tree.collide_with_ids(ids, flags).collisions, {}));
	}
	compare(read_lines("octree_cuda.txt", "octcoll "), mine);
}
