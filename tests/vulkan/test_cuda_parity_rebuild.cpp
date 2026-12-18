// CUDA parity, scenario 14: the Vulkan Octree against CUDA for the collisions on coarser tree levels and for rebuild(). The lines were printed by
// tests/cuda_parity/cuda_rebuild_dump.cu (golden/rebuild_cuda.txt, the same inputs from tests/cuda_parity/parity_rebuild_inputs.h).
#include "vulkan_fixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/Morton.h>
#include <gpu_voxels/vulkan/Octree.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_rebuild_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "rebuild_cuda.txt");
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

	/// The line without " status=..." and " st=...": these two fields hold the STATIC_MAP / DYNAMIC_MAP bits.
	std::string without_map_bits(std::string line)
	{
		for (const char* name : { " status=", " st=" })
		{
			const std::size_t from = line.find(name);
			if (from == std::string::npos)
				continue;
			const std::size_t to = line.find(' ', from + 1);
			line.erase(from, to == std::string::npos ? std::string::npos : to - from);
		}
		return line;
	}

	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan)
	{
		ASSERT_FALSE(vulkan.empty());
		std::map<std::string, std::string> expected; // by label: everything in front of the first " count=" or " levels="
		const auto label = [](const std::string& line) {
			const std::size_t count = line.find(" count="), levels = line.find(" levels=");
			return line.substr(0, std::min(count, levels));
		};
		for (const std::string& line : cuda)
			ASSERT_TRUE(expected.emplace(label(line), line).second) << "label twice: " << line;
		std::size_t different = 0;
		for (const std::string& line : vulkan)
		{
			const auto found = expected.find(label(line));
			ASSERT_NE(found, expected.end()) << "golden file missing or incomplete, no line: " << label(line);
			// lookups of the sensor trees: CUDA gives the nodes of a new tree STATIC_MAP / DYNAMIC_MAP, Vulkan's empty tree has neither (known, scenario 11)
			bool sensor = false;
			for (const char* name : { " few_rays ", " cloud ", " fine_then_coarse ", " one_ray " })
				sensor = sensor || (line.rfind("octfind ", 0) == 0 && line.find(name) != std::string::npos);
			const bool equal = sensor ? without_map_bits(found->second) == without_map_bits(line) : found->second == line;
			if (!equal && different++ < 60)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << found->second << "\nVulkan: " << line;
		}
		EXPECT_EQ(different, 0u) << "of " << vulkan.size() << " lines";
	}

	std::vector<Point3f> to_points(const std::vector<std::array<float, 3>>& in)
	{
		std::vector<Point3f> points;
		for (const auto& p : in)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	uint64_t id_of(const std::array<float, 3>& p)
	{
		return morton::code60(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2]));
	}

	/// CUDA GvlNTree fills an empty tree with build() (all nodes STATIC_MAP) and inserts afterwards; the same path here, so the status bytes can be compared.
	std::unique_ptr<Octree> filled(Context& context, OctreeKind kind, const std::vector<gvl_parity::PointSet>& sets)
	{
		auto tree = std::make_unique<Octree>(context, kind, 1.0f);
		std::vector<uint64_t> ids;
		for (const auto& p : sets.front().points)
			ids.push_back(id_of(p));
		tree->build_from_ids(ids);
		for (std::size_t i = 1; i < sets.size(); ++i)
			tree->insert_point_cloud(to_points(sets[i].points));
		return tree;
	}

	std::vector<gvl_parity::OctCube> cubes_of(const Octree& tree, const char* selection, uint32_t min_level = 0)
	{
		OctreeExtractOptions options;
		options.min_level = min_level;
		options.status_selection = gvl_parity::status_selection(selection);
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

	/// CUDA's extractCubes removes the COLLISION bit of every node it visits; Vulkan's extract() leaves the tree as it is, so the test removes the marks itself.
	std::vector<gvl_parity::OctCube> cubes_like_cuda(Octree& tree, const char* selection, uint32_t min_level = 0)
	{
		std::vector<gvl_parity::OctCube> cubes = cubes_of(tree, selection, min_level);
		tree.clear_collision_flags();
		return cubes;
	}

	struct Probes
	{
		std::unique_ptr<GpuVoxels> gvl;
		const BitVoxelMap* bits;
		const ProbVoxelMap* probs;
		const BitVoxelList* list;
		std::vector<uint64_t> morton_ids; ///< the Morton voxel list: every voxel once, with its bit vector
		std::vector<BitVector256> morton_flags;
	};

	void make_probes(Context& context, Probes& probes)
	{
		constexpr Dim3ui dims{ gvl_parity::kOctDim, gvl_parity::kOctDim, gvl_parity::kOctDim };
		probes.gvl = std::make_unique<GpuVoxels>(context);
		probes.gvl->initialize(dims, 1.0f);
		ASSERT_NE(probes.gvl->add_map(MT_BITVECTOR_VOXELMAP, "bits"), nullptr);
		ASSERT_NE(probes.gvl->add_map(MT_PROBAB_VOXELMAP, "probs"), nullptr);
		ASSERT_NE(probes.gvl->add_map(MT_BITVECTOR_VOXELLIST, "list"), nullptr);
		std::map<uint64_t, BitVector256> morton_list;
		for (const auto& set : gvl_parity::octree_probe_sets(false))
		{
			ASSERT_TRUE(probes.gvl->insert_point_cloud_into_map(to_points(set.points), "bits", static_cast<uint8_t>(set.meaning)));
			ASSERT_TRUE(probes.gvl->insert_point_cloud_into_map(to_points(set.points), "list", static_cast<uint8_t>(set.meaning)));
			for (const auto& p : set.points)
				morton_list.try_emplace(id_of(p), BitVector256{}).first->second[set.meaning / 32] |= 1u << (set.meaning % 32);
		}
		for (const auto& set : gvl_parity::octree_probe_sets(true))
			ASSERT_TRUE(probes.gvl->insert_point_cloud_into_map(to_points(set.points), "probs", static_cast<uint8_t>(set.meaning)));
		probes.bits = probes.gvl->get_map("bits")->as<BitVoxelMap>();
		probes.probs = probes.gvl->get_map("probs")->as<ProbVoxelMap>();
		probes.list = probes.gvl->get_map("list")->as<BitVoxelList>();
		for (const auto& [id, flags] : morton_list)
		{
			probes.morton_ids.push_back(id);
			probes.morton_flags.push_back(flags);
		}
	}

	OctreeCollisionOptions options_for(uint32_t level, const std::array<int, 3>& offset, bool types)
	{
		OctreeCollisionOptions options;
		options.min_level = level;
		options.offset_x = offset[0];
		options.offset_y = offset[1];
		options.offset_z = offset[2];
		options.compute_voxel_flags = types;
		return options;
	}

	void coarse(Context& context, OctreeKind kind, const std::string& name_of_kind, Probes& probes, std::vector<std::string>& colls, std::vector<std::string>& cubes,
		std::vector<std::string>& api)
	{
		const auto fresh = [&](int side) { return filled(context, kind, gvl_parity::octree_collision_tree(side)); };
		uint32_t marked_level = 0; // marks on inner nodes are only extracted when the extraction stops at their level
		const auto marked = [&](const std::string& label, const Octree& tree) {
			cubes.push_back(gvl_parity::octcubes_line(label + " sel=marked", cubes_of(tree, "marked", marked_level)));
		};
		for (const uint32_t level : gvl_parity::coarse_levels())
		{
			const std::string name = name_of_kind + " level=" + std::to_string(level) + " ";
			marked_level = level;
			std::array<uint64_t, 4> at_level{}; // bit map, probabilistic map, bit list and Morton list without offset
			for (const auto& o : gvl_parity::coarse_offsets())
			{
				const std::string at = " " + std::to_string(o[0]) + "," + std::to_string(o[1]) + "," + std::to_string(o[2]);
				const auto query = [&](const std::string& probe, const auto& source, bool types) {
					auto tree = fresh(0);
					const OctreeCollisionResult result = tree->collide_with(source, options_for(level, o, types));
					colls.push_back(gvl_parity::octcoll_line(name + probe, o, result.collisions, types ? bits_of(result.voxel_flags) : std::vector<int>{}));
					if (!types)
						marked(name + probe + at, *tree);
					if (!types && o[0] == 0)
						at_level[probe == "bitmap" ? 0 : probe == "probmap" ? 1 : 2] = result.collisions;
				};
				query("bitmap", *probes.bits, false);
				query("bitmap_types", *probes.bits, true);
				query("probmap", *probes.probs, false);
				query("bitlist", *probes.list, false);
				query("bitlist_types", *probes.list, true);
			}
			{
				auto tree = fresh(0);
				const uint64_t n = tree->collide_with_ids(probes.morton_ids, probes.morton_flags, options_for(level, { 0, 0, 0 }, false)).collisions;
				colls.push_back(gvl_parity::octcoll_line(name + "morton", { 0, 0, 0 }, n, {}));
				marked(name + "morton", *tree);
				at_level[3] = n;
			}
			{
				auto tree = fresh(0), other = fresh(1);
				OctreeTreeCollisionOptions options;
				options.min_level = level;
				colls.push_back(gvl_parity::octcoll_line(name + "tree", { 0, 0, 0 }, tree->collide_with(*other, options), {}));
				marked(name + "tree", *tree);
				marked(name + "tree_other", *other);
			}
			// CUDA's public call collideWithResolution must give the same counts (it ignored the level for maps and lists until K51 was fixed)
			const std::string prefix = name_of_kind + " api level=" + std::to_string(level) + " ";
			const std::array<const char*, 4> probe_names{ "bitmap", "probmap", "bitlist", "morton" };
			for (std::size_t i = 0; i < probe_names.size(); ++i)
				api.push_back(gvl_parity::octcoll_line(prefix + probe_names[i], { 0, 0, 0 }, at_level[i], {}));
		}
	}

	struct State
	{
		std::vector<std::string> found, cubes, colls;
		std::vector<std::string> kept; ///< marks of subdivided nodes after a rebuild: Vulkan keeps them, CUDA does not
	};

	void lookups(const std::string& label, const Octree& tree, State& out)
	{
		std::vector<uint64_t> ids;
		for (uint32_t z = 0; z < gvl_parity::kFindDim; ++z)
			for (uint32_t y = 0; y < gvl_parity::kFindDim; ++y)
				for (uint32_t x = 0; x < gvl_parity::kFindDim; ++x)
					ids.push_back(morton::code60(x, y, z));
		std::vector<gvl_parity::Found> found;
		for (const OctreeLookup& f : tree.find(ids))
			found.push_back({ f.level, f.status, tree.kind() == OctreeKind::Probabilistic ? static_cast<int>(f.occupancy) : 0 });
		out.found.push_back(gvl_parity::find_line(label, found));
	}

	void state(const std::string& label, Octree& tree, State& out)
	{
		lookups(label, tree, out);
		for (const char* selection : { "marked", "all", "occupied" })
			out.cubes.push_back(gvl_parity::octcubes_line(label + " sel=" + selection, cubes_like_cuda(tree, selection)));
	}

	void rebuild(Context& context, OctreeKind kind, const std::string& name_of_kind, Probes& probes, State& out)
	{
		const std::string prefix = "rebuild_" + name_of_kind + " ";
		{
			auto tree = filled(context, kind, gvl_parity::octree_insert_calls());
			state(prefix + "inserts before", *tree, out);
			tree->rebuild();
			state(prefix + "inserts after", *tree, out);
			tree->insert_point_cloud(to_points(gvl_parity::rebuild_extra_set().points));
			state(prefix + "inserts then_insert", *tree, out);
		}
		for (const uint32_t level : { 0u, 3u })
		{
			auto tree = filled(context, kind, gvl_parity::octree_collision_tree(0));
			const std::string label = prefix + "marked level=" + std::to_string(level) + " ";
			tree->collide_with(*probes.bits, options_for(level, { 0, 0, 0 }, false));
			lookups(label + "before", *tree, out);
			tree->rebuild();
			lookups(label + "after", *tree, out);
			const auto marked = [&](const std::string& name) {
				out.cubes.push_back(gvl_parity::octcubes_line(label + name + " sel=marked", cubes_like_cuda(*tree, "marked", level)));
			};
			if (level == 0) // marks of leaves and uniform nodes: both keep them
				marked("after");
			else // CUDA builds the subdivided nodes anew from the cubes below them, so their marks are gone; Vulkan copies them
				out.kept.push_back(gvl_parity::octcubes_line(label + "after sel=marked", cubes_like_cuda(*tree, "marked", level)));
			lookups(label + "after_extraction", *tree, out);
			const uint32_t n = tree->collide_with(*probes.bits, options_for(level, { 0, 0, 0 }, false)).collisions;
			out.colls.push_back(gvl_parity::octcoll_line(label + "collide_again", { 0, 0, 0 }, n, {}));
			marked("collide_again");
			marked("extracted_twice");
		}
		for (const std::string& wanted : gvl_parity::rebuild_sensor_cases(kind == OctreeKind::Probabilistic))
			for (const auto& c : gvl_parity::sensor_cases())
			{
				if (wanted != c.name)
					continue;
				Octree tree(context, kind, 1.0f);
				for (const auto& cloud : c.clouds)
				{
					Matrix4f pose;
					pose.m = gvl_parity::pose_matrix(cloud);
					OctreeSensorOptions options;
					options.free_space_scale = cloud.free_scale ? cloud.free_scale : c.free_scale;
					options.object_scale = cloud.object_scale ? cloud.object_scale : c.object_scale;
					options.object_model = { 0, 100 }; // CUDA INITIAL_OCCUPIED_PROBABILITY, OCCUPIED_UPDATE_PROBABILITY
					tree.insert_point_cloud_with_free_space(to_points(cloud.points), pose, options);
				}
				state(prefix + wanted + " before", tree, out);
				tree.rebuild();
				state(prefix + wanted + " after", tree, out);
			}
	}

	std::vector<std::string> join(std::vector<std::string> a, const std::vector<std::string>& b)
	{
		a.insert(a.end(), b.begin(), b.end());
		return a;
	}
}

TEST_F(VulkanTest, CudaParityOctreeCoarseLevels)
{
	Probes probes;
	make_probes(ctx(), probes);
	std::vector<std::string> colls, cubes, api;
	coarse(ctx(), OctreeKind::Deterministic, "det", probes, colls, cubes, api);
	coarse(ctx(), OctreeKind::Probabilistic, "prob", probes, colls, cubes, api);
	const std::vector<std::string> golden_colls = join(read_lines("octcoll det "), read_lines("octcoll prob "));
	compare(golden_colls, colls);
	compare(golden_colls, api);
	compare(join(read_lines("octree det "), read_lines("octree prob ")), cubes);
}

TEST_F(VulkanTest, CudaParityOctreeRebuild)
{
	Probes probes;
	make_probes(ctx(), probes);
	State mine;
	rebuild(ctx(), OctreeKind::Deterministic, "det", probes, mine);
	rebuild(ctx(), OctreeKind::Probabilistic, "prob", probes, mine);
	compare(join(read_lines("octfind rebuild_det "), read_lines("octfind rebuild_prob ")), mine.found);
	compare(join(read_lines("octree rebuild_det "), read_lines("octree rebuild_prob ")), mine.cubes);
	compare(read_lines("octcoll rebuild_"), mine.colls);
	ASSERT_EQ(mine.kept.size(), 2u);
	for (const std::string kind : { "det", "prob" })
	{
		// CUDA after the rebuild: nothing marked. Vulkan after the rebuild: exactly the nodes CUDA had marked by the collision before.
		const auto cuda_after = read_lines("octree rebuild_" + kind + " marked level=3 after sel=marked");
		const auto cuda_marked = read_lines("octree " + kind + " level=3 bitmap 0,0,0 sel=marked");
		ASSERT_EQ(cuda_after.size(), 1u);
		ASSERT_EQ(cuda_marked.size(), 1u);
		EXPECT_NE(cuda_after[0].find(" count=0 "), std::string::npos) << cuda_after[0];
		const std::string& vulkan = mine.kept[kind == "det" ? 0 : 1];
		EXPECT_EQ(vulkan.substr(vulkan.find(" count=")), cuda_marked[0].substr(cuda_marked[0].find(" count="))) << vulkan;
	}
}

// K36 / insertVoxelData: CUDA's GvlNTree fills an EMPTY tree with build() (all nodes STATIC_MAP) and inserts only into a tree that holds data (DYNAMIC). The CUDA golden file was made that way;
// here every set goes through the public insert_point_cloud, also the first one.
TEST_F(VulkanTest, CudaParityOctreeFillThroughTheInsertCall)
{
	for (const auto kind : { OctreeKind::Deterministic, OctreeKind::Probabilistic })
	{
		const std::string name = kind == OctreeKind::Deterministic ? "det" : "prob";
		SCOPED_TRACE(name);
		Octree tree(ctx(), kind, 1.0f);
		for (const auto& set : gvl_parity::octree_insert_calls())
			tree.insert_point_cloud(to_points(set.points));
		State mine;
		lookups("rebuild_" + name + " inserts before", tree, mine);
		compare(read_lines("octfind rebuild_" + name + " inserts before"), mine.found);
	}
}
