// CUDA parity, scenario 11: the probabilistic octree (insert, extraction, lookups, collisions) and the point cloud insert with free space, against the CUDA octree.
// The lines were printed by tests/cuda_parity/cuda_sensor_dump.cu (the same inputs from tests/cuda_parity/parity_sensor_inputs.h): golden/sensor_cuda.txt by
// the CUDA library with the K48 fix, golden/sensor_cuda_serial.txt by the same library with tests/cuda_parity/serial_ray_cast.patch applied,
// golden/sensor_large_cuda.txt (`cuda_sensor_dump large`) by the library with the K48 and K49 fixes, golden/sensor_large_cuda_serial.txt by that with the patch.
#include "vulkan_fixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/Morton.h>
#include <gpu_voxels/vulkan/Octree.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_sensor_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& prefix, const std::string& file = "sensor_cuda.txt")
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / file);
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

	/// Removes " name=value" from a line.
	std::string without(std::string line, const std::string& name)
	{
		const std::size_t from = line.find(" " + name + "=");
		if (from == std::string::npos)
			return line;
		const std::size_t to = line.find(' ', from + 1);
		return line.erase(from, to == std::string::npos ? std::string::npos : to - from);
	}

	/// Compares line by line; the fields named in `ignored` are removed from both sides first.
	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan, const std::vector<std::string>& ignored = {})
	{
		ASSERT_FALSE(vulkan.empty());
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
		{
			std::string expected = cuda[i], actual = vulkan[i];
			for (const std::string& name : ignored)
			{
				expected = without(expected, name);
				actual = without(actual, name);
			}
			if (expected != actual && different++ < 40)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		}
		EXPECT_EQ(different, 0u);
	}

	std::vector<Point3f> to_points(const std::vector<std::array<float, 3>>& in)
	{
		std::vector<Point3f> points;
		for (const auto& p : in)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	std::vector<gvl_parity::OctCube> cubes_of(const Octree& tree, const std::vector<uint8_t>& selection)
	{
		OctreeExtractOptions options;
		options.status_selection = selection;
		std::vector<gvl_parity::OctCube> out;
		for (const OctreeCube& cube : tree.extract(options))
		{
			const auto c = morton::decode60(cube.id << (3u * cube.level));
			out.push_back({ 1u << cube.level, c.x, c.y, c.z });
		}
		return out;
	}

	std::vector<gvl_parity::Found> find_all(const Octree& tree)
	{
		std::vector<uint64_t> ids;
		for (uint32_t z = 0; z < gvl_parity::kFindDim; ++z)
			for (uint32_t y = 0; y < gvl_parity::kFindDim; ++y)
				for (uint32_t x = 0; x < gvl_parity::kFindDim; ++x)
					ids.push_back(morton::code60(x, y, z));
		std::vector<gvl_parity::Found> out;
		for (const OctreeLookup& found : tree.find(ids))
			out.push_back({ found.level, found.status, tree.kind() == OctreeKind::Probabilistic ? static_cast<int>(found.occupancy) : 0 });
		return out;
	}

	void describe(const std::string& label, const Octree& tree, std::vector<std::string>& cubes, std::vector<std::string>& found)
	{
		std::vector<uint8_t> occupied(256, 0), all(256, 1);
		for (int s = 0; s < 256; ++s)
			occupied[s] = (s & 4) ? 1 : 0;
		cubes.push_back(gvl_parity::octcubes_line(label + " sel=occupied", cubes_of(tree, occupied)));
		cubes.push_back(gvl_parity::octcubes_line(label + " sel=all", cubes_of(tree, all)));
		found.push_back(gvl_parity::find_line(label, find_all(tree)));
	}

	void sensor_scenarios(Context& context, OctreeKind kind, const std::string& name)
	{
		std::vector<std::string> cubes, found;
		for (const auto& c : gvl_parity::sensor_cases())
		{
			Octree tree(context, kind, 1.0f);
			int step = 0;
			for (const auto& cloud : c.clouds)
			{
				Matrix4f pose;
				pose.m = gvl_parity::pose_matrix(cloud);
				OctreeSensorOptions options;
				options.free_space_scale = cloud.free_scale ? cloud.free_scale : c.free_scale;
				options.object_scale = cloud.object_scale ? cloud.object_scale : c.object_scale;
				options.object_model = { 0, 100 }; // CUDA INITIAL_OCCUPIED_PROBABILITY, OCCUPIED_UPDATE_PROBABILITY
				tree.insert_point_cloud_with_free_space(to_points(cloud.points), pose, options);
				describe("sensor_" + name + " " + c.name + " step=" + std::to_string(step++), tree, cubes, found);
			}
		}
		compare(read_lines("octree sensor_" + name + " "), cubes);

		// "status" / "st" hold STATIC_MAP / DYNAMIC_MAP, "base" is the status without them: CUDA gives the root of a new tree both bits (NTree constructor),
		// Vulkan's empty tree has neither, so the nodes that never got another value differ in exactly these two bits.
		const std::string prefix = "octfind sensor_" + name + " ";
		if (kind == OctreeKind::Deterministic)
			compare(read_lines(prefix), found, { "status", "st" });
		else
		{
			// CUDA's rays add the free values without atomics ("a conflict shouldn't happen that often", kernel_common.h), so hits get lost on voxels that several
			// rays cross. Levels and status are compared with CUDA as it is, the occupancy values with CUDA built with serial_ray_cast.patch (one ray at a time).
			compare(read_lines(prefix), found, { "status", "st", "occ", "values" });
			compare(read_lines(prefix, "sensor_cuda_serial.txt"), found, { "status", "st" });
		}
	}

	constexpr Dim3ui kDims{ gvl_parity::kOctDim, gvl_parity::kOctDim, gvl_parity::kOctDim };
}

// Scenario 11a: lookups of the deterministic tree, insert / extraction / lookups of the probabilistic tree
TEST_F(VulkanTest, CudaParityProbOctreeInsert)
{
	Octree det(ctx(), OctreeKind::Deterministic, 1.0f), prob(ctx(), OctreeKind::Probabilistic, 1.0f);
	std::vector<std::string> cubes, prob_found, det_found;
	int stage = 0;
	for (const auto& set : gvl_parity::octree_insert_calls())
	{
		if (stage == 0)
		{
			// CUDA GvlNTree fills an EMPTY tree with build() (all nodes STATIC_MAP) and inserts afterwards (DYNAMIC_MAP); Vulkan's insert_point_cloud always takes the
			// insert path (documented difference, vulkan_octree_facade.md). Building the first set here reproduces CUDA's path, so the status bytes can be compared.
			std::vector<uint64_t> ids;
			for (const auto& p : set.points)
				ids.push_back(morton::code60(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2])));
			det.build_from_ids(ids);
			prob.build_from_ids(ids);
		}
		else
		{
			det.insert_point_cloud(to_points(set.points));
			prob.insert_point_cloud(to_points(set.points));
		}
		det_found.push_back(gvl_parity::find_line("det stage=" + std::to_string(stage), find_all(det)));
		describe("prob stage=" + std::to_string(stage), prob, cubes, prob_found);
		++stage;
	}
	compare(read_lines("octfind det "), det_found);
	compare(read_lines("octree prob "), cubes);
	compare(read_lines("octfind prob "), prob_found);
}

// Scenario 11b: collisions of the probabilistic tree
TEST_F(VulkanTest, CudaParityProbOctreeCollisions)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "bits"), nullptr);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "probs"), nullptr);
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "list"), nullptr);
	for (const auto& set : gvl_parity::octree_probe_sets(false))
	{
		ASSERT_TRUE(gvl.insert_point_cloud_into_map(to_points(set.points), "bits", static_cast<uint8_t>(set.meaning)));
		ASSERT_TRUE(gvl.insert_point_cloud_into_map(to_points(set.points), "list", static_cast<uint8_t>(set.meaning)));
	}
	for (const auto& set : gvl_parity::octree_probe_sets(true))
		ASSERT_TRUE(gvl.insert_point_cloud_into_map(to_points(set.points), "probs", static_cast<uint8_t>(set.meaning)));
	const BitVoxelMap& bits = *gvl.get_map("bits")->as<BitVoxelMap>();
	const ProbVoxelMap& probs = *gvl.get_map("probs")->as<ProbVoxelMap>();
	const BitVoxelList& list = *gvl.get_map("list")->as<BitVoxelList>();

	const auto fresh = [&](int side) {
		auto tree = std::make_unique<Octree>(ctx(), OctreeKind::Probabilistic, 1.0f);
		for (const auto& set : gvl_parity::octree_collision_tree(side))
			tree->insert_point_cloud(to_points(set.points));
		return tree;
	};
	std::vector<std::string> mine;
	for (const auto& o : gvl_parity::octree_offsets())
	{
		OctreeCollisionOptions options;
		options.offset_x = o[0];
		options.offset_y = o[1];
		options.offset_z = o[2];
		mine.push_back(gvl_parity::octcoll_line("prob_bitmap", o, fresh(0)->collide_with(bits, options).collisions, {}));
		mine.push_back(gvl_parity::octcoll_line("prob_probmap", o, fresh(0)->collide_with(probs, options).collisions, {}));
		mine.push_back(gvl_parity::octcoll_line("prob_bitlist", o, fresh(0)->collide_with(list, options).collisions, {}));
	}
	const auto tree = fresh(0), other = fresh(1);
	mine.push_back(gvl_parity::octcoll_line("prob_tree", { 0, 0, 0 }, tree->collide_with(*other), {}));
	compare(read_lines("octcoll "), mine);
}

// Scenario 11d: more rays in one insert than CUDA's ray cast kernel has threads (K49)
TEST_F(VulkanTest, CudaParitySensorInsertManyRays)
{
	const gvl_parity::SensorCloud cloud = gvl_parity::large_cloud();
	Matrix4f pose;
	pose.m = gvl_parity::pose_matrix(cloud);
	OctreeSensorOptions options;
	options.object_model = { 0, 100 };
	std::vector<uint64_t> ids;
	for (const auto& p : gvl_parity::large_cloud_probes())
		ids.push_back(morton::code60(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2])));
	std::vector<uint8_t> occupied(256, 0), all(256, 1);
	for (int s = 0; s < 256; ++s)
		occupied[s] = (s & 4) ? 1 : 0;

	std::vector<std::string> mine;
	for (const OctreeKind kind : { OctreeKind::Deterministic, OctreeKind::Probabilistic })
	{
		const std::string name = kind == OctreeKind::Deterministic ? "det" : "prob";
		Octree tree(ctx(), kind, 1.0f);
		tree.insert_point_cloud_with_free_space(to_points(cloud.points), pose, options);
		const auto found = tree.find(ids);
		std::size_t i = 0;
		for (const auto& p : gvl_parity::large_cloud_probes())
		{
			const int occupancy = kind == OctreeKind::Probabilistic ? static_cast<int>(found[i].occupancy) : 0;
			mine.push_back(gvl_parity::probe_line(name.c_str(), p, { found[i].level, found[i].status, occupancy }));
			++i;
		}
		mine.push_back(gvl_parity::octcubes_line("large_" + name + " sel=occupied", cubes_of(tree, occupied)));
		mine.push_back(gvl_parity::octcubes_line("large_" + name + " sel=all", cubes_of(tree, all)));

		std::vector<uint64_t> lattice;
		for (const auto& p : gvl_parity::large_cloud_lattice())
			lattice.push_back(morton::code60(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2])));
		std::vector<gvl_parity::Found> at_lattice;
		for (const OctreeLookup& f : tree.find(lattice))
			at_lattice.push_back({ f.level, f.status, kind == OctreeKind::Probabilistic ? static_cast<int>(f.occupancy) : 0 });
		mine.push_back(gvl_parity::class_line(name.c_str(), at_lattice));
	}
	// CUDA one ray at a time: everything, every value of the probabilistic tree included
	compare(read_lines("oct", "sensor_large_cuda_serial.txt"), mine);

	// CUDA as it is: lost hits change the values of the probabilistic tree and with them what is packed, so its list of all cubes is not in the golden file
	// and of its lattice only "which voxels are known" is compared. The deterministic tree and the probes (crossed by one ray each) are compared fully.
	std::vector<std::string> stable;
	for (const std::string& line : mine)
		if (line.rfind("octree large_prob sel=all", 0) != 0)
			stable.push_back(line);
	const std::vector<std::string> cuda = read_lines("oct", "sensor_large_cuda.txt");
	ASSERT_EQ(stable.size(), cuda.size());
	for (std::size_t i = 0; i < stable.size(); ++i)
	{
		const bool values_differ = stable[i].rfind("octclass large_prob", 0) == 0;
		compare({ cuda[i] }, { stable[i] }, values_differ ? std::vector<std::string>{ "free", "occupied", "values" } : std::vector<std::string>{});
	}
}

// Scenario 11c: point cloud insert with free space
TEST_F(VulkanTest, CudaParitySensorInsertDeterministic) { sensor_scenarios(ctx(), OctreeKind::Deterministic, "det"); }
TEST_F(VulkanTest, CudaParitySensorInsertProbabilistic) { sensor_scenarios(ctx(), OctreeKind::Probabilistic, "prob"); }
