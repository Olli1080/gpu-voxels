// CUDA parity, scenario 14: NTree::rebuild and the collisions of the deterministic and the probabilistic octree on coarser tree levels (count, voxel types and the
// nodes marked as colliding). Inputs: parity_rebuild_inputs.h. The output is stored in tests/cuda_parity/golden/rebuild_cuda.txt and compared by
// tests/vulkan/test_cuda_parity_rebuild.cpp. rebuild() prints the device memory on stdout, so keep only the lines that start with "oct".
// Usage: cuda_rebuild_dump > rebuild_cuda.txt
// The dump takes over an hour on one core (the GPU is idle 90 % of the time). Every part is independent (a fresh tree per call, the probe maps are only read):
// with the environment variable GVL_DUMP_PART=<part> only that part runs, so that the parts can run as separate processes and be concatenated in the order
// of parts() below (see "parts" at the end of this file). Without the variable everything runs, as before.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <iostream>
#include <memory>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/octree/GvlNTree.h>

#include "parity_rebuild_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	void line(const std::string& text) { std::printf("\n%s\n", text.c_str()); }

	std::vector<Vector3f> to_points(const std::vector<std::array<float, 3>>& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	template<class Tree>
	std::vector<OctCube> extract(Tree& tree, const char* selection_name, uint32_t min_level = 0)
	{
		const std::vector<uint8_t> selection = status_selection(selection_name);
		uint8_t* d_selection = nullptr;
		HANDLE_CUDA_ERROR(cudaMalloc(&d_selection, 256));
		HANDLE_CUDA_ERROR(cudaMemcpy(d_selection, selection.data(), 256, cudaMemcpyHostToDevice));
		thrust::device_vector<Cube>* d_cubes = nullptr;
		tree.extractCubes(d_cubes, d_selection, min_level); // clears the COLLISION bit of every node it visits
		thrust::host_vector<Cube> cubes = *d_cubes;
		delete d_cubes;
		HANDLE_CUDA_ERROR(cudaFree(d_selection));
		std::vector<OctCube> out;
		for (const Cube& c : cubes)
			out.push_back({ c.m_side_length, c.m_position.x(), c.m_position.y(), c.m_position.z() });
		return out;
	}

	/// Marks on inner nodes are only extracted when the extraction stops at their level.
	template<class Tree>
	void marked(const std::string& label, Tree& tree, uint32_t level)
	{
		line(octcubes_line(label + " sel=marked", extract(tree, "marked", level)));
	}

	int occupancy_of(const NTree::Environment::LeafNode&) { return 0; }
	int occupancy_of(const NTree::Environment::LeafNodeProb& node) { return static_cast<int>(node.getOccupancy()); }

	/// The lookups only: unlike the extraction they leave the tree as it is.
	template<class Leaf, class Tree>
	void lookups(const std::string& label, Tree& tree)
	{
		thrust::host_vector<Vector3ui> voxels;
		for (int z = 0; z < kFindDim; ++z)
			for (int y = 0; y < kFindDim; ++y)
				for (int x = 0; x < kFindDim; ++x)
					voxels.push_back(Vector3ui(x, y, z));
		thrust::host_vector<NTree::FindResult<Leaf>> results(voxels.size());
		tree.find(voxels, results);
		std::vector<Found> found;
		for (const auto& r : results)
			found.push_back({ r.m_level, static_cast<uint32_t>(r.m_node_data.getStatus()), occupancy_of(r.m_node_data) });
		line(find_line(label, found));
	}

	/// Lookups, then the extractions; the marked nodes first, because every extraction removes the marks.
	template<class Leaf, class Tree>
	void state(const std::string& label, Tree& tree)
	{
		lookups<Leaf>(label, tree);
		for (const char* selection : { "marked", "all", "occupied" })
			line(octcubes_line(label + " sel=" + selection, extract(tree, selection)));
	}

	std::vector<int> set_bits(const BitVectorVoxel& voxel)
	{
		std::vector<int> bits;
		for (int b = 0; b < 256; ++b)
			if (voxel.bitVector().getBit(b))
				bits.push_back(b);
		return bits;
	}

	/// The part this process is to run (environment variable GVL_DUMP_PART); empty: all.
	std::string g_part;
	bool want(const std::string& part) { return g_part.empty() || g_part == part; }

	struct Probes
	{
		voxelmap::BitVectorVoxelMap* bits;
		voxelmap::ProbVoxelMap* probs;
		voxellist::BitVectorVoxelList* list;
		voxellist::BitVectorMortonVoxelList* morton;
	};

	template<class Tree>
	std::unique_ptr<Tree> filled(MapType type, const std::vector<PointSet>& sets)
	{
		auto tree = std::make_unique<Tree>(1.0f, type);
		for (const PointSet& set : sets)
			tree->insertPointCloud(to_points(set.points), eBVM_OCCUPIED);
		return tree;
	}

	/// Scenario 14a: collisions on coarser levels, a fresh tree for every call.
	template<class Tree>
	void coarse(const std::string& kind, MapType type, const Probes& probes)
	{
		const auto fresh = [&](int side) { return filled<Tree>(type, octree_collision_tree(side)); };
		const std::vector<uint32_t> levels = coarse_levels();
		for (std::size_t level_index = 0; level_index < levels.size(); ++level_index)
		{
			if (!want("coarse_" + kind + ":" + std::to_string(level_index)))
				continue;
			const uint32_t level = levels[level_index];
			for (const auto& o : coarse_offsets())
			{
				const Vector3i offset(o[0], o[1], o[2]);
				const std::string name = kind + " level=" + std::to_string(level) + " ";
				const std::string at = " " + std::to_string(o[0]) + "," + std::to_string(o[1]) + "," + std::to_string(o[2]);
				{
					auto tree = fresh(0);
					const size_t n = tree->template intersect_sparse<true, false, false, BitVectorVoxel>(*probes.bits, nullptr, level, offset, nullptr);
					line(octcoll_line(name + "bitmap", o, n, {}));
					marked(name + "bitmap" + at, *tree, level);
				}
				{
					auto tree = fresh(0);
					BitVectorVoxel types;
					const size_t n = tree->template intersect_sparse<true, true, false, BitVectorVoxel>(*probes.bits, &types, level, offset, nullptr);
					line(octcoll_line(name + "bitmap_types", o, n, set_bits(types)));
				}
				{
					auto tree = fresh(0);
					const size_t n = tree->template intersect_sparse<true, false, false, ProbabilisticVoxel>(*probes.probs, nullptr, level, offset, nullptr);
					line(octcoll_line(name + "probmap", o, n, {}));
					marked(name + "probmap" + at, *tree, level);
				}
				{
					auto tree = fresh(0);
					const size_t n = tree->template intersect_sparse<true, false, false, BitVectorVoxel>(*probes.list, nullptr, level, offset, nullptr);
					line(octcoll_line(name + "bitlist", o, n, {}));
					marked(name + "bitlist" + at, *tree, level);
				}
				{
					auto tree = fresh(0);
					BitVectorVoxel types;
					const size_t n = tree->template intersect_sparse<true, true, false, BitVectorVoxel>(*probes.list, &types, level, offset, nullptr);
					line(octcoll_line(name + "bitlist_types", o, n, set_bits(types)));
				}
			}
			const std::string name = kind + " level=" + std::to_string(level) + " ";
			{
				auto tree = fresh(0);
				const size_t n = tree->template intersect_morton<true, false, false, BitVectorVoxel>(*probes.morton, nullptr, level, nullptr);
				line(octcoll_line(name + "morton", { 0, 0, 0 }, n, {}));
				marked(name + "morton", *tree, level);
			}
			{
				auto tree = fresh(0);
				auto other = fresh(1);
				const size_t n = tree->collideWithResolution(other.get(), 1.0f, level, Vector3i(0, 0, 0));
				line(octcoll_line(name + "tree", { 0, 0, 0 }, n, {}));
				marked(name + "tree", *tree, level);
				marked(name + "tree_other", *other, level);
			}
			// the public call with a level: for maps and lists
			const std::string api = kind + " api level=" + std::to_string(level) + " ";
			line(octcoll_line(api + "bitmap", { 0, 0, 0 }, fresh(0)->collideWithResolution(probes.bits, 1.0f, level, Vector3i(0, 0, 0)), {}));
			line(octcoll_line(api + "probmap", { 0, 0, 0 }, fresh(0)->collideWithResolution(probes.probs, 1.0f, level, Vector3i(0, 0, 0)), {}));
			line(octcoll_line(api + "bitlist", { 0, 0, 0 }, fresh(0)->collideWithResolution(probes.list, 1.0f, level, Vector3i(0, 0, 0)), {}));
			line(octcoll_line(api + "morton", { 0, 0, 0 }, fresh(0)->collideWithResolution(probes.morton, 1.0f, level, Vector3i(0, 0, 0)), {}));
		}
	}

	/// Scenario 14b: rebuild.
	template<class Tree, class Leaf>
	void rebuild(const std::string& kind, MapType type, const Probes& probes, bool probabilistic)
	{
		const std::string prefix = "rebuild_" + kind + " ";
		if (want("rebuild_" + kind + ":inserts"))
		{
			auto tree = filled<Tree>(type, octree_insert_calls());
			state<Leaf>(prefix + "inserts before", *tree);
			tree->rebuild();
			state<Leaf>(prefix + "inserts after", *tree);
			tree->insertPointCloud(to_points(rebuild_extra_set().points), eBVM_OCCUPIED);
			state<Leaf>(prefix + "inserts then_insert", *tree);
		}
		for (const uint32_t level : { 0u, 3u })
		{
			if (!want("rebuild_" + kind + ":marked" + std::to_string(level)))
				continue;
			auto tree = filled<Tree>(type, octree_collision_tree(0));
			const std::string label = prefix + "marked level=" + std::to_string(level) + " ";
			tree->template intersect_sparse<true, false, false, BitVectorVoxel>(*probes.bits, nullptr, level, Vector3i(0, 0, 0), nullptr);
			lookups<Leaf>(label + "before", *tree);
			tree->rebuild();
			lookups<Leaf>(label + "after", *tree);
			marked(label + "after", *tree, level);
			lookups<Leaf>(label + "after_extraction", *tree);
			const size_t n = tree->template intersect_sparse<true, false, false, BitVectorVoxel>(*probes.bits, nullptr, level, Vector3i(0, 0, 0), nullptr);
			line(octcoll_line(label + "collide_again", { 0, 0, 0 }, n, {}));
			marked(label + "collide_again", *tree, level);
			marked(label + "extracted_twice", *tree, level);
		}
		const std::vector<std::string> wanted_cases = rebuild_sensor_cases(probabilistic);
		for (std::size_t case_index = 0; case_index < wanted_cases.size(); ++case_index)
			for (const SensorCase& c : sensor_cases())
			{
				const std::string& wanted = wanted_cases[case_index];
				if (wanted != c.name || !want("rebuild_" + kind + ":sensor" + std::to_string(case_index)))
					continue;
				auto tree = std::make_unique<Tree>(1.0f, type);
				for (const SensorCloud& cloud : c.clouds)
				{
					const std::array<float, 16> m = pose_matrix(cloud);
					Matrix4f pose;
					for (int row = 0; row < 4; ++row)
						for (int column = 0; column < 4; ++column)
							pose(row, column) = m[row * 4 + column];
					tree->insertPointCloudWithFreespaceCalculation(to_points(cloud.points), pose, 1000 * (cloud.free_scale ? cloud.free_scale : c.free_scale),
						1000 * (cloud.object_scale ? cloud.object_scale : c.object_scale));
				}
				state<Leaf>(prefix + wanted + " before", *tree);
				tree->rebuild();
				state<Leaf>(prefix + wanted + " after", *tree);
			}
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	if (const char* part = std::getenv("GVL_DUMP_PART"))
		g_part = part;
	if (argc > 1 && std::string(argv[1]) == "parts")
	{
		// the parts in the order of the output
		for (const char* kind : { "det", "prob" })
			for (std::size_t i = 0; i < coarse_levels().size(); ++i)
				std::printf("coarse_%s:%zu\n", kind, i);
		for (const char* kind : { "det", "prob" })
		{
			std::printf("rebuild_%s:inserts\nrebuild_%s:marked0\nrebuild_%s:marked3\n", kind, kind, kind);
			for (std::size_t i = 0; i < rebuild_sensor_cases(std::string(kind) == "prob").size(); ++i)
				std::printf("rebuild_%s:sensor%zu\n", kind, i);
		}
		return 0;
	}
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kOctDim, kOctDim, kOctDim, 1.0f);

	gvl->addMap(MT_BITVECTOR_VOXELMAP, "bits");
	gvl->addMap(MT_PROBAB_VOXELMAP, "probs");
	gvl->addMap(MT_BITVECTOR_VOXELLIST, "list");
	voxellist::BitVectorMortonVoxelList morton(Vector3ui(kOctDim, kOctDim, kOctDim), 1.0f, MT_BITVECTOR_MORTON_VOXELLIST);
	for (const PointSet& set : octree_probe_sets(false))
	{
		gvl->insertPointCloudIntoMap(to_points(set.points), "bits", BitVoxelMeaning(set.meaning));
		gvl->insertPointCloudIntoMap(to_points(set.points), "list", BitVoxelMeaning(set.meaning));
		morton.insertPointCloud(to_points(set.points), BitVoxelMeaning(set.meaning));
	}
	for (const PointSet& set : octree_probe_sets(true))
		gvl->insertPointCloudIntoMap(to_points(set.points), "probs", BitVoxelMeaning(set.meaning));
	const Probes probes{ gvl->getMap("bits")->as<voxelmap::BitVectorVoxelMap>(), gvl->getMap("probs")->as<voxelmap::ProbVoxelMap>(),
		gvl->getMap("list")->as<voxellist::BitVectorVoxelList>(), &morton };

	coarse<NTree::GvlNTreeDet>("det", MT_BITVECTOR_OCTREE, probes);
	coarse<NTree::GvlNTreeProb>("prob", MT_PROBAB_OCTREE, probes);
	rebuild<NTree::GvlNTreeDet, NTree::Environment::LeafNode>("det", MT_BITVECTOR_OCTREE, probes, false);
	rebuild<NTree::GvlNTreeProb, NTree::Environment::LeafNodeProb>("prob", MT_PROBAB_OCTREE, probes, true);
	gvl.reset();
	return 0;
}
