// CUDA parity, scenario 9: the CUDA octree (GvlNTreeDet) - extraction of nodes after several inserts and the collision queries against maps, lists and a second tree
// (inputs: parity_octree_inputs.h). The output is stored in tests/cuda_parity/golden/octree_cuda.txt and compared by tests/vulkan/test_cuda_parity_octree.cpp.
// Usage: cuda_octree_dump > octree_cuda.txt
#include <cstdio>
#include <iostream>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/octree/GvlNTree.h>

#include "parity_octree_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	std::vector<Vector3f> to_points(const PointSet& set)
	{
		std::vector<Vector3f> points;
		for (const auto& p : set.points)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	void insert_map(GpuVoxelsSharedPtr& gvl, const char* map, const std::vector<PointSet>& sets)
	{
		for (const PointSet& set : sets)
			if (!gvl->insertPointCloudIntoMap(to_points(set), map, BitVoxelMeaning(set.meaning)))
				std::fprintf(stderr, "insert into %s failed\n", map);
	}

	NTree::GvlNTreeDet* fresh_tree(GpuVoxelsSharedPtr& gvl, const char* name, const std::vector<PointSet>& sets)
	{
		gvl->delMap(name);
		gvl->addMap(MT_BITVECTOR_OCTREE, name);
		auto* tree = gvl->getMap(name)->as<NTree::GvlNTreeDet>();
		for (const PointSet& set : sets)
			tree->insertPointCloud(to_points(set), BitVoxelMeaning(set.meaning));
		return tree;
	}

	/// The cubes the extraction returns for a status selection (flags per status byte) and a minimum level.
	std::vector<OctCube> extract(NTree::GvlNTreeDet* tree, const std::vector<uint8_t>& selection, uint32_t min_level)
	{
		uint8_t* d_selection = nullptr;
		HANDLE_CUDA_ERROR(cudaMalloc(&d_selection, 256));
		HANDLE_CUDA_ERROR(cudaMemcpy(d_selection, selection.data(), 256, cudaMemcpyHostToDevice));
		thrust::device_vector<Cube>* d_cubes = nullptr;
		tree->extractCubes(d_cubes, d_selection, min_level);
		thrust::host_vector<Cube> cubes = *d_cubes;
		delete d_cubes;
		HANDLE_CUDA_ERROR(cudaFree(d_selection));
		std::vector<OctCube> out;
		for (const Cube& c : cubes)
			out.push_back({ c.m_side_length, c.m_position.x(), c.m_position.y(), c.m_position.z() });
		return out;
	}

	std::vector<int> set_bits(const BitVectorVoxel& voxel)
	{
		std::vector<int> bits;
		for (int b = 0; b < 256; ++b)
			if (voxel.bitVector().getBit(b))
				bits.push_back(b);
		return bits;
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kOctDim, kOctDim, kOctDim, 1.0f);

	// scenario 9a: extraction after each insert into the same tree: status selections "occupied" (bit 4 of the status byte) and "all nodes", minimum levels 0 and 2
	{
		std::vector<uint8_t> occupied(256, 0), all(256, 1);
		for (int s = 0; s < 256; ++s)
			occupied[s] = (s & 4) ? 1 : 0;
		gvl->delMap("tree");
		gvl->addMap(MT_BITVECTOR_OCTREE, "tree");
		auto* tree = gvl->getMap("tree")->as<NTree::GvlNTreeDet>();
		int stage = 0;
		for (const PointSet& set : octree_insert_calls())
		{
			tree->insertPointCloud(to_points(set), BitVoxelMeaning(set.meaning));
			for (const uint32_t level : { 0u, 2u })
			{
				std::printf("%s\n", octcubes_line("stage=" + std::to_string(stage) + " sel=occupied min=" + std::to_string(level), extract(tree, occupied, level)).c_str());
				std::printf("%s\n", octcubes_line("stage=" + std::to_string(stage) + " sel=all min=" + std::to_string(level), extract(tree, all, level)).c_str());
			}
			++stage;
		}
	}

	// scenario 9b: collision queries with a fresh tree for every call (the tree marks its nodes), the probes are a bit map, a probabilistic map, a bit list, a Morton list and a second tree
	gvl->delMap("bits");
	gvl->addMap(MT_BITVECTOR_VOXELMAP, "bits");
	insert_map(gvl, "bits", octree_probe_sets(false));
	gvl->delMap("probs");
	gvl->addMap(MT_PROBAB_VOXELMAP, "probs");
	insert_map(gvl, "probs", octree_probe_sets(true));
	gvl->delMap("list");
	gvl->addMap(MT_BITVECTOR_VOXELLIST, "list");
	insert_map(gvl, "list", octree_probe_sets(false));
	auto* bits = gvl->getMap("bits")->as<voxelmap::BitVectorVoxelMap>();
	auto* probs = gvl->getMap("probs")->as<voxelmap::ProbVoxelMap>();
	auto* list = gvl->getMap("list")->as<voxellist::BitVectorVoxelList>();
	for (const auto& o : octree_offsets())
	{
		const Vector3i offset(o[0], o[1], o[2]);
		{
			auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
			std::printf("%s\n", octcoll_line("bitmap", o, tree->collideWith(bits, 1.0f, offset), {}).c_str());
		}
		{
			auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
			BitVectorVoxel types;
			const size_t count = tree->collideWithTypes(bits, types, 1.0f, offset);
			std::printf("%s\n", octcoll_line("bitmap_types", o, count, set_bits(types)).c_str());
		}
		{
			auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
			std::printf("%s\n", octcoll_line("probmap", o, tree->collideWith(probs, 1.0f, offset), {}).c_str());
		}
		{
			auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
			std::printf("%s\n", octcoll_line("bitlist", o, tree->collideWith(list, 1.0f, offset), {}).c_str());
		}
		{
			auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
			BitVectorVoxel types;
			const size_t count = tree->collideWithTypes(list, types, 1.0f, offset);
			std::printf("%s\n", octcoll_line("bitlist_types", o, count, set_bits(types)).c_str());
		}
	}
	{
		auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
		auto* other = fresh_tree(gvl, "t2", octree_collision_tree(1));
		std::printf("%s\n", octcoll_line("tree", { 0, 0, 0 }, tree->collideWith(other, 1.0f, Vector3i::Zero()), {}).c_str());
	}
	{
		auto* tree = fresh_tree(gvl, "t", octree_collision_tree(0));
		voxellist::BitVectorMortonVoxelList morton(Vector3ui(kOctDim, kOctDim, kOctDim), 1.0f, MT_BITVECTOR_MORTON_VOXELLIST);
		for (const PointSet& set : octree_probe_sets(false))
			morton.insertPointCloud(to_points(set), BitVoxelMeaning(set.meaning));
		std::printf("%s\n", octcoll_line("morton", { 0, 0, 0 }, tree->collideWith(&morton, 1.0f, Vector3i::Zero()), {}).c_str());
	}
	gvl.reset();
	return 0;
}
