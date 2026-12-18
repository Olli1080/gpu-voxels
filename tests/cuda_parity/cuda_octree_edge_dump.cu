// CUDA octree edge cases (K31, K33): probes outside the tree's coordinate grid (map / list coordinate + offset wraps around) and collisions with an empty tree.
// Each case runs in its own process (a crash must not hide the other cases): cuda_octree_edge_dump <case>. The cases are listed by `cuda_octree_edge_dump list`.
// The output (one line per case) is stored in tests/cuda_parity/golden/octree_edge_cuda.txt and compared by tests/vulkan/test_cuda_parity_octree_edge.cpp.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/octree/GvlNTree.h>

using namespace gpu_voxels;

namespace
{
	const char* const kCases[] = {
		"ok_map", "ok_list", "neg_map", "neg_list", "neg_y_map", "neg_z_map", "pos_map", "pos_list", "pos_y_map", "pos_z_map",
		"far_map_far", "far_list_far", "ok_prob", "neg_prob", "pos_prob",
		"empty_vs_tree", "tree_vs_empty", "empty_vs_empty", "empty_map", "empty_list", "empty_prob", "empty_resolution_map", "empty_resolution_tree", "empty_types_map", "cleared_vs_tree",
	};

	std::vector<Vector3f> cell(float x, float y, float z) { return { Vector3f(x + 0.5f, y + 0.5f, z + 0.5f) }; }

	NTree::GvlNTreeDet* tree_with(GpuVoxelsSharedPtr& gvl, const char* name, const std::vector<Vector3f>& points)
	{
		gvl->delMap(name);
		gvl->addMap(MT_BITVECTOR_OCTREE, name);
		auto* tree = gvl->getMap(name)->as<NTree::GvlNTreeDet>();
		if (!points.empty())
			tree->insertPointCloud(points, eBVM_OCCUPIED);
		return tree;
	}

	template <class Map>
	Map* map_with(GpuVoxelsSharedPtr& gvl, MapType type, const char* name, const std::vector<Vector3f>& points)
	{
		gvl->delMap(name);
		gvl->addMap(type, name);
		gvl->insertPointCloudIntoMap(points, name, eBVM_OCCUPIED);
		return gvl->getMap(name)->as<Map>();
	}

	size_t run(const std::string& c, GpuVoxelsSharedPtr& gvl)
	{
		const float edge = 16383.0f; // the last cell of a tree with 2^14 cells per axis
		// map / list voxel at the origin, tree voxel at the far edge: with offset -1 the voxel is outside the tree, a wrapped coordinate would hit the far edge
		auto at_origin = [&](bool list) -> const void*
		{
			if (list)
				return map_with<voxellist::BitVectorVoxelList>(gvl, MT_BITVECTOR_VOXELLIST, "probe_list", cell(0, 0, 0));
			return map_with<voxelmap::BitVectorVoxelMap>(gvl, MT_BITVECTOR_VOXELMAP, "probe_map", cell(0, 0, 0));
		};
		// map / list voxel at x = 31 (the last cell of the 32^3 reference map); an offset of 2^14 - 31 moves it to x = 2^14, outside the tree
		auto at_last = [&](bool list) -> const void*
		{
			if (list)
				return map_with<voxellist::BitVectorVoxelList>(gvl, MT_BITVECTOR_VOXELLIST, "probe_list", cell(31, 31, 31));
			return map_with<voxelmap::BitVectorVoxelMap>(gvl, MT_BITVECTOR_VOXELMAP, "probe_map", cell(31, 31, 31));
		};
		auto collide = [&](NTree::GvlNTreeDet* tree, bool list, const void* probe, Vector3i offset) -> size_t
		{
			return list ? tree->collideWith(static_cast<const voxellist::BitVectorVoxelList*>(probe), 1.0f, offset)
			            : tree->collideWith(static_cast<const voxelmap::BitVectorVoxelMap*>(probe), 1.0f, offset);
		};

		if (c == "ok_map" || c == "ok_list")
		{
			auto* tree = tree_with(gvl, "t", cell(5, 0, 0));
			return collide(tree, c == "ok_list", at_origin(c == "ok_list"), Vector3i(5, 0, 0));
		}
		if (c == "neg_map" || c == "neg_list")
		{
			auto* tree = tree_with(gvl, "t", cell(edge, 0, 0));
			return collide(tree, c == "neg_list", at_origin(c == "neg_list"), Vector3i(-1, 0, 0));
		}
		if (c == "neg_y_map")
		{
			auto* tree = tree_with(gvl, "t", cell(0, edge, 0));
			return collide(tree, false, at_origin(false), Vector3i(0, -1, 0));
		}
		if (c == "neg_z_map")
		{
			auto* tree = tree_with(gvl, "t", cell(0, 0, edge));
			return collide(tree, false, at_origin(false), Vector3i(0, 0, -1));
		}
		if (c == "pos_map" || c == "pos_list")
		{
			auto* tree = tree_with(gvl, "t", cell(0, 31, 31));
			return collide(tree, c == "pos_list", at_last(c == "pos_list"), Vector3i(16384 - 31, 0, 0));
		}
		if (c == "pos_y_map")
		{
			auto* tree = tree_with(gvl, "t", cell(31, 0, 31));
			return collide(tree, false, at_last(false), Vector3i(0, 16384 - 31, 0));
		}
		if (c == "pos_z_map")
		{
			auto* tree = tree_with(gvl, "t", cell(31, 31, 0));
			return collide(tree, false, at_last(false), Vector3i(0, 0, 16384 - 31));
		}
		if (c == "far_map_far" || c == "far_list_far")
		{
			// the voxel really is at the far edge (31 + 16352): a correct collision
			auto* tree = tree_with(gvl, "t", cell(edge, 31, 31));
			return collide(tree, c == "far_list_far", at_last(c == "far_list_far"), Vector3i(16383 - 31, 0, 0));
		}

		if (c == "ok_prob" || c == "neg_prob" || c == "pos_prob")
		{
			auto* prob = map_with<voxelmap::ProbVoxelMap>(gvl, MT_PROBAB_VOXELMAP, "probe_prob", cell(c == "pos_prob" ? 31 : 0, c == "pos_prob" ? 31 : 0, c == "pos_prob" ? 31 : 0));
			auto* tree = tree_with(gvl, "t", c == "ok_prob" ? cell(5, 0, 0) : c == "neg_prob" ? cell(edge, 0, 0) : cell(0, 31, 31));
			const Vector3i offset = c == "ok_prob" ? Vector3i(5, 0, 0) : c == "neg_prob" ? Vector3i(-1, 0, 0) : Vector3i(16384 - 31, 0, 0);
			return tree->collideWith(prob, 0.5f, offset);
		}

		auto* data = tree_with(gvl, "t", cell(3, 4, 5));
		auto* empty = tree_with(gvl, "e", {});
		if (c == "empty_vs_tree")
			return empty->collideWith(data, 1.0f, Vector3i::Zero());
		if (c == "tree_vs_empty")
			return data->collideWith(empty, 1.0f, Vector3i::Zero());
		if (c == "empty_vs_empty")
		{
			auto* other = tree_with(gvl, "e2", {});
			return empty->collideWith(other, 1.0f, Vector3i::Zero());
		}
		if (c == "empty_map")
			return empty->collideWith(static_cast<const voxelmap::BitVectorVoxelMap*>(at_origin(false)), 1.0f, Vector3i::Zero());
		if (c == "empty_list")
			return empty->collideWith(static_cast<const voxellist::BitVectorVoxelList*>(at_origin(true)), 1.0f, Vector3i::Zero());
		if (c == "empty_prob")
		{
			auto* prob = map_with<voxelmap::ProbVoxelMap>(gvl, MT_PROBAB_VOXELMAP, "probe_prob", cell(0, 0, 0));
			return empty->collideWith(prob, 1.0f, Vector3i::Zero());
		}
		if (c == "empty_resolution_map")
			return empty->collideWithResolution(static_cast<const voxelmap::BitVectorVoxelMap*>(at_origin(false)), 1.0f, 2, Vector3i::Zero());
		if (c == "empty_resolution_tree")
			return empty->collideWithResolution(data, 1.0f, 2, Vector3i::Zero());
		if (c == "empty_types_map")
		{
			BitVectorVoxel types;
			return empty->collideWithTypes(static_cast<const voxelmap::BitVectorVoxelMap*>(at_origin(false)), types, 1.0f, Vector3i::Zero());
		}
		if (c == "cleared_vs_tree")
		{
			auto* cleared = tree_with(gvl, "c", cell(1, 1, 1));
			cleared->clearMap();
			return cleared->collideWith(data, 1.0f, Vector3i::Zero());
		}
		std::fprintf(stderr, "unknown case %s\n", c.c_str());
		return static_cast<size_t>(-2);
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	if (argc >= 2 && std::strcmp(argv[1], "list") == 0)
	{
		for (const char* c : kCases)
			std::printf("%s\n", c);
		return 0;
	}
	if (argc < 2)
		return 2;
	const std::string name = argv[1];
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(32, 32, 32, 1.0f);
	const size_t count = run(name, gvl);
	HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
	std::printf("edge %s count=%zu\n", name.c_str(), count);
	gvl.reset();
	return 0;
}
