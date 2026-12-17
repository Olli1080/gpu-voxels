// CUDA parity, scenario 11: the probabilistic octree (insert, extraction, lookups, collisions) and the point cloud insert with free space
// (insertPointCloudWithFreespaceCalculation) for the deterministic and the probabilistic tree. Inputs: parity_sensor_inputs.h. The output is stored in
// tests/cuda_parity/golden/sensor_cuda.txt and compared by tests/vulkan/test_cuda_parity_sensor.cpp.
// Usage: cuda_sensor_dump > sensor_cuda.txt
//        cuda_sensor_dump large > sensor_large_cuda.txt, without the line "octree large_prob sel=all" (CUDA packs differently from run to run)
//        with serial_ray_cast.patch applied: both commands again, into sensor_cuda_serial.txt and sensor_large_cuda_serial.txt
#include <cstdio>
#include <iostream>
#include <memory>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/octree/GvlNTree.h>

#include "parity_sensor_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	std::vector<Vector3f> to_points(const std::vector<std::array<float, 3>>& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	template<class Tree>
	std::vector<OctCube> extract(Tree& tree, const std::vector<uint8_t>& selection, uint32_t min_level)
	{
		uint8_t* d_selection = nullptr;
		HANDLE_CUDA_ERROR(cudaMalloc(&d_selection, 256));
		HANDLE_CUDA_ERROR(cudaMemcpy(d_selection, selection.data(), 256, cudaMemcpyHostToDevice));
		thrust::device_vector<Cube>* d_cubes = nullptr;
		tree.extractCubes(d_cubes, d_selection, min_level);
		thrust::host_vector<Cube> cubes = *d_cubes;
		delete d_cubes;
		HANDLE_CUDA_ERROR(cudaFree(d_selection));
		std::vector<OctCube> out;
		for (const Cube& c : cubes)
			out.push_back({ c.m_side_length, c.m_position.x(), c.m_position.y(), c.m_position.z() });
		return out;
	}

	int occupancy_of(const NTree::Environment::LeafNode&) { return 0; }
	int occupancy_of(const NTree::Environment::LeafNodeProb& node) { return static_cast<int>(node.getOccupancy()); }

	template<class Leaf, class Tree>
	std::vector<Found> find_all(Tree& tree)
	{
		thrust::host_vector<Vector3ui> voxels;
		for (int z = 0; z < kFindDim; ++z)
			for (int y = 0; y < kFindDim; ++y)
				for (int x = 0; x < kFindDim; ++x)
					voxels.push_back(Vector3ui(x, y, z));
		thrust::host_vector<NTree::FindResult<Leaf>> results(voxels.size());
		tree.find(voxels, results);
		std::vector<Found> out;
		for (const auto& r : results)
			out.push_back({ r.m_level, static_cast<uint32_t>(r.m_node_data.getStatus()), occupancy_of(r.m_node_data) });
		return out;
	}

	template<class Leaf, class Tree>
	void print_tree(const std::string& label, Tree& tree)
	{
		std::vector<uint8_t> occupied(256, 0), all(256, 1);
		for (int s = 0; s < 256; ++s)
			occupied[s] = (s & 4) ? 1 : 0;
		std::printf("%s\n", octcubes_line(label + " sel=occupied", extract(tree, occupied, 0)).c_str());
		std::printf("%s\n", octcubes_line(label + " sel=all", extract(tree, all, 0)).c_str());
		std::printf("%s\n", find_line(label, find_all<Leaf>(tree)).c_str());
	}

	template<class Tree, class Leaf>
	void large_scenario(const char* kind, MapType type)
	{
		auto tree = std::make_unique<Tree>(1.0f, type);
		const SensorCloud cloud = large_cloud();
		const std::array<float, 16> m = pose_matrix(cloud);
		Matrix4f pose;
		for (int row = 0; row < 4; ++row)
			for (int column = 0; column < 4; ++column)
				pose(row, column) = m[row * 4 + column];
		tree->insertPointCloudWithFreespaceCalculation(to_points(cloud.points), pose, 1000, 1000);

		thrust::host_vector<Vector3ui> voxels;
		for (const auto& p : large_cloud_probes())
			voxels.push_back(Vector3ui(p[0], p[1], p[2]));
		thrust::host_vector<NTree::FindResult<Leaf>> results(voxels.size());
		tree->find(voxels, results);
		std::size_t i = 0;
		for (const auto& p : large_cloud_probes())
		{
			const auto& r = results[i++];
			std::printf("%s\n", probe_line(kind, p, { r.m_level, static_cast<uint32_t>(r.m_node_data.getStatus()), occupancy_of(r.m_node_data) }).c_str());
		}
		std::vector<uint8_t> occupied(256, 0), all(256, 1);
		for (int s = 0; s < 256; ++s)
			occupied[s] = (s & 4) ? 1 : 0;
		const std::string label = std::string("large_") + kind;
		std::printf("%s\n", octcubes_line(label + " sel=occupied", extract(*tree, occupied, 0)).c_str());
		std::printf("%s\n", octcubes_line(label + " sel=all", extract(*tree, all, 0)).c_str());

		thrust::host_vector<Vector3ui> lattice;
		for (const auto& p : large_cloud_lattice())
			lattice.push_back(Vector3ui(p[0], p[1], p[2]));
		thrust::host_vector<NTree::FindResult<Leaf>> at_lattice(lattice.size());
		tree->find(lattice, at_lattice);
		std::vector<Found> found;
		for (const auto& r : at_lattice)
			found.push_back({ r.m_level, static_cast<uint32_t>(r.m_node_data.getStatus()), occupancy_of(r.m_node_data) });
		std::printf("%s\n", class_line(kind, found).c_str());
	}

	template<class Tree, class Leaf>
	void sensor_scenarios(const char* kind, MapType type)
	{
		for (const SensorCase& c : sensor_cases())
		{
			auto tree = std::make_unique<Tree>(1.0f, type);
			int step = 0;
			for (const SensorCloud& cloud : c.clouds)
			{
				const std::array<float, 16> m = pose_matrix(cloud);
				Matrix4f pose;
				for (int row = 0; row < 4; ++row)
					for (int column = 0; column < 4; ++column)
						pose(row, column) = m[row * 4 + column];
				tree->insertPointCloudWithFreespaceCalculation(to_points(cloud.points), pose, 1000 * (cloud.free_scale ? cloud.free_scale : c.free_scale),
					1000 * (cloud.object_scale ? cloud.object_scale : c.object_scale));
				print_tree<Leaf>(std::string("sensor_") + kind + " " + c.name + " step=" + std::to_string(step++), *tree);
			}
		}
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	const bool large = argc > 1 && std::string(argv[1]) == "large"; // scenario 11d, its own golden file
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kOctDim, kOctDim, kOctDim, 1.0f);

	using DetLeaf = NTree::Environment::LeafNode;
	using ProbLeaf = NTree::Environment::LeafNodeProb;

	if (large)
	{
		large_scenario<NTree::GvlNTreeDet, DetLeaf>("det", MT_BITVECTOR_OCTREE);
		large_scenario<NTree::GvlNTreeProb, ProbLeaf>("prob", MT_PROBAB_OCTREE);
		gvl.reset();
		return 0;
	}

	// scenario 11a: lookups of the deterministic tree and insert / extraction / lookups of the probabilistic tree with the inserts of scenario 9a
	{
		auto det = std::make_unique<NTree::GvlNTreeDet>(1.0f, MT_BITVECTOR_OCTREE);
		auto prob = std::make_unique<NTree::GvlNTreeProb>(1.0f, MT_PROBAB_OCTREE);
		int stage = 0;
		for (const PointSet& set : octree_insert_calls())
		{
			std::vector<std::array<float, 3>> points(set.points.begin(), set.points.end());
			det->insertPointCloud(to_points(points), eBVM_OCCUPIED);
			prob->insertPointCloud(to_points(points), eBVM_OCCUPIED);
			std::printf("%s\n", find_line("det stage=" + std::to_string(stage), find_all<DetLeaf>(*det)).c_str());
			print_tree<ProbLeaf>("prob stage=" + std::to_string(stage), *prob);
			++stage;
		}
	}

	// scenario 11b: collisions of the probabilistic tree with the probes of scenario 9b
	gvl->addMap(MT_BITVECTOR_VOXELMAP, "bits");
	gvl->addMap(MT_PROBAB_VOXELMAP, "probs");
	gvl->addMap(MT_BITVECTOR_VOXELLIST, "list");
	for (const PointSet& set : octree_probe_sets(false))
	{
		std::vector<std::array<float, 3>> points(set.points.begin(), set.points.end());
		gvl->insertPointCloudIntoMap(to_points(points), "bits", BitVoxelMeaning(set.meaning));
		gvl->insertPointCloudIntoMap(to_points(points), "list", BitVoxelMeaning(set.meaning));
	}
	for (const PointSet& set : octree_probe_sets(true))
	{
		std::vector<std::array<float, 3>> points(set.points.begin(), set.points.end());
		gvl->insertPointCloudIntoMap(to_points(points), "probs", BitVoxelMeaning(set.meaning));
	}
	auto* bits = gvl->getMap("bits")->as<voxelmap::BitVectorVoxelMap>();
	auto* probs = gvl->getMap("probs")->as<voxelmap::ProbVoxelMap>();
	auto* list = gvl->getMap("list")->as<voxellist::BitVectorVoxelList>();
	const auto fresh = [](int side) {
		auto tree = std::make_unique<NTree::GvlNTreeProb>(1.0f, MT_PROBAB_OCTREE);
		for (const PointSet& set : octree_collision_tree(side))
		{
			std::vector<std::array<float, 3>> points(set.points.begin(), set.points.end());
			tree->insertPointCloud(to_points(points), eBVM_OCCUPIED);
		}
		return tree;
	};
	for (const auto& o : octree_offsets())
	{
		const Vector3i offset(o[0], o[1], o[2]);
		std::printf("%s\n", octcoll_line("prob_bitmap", o, fresh(0)->collideWith(bits, 1.0f, offset), {}).c_str());
		std::printf("%s\n", octcoll_line("prob_probmap", o, fresh(0)->collideWith(probs, 1.0f, offset), {}).c_str());
		std::printf("%s\n", octcoll_line("prob_bitlist", o, fresh(0)->collideWith(list, 1.0f, offset), {}).c_str());
	}
	{
		auto tree = fresh(0);
		auto other = fresh(1);
		std::printf("%s\n", octcoll_line("prob_tree", { 0, 0, 0 }, tree->collideWith(other.get(), 1.0f, Vector3i::Zero()), {}).c_str());
	}

	// scenario 11c: point cloud insert with free space
	sensor_scenarios<NTree::GvlNTreeDet, DetLeaf>("det", MT_BITVECTOR_OCTREE);
	sensor_scenarios<NTree::GvlNTreeProb, ProbLeaf>("prob", MT_PROBAB_OCTREE);
	gvl.reset();
	return 0;
}
