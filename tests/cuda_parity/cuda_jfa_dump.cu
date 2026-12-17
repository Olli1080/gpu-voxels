// CUDA parity, scenario 17: DistanceVoxelMap::jumpFlood3D and differences3D (inputs: parity_jfa_inputs.h).
// The output is stored in tests/cuda_parity/golden/jfa_cuda.txt and compared by tests/vulkan/test_cuda_parity_jfa.cpp.
// Usage: cuda_jfa_dump > jfa_cuda.txt
#include <cstdio>
#include <memory>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/voxelmap/VoxelMap.h>

#include "parity_jfa_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	using MapPtr = std::shared_ptr<voxelmap::DistanceVoxelMap>;

	Vector3ui to_dims(const std::array<uint32_t, 3>& d) { return Vector3ui(d[0], d[1], d[2]); }

	std::vector<Vector3f> to_points(const DistPoints& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	MapPtr new_map(const DistCase& c)
	{
		auto map = std::make_shared<voxelmap::DistanceVoxelMap>(to_dims(c.dims), 1.0f, MT_DISTANCE_VOXELMAP);
		map->clearMap();
		map->insertPointCloud(to_points(c.points), eBVM_OCCUPIED);
		return map;
	}

	std::vector<uint32_t> words_of(voxelmap::DistanceVoxelMap& map)
	{
		std::vector<uint32_t> words(map.getVoxelMapSize());
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		HANDLE_CUDA_ERROR(cudaMemcpy(words.data(), map.getVoidDeviceDataPtr(), words.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		return words;
	}

	std::vector<int32_t> squared_of(voxelmap::DistanceVoxelMap& map)
	{
		std::vector<uint32_t> indices(map.getVoxelMapSize());
		for (uint32_t i = 0; i < indices.size(); ++i)
			indices[i] = i;
		std::vector<int32_t> squared(indices.size());
		map.getSquaredDistancesToHost(indices, squared);
		return squared;
	}

	void print_map(const std::string& label, voxelmap::DistanceVoxelMap& map)
	{
		std::printf("%s\n", distance_line(label, { 0, 0, 0 }, squared_of(map), words_of(map)).c_str());
	}

	void print_diff(const std::string& label, const MapPtr& a, const MapPtr& b)
	{
		const DistanceVoxel::accumulated_diff d = a->differences3D(b, 0, false);
		std::printf("%s\n", jfa_diff_line(label, d.sum, d.count, d.maxerr).c_str());
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(32, 32, 32, 1.0f);

	for (const DistCase& c : distance_cases())
	{
		const std::string name = c.name;
		MapPtr jfa = new_map(c);
		jfa->jumpFlood3D();
		print_map("jfa " + name, *jfa);
		jfa->jumpFlood3D(); // on its own result
		print_map("jfa_again " + name, *jfa);
		jfa->jumpFlood3D();
		MapPtr once = new_map(c);
		once->jumpFlood3D();

		MapPtr exact = new_map(c);
		std::vector<Vector3f> obstacles = to_points(c.points);
		exact->exactDistances3D(obstacles);
		print_map("exactmap " + name, *exact);
		MapPtr pba = new_map(c);
		pba->parallelBanding3D(1, 1, 1);
		MapPtr empty = std::make_shared<voxelmap::DistanceVoxelMap>(to_dims(c.dims), 1.0f, MT_DISTANCE_VOXELMAP);
		empty->clearMap();
		print_diff("exact_pba " + name, exact, pba);
		print_diff("exact_jfa " + name, exact, once);
		print_diff("jfa_exact " + name, once, exact);
		print_diff("jfa_pba " + name, once, pba);
		print_diff("jfa_jfa " + name, once, once);
		print_diff("empty_jfa " + name, empty, once);

		if (jfa_refine_case(name))
		{
			MapPtr refined = new_map(c);
			refined->parallelBanding3D(1, 1, 1);
			refined->jumpFlood3D();
			print_map("jfa_after_pba " + name, *refined);
			MapPtr refined_exact = new_map(c);
			refined_exact->exactDistances3D(obstacles);
			refined_exact->jumpFlood3D();
			print_map("jfa_after_exact " + name, *refined_exact);
		}
	}
	for (const DistCase& c : jfa_extra_cases())
	{
		const std::string name = c.name;
		MapPtr jfa = new_map(c);
		jfa->jumpFlood3D(); // an odd dimension x or y: CUDA logs an error and does nothing
		print_map("jfa " + name, *jfa);
		MapPtr exact = new_map(c);
		std::vector<Vector3f> obstacles = to_points(c.points);
		exact->exactDistances3D(obstacles);
		print_map("exactmap " + name, *exact);
		print_diff("exact_jfa " + name, exact, jfa);
	}
	return 0;
}
