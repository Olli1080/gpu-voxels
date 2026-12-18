// CUDA parity, scenario 12: voxelmap::DistanceVoxelMap (parallelBanding3D, queries, extract_distances, the insert paths). Inputs: parity_distance_inputs.h.
// The output is stored in tests/cuda_parity/golden/distance_cuda.txt and compared by tests/vulkan/test_cuda_parity_distance.cpp.
// Usage: cuda_distance_dump > distance_cuda.txt
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include <gpu_voxels/helpers/MetaPointCloud.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/voxellist/VoxelList.h>
#include <gpu_voxels/voxelmap/VoxelMap.h>

#include "parity_distance_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	Vector3ui to_dims(const std::array<uint32_t, 3>& d) { return Vector3ui(d[0], d[1], d[2]); }

	std::vector<Vector3f> to_points(const DistPoints& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	std::shared_ptr<voxelmap::DistanceVoxelMap> new_map(const std::array<uint32_t, 3>& dims)
	{
		auto map = std::make_shared<voxelmap::DistanceVoxelMap>(to_dims(dims), 1.0f, MT_DISTANCE_VOXELMAP);
		map->clearMap();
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

	void compute(voxelmap::DistanceVoxelMap& map, const DistBands& bands) { map.parallelBanding3D(bands[0], bands[1], bands[2]); }

	void queries(const DistCase& c, voxelmap::DistanceVoxelMap& map)
	{
		std::vector<uint32_t> indices = distance_query_indices(c.dims);
		std::vector<int32_t> squared(indices.size()), distances(indices.size()), single_squared, single;
		map.getSquaredDistancesToHost(indices, squared);
		map.getDistancesToHost(indices, distances);
		for (const uint32_t i : indices)
		{
			const Vector3ui p(i % c.dims[0], (i / c.dims[0]) % c.dims[1], i / (c.dims[0] * c.dims[1]));
			single_squared.push_back(map.getSquaredObstacleDistance(p));
			single.push_back(map.getObstacleDistance(p));
		}
		std::printf("distquery %s batch_sq=%s\n", c.name, values_text(squared).c_str());
		std::printf("distquery %s batch=%s\n", c.name, values_text(distances).c_str());
		std::printf("distquery %s single_sq=%s\n", c.name, values_text(single_squared).c_str());
		std::printf("distquery %s single=%s\n", c.name, values_text(single).c_str());

		int8_t* d_free = nullptr;
		HANDLE_CUDA_ERROR(cudaMalloc(&d_free, map.getVoxelMapSize()));
		std::vector<int8_t> free_space(map.getVoxelMapSize());
		for (const int radius : distance_radii())
		{
			map.extract_distances(d_free, radius);
			HANDLE_CUDA_ERROR(cudaMemcpy(free_space.data(), d_free, free_space.size(), cudaMemcpyDeviceToHost));
			std::printf("%s\n", extract_line(c.name, radius, free_space).c_str());
		}
		HANDLE_CUDA_ERROR(cudaFree(d_free));
	}

	void inserts()
	{
		const std::vector<DistPoints> clouds = distance_insert_clouds();
		{
			auto map = new_map(kDistInsertDims);
			for (const DistPoints& cloud : clouds)
				map->insertPointCloud(to_points(cloud), eBVM_OCCUPIED);
			std::printf("%s\n", insert_line("points", words_of(*map)).c_str());
		}
		{
			std::vector<std::vector<Vector3f>> subclouds;
			for (const DistPoints& cloud : clouds)
				subclouds.push_back(to_points(cloud));
			MetaPointCloud meta(subclouds);
			meta.syncToDevice();
			auto map = new_map(kDistInsertDims);
			map->insertMetaPointCloud(meta, eBVM_OCCUPIED);
			std::printf("%s\n", insert_line("meta", words_of(*map)).c_str());
		}
		{
			auto list = std::make_shared<voxellist::BitVectorVoxelList>(to_dims(kDistInsertDims), 1.0f, MT_BITVECTOR_VOXELLIST);
			list->insertPointCloud(to_points(clouds[0]), eBVM_OCCUPIED);
			auto map = new_map(kDistInsertDims);
			map->insertPointCloud(to_points({ voxel_centre(1, 2, 3) }), eBVM_OCCUPIED);
			const bool merged = map->merge(GpuVoxelsMapSharedPtr(list), Vector3i(0, 0, 0));
			std::printf("%s merged=%d\n", insert_line("list", words_of(*map)).c_str(), merged ? 1 : 0);
		}
		{
			auto prob = std::make_shared<voxelmap::ProbVoxelMap>(to_dims(kDistInsertDims), 1.0f, MT_PROBAB_VOXELMAP);
			prob->clearMap();
			for (const PointSet& set : distance_prob_sets())
				prob->insertPointCloud(to_points(set.points), BitVoxelMeaning(set.meaning));
			for (const float threshold : distance_thresholds())
			{
				auto map = new_map(kDistInsertDims);
				map->insertPointCloud(to_points({ voxel_centre(1, 2, 3) }), eBVM_OCCUPIED);
				map->mergeOccupied(prob, Vector3ui::Zero(), threshold);
				char label[32];
				std::snprintf(label, sizeof label, "prob_threshold=%.2f", threshold);
				std::printf("%s\n", insert_line(label, words_of(*map)).c_str());
			}
		}
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);

	// scenario 12a: distances, then queries and extraction on the result of the first band setting
	for (const DistCase& c : distance_cases())
	{
		bool first = true;
		for (const DistBands& bands : c.bands)
		{
			auto map = new_map(c.dims);
			if (!c.points.empty())
				map->insertPointCloud(to_points(c.points), eBVM_OCCUPIED);
			compute(*map, bands);
			std::printf("%s\n", distance_line(std::string("distmap ") + c.name, bands, squared_of(*map), words_of(*map)).c_str());
			if (first && distance_query_case(c.name))
				queries(c, *map);
			first = false;
		}
	}

	// scenario 12b: the insert paths
	inserts();

	// scenario 12c: inputs on which CUDA was wrong (K26)
	for (const DistRegression& s : distance_regressions())
	{
		auto map = new_map(s.dims);
		std::vector<Vector3f> first = to_points(s.first);
		if (s.offset_z)
		{
			auto prob = std::make_shared<voxelmap::ProbVoxelMap>(to_dims(s.dims), 1.0f, MT_PROBAB_VOXELMAP);
			prob->clearMap();
			prob->insertPointCloud(first, eBVM_OCCUPIED);
			map->mergeOccupied(prob, Vector3ui(0, 0, s.offset_z), 0.5f);
		}
		else
			map->insertPointCloud(first, eBVM_OCCUPIED);
		if (s.before == 1)
			map->jumpFlood3D();
		else if (s.before == 2)
			map->exactDistances3D(first);
		else
			compute(*map, s.bands);
		if (!s.second.empty())
		{
			map->insertPointCloud(to_points(s.second), eBVM_OCCUPIED);
			compute(*map, s.bands);
		}
		std::printf("%s\n", distance_line(std::string("distfixed ") + s.name, s.bands, squared_of(*map), words_of(*map)).c_str());
	}

	// scenario 12d: band counts and sizes at the edge of the documented limits (K26 (c), (d)); GVL_DISTANCE_LIMIT selects one case (the sizes may crash CUDA)
	const char* only = std::getenv("GVL_DISTANCE_LIMIT");
	int index = 0;
	for (const DistLimit& l : distance_limits())
	{
		if (only && std::atoi(only) != index++)
			continue;
		const DistPoints cloud = random_obstacles(l.seed, l.count, l.dims);
		for (const DistBands& bands : { DistBands{ 1, 1, 1 }, l.bands })
		{
			auto map = new_map(l.dims);
			map->insertPointCloud(to_points(cloud), eBVM_OCCUPIED);
			compute(*map, bands);
			std::printf("%s\n", distance_line(std::string("distlimit ") + l.name, bands, squared_of(*map), words_of(*map)).c_str());
		}
	}
	return 0;
}
