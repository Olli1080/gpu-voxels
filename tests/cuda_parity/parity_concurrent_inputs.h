// Inputs of scenario 20 (2026-12-18): ProbVoxelMap updates from many threads at the same time (K24 / K42). Plain C++ without any GPU API, shared by
// cuda_concurrent_dump.cu and tests/vulkan/test_cuda_parity_concurrent.cpp. Every case runs on a fresh 16^3 map (kDim of parity_inputs.h).
// The results are the same for every order of the updates: no voxel saturates before its last update, so the sum is exact.
#ifndef GVL_PARITY_CONCURRENT_INPUTS_H_INCLUDED
#define GVL_PARITY_CONCURRENT_INPUTS_H_INCLUDED

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "parity_inputs.h"

namespace gvl_parity
{
	struct ConcurrentCase
	{
		std::string name;
		bool sensor;                       ///< false: insertPointCloud(points, meaning); true: insertSensorData(points, pose, raycast)
		uint32_t meaning;                  ///< insertPointCloud only
		std::array<float, 3> pose;         ///< insertSensorData only
		bool raycast;
		std::vector<std::array<float, 3>> points;
	};

	inline std::vector<ConcurrentCase> concurrent_cases()
	{
		std::vector<ConcurrentCase> cases;
		const auto cell = [](int x, int y, int z) { return std::array<float, 3>{ x + 0.5f, y + 0.5f, z + 0.5f }; };

		// 1. 1000 free updates of one voxel: -127 (unknown takes the first, the others add and saturate)
		{
			ConcurrentCase c{ "free_1000_one_voxel", false, 0, {}, false, {} };
			c.points.assign(1000, cell(3, 4, 5));
			cases.push_back(c);
		}
		// 2. 5 occupied updates of one voxel: +127 (K42 measured 72 in CUDA)
		{
			ConcurrentCase c{ "occupied_5_one_voxel", false, 1, {}, false, {} };
			c.points.assign(5, cell(7, 7, 7));
			cases.push_back(c);
		}
		// 3. 30 updates of +1 (meaning 130 = 129 + 1) in each of 100 voxels, interleaved: every voxel ends at 30, no saturation
		{
			ConcurrentCase c{ "plus_one_30_in_100_voxels", false, 130, {}, false, {} };
			for (int i = 0; i < 3000; ++i)
				c.points.push_back(cell(i % 10, (i / 10) % 10, 2));
			cases.push_back(c);
		}
		// 4. 4096 + 904 measurements for a map of 4096 voxels (loop limit of the sensor kernel, K24): 904 voxels are hit twice (127), the others once (72)
		{
			ConcurrentCase c{ "sensor_more_points_than_voxels", true, 0, { 0.5f, 0.5f, 0.5f }, false, {} };
			for (int i = 0; i < 5000; ++i)
			{
				const int v = i % (kDim * kDim * kDim);
				c.points.push_back(cell(v % kDim, (v / kDim) % kDim, v / (kDim * kDim)));
			}
			cases.push_back(c);
		}
		// 5. eight rays in one call that all start in the sensor voxel (-80 there) and end in different voxels (+72); rays do not cross foreign hits
		{
			ConcurrentCase c{ "sensor_eight_rays_one_call", true, 0, { 8.5f, 8.5f, 8.5f }, true, {} };
			c.points = { cell(1, 8, 8), cell(15, 8, 8), cell(8, 1, 8), cell(8, 15, 8), cell(8, 8, 1), cell(8, 8, 15), cell(2, 2, 2), cell(14, 14, 14) };
			cases.push_back(c);
		}
		// 6. the same hit voxel for two rays: the hit voxel gets 2 x (-10 + 72) = 124 in every order (a ray frees its hit voxel first), the sensor voxel -20
		{
			ConcurrentCase c{ "sensor_two_hits_one_voxel", true, 0, { 8.5f, 8.5f, 8.5f }, true, {} };
			c.points.assign(2, cell(12, 8, 8));
			cases.push_back(c);
		}
		return cases;
	}
}

#endif
