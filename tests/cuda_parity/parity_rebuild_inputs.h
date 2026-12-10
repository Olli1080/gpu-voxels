// Inputs of scenario 14 (CUDA NTree::rebuild and the octree collisions on coarser tree levels against the Vulkan Octree). Plain C++, shared by the CUDA dump
// (cuda_rebuild_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_rebuild.cpp). The trees, probes and line formats are those of scenarios 9 and 11.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "parity_sensor_inputs.h"

namespace gvl_parity
{
	/// Tree levels of the coarse collisions (0: single voxels, 13: the highest level the API accepts is 14).
	inline std::vector<uint32_t> coarse_levels() { return { 0, 1, 2, 3, 5, 9, 13 }; }

	inline std::vector<std::array<int, 3>> coarse_offsets() { return { { 0, 0, 0 }, { 2, -1, 3 } }; }

	/// Status selections of the extraction: every node, the occupied ones, the ones marked as colliding.
	inline std::vector<uint8_t> status_selection(const char* name)
	{
		std::vector<uint8_t> selection(256, 0);
		for (int s = 0; s < 256; ++s)
			selection[s] = std::strcmp(name, "all") == 0 ? 1 : std::strcmp(name, "occupied") == 0 ? ((s & 4) ? 1 : 0) : ((s & 32) ? 1 : 0);
		return selection;
	}

	/// The insert that follows a rebuild.
	inline PointSet rebuild_extra_set()
	{
		Lcg rng(140);
		return scatter_set(rng, 1, 90, 0, kFindDim);
	}

	/// The sensor cases (sensor_cases() of scenario 11) whose trees are rebuilt: free space, and cubes inserted over finer structure.
	inline std::vector<std::string> rebuild_sensor_cases(bool probabilistic)
	{
		if (probabilistic) // CUDA loses free space hits at random where rays cross: only cases without that
			return { "one_ray" };
		return { "few_rays", "cloud", "fine_then_coarse" };
	}
}
