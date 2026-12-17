// Inputs of scenario 17 (2026-12-17): CUDA voxelmap::DistanceVoxelMap::jumpFlood3D and differences3D against the Vulkan jump_flood / differences.
// Plain C++, shared by cuda_jfa_dump.cu and tests/vulkan/test_cuda_parity_jfa.cpp. The maps of distance_cases() (parity_distance_inputs.h) are used as they are.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "parity_distance_inputs.h"

namespace gvl_parity
{
	/// Maps for jumpFlood3D that parallelBanding3D cannot do (dim_x != dim_y), maps with an odd dimension (odd x or y: CUDA refuses) and tiny ones.
	inline std::vector<DistCase> jfa_extra_cases()
	{
		const std::array<uint32_t, 3> odd_x{ 63, 64, 8 }, odd_y{ 64, 63, 8 }, odd_z{ 64, 64, 9 }, tiny_dims{ 2, 2, 2 }, short_dims{ 4, 2, 1 }, thin_dims{ 2, 64, 5 }, rect_dims{ 96, 40, 7 };
		return {
			{ "odd_x", odd_x, random_obstacles(231, 30, odd_x), {} },
			{ "odd_y", odd_y, random_obstacles(232, 30, odd_y), {} },
			{ "odd_z", odd_z, random_obstacles(233, 30, odd_z), {} },
			{ "tiny", tiny_dims, { voxel_centre(1, 0, 1) }, {} },
			{ "small", short_dims, random_obstacles(234, 2, short_dims), {} },
			{ "thin", thin_dims, random_obstacles(235, 12, thin_dims), {} },
			{ "rect", rect_dims, random_obstacles(236, 60, rect_dims), {} },
		};
	}

	/// Cases where jumpFlood3D runs on the result of parallelBanding3D (it keeps what the map holds).
	inline bool jfa_refine_case(const std::string& name) { return name == "three" || name == "random300" || name == "walls"; }

	inline std::string jfa_diff_line(const std::string& label, double sum, uint32_t count, double max_error)
	{
		char text[300];
		std::snprintf(text, sizeof text, "jfadiff %s sum=%.17g count=%u max=%.17g", label.c_str(), sum, count, max_error);
		return text;
	}
}
