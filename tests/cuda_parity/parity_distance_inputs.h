// Inputs and line formats of scenario 12 (CUDA voxelmap::DistanceVoxelMap against the Vulkan DistanceVoxelMap). Plain C++, shared by the CUDA dump
// (cuda_distance_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_distance.cpp). All maps have the voxel side length 1.
// CUDA's parallelBanding3D needs dim_x == dim_y, a multiple of 64; the height is free.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "parity_inputs.h"

namespace gvl_parity
{
	using DistPoints = std::vector<std::array<float, 3>>;
	/// Band counts m1, m2, m3 of parallelBanding3D.
	using DistBands = std::array<uint32_t, 3>;

	struct DistCase
	{
		const char* name;
		std::array<uint32_t, 3> dims;
		DistPoints points; ///< obstacles
		std::vector<DistBands> bands;
	};

	inline std::array<float, 3> voxel_centre(int x, int y, int z) { return { x + 0.5f, y + 0.5f, z + 0.5f }; }

	/// `count` random voxel centres of a map (duplicates are possible: marking an obstacle twice changes nothing).
	inline DistPoints random_obstacles(uint64_t seed, int count, const std::array<uint32_t, 3>& dims)
	{
		Lcg rng(seed);
		DistPoints points;
		for (int i = 0; i < count; ++i)
		{
			const int x = static_cast<int>(rng.next() % dims[0]);
			const int y = static_cast<int>(rng.next() % dims[1]);
			const int z = static_cast<int>(rng.next() % dims[2]);
			points.push_back(voxel_centre(x, y, z));
		}
		return points;
	}

	/// An obstacle at every `step`-th voxel per axis: most voxels have several nearest obstacles.
	inline DistPoints lattice_obstacles(int step, const std::array<uint32_t, 3>& dims)
	{
		DistPoints points;
		for (int z = 0; z < static_cast<int>(dims[2]); z += step)
			for (int y = 0; y < static_cast<int>(dims[1]); y += step)
				for (int x = 0; x < static_cast<int>(dims[0]); x += step)
					points.push_back(voxel_centre(x, y, z));
		return points;
	}

	inline std::vector<DistCase> distance_cases()
	{
		const std::array<uint32_t, 3> low{ 64, 64, 32 }, cube{ 64, 64, 64 }, thin{ 64, 64, 8 }, big{ 128, 128, 48 }, wide{ 192, 192, 16 }, flat{ 64, 64, 1 },
			odd{ 64, 64, 37 }, huge{ 960, 960, 2 };
		DistPoints walls;
		for (int a = 0; a < 64; ++a)
			for (int b = 0; b < 32; ++b)
				walls.push_back(voxel_centre(10, a, b));
		for (int y = 0; y < 64; ++y)
			for (int x = 0; x < 64; ++x)
				walls.push_back(voxel_centre(x, y, 25));
		DistPoints pairs; // symmetric obstacles: planes of voxels with equally near obstacles
		const std::array<std::array<int, 3>, 6> pair_voxels{ { { 10, 10, 10 }, { 30, 10, 10 }, { 10, 30, 10 }, { 30, 30, 10 }, { 20, 20, 4 }, { 20, 20, 16 } } };
		for (const auto& p : pair_voxels)
			pairs.push_back(voxel_centre(p[0], p[1], p[2]));
		return {
			{ "empty", low, {}, { { 1, 1, 1 }, { 4, 4, 4 } } },
			{ "corner", low, { voxel_centre(0, 0, 0) }, { { 1, 1, 1 }, { 2, 16, 16 } } },
			{ "far_corner", low, { voxel_centre(63, 63, 31) }, { { 1, 1, 1 }, { 4, 4, 4 } } },
			{ "three", low, random_obstacles(201, 3, low), { { 1, 1, 1 }, { 4, 4, 4 }, { 16, 64, 16 } } },
			{ "random300", cube, random_obstacles(202, 300, cube), { { 1, 1, 1 }, { 4, 4, 4 }, { 8, 8, 16 }, { 32, 64, 16 } } },
			{ "dense", low, random_obstacles(203, 6000, low), { { 1, 1, 1 }, { 4, 8, 8 } } },
			{ "full", thin, lattice_obstacles(1, thin), { { 1, 1, 1 } } },
			{ "pairs", low, pairs, { { 1, 1, 1 }, { 4, 4, 4 } } },
			{ "lattice4", low, lattice_obstacles(4, low), { { 1, 1, 1 }, { 4, 4, 4 }, { 8, 16, 16 } } },
			{ "walls", low, walls, { { 1, 1, 1 }, { 4, 4, 4 } } },
			{ "big", big, random_obstacles(204, 500, big), { { 1, 1, 1 }, { 4, 4, 4 }, { 6, 32, 16 } } },
			{ "wide", wide, random_obstacles(205, 200, wide), { { 1, 1, 1 }, { 2, 64, 16 } } },
			{ "flat", flat, random_obstacles(206, 40, flat), { { 1, 1, 1 }, { 1, 8, 8 } } },
			{ "odd_height", odd, random_obstacles(207, 100, odd), { { 1, 1, 1 }, { 1, 4, 4 } } },
			{ "huge", huge, random_obstacles(215, 150, huge), { { 1, 1, 1 }, { 1, 64, 16 } } },
		};
	}

	/// Inputs on which CUDA's parallelBanding3D was wrong until 2026-12-10 (K26): tall maps, one layer per band, computing again without clearMap.
	struct DistRegression
	{
		const char* name;
		std::array<uint32_t, 3> dims;
		DistPoints first;  ///< inserted, then distances computed
		DistPoints second; ///< if not empty: inserted afterwards and distances computed again without clearing
		DistBands bands;
		int before = 0;    ///< CUDA's first computation: 0 parallelBanding3D, 1 jumpFlood3D, 2 exactDistances3D
		int offset_z = 0;  ///< not 0: `first` reaches CUDA through mergeOccupied with this z offset; Vulkan inserts the shifted obstacles
	};

	inline std::vector<DistRegression> distance_regressions()
	{
		const std::array<uint32_t, 3> tall{ 64, 64, 1022 }, low{ 64, 64, 32 };
		return {
			{ "tall_map", tall, { voxel_centre(3, 3, 520) }, {}, { 1, 1, 1 } },
			{ "tall_map_banded", tall, { voxel_centre(3, 3, 520) }, {}, { 2, 1, 1 } },
			{ "tall_map_many_bands", tall, { voxel_centre(3, 3, 520), voxel_centre(40, 50, 7), voxel_centre(20, 9, 1001) }, {}, { 14, 4, 4 } },
			// nothing above the obstacle: only the inter band steps bring it into the upper layers
			{ "tall_map_low_obstacle", tall, { voxel_centre(30, 30, 7) }, {}, { 14, 1, 1 } },
			{ "one_layer_bands", low, { voxel_centre(5, 5, 10), voxel_centre(5, 5, 30) }, {}, { 32, 1, 1 } },
			{ "computed_twice", low, random_obstacles(209, 3, low), random_obstacles(210, 3, low), { 1, 1, 1 } },
			{ "computed_twice_banded", low, random_obstacles(216, 40, low), random_obstacles(217, 40, low), { 4, 4, 4 } },
			{ "computed_after_jump_flood", low, random_obstacles(218, 40, low), random_obstacles(219, 40, low), { 1, 1, 1 }, 1 },
			{ "computed_after_exact", low, random_obstacles(220, 40, low), random_obstacles(221, 40, low), { 1, 1, 1 }, 2 },
			// what mergeOccupied with an offset stores points to a voxel without an own obstacle: it must not be reset
			{ "merged_with_z_offset", low, random_obstacles(222, 30, { 64, 64, 28 }), {}, { 1, 1, 1 }, 0, 3 },
		};
	}

	/// Band counts and sizes at the edge of what CUDA's parallelBanding3D documents (K26 (c), (d)): a band count that is no power of two, more than 16 bands in phase 3,
	/// maps with dim_x != dim_y or dim_x not a multiple of 64. Every case is computed with the bands under test and with { 1, 1, 1 } as the reference.
	struct DistLimit
	{
		const char* name;
		std::array<uint32_t, 3> dims;
		uint64_t seed;
		int count;
		DistBands bands;
	};

	inline std::vector<DistLimit> distance_limits()
	{
		return {
			{ "m2_three", { 192, 192, 16 }, 301, 200, { 1, 3, 1 } },
			{ "m2_six", { 192, 192, 16 }, 302, 200, { 1, 6, 1 } },
			{ "m2_twelve", { 192, 192, 16 }, 303, 200, { 1, 12, 1 } },
			{ "m2_sixty_four", { 192, 192, 16 }, 304, 200, { 1, 64, 1 } },
			{ "m3_three", { 192, 192, 16 }, 305, 200, { 1, 1, 3 } },
			{ "m3_thirty_two", { 64, 64, 16 }, 306, 100, { 1, 1, 32 } },
			{ "m3_sixty_four", { 64, 64, 16 }, 307, 100, { 1, 1, 64 } },
			{ "x_not_y", { 128, 64, 16 }, 308, 100, { 1, 1, 1 } },
			{ "y_not_x", { 64, 128, 16 }, 309, 100, { 1, 1, 1 } },
			{ "x_96", { 96, 96, 16 }, 310, 100, { 1, 1, 1 } },
			{ "x_32", { 32, 32, 16 }, 311, 50, { 1, 1, 1 } },
			{ "x_100", { 100, 100, 16 }, 312, 100, { 1, 1, 1 } },
		};
	}

	/// All squared distances and all packed voxels (x | y << 10 | z << 20) of a map as text.
	inline std::string distance_line(const std::string& label, const DistBands& bands, const std::vector<int32_t>& squared, const std::vector<uint32_t>& words)
	{
		uint64_t squared_hash = 1469598103934665603ULL, word_hash = squared_hash;
		const auto mix = [](uint64_t& h, uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
		std::size_t uninitialised = 0;
		int32_t largest = 0;
		for (const int32_t d : squared)
		{
			mix(squared_hash, static_cast<uint32_t>(d));
			if (d == 2147483647)
				++uninitialised;
			else if (d > largest)
				largest = d;
		}
		for (const uint32_t w : words)
			mix(word_hash, w);
		char text[240];
		std::snprintf(text, sizeof text, " bands=%u,%u,%u voxels=%zu uninit=%zu max=%d sq=%016llx words=%016llx", bands[0], bands[1], bands[2], squared.size(),
			uninitialised, largest, static_cast<unsigned long long>(squared_hash), static_cast<unsigned long long>(word_hash));
		return label + text;
	}

	/// Cases whose single voxel queries and extract_distances results are compared.
	inline bool distance_query_case(const std::string& name) { return name == "empty" || name == "three" || name == "random300" || name == "flat" || name == "walls"; }

	/// Linear indices of the batch and single voxel queries.
	inline std::vector<uint32_t> distance_query_indices(const std::array<uint32_t, 3>& dims)
	{
		const uint32_t count = dims[0] * dims[1] * dims[2];
		std::vector<uint32_t> indices{ 0, 1, dims[0] - 1, dims[0], count / 2, count - 1 };
		Lcg rng(211);
		for (int i = 0; i < 20; ++i)
			indices.push_back(rng.next() % count);
		return indices;
	}

	inline std::string values_text(const std::vector<int32_t>& values)
	{
		std::string text;
		for (const int32_t v : values)
			text += std::to_string(v) + ",";
		return text;
	}

	/// Robot radii of extract_distances.
	inline std::vector<int> distance_radii() { return { 0, 1, 3, 10, 33, 100 }; }

	inline std::string extract_line(const std::string& name, int radius, const std::vector<int8_t>& distances)
	{
		uint64_t h = 1469598103934665603ULL;
		std::size_t capped = 0, zero = 0;
		long long sum = 0;
		for (const int8_t d : distances)
		{
			h = (h ^ static_cast<uint8_t>(d)) * 1099511628211ULL;
			capped += d == 127;
			zero += d == 0;
			sum += d;
		}
		char text[200];
		std::snprintf(text, sizeof text, "distextract %s radius=%d sum=%lld capped=%zu zero=%zu hash=%016llx", name.c_str(), radius, sum, capped, zero,
			static_cast<unsigned long long>(h));
		return text;
	}

	/// The map that the four insert paths fill (no distance computation).
	inline constexpr std::array<uint32_t, 3> kDistInsertDims{ 64, 64, 8 };

	/// Obstacles for the point cloud, meta cloud and list inserts, some of them outside the map.
	inline std::vector<DistPoints> distance_insert_clouds()
	{
		std::vector<DistPoints> clouds{ random_obstacles(212, 200, kDistInsertDims), random_obstacles(213, 100, kDistInsertDims) };
		clouds[0].push_back(voxel_centre(64, 0, 0));
		clouds[0].push_back(voxel_centre(0, 64, 3));
		clouds[0].push_back(voxel_centre(5, 5, 8));
		clouds[1].push_back({ -0.5f, 3.5f, 3.5f });
		clouds[1].push_back({ 3.5f, 3.5f, -0.5f });
		clouds[1].push_back(voxel_centre(2000, 2, 2));
		return clouds;
	}

	/// Content of the probabilistic map for mergeOccupied: meanings that give different occupancies, every voxel at most once per call (CUDA loses
	/// repeated updates within one call, K42).
	inline std::vector<PointSet> distance_prob_sets()
	{
		std::vector<PointSet> sets;
		uint64_t seed = 214;
		for (const int meaning : { 1, 200, 100, 0, 129, 130, 131, 160, 1 })
		{
			std::set<std::array<float, 3>> distinct;
			for (const auto& p : random_obstacles(seed++, 150, kDistInsertDims))
				distinct.insert(p);
			sets.push_back({ meaning, { distinct.begin(), distinct.end() } });
		}
		return sets;
	}

	inline std::vector<float> distance_thresholds() { return { 0.0f, 0.5f, 0.7f, 0.9f, 1.0f }; }

	/// The packed voxels after an insert (before any distance computation).
	inline std::string insert_line(const std::string& label, const std::vector<uint32_t>& words)
	{
		uint64_t h = 1469598103934665603ULL;
		std::size_t obstacles = 0;
		for (const uint32_t w : words)
		{
			h = (h ^ w) * 1099511628211ULL;
			obstacles += w != 0x3FFFFFFFu;
		}
		char text[120];
		std::snprintf(text, sizeof text, "distinsert %s obstacles=%zu words=%016llx", label.c_str(), obstacles, static_cast<unsigned long long>(h));
		return text;
	}
}
