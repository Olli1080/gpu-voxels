// Inputs and line formats of scenario 13 (CUDA voxellist::CountingVoxelList and the clone of the voxel maps against the Vulkan classes). Plain C++, shared by
// the CUDA dump (cuda_counting_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_counting.cpp). All maps and lists have the voxel side length 1.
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
	inline constexpr std::array<uint32_t, 3> kCountDims{ 16, 16, 8 };

	using CountPoints = std::vector<std::array<float, 3>>;

	inline std::array<float, 3> count_centre(int x, int y, int z) { return { x + 0.5f, y + 0.5f, z + 0.5f }; }

	/// `count` random voxel centres of the map; duplicates are wanted (they are counted).
	inline CountPoints count_random(uint64_t seed, int count)
	{
		Lcg rng(seed);
		CountPoints points;
		for (int i = 0; i < count; ++i)
		{
			const int x = static_cast<int>(rng.next() % kCountDims[0]);
			const int y = static_cast<int>(rng.next() % kCountDims[1]);
			const int z = static_cast<int>(rng.next() % kCountDims[2]);
			points.push_back(count_centre(x, y, z));
		}
		return points;
	}

	/// The first insert of the counting list: voxels hit a given number of times around the limits of the int8 count, random points and points outside.
	inline CountPoints count_first_insert()
	{
		CountPoints points;
		int k = 0;
		for (const int repeat : { 1, 2, 3, 4, 126, 127, 128, 129, 200, 255, 256, 257, 300 })
		{
			for (int i = 0; i < repeat; ++i)
				points.push_back(count_centre(k, 15, 7));
			++k;
		}
		for (const auto& p : count_random(301, 500))
			points.push_back(p);
		points.push_back(count_centre(16, 0, 0));
		points.push_back(count_centre(0, 16, 0));
		points.push_back(count_centre(0, 0, 8));
		points.push_back({ -0.5f, 1.5f, 1.5f });
		return points;
	}

	inline CountPoints count_second_insert() { return count_random(302, 300); }
	/// Content of the bit lists (collision, merge, subtraction).
	inline CountPoints count_bit_points() { return count_random(303, 400); }
	/// Content of the counting list that is merged into / subtracted from the first one.
	inline CountPoints count_other_points() { return count_random(304, 350); }

	inline std::vector<int> count_thresholds() { return { -128, -1, 0, 1, 2, 3, 100, 127 }; }

	inline std::vector<std::array<int, 3>> count_offsets() { return { { 0, 0, 0 }, { 1, 0, 0 }, { -3, 2, 5 }, { 20, 0, 0 } }; }

	/// One entry of a counting list.
	struct CountEntry
	{
		uint32_t id, x, y, z;
		int count;
	};

	inline std::string count_line(const std::string& label, const std::vector<CountEntry>& entries)
	{
		uint64_t h = 1469598103934665603ULL;
		const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
		long long sum = 0;
		int low = 0, high = 0;
		for (const CountEntry& e : entries)
		{
			mix(e.id), mix(e.x), mix(e.y), mix(e.z), mix(static_cast<uint32_t>(e.count));
			sum += e.count;
			low = e.count < low ? e.count : low;
			high = e.count > high ? e.count : high;
		}
		char text[160];
		std::snprintf(text, sizeof text, " size=%zu sum=%lld min=%d max=%d hash=%016llx", entries.size(), sum, low, high, static_cast<unsigned long long>(h));
		return "count " + label + text;
	}

	inline std::string offset_label(const std::array<int, 3>& o)
	{
		return "off=" + std::to_string(o[0]) + "," + std::to_string(o[1]) + "," + std::to_string(o[2]);
	}

	/// The raw voxels of a voxel map.
	inline std::string clone_line(const std::string& label, const void* data, std::size_t bytes)
	{
		uint64_t h = 1469598103934665603ULL;
		std::size_t used = 0;
		const auto* p = static_cast<const uint8_t*>(data);
		for (std::size_t i = 0; i < bytes; ++i)
		{
			h = (h ^ p[i]) * 1099511628211ULL;
			used += p[i] != 0;
		}
		char text[120];
		std::snprintf(text, sizeof text, " bytes=%zu nonzero=%zu hash=%016llx", bytes, used, static_cast<unsigned long long>(h));
		return "clone " + label + text;
	}

	/// Maps of the clone calls and the dimensions that must be refused.
	inline constexpr std::array<uint32_t, 3> kCloneDims{ 64, 64, 8 }, kCloneOtherDims{ 64, 64, 4 };

	inline CountPoints clone_points(uint64_t seed, const std::array<uint32_t, 3>& dims)
	{
		Lcg rng(seed);
		std::set<std::array<float, 3>> points; // every voxel once: CUDA loses repeated updates of a probabilistic voxel in one call (K42)
		for (int i = 0; i < 200; ++i)
		{
			const int x = static_cast<int>(rng.next() % dims[0]);
			const int y = static_cast<int>(rng.next() % dims[1]);
			const int z = static_cast<int>(rng.next() % dims[2]);
			points.insert(count_centre(x, y, z));
		}
		return { points.begin(), points.end() };
	}
}
