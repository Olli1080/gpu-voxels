// Inputs and line formats of the octree parity scenario (scenario 9, CUDA GvlNTreeDet against the Vulkan Octree). Plain C++, shared by the CUDA dump
// (cuda_octree_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_octree.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "parity_inputs.h"

namespace gvl_parity
{
	/// Maps and lists of the collision scenarios: 32 x 32 x 32 voxels of side 1 (the octree has 2^14 voxels per axis, the same coordinates).
	inline constexpr int kOctDim = 32;

	/// A filled box of voxel centres [lo, hi) per axis.
	inline PointSet box_set(int meaning, int lo, int hi)
	{
		PointSet set{ meaning, {} };
		for (int x = lo; x < hi; ++x)
			for (int y = lo; y < hi; ++y)
				for (int z = lo; z < hi; ++z)
					set.points.push_back({ x + 0.5f, y + 0.5f, z + 0.5f });
		return set;
	}

	/// `count` random voxel centres in [lo, hi) per axis (duplicates are possible and allowed: an octree insert is idempotent).
	inline PointSet scatter_set(Lcg& rng, int meaning, int count, int lo, int hi)
	{
		PointSet set{ meaning, {} };
		for (int i = 0; i < count; ++i)
		{
			const float x = static_cast<float>(lo + static_cast<int>(rng.next() % static_cast<uint32_t>(hi - lo))) + 0.5f;
			const float y = static_cast<float>(lo + static_cast<int>(rng.next() % static_cast<uint32_t>(hi - lo))) + 0.5f;
			const float z = static_cast<float>(lo + static_cast<int>(rng.next() % static_cast<uint32_t>(hi - lo))) + 0.5f;
			set.points.push_back({ x, y, z });
		}
		return set;
	}

	/// `count` different random voxel centres in [0, dim) per axis.
	inline PointSet distinct_set_in(Lcg& rng, int meaning, int count, int dim)
	{
		PointSet set{ meaning, {} };
		std::set<std::array<int, 3>> used;
		while (static_cast<int>(set.points.size()) < count)
		{
			const PointSet one = scatter_set(rng, meaning, 1, 0, dim);
			const std::array<int, 3> voxel{ static_cast<int>(one.points[0][0]), static_cast<int>(one.points[0][1]), static_cast<int>(one.points[0][2]) };
			if (used.insert(voxel).second)
				set.points.push_back(one.points[0]);
		}
		return set;
	}

	/// The inserts of the extraction scenario (the CUDA octree only accepts eBVM_OCCUPIED = 1), one per call into the same tree: an aligned 8-cube (one node of level 3 after the propagation), scattered voxels
	/// next to it, and a far cluster that crosses a boundary of the upper levels.
	inline std::vector<PointSet> octree_insert_calls()
	{
		Lcg rng(90);
		std::vector<PointSet> calls;
		calls.push_back(box_set(1, 8, 16));
		calls.push_back(scatter_set(rng, 1, 150, 0, kOctDim));
		calls.push_back(scatter_set(rng, 1, 100, 100, 140));
		calls.push_back(scatter_set(rng, 1, 60, 0, kOctDim)); // a later insert into the tree that already holds data
		return calls;
	}

	/// The tree of the collision scenarios (`side` 0) and the second tree of the tree x tree collision (`side` 1).
	inline std::vector<PointSet> octree_collision_tree(int side)
	{
		Lcg rng(side == 0 ? 100 : 101);
		std::vector<PointSet> sets;
		sets.push_back(box_set(1, 4 + 4 * side, 12 + 4 * side));
		sets.push_back(scatter_set(rng, 1, 120, 0, kOctDim));
		return sets;
	}

	/// The content of the bit map, the probabilistic map and the lists that collide with the tree: 200 distinct voxels with meaning 1 and 200 with 130 (the
	/// probabilistic map loses all but one update of a voxel hit twice in one call, K42). Then a box of meaning 40 (bit map and lists), or for the probabilistic
	/// map three boxes inside the tree's box whose occupancy is exactly 49, 50 and 51 (a probabilistic voxel gets meaning - 129), around the threshold 50.
	inline std::vector<PointSet> octree_probe_sets(bool prob)
	{
		Lcg rng(prob ? 111 : 110);
		std::vector<PointSet> sets;
		for (const int meaning : { 1, 130 })
			sets.push_back(distinct_set_in(rng, meaning, 200, kOctDim));
		if (!prob)
			sets.push_back(box_set(40, 10, 14));
		else
		{
			sets.push_back(box_set(178, 4, 7));  // +49
			sets.push_back(box_set(179, 7, 9));  // +50
			sets.push_back(box_set(180, 9, 11)); // +51
		}
		return sets;
	}

	/// Offsets of the collision queries with maps and lists.
	inline std::vector<std::array<int, 3>> octree_offsets() { return { { 0, 0, 0 }, { 1, 0, 0 }, { 2, -1, 3 }, { -4, 5, 0 } }; }

	/// Sorted cube list as text: count and hash over (side, x, y, z).
	struct OctCube
	{
		uint32_t side;
		uint32_t x, y, z;
		friend bool operator<(const OctCube& a, const OctCube& b) { return std::tie(a.side, a.x, a.y, a.z) < std::tie(b.side, b.x, b.y, b.z); }
		friend bool operator==(const OctCube& a, const OctCube& b) { return std::tie(a.side, a.x, a.y, a.z) == std::tie(b.side, b.x, b.y, b.z); }
	};

	inline std::string octcubes_line(const std::string& label, std::vector<OctCube> cubes)
	{
		std::sort(cubes.begin(), cubes.end());
		uint64_t h = 1469598103934665603ULL;
		const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
		std::string sides;
		uint32_t counts[16] = {};
		for (const OctCube& c : cubes)
		{
			mix(c.side); mix(c.x); mix(c.y); mix(c.z);
			uint32_t level = 0;
			while ((1u << level) < c.side) ++level;
			if (level < 16) ++counts[level];
		}
		for (int l = 0; l < 16; ++l)
			if (counts[l])
				sides += std::to_string(l) + ":" + std::to_string(counts[l]) + ",";
		char tail[64];
		std::snprintf(tail, sizeof tail, " hash=%016llx", static_cast<unsigned long long>(h));
		return "octree " + label + " count=" + std::to_string(cubes.size()) + " levels=" + sides + tail;
	}

	inline std::string octcoll_line(const std::string& name, const std::array<int, 3>& offset, uint64_t count, const std::vector<int>& types)
	{
		std::string text = "octcoll " + name + " off=" + std::to_string(offset[0]) + "," + std::to_string(offset[1]) + "," + std::to_string(offset[2]) + " count=" + std::to_string(count) + " types=[";
		for (std::size_t i = 0; i < types.size(); ++i)
			text += (i ? "," : "") + std::to_string(types[i]);
		return text + "]";
	}
}
