// CUDA parity, scenarios 6 and 7 (the functions added on 2026-12-09): bit map shift and windowed type collision, probabilistic map erosion, dilation and closing.
// Plain C++ without any GPU API, shared by the CUDA dump program (cuda_ops_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_ops.cpp).
// Method: Agent/Analysis/2026-11-03_cuda_parity.md; results: Agent/Analysis/2026-12-09_cuda_parity_ops.md
#ifndef GVL_CUDA_PARITY_OPS_INPUTS_H_INCLUDED
#define GVL_CUDA_PARITY_OPS_INPUTS_H_INCLUDED

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "parity_inputs.h"

namespace gvl_parity
{
	// ---- scenario 6: bit maps ----------------------------------------------------------------------------------------------------------------
	/// Shift sizes of shiftLeftSweptVolumeIDs (CUDA limit: below 64; Vulkan refuses above 56, so that is the largest one used).
	inline std::vector<int> shift_sizes() { return { 0, 1, 3, 4, 8, 13, 32, 56, 57, 64 }; }
	/// SVCollider window sizes of the windowed type collision (Vulkan: at most 32).
	inline std::vector<uint32_t> window_sizes() { return { 0, 1, 2, 3, 4, 5, 8, 20, 31, 32 }; }

	/// Content of the two bit maps of the windowed collision: meanings whose bit distances are 1 (10 / 11), 0 (20), 1 (30 / 31), 32 (40 / 72) and 2 (60 / 58),
	/// so that every window size from 1 to 32 changes the result at some distance (the sets of scenario 3 only have distances of 0, 4 and more).
	inline std::vector<PointSet> window_sets(int side)
	{
		Lcg rng(60 + side);
		std::vector<PointSet> sets;
		for (const int meaning : (side == 0 ? std::vector<int>{ 10, 20, 30, 40, 60 } : std::vector<int>{ 11, 20, 31, 72, 58 }))
			sets.push_back(distinct_set(rng, meaning, 160));
		return sets;
	}

	inline std::string shift_line(int shift, uint64_t hash)
	{
		char text[120];
		std::snprintf(text, sizeof text, "bitshift %d hash=%016llx", shift, static_cast<unsigned long long>(hash));
		return text;
	}

	/// `after_hash` = hash of the map the call was made on (marked voxels included).
	inline std::string window_line(uint32_t window, uint64_t count, const std::vector<int>& types, uint64_t after_hash, bool close_bits = false)
	{
		std::string text = std::string(close_bits ? "winclose " : "window ") + std::to_string(window) + " count=" + std::to_string(count) + " types=[";
		for (std::size_t i = 0; i < types.size(); ++i)
			text += (i ? "," : "") + std::to_string(types[i]);
		char tail[60];
		std::snprintf(tail, sizeof tail, "] hash=%016llx", static_cast<unsigned long long>(after_hash));
		return text + tail;
	}

	// ---- scenario 7: probabilistic map morphology --------------------------------------------------------------------------------------------
	/// Erosion: thresholds of the share of occupied neighbours and the occupied thresholds (integers of the log-odds scale).
	/// Content of the map that is eroded: distinct voxels in every call (a voxel hit twice in one call loses an update in CUDA, K42, which would differ before the erosion).
	inline std::vector<PointSet> erosion_sets() { return map_sets(true, 0); }

	inline std::vector<float> erode_thresholds() { return { 0.0f, 0.1f, 0.3f, 0.5f, 0.8f, 1.0f }; }
	inline std::vector<float> occupied_thresholds() { return { 0.0f, 0.5f, 1.0f, 49.5f, 50.0f, 127.0f }; }

	/// Coordinate sets for dilation and closing (16^3 map): "spaced" = centres 4 apart (the 3x3x3 neighbourhoods never overlap), "blob" = a solid
	/// 4x4x4 cube plus three lonely voxels, "border" = centres on the map border and corners, "dense" = every second voxel of a 6^3 box
	/// (neighbourhoods overlap, a voxel is hit up to eight times).
	struct CoordinateSet
	{
		std::string name;
		std::vector<std::array<uint32_t, 3>> coordinates;
	};

	inline std::vector<CoordinateSet> coordinate_sets()
	{
		std::vector<CoordinateSet> sets;
		CoordinateSet spaced{ "spaced", {} };
		for (uint32_t z = 2; z < 16; z += 4)
			for (uint32_t y = 2; y < 16; y += 4)
				for (uint32_t x = 2; x < 16; x += 4)
					spaced.coordinates.push_back({ x, y, z });
		sets.push_back(spaced);
		CoordinateSet blob{ "blob", {} };
		for (uint32_t z = 5; z < 9; ++z)
			for (uint32_t y = 5; y < 9; ++y)
				for (uint32_t x = 5; x < 9; ++x)
					blob.coordinates.push_back({ x, y, z });
		blob.coordinates.push_back({ 1, 1, 1 });
		blob.coordinates.push_back({ 13, 2, 11 });
		blob.coordinates.push_back({ 12, 13, 3 });
		sets.push_back(blob);
		sets.push_back({ "border", { { 0, 0, 0 }, { 15, 15, 15 }, { 0, 15, 7 }, { 7, 0, 15 }, { 15, 0, 0 }, { 8, 8, 0 }, { 8, 8, 15 } } });
		CoordinateSet dense{ "dense", {} };
		for (uint32_t z = 4; z < 10; z += 2)
			for (uint32_t y = 4; y < 10; y += 2)
				for (uint32_t x = 4; x < 10; x += 2)
					dense.coordinates.push_back({ x, y, z });
		sets.push_back(dense);
		return sets;
	}

	inline std::vector<int> dilate_meanings() { return { 1, 100, 0 }; }

	struct ClosingCall
	{
		float erode_threshold;
		float occupied_threshold;
	};
	inline std::vector<ClosingCall> closing_calls() { return { { 0.0f, 0.0f }, { 0.1f, 0.0f }, { 0.3f, 0.0f }, { 0.5f, 0.0f }, { 1.0f, 0.0f }, { 0.5f, 50.0f } }; }

	// ---- scenario 8: bit voxel lists ---------------------------------------------------------------------------------------------------------
	/// Shift sizes for the list shift, window sizes (margins) of the bitcheck.
	inline std::vector<int> list_shift_sizes() { return { 0, 1, 4, 13, 56, 57 }; }
	inline std::vector<int> bitcheck_margins() { return { 0, 1, 2, 5, 8 }; }

	/// Pairs of lists for `equals` (list 2 may be the clone of list 1).
	struct EqualsCase
	{
		std::string name;
		std::vector<PointSet> first;
		std::vector<PointSet> second;
		bool clone;
	};

	inline std::vector<EqualsCase> equals_cases()
	{
		std::vector<EqualsCase> cases;
		const std::vector<PointSet> a = list_sets();
		std::vector<PointSet> extra_point = a;
		extra_point.push_back(PointSet{ 3, { { 15.5f, 15.5f, 15.5f } } });
		std::vector<PointSet> other_meaning = a;
		other_meaning.back().meaning = other_meaning.back().meaning == 9 ? 10 : 9;
		cases.push_back({ "same_content", a, a, false });
		cases.push_back({ "clone", a, {}, true });
		cases.push_back({ "other_list", a, merge_target_sets(), false });
		cases.push_back({ "extra_point", a, extra_point, false });
		cases.push_back({ "other_meaning", a, other_meaning, false });
		cases.push_back({ "both_empty", {}, {}, false });
		cases.push_back({ "empty_vs_filled", {}, a, false });
		return cases;
	}

	inline std::string equals_line(const std::string& name, bool equal) { return "listeq " + name + " " + (equal ? "1" : "0"); }

	inline std::string matching_line(const std::vector<ListEntry>& first, const std::vector<ListEntry>& second)
	{
		char text[160];
		std::snprintf(text, sizeof text, "listmatch first=%zu hash=%016llx second=%zu hash=%016llx", first.size(), static_cast<unsigned long long>(hash_entries(first)),
			second.size(), static_cast<unsigned long long>(hash_entries(second)));
		return text;
	}

	/// `per_meaning` has 256 entries.
	inline std::string counting_line(uint64_t total, const std::vector<uint64_t>& per_meaning)
	{
		std::string text = "listcount total=" + std::to_string(total) + " per=";
		for (std::size_t m = 0; m < per_meaning.size(); ++m)
			if (per_meaning[m] != 0)
				text += std::to_string(m) + ":" + std::to_string(per_meaning[m]) + ",";
		return text;
	}

	/// collideWithTypes(list): `types` = the set bits (0..255) of the OR of the colliding entries of both lists.
	inline std::string list_types_line(const std::string& name, uint64_t count, const std::array<uint32_t, 8>& words)
	{
		std::string text = "listtypes " + name + " count=" + std::to_string(count) + " bits=";
		for (int bit = 0; bit < 256; ++bit)
			if ((words[bit / 32] >> (bit % 32)) & 1u)
				text += std::to_string(bit) + ",";
		return text;
	}

	inline std::string bitcheck_line(int margin, uint64_t count, bool near_bits = false) { return std::string(near_bits ? "listbitcheck_near margin=" : "listbitcheck margin=") + std::to_string(margin) + " count=" + std::to_string(count); }

	/// Two lists on the SAME coordinates (6 per group, 8 groups) whose meanings are 100 (side 0) and 100 + d (side 1) with d = 0, 1, 2, 3, 5, 6, 8, 9: the bitcheck
	/// count then grows with the margin (a margin of m accepts the groups with d <= m), which the lists of scenario 8 (the same count for every margin) cannot show.
	inline std::vector<PointSet> bitcheck_near_sets(int side)
	{
		Lcg rng(80);
		std::vector<PointSet> sets;
		for (const int d : { 0, 1, 2, 3, 5, 6, 8, 9 })
			sets.push_back(distinct_set(rng, side == 0 ? 100 : 100 + d, 6));
		return sets;
	}

	inline std::string list_shift_line(int shift, const std::vector<ListEntry>& entries)
	{
		char text[120];
		std::snprintf(text, sizeof text, "listshift %d entries=%zu hash=%016llx", shift, entries.size(), static_cast<unsigned long long>(hash_entries(entries)));
		return text;
	}

	// ---- scenario 9: getVoxelIndexSigned (CUDA int32_t) against voxel_index_signed (Vulkan, 64 bit) -------------------------------------------------
	struct IndexCase
	{
		std::array<uint32_t, 3> dimensions;
		std::array<int, 3> offset;
	};

	/// Values stay inside int32_t (where CUDA is defined).
	inline std::vector<IndexCase> index_cases()
	{
		std::vector<IndexCase> cases;
		const std::vector<std::array<uint32_t, 3>> dimensions{ { 16, 16, 16 }, { 1, 1, 1 }, { 7, 13, 5 }, { 256, 256, 256 }, { 500, 500, 200 }, { 1023, 1023, 1023 } };
		const std::vector<std::array<int, 3>> offsets{ { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, { -1, 0, 0 }, { 0, -1, 0 }, { 0, 0, -1 }, { -1, -1, -1 }, { 3, -2, 1 },
			{ -30, 0, 0 }, { 5, 7, -2 }, { 0, 100, 0 }, { 15, -15, 3 } };
		for (const auto& d : dimensions)
			for (const auto& o : offsets)
				cases.push_back({ d, o });
		return cases;
	}

	inline std::string index_line(const IndexCase& c, int64_t value)
	{
		char text[160];
		std::snprintf(text, sizeof text, "index dim=%u,%u,%u off=%d,%d,%d value=%lld", c.dimensions[0], c.dimensions[1], c.dimensions[2], c.offset[0], c.offset[1], c.offset[2],
			static_cast<long long>(value));
		return text;
	}
}

#endif
