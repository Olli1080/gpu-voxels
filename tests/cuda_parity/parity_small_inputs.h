// CUDA parity, scenario 14 (the small functions added on 2026-12-11): centre of mass of bit / probabilistic maps and bit lists, clearBit / clearBits,
// bit map erosion / closing, DistanceMapConverter, geometry generation. Plain C++ without any GPU API, shared by the CUDA dump program
// (cuda_small_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_small.cpp). Results: Agent/Analysis/2026-12-11_cuda_parity_small.md
#ifndef GVL_PARITY_SMALL_INPUTS_H_INCLUDED
#define GVL_PARITY_SMALL_INPUTS_H_INCLUDED

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "parity_distance_inputs.h"
#include "parity_ops_inputs.h"

namespace gvl_parity
{
	// ---- centre of mass ------------------------------------------------------------------------------------------------------------------------
	struct Box
	{
		std::string name;
		std::array<uint32_t, 3> lower, upper; ///< lower <= c < upper
	};

	/// Boxes on the 16^3 map: the whole map, an inner box, a corner, a slab, a one voxel thick wall, a box that reaches beyond the map, a box without
	/// voxels (CUDA: NaN for maps) and an inverted box (lower > upper).
	inline std::vector<Box> com_boxes()
	{
		return { { "full", { 0, 0, 0 }, { 16, 16, 16 } }, { "inner", { 2, 3, 1 }, { 12, 10, 14 } }, { "corner", { 0, 0, 0 }, { 8, 8, 8 } },
			{ "slab", { 0, 0, 2 }, { 16, 16, 4 } }, { "wall", { 5, 0, 0 }, { 6, 16, 16 } }, { "beyond", { 3, 3, 3 }, { 40, 40, 40 } },
			{ "nothing", { 20, 20, 20 }, { 30, 30, 30 } }, { "inverted", { 10, 10, 10 }, { 4, 4, 4 } } };
	}

	/// `has` false: no voxel in the box (CUDA: NaN for maps; the list function is not called then, it returns an uninitialised vector).
	inline std::string com_line(const std::string& kind, const std::string& box, bool has, float x, float y, float z)
	{
		char text[200];
		if (!has)
		{
			std::snprintf(text, sizeof text, "com %s %s empty", kind.c_str(), box.c_str());
			return text;
		}
		uint32_t bits[3];
		std::memcpy(&bits[0], &x, 4);
		std::memcpy(&bits[1], &y, 4);
		std::memcpy(&bits[2], &z, 4);
		std::snprintf(text, sizeof text, "com %s %s x=%08x y=%08x z=%08x (%.7g %.7g %.7g)", kind.c_str(), box.c_str(), bits[0], bits[1], bits[2], static_cast<double>(x),
			static_cast<double>(y), static_cast<double>(z));
		return text;
	}

	// ---- clearBit / clearBits ------------------------------------------------------------------------------------------------------------------
	inline std::vector<std::vector<int>> clear_masks()
	{
		std::vector<int> high, all;
		for (int b = 200; b < 231; ++b)
			high.push_back(b);
		for (int b = 0; b < 256; ++b)
			all.push_back(b);
		return { {}, { 0 }, { 1 }, { 5, 6 }, { 3, 4, 100, 255 }, { 1, 5, 40, 130, 200 }, high, all };
	}
	inline std::vector<int> clear_single_bits() { return { 0, 1, 4, 5, 33, 40, 100, 130, 200, 255 }; }

	inline std::string clear_line(const std::string& what, uint64_t hash)
	{
		char text[120];
		std::snprintf(text, sizeof text, "clear %s hash=%016llx", what.c_str(), static_cast<unsigned long long>(hash));
		return text;
	}

	// ---- bit map erosion and closing -----------------------------------------------------------------------------------------------------------
	/// A solid 6^3 block (meaning 5), a block in the corner of the map (meaning 40, fewer neighbours at the borders), three lonely voxels (meaning 130), a
	/// plane of voxels that only have the FREE bit (never occupied) next to the block, and scattered voxels (meaning 200).
	inline std::vector<PointSet> bit_erosion_sets()
	{
		std::vector<PointSet> sets;
		PointSet block{ 5, {} }, corner{ 40, {} }, lonely{ 130, {} }, free_plane{ 0, {} };
		for (int z = 5; z < 11; ++z)
			for (int y = 5; y < 11; ++y)
				for (int x = 5; x < 11; ++x)
					block.points.push_back({ x + 0.5f, y + 0.5f, z + 0.5f });
		for (int z = 0; z < 3; ++z)
			for (int y = 0; y < 4; ++y)
				for (int x = 0; x < 4; ++x)
					corner.points.push_back({ x + 0.5f, y + 0.5f, z + 0.5f });
		lonely.points = { { 13.5f, 2.5f, 11.5f }, { 12.5f, 13.5f, 3.5f }, { 14.5f, 14.5f, 14.5f } };
		for (int z = 5; z < 11; ++z)
			for (int y = 5; y < 11; ++y)
				free_plane.points.push_back({ 11.5f, y + 0.5f, z + 0.5f });
		Lcg rng(11);
		sets.push_back(block);
		sets.push_back(corner);
		sets.push_back(lonely);
		sets.push_back(free_plane);
		sets.push_back(random_set(rng, 200, 700));
		return sets;
	}

	inline std::vector<float> bit_erode_thresholds() { return { 0.0f, 0.1f, 0.3f, 0.5f, 0.6f, 0.8f, 1.0f }; }

	inline std::string bit_hash_line(const std::string& what, uint64_t hash)
	{
		char text[160];
		std::snprintf(text, sizeof text, "biterode %s hash=%016llx", what.c_str(), static_cast<unsigned long long>(hash));
		return text;
	}

	// ---- geometry generation (GeometryGeneration.h) --------------------------------------------------------------------------------------------
	struct BoxCase
	{
		std::string name;
		std::array<float, 3> min, max;
		float delta, side;
	};
	/// `negative` cases are only used for the float functions: the coordinate versions convert negative values to unsigned (undefined in CUDA).
	inline std::vector<BoxCase> box_cases()
	{
		return { { "example", { 0.9f, 0.9f, 0.9f }, { 1.1f, 1.1f, 1.1f }, 0.01f, 0.01f }, { "unit", { 0.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, 0.25f, 0.25f },
			{ "odd", { 0.1f, 0.2f, 0.3f }, { 0.55f, 0.5f, 0.31f }, 0.07f, 0.05f }, { "point", { 0.5f, 0.5f, 0.5f }, { 0.5f, 0.5f, 0.5f }, 0.1f, 0.1f },
			{ "wide", { 0.0f, 0.2f, 0.4f }, { 2.0f, 0.2f, 0.9f }, 0.3f, 0.1f }, { "stride2", { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.5f, 0.5f }, 0.2f, 0.1f },
			{ "fraction", { 0.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, 0.18f, 0.1f } }; // 0.18 / 0.1 = 1.8 voxels: a step of 2 (rounded), not 1 (cut off)
	}
	inline std::vector<BoxCase> box_cases_negative() { return { { "negative", { -0.5f, 0.0f, -0.25f }, { 0.5f, 0.5f, 0.25f }, 0.25f, 0.25f } }; }

	struct SolidCase
	{
		std::string name;
		std::array<float, 3> center;
		float radius, length, delta, side;
	};
	inline std::vector<SolidCase> sphere_cases()
	{
		return { { "example", { 0.9f, 0.5f, 0.9f }, 0.1f, 0.0f, 0.01f, 0.01f }, { "boundary", { 0.5f, 0.5f, 0.5f }, 0.3f, 0.0f, 0.1f, 0.1f },
			{ "grid", { 1.0f, 1.0f, 1.0f }, 0.5f, 0.0f, 0.125f, 0.125f }, { "point", { 0.7f, 0.3f, 0.2f }, 0.0f, 0.0f, 0.1f, 0.1f },
			{ "stride2", { 1.0f, 0.8f, 0.6f }, 0.4f, 0.0f, 0.2f, 0.1f },
			// radius = the distance of a grid point, so that the point sits exactly on the surface: found by a search over the two ways to add x^2 + y^2 + z^2 in
			// floats (Eigen: x^2 + (y^2 + z^2)); the other order gives 107, 909 and 110 points instead of 105, 910 and 114
			{ "order1", { 0.25f, 0.25f, 0.5f }, 0.20999997854232788f, 0.0f, 0.07f, 0.07f }, { "order2", { 1.3f, 0.61f, 1.0f }, 0.42000001668930054f, 0.0f, 0.07f, 0.07f },
			{ "order3", { 0.37f, 0.61f, 0.25f }, 0.20999997854232788f, 0.0f, 0.07f, 0.07f } };
	}
	inline std::vector<SolidCase> sphere_cases_negative() { return { { "negative", { 0.05f, 0.05f, 0.05f }, 0.2f, 0.0f, 0.05f, 0.05f } }; }
	/// A cylinder is only a cylinder when it is longer or shorter than a sphere: "example" (length = diameter) is a sphere in the unfixed CUDA library.
	inline std::vector<SolidCase> cylinder_cases()
	{
		return { { "example", { 0.9f, 1.5f, 0.9f }, 0.1f, 0.2f, 0.01f, 0.01f }, { "long", { 0.5f, 0.5f, 0.5f }, 0.2f, 0.6f, 0.1f, 0.1f },
			{ "disk", { 0.5f, 0.5f, 0.5f }, 0.3f, 0.1f, 0.1f, 0.1f }, { "grid", { 1.0f, 1.0f, 1.0f }, 0.5f, 1.0f, 0.125f, 0.125f },
			{ "stride2", { 1.0f, 0.8f, 0.6f }, 0.4f, 0.8f, 0.2f, 0.1f } };
	}

	inline uint64_t hash_words(const std::vector<uint32_t>& words)
	{
		uint64_t h = 14695981039346656037ULL;
		for (const uint32_t v : words)
			for (int i = 0; i < 4; ++i)
			{
				h ^= (v >> (8 * i)) & 0xFFu;
				h *= 1099511628211ULL;
			}
		return h;
	}

	inline uint32_t float_bits(float v)
	{
		uint32_t bits;
		std::memcpy(&bits, &v, 4);
		return bits;
	}

	inline std::string geo_line(const std::string& what, std::size_t count, const std::vector<uint32_t>& words)
	{
		char text[200];
		std::snprintf(text, sizeof text, "geo %s n=%zu hash=%016llx", what.c_str(), count, static_cast<unsigned long long>(hash_words(words)));
		return text;
	}

	struct OrientedCase
	{
		std::string name;
		std::array<float, 3> dim, center, rot;
		float spacing;
	};
	inline std::vector<OrientedCase> oriented_cases()
	{
		return { { "aligned", { 0.5f, 0.25f, 0.125f }, { 1.0f, 2.0f, 3.0f }, { 0.0f, 0.0f, 0.0f }, 0.125f },
			{ "rotated", { 0.5f, 0.25f, 0.125f }, { 1.0f, 2.0f, 3.0f }, { 0.3f, -0.2f, 1.1f }, 0.125f }, { "yaw", { 0.3f, 0.3f, 0.3f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.5707964f }, 0.15f } };
	}

	struct GridCase
	{
		std::string name;
		std::size_t max_points;
		std::array<uint32_t, 3> max_coords;
		float side;
	};
	inline std::vector<GridCase> grid_cases() { return { { "small", 50, { 16, 16, 16 }, 0.1f }, { "all", 100000, { 8, 6, 10 }, 0.25f }, { "none", 0, { 16, 16, 16 }, 0.1f }, { "odd", 7, { 9, 4, 5 }, 0.2f } }; }

	// ---- DistanceMapConverter::extract_given_distances -----------------------------------------------------------------------------------------
	/// (min, max) of the accepted free space distances (int8, inclusive): single values, ranges, a range with a negative bound, an empty range (min > max).
	inline std::vector<std::array<int, 2>> converter_ranges()
	{
		return { { 0, 0 }, { 1, 1 }, { 0, 5 }, { 3, 10 }, { 5, 127 }, { 0, 127 }, { -3, 2 }, { 10, 5 }, { 127, 127 }, { 20, 60 } };
	}

	inline std::string converter_line(const std::string& name, int min, int max, std::size_t returned, const std::vector<ListEntry>& entries)
	{
		char text[200];
		std::snprintf(text, sizeof text, "distconv %s min=%d max=%d returned=%zu entries=%zu hash=%016llx", name.c_str(), min, max, returned, entries.size(),
			static_cast<unsigned long long>(hash_entries(entries)));
		return text;
	}
}

#endif
