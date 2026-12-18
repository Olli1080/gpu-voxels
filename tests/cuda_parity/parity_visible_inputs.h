// Inputs of scenario 18 (2026-12-18): CUDA voxelmap::extract_visual_voxels (CullHiddenVoxels) against BitVoxelMap::extract_visual_voxels of the Vulkan backend.
// Plain C++ without any GPU API, shared by cuda_visible_dump.cu and tests/vulkan/test_cuda_parity_visible.cpp.
#ifndef GVL_PARITY_VISIBLE_INPUTS_H_INCLUDED
#define GVL_PARITY_VISIBLE_INPUTS_H_INCLUDED

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace gvl_parity
{
	/// A voxel of the map and the meaning that is inserted into it (meaning 0 = eBVM_FREE: the voxel has a bit but is not occupied).
	struct VisibleVoxel
	{
		uint32_t x, y, z;
		uint32_t meaning;
	};

	struct VisibleCase
	{
		std::string name;
		std::array<uint32_t, 3> dims;
		std::vector<VisibleVoxel> voxels;
	};

	inline uint32_t visible_next(uint64_t& state)
	{
		state = state * 6364136223846793005ull + 1442695040888963407ull;
		return static_cast<uint32_t>(state >> 33);
	}

	/// Every voxel of the box [lo, hi) once with the given meaning.
	inline void visible_box(std::vector<VisibleVoxel>& out, std::array<uint32_t, 3> lo, std::array<uint32_t, 3> hi, uint32_t meaning)
	{
		for (uint32_t z = lo[2]; z < hi[2]; ++z)
			for (uint32_t y = lo[1]; y < hi[1]; ++y)
				for (uint32_t x = lo[0]; x < hi[0]; ++x)
					out.push_back({ x, y, z, meaning });
	}

	/// Each voxel of the map with probability percent / 100, meaning cycling over 5, 40, 130, 200 (all four words of the 256 bits are used).
	inline std::vector<VisibleVoxel> visible_scatter(uint64_t seed, std::array<uint32_t, 3> dims, uint32_t percent)
	{
		static constexpr uint32_t meanings[] = { 5, 40, 130, 200 };
		std::vector<VisibleVoxel> out;
		uint64_t state = seed;
		for (uint32_t z = 0; z < dims[2]; ++z)
			for (uint32_t y = 0; y < dims[1]; ++y)
				for (uint32_t x = 0; x < dims[0]; ++x)
					if (visible_next(state) % 100 < percent)
						out.push_back({ x, y, z, meanings[visible_next(state) % 4] });
		return out;
	}

	/// Includes dimensions of 1 (defined since K60 was fixed on 2026-12-18; before, CUDA computed `dim - 2` unsigned and read the next voxel in memory).
	inline std::vector<VisibleCase> visible_cases()
	{
		std::vector<VisibleCase> cases;
		cases.push_back({ "empty", { 16, 16, 16 }, {} });
		cases.push_back({ "single", { 16, 16, 16 }, { { 7, 8, 9, 5 } } });
		cases.push_back({ "single_corner_low", { 16, 16, 16 }, { { 0, 0, 0, 5 } } });
		cases.push_back({ "single_corner_high", { 16, 16, 16 }, { { 15, 15, 15, 5 } } });
		{
			VisibleCase c{ "block_inner", { 16, 16, 16 }, {} };
			visible_box(c.voxels, { 3, 3, 3 }, { 11, 11, 11 }, 5);
			cases.push_back(c);
		}
		{
			// touches the upper faces: the layers dim - 2 and dim - 1 are always returned, the inner voxels at 1 .. dim - 3 are not
			VisibleCase c{ "block_upper_faces", { 16, 16, 16 }, {} };
			visible_box(c.voxels, { 6, 6, 6 }, { 16, 16, 16 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "block_lower_faces", { 16, 16, 16 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 10, 10, 10 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid", { 8, 8, 8 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 8, 8, 8 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_2x2x2", { 2, 2, 2 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 2, 2, 2 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_3x3x3", { 3, 3, 3 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 3, 3, 3 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_2x5x7", { 2, 5, 7 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 2, 5, 7 }, 40);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_9x2x6", { 9, 2, 6 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 9, 2, 6 }, 200);
			cases.push_back(c);
		}
		{
			// meanings in different words of the 256 bits, a cavity of empty voxels inside, a plane of FREE-only voxels (not occupied) beside it
			VisibleCase c{ "layers_and_cavity", { 20, 18, 14 }, {} };
			visible_box(c.voxels, { 2, 2, 2 }, { 12, 12, 6 }, 5);
			visible_box(c.voxels, { 2, 2, 6 }, { 12, 12, 10 }, 130);
			visible_box(c.voxels, { 2, 2, 10 }, { 12, 12, 12 }, 255);
			for (auto it = c.voxels.begin(); it != c.voxels.end();)
				(it->x >= 5 && it->x < 8 && it->y >= 5 && it->y < 8 && it->z >= 4 && it->z < 8) ? it = c.voxels.erase(it) : ++it;
			visible_box(c.voxels, { 12, 2, 2 }, { 13, 12, 12 }, 0);
			cases.push_back(c);
		}
		{
			// a shell of FREE-only voxels around an occupied block: the block is a surface voxel, the shell is not occupied
			VisibleCase c{ "free_shell", { 14, 14, 14 }, {} };
			visible_box(c.voxels, { 2, 2, 2 }, { 12, 12, 12 }, 0);
			visible_box(c.voxels, { 4, 4, 4 }, { 10, 10, 10 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_1x1x1", { 1, 1, 1 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 1, 1, 1 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_1x5x4", { 1, 5, 4 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 1, 5, 4 }, 5);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_6x1x3", { 6, 1, 3 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 6, 1, 3 }, 40);
			cases.push_back(c);
		}
		{
			VisibleCase c{ "solid_3x4x1", { 3, 4, 1 }, {} };
			visible_box(c.voxels, { 0, 0, 0 }, { 3, 4, 1 }, 200);
			cases.push_back(c);
		}
		cases.push_back({ "scatter_thin", { 1, 30, 30 }, visible_scatter(17, { 1, 30, 30 }, 85) });
		cases.push_back({ "scatter_half", { 12, 10, 9 }, visible_scatter(11, { 12, 10, 9 }, 50) });
		cases.push_back({ "scatter_dense", { 20, 20, 20 }, visible_scatter(12, { 20, 20, 20 }, 90) });
		cases.push_back({ "scatter_very_dense", { 24, 21, 17 }, visible_scatter(13, { 24, 21, 17 }, 98) });
		cases.push_back({ "scatter_odd", { 17, 23, 5 }, visible_scatter(14, { 17, 23, 5 }, 80) });
		cases.push_back({ "scatter_large", { 70, 66, 68 }, visible_scatter(15, { 70, 66, 68 }, 75) });
		cases.push_back({ "scatter_flat", { 130, 40, 33 }, visible_scatter(16, { 130, 40, 33 }, 85) });
		return cases;
	}

	/// FNV-1a over the coordinates (x, y, z of every returned voxel, in the returned order).
	inline uint64_t visible_hash(const std::vector<std::array<uint32_t, 3>>& coordinates)
	{
		uint64_t h = 1469598103934665603ull;
		for (const auto& c : coordinates)
			for (uint32_t v : c)
				for (int b = 0; b < 4; ++b)
				{
					h ^= (v >> (8 * b)) & 0xFFu;
					h *= 1099511628211ull;
				}
		return h;
	}

	inline std::string visible_line(const std::string& name, const std::vector<std::array<uint32_t, 3>>& coordinates)
	{
		char text[200];
		std::snprintf(text, sizeof text, "visible %s count=%zu hash=%016llx", name.c_str(), coordinates.size(),
			static_cast<unsigned long long>(visible_hash(coordinates)));
		return text;
	}
}

#endif
