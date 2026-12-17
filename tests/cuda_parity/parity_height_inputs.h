// Inputs and line format of the height map parity scenario (scenario 10, CUDA file_handling::HeightMapLoader against the Vulkan load_height_map). Plain C++,
// shared by the CUDA dump (cuda_height_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_height.cpp). The images are written as binary PGM files
// (stb_image decodes them to the same grey values in both programs).
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace gvl_parity
{
	inline constexpr int kHeightW = 9;
	inline constexpr int kHeightH = 7;

	/// Grey value of the bottom image at pixel (x, y) and of the ceiling image.
	inline uint8_t bottom_grey(int x, int y) { return static_cast<uint8_t>((x * 29 + y * 53 + x * y * 7) % 256); }
	/// The first three columns have a ceiling 1, 2 and 3 grey levels above the bottom value (touching ranges, a gap of one height, a gap of two).
	inline uint8_t ceiling_grey(int x, int y)
	{
		if (x < 3 && bottom_grey(x, y) < 250)
			return static_cast<uint8_t>(bottom_grey(x, y) + x + 1);
		return static_cast<uint8_t>(255 - ((x * 41 + y * 17) % 200));
	}

	inline void write_pgm(const std::filesystem::path& path, int w, int h, uint8_t (*grey)(int, int))
	{
		std::ofstream out(path, std::ios::binary);
		out << "P5\n" << w << " " << h << "\n255\n";
		for (int y = 0; y < h; ++y)
			for (int x = 0; x < w; ++x)
				out.put(static_cast<char>(grey(x, y)));
	}

	/// Writes bottom.pgm, ceiling.pgm (the same size) and small.pgm (another size, a ceiling that does not fit) into `dir`.
	inline void write_height_images(const std::filesystem::path& dir)
	{
		std::filesystem::create_directories(dir);
		write_pgm(dir / "bottom.pgm", kHeightW, kHeightH, bottom_grey);
		write_pgm(dir / "ceiling.pgm", kHeightW, kHeightH, ceiling_grey);
		write_pgm(dir / "small.pgm", 4, 3, ceiling_grey);
	}

	struct HeightCase
	{
		const char* name;
		const char* bottom;
		const char* ceiling;
		uint64_t start, end;
		float per_pixel, per_grey;
		float offset[3];
	};

	inline std::vector<HeightCase> height_cases()
	{
		return {
			{ "bottom", "bottom.pgm", "", 0, 255, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "bottom_range", "bottom.pgm", "", 17, 130, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "bottom_offset", "bottom.pgm", "", 0, 40, 0.25f, 0.5f, { -1.5f, 2.25f, 0.125f } },
			{ "bottom_ceiling", "bottom.pgm", "ceiling.pgm", 0, 255, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "bottom_ceiling_range", "bottom.pgm", "ceiling.pgm", 60, 200, 0.3f, 0.07f, { 1.0f, -2.0f, 3.0f } },
			{ "end_below_start", "bottom.pgm", "", 100, 99, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "single_level", "bottom.pgm", "ceiling.pgm", 128, 128, 1.0f, 1.0f, { 0.0f, 0.0f, 0.0f } },
			{ "no_maps", "", "", 0, 255, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "ceiling_only", "", "ceiling.pgm", 0, 255, 0.1f, 0.05f, { 0.0f, 0.0f, 0.0f } },
			{ "ceiling_only_range", "", "ceiling.pgm", 30, 90, 0.2f, 0.1f, { 1.0f, 2.0f, 3.0f } },
		};
	}

	/// The points of one call as text: count, hash of the bit patterns of all coordinates in order, and the first and last point.
	inline std::string height_line(const std::string& name, const std::vector<std::array<float, 3>>& points)
	{
		uint64_t h = 1469598103934665603ULL;
		for (const auto& p : points)
			for (const float c : p)
			{
				uint32_t bits;
				std::memcpy(&bits, &c, 4);
				h = (h ^ bits) * 1099511628211ULL;
			}
		char tail[200] = "";
		if (!points.empty())
			std::snprintf(tail, sizeof tail, " first=%.6f,%.6f,%.6f last=%.6f,%.6f,%.6f", points.front()[0], points.front()[1], points.front()[2], points.back()[0], points.back()[1], points.back()[2]);
		char hash[40];
		std::snprintf(hash, sizeof hash, " hash=%016llx", static_cast<unsigned long long>(h));
		return "height " + name + " count=" + std::to_string(points.size()) + hash + tail;
	}
}
