// Inputs shared by the CUDA dump (cuda_cloud_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_cloud.cpp), 2026-12-17:
// host operations of PointCloud (scale, transform) and the names of a MetaPointCloud. Plain C++ (no CUDA, no Vulkan).
#ifndef GVL_PARITY_CLOUD_INPUTS_H_INCLUDED
#define GVL_PARITY_CLOUD_INPUTS_H_INCLUDED

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "parity_small_inputs.h"

namespace gvl_parity
{
	using Pt = std::array<float, 3>;

	struct CloudCase
	{
		std::string name;
		std::vector<Pt> points;
	};

	/// Points that are not exactly representable in a few float steps, so that a different order of additions shows.
	inline std::vector<Pt> lcg_points(uint32_t seed, int n, float scale)
	{
		std::vector<Pt> out;
		uint32_t s = seed;
		const auto next = [&s]() {
			s = s * 1664525u + 1013904223u;
			return static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) / static_cast<float>(1 << 23);
		};
		for (int i = 0; i < n; ++i)
		{
			const float x = next() * scale, y = next() * scale, z = next() * scale;
			out.push_back({ x, y, z });
		}
		return out;
	}

	inline std::vector<CloudCase> cloud_ops_clouds()
	{
		return { { "random", lcg_points(7u, 61, 3.7f) },
			{ "wide", lcg_points(99u, 29, 4000.5f) },
			{ "empty", {} },
			{ "single", { { 0.1f, -0.2f, 0.3f } } },
			{ "special", { { 0.0f, -0.0f, 0.0f }, { 1e-30f, -1e-30f, 1e30f }, { 3.0e38f, -3.0e38f, 1.0f }, { 1.0f, 1.0f, 1.0f } } } };
	}

	struct MatrixCase
	{
		std::string name;
		std::array<float, 16> m; // row-major
	};

	inline std::vector<MatrixCase> cloud_ops_matrices()
	{
		return { { "identity", { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } },
			{ "translation", { 1, 0, 0, 0.3f, 0, 1, 0, -1.7f, 0, 0, 1, 2.9f, 0, 0, 0, 1 } },
			{ "rotation_z_30", { 0.8660254f, -0.5f, 0, 0, 0.5f, 0.8660254f, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } },
			{ "general", { 0.36f, 0.48f, -0.8f, 0.17f, -0.8f, 0.6f, 0.0f, -2.31f, 0.48f, 0.64f, 0.6f, 0.77f, 0, 0, 0, 1 } },
			{ "skew_scale", { 1.1f, 0.13f, -0.27f, 5.1f, 0.31f, 0.7f, 0.19f, -3.3f, -0.41f, 0.23f, 2.3f, 0.07f, 0, 0, 0, 1 } },
			{ "last_row_set", { 0.9f, 0.1f, 0.2f, 0.5f, -0.3f, 1.2f, 0.4f, 0.6f, 0.7f, -0.5f, 0.8f, 0.9f, 0.1f, 0.2f, 0.3f, 2.0f } },
			{ "zero", { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } } };
	}

	struct ScaleCase
	{
		std::string name;
		Pt s;
	};
	inline std::vector<ScaleCase> cloud_ops_scalings()
	{
		return { { "one", { 1, 1, 1 } }, { "mixed", { 2.0f, 0.5f, -3.0f } }, { "zero", { 0, 0, 0 } }, { "odd", { 0.1f, 0.7f, 1.3f } }, { "huge", { 1e20f, 1e-20f, 3e10f } } };
	}

	inline std::string pcops_line(const std::string& what, std::size_t n, const std::vector<Pt>& points)
	{
		std::vector<uint32_t> words;
		for (const Pt& p : points)
			for (float v : p)
				words.push_back(float_bits(v));
		char text[240];
		std::snprintf(text, sizeof text, "pcops %s n=%zu hash=%016llx", what.c_str(), n, static_cast<unsigned long long>(hash_words(words)));
		return text;
	}

	// ---- names of a MetaPointCloud ----

	/// Points on a grid of 1/64 (exactly representable, so the text of a file reads back identically in CUDA and in Vulkan).
	inline std::vector<Pt> grid_points(int index, int n)
	{
		std::vector<Pt> out;
		for (int i = 0; i < n; ++i)
			out.push_back({ static_cast<float>(index * 7 + i) / 64.0f, static_cast<float>((i * 5) % 11 - 3) / 64.0f, static_cast<float>(index + 2 * i) / 8.0f });
		return out;
	}

	inline void write_xyz(const std::filesystem::path& file, const std::vector<Pt>& points)
	{
		std::ofstream out(file);
		for (const Pt& p : points)
		{
			char text[120];
			std::snprintf(text, sizeof text, "%.6f %.6f %.6f\n", static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2]));
			out << text;
		}
	}

	inline std::string join_sizes(const std::vector<uint32_t>& sizes)
	{
		std::string s = "[";
		for (std::size_t i = 0; i < sizes.size(); ++i)
			s += (i ? "," : "") + std::to_string(sizes[i]);
		return s + "]";
	}

	/// One state line: sizes, names (index:name, ascending), hash of all points.
	inline std::string mpc_line(const std::string& label, const std::vector<uint32_t>& sizes, const std::vector<std::pair<unsigned, std::string>>& names, const std::vector<Pt>& points)
	{
		std::string n = "{";
		for (std::size_t i = 0; i < names.size(); ++i)
			n += (i ? "," : "") + std::to_string(names[i].first) + ":" + names[i].second;
		n += "}";
		std::vector<uint32_t> words;
		for (const Pt& p : points)
			for (float v : p)
				words.push_back(float_bits(v));
		char text[400];
		std::snprintf(text, sizeof text, "mpc %s sizes=%s names=%s pts=%016llx", label.c_str(), join_sizes(sizes).c_str(), n.c_str(), static_cast<unsigned long long>(hash_words(words)));
		return text;
	}

	/// "found:<n>" or "none" for a lookup of a name (getCloudNumber)
	inline std::string number_text(bool found, unsigned number)
	{
		return found ? "found:" + std::to_string(number) : "none";
	}
}

#endif
