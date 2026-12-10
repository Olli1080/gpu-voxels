// Inputs and line formats of scenario 15 (DH robot, MetaPointCloud transformations, insertion of meta clouds, self collision check). Plain C++, shared by the CUDA
// dump (cuda_robot_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_robot.cpp). All maps and lists have the voxel side length 1.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "parity_inputs.h"

namespace gvl_parity
{
	using RobotPoint = std::array<float, 3>;
	using RobotCloud = std::vector<RobotPoint>;
	using RobotMatrix = std::array<float, 16>; ///< row major

	inline constexpr std::array<uint32_t, 3> kRobotDims{ 16, 16, 8 };
	inline constexpr float kRobotPi = 3.14159265358979323846f;

	inline float robot_uniform(Lcg& rng, float low, float high) { return low + (high - low) * static_cast<float>(rng.next() % 100000) / 100000.0f; }

	inline RobotCloud robot_random_cloud(uint64_t seed, int count, float extent)
	{
		Lcg rng(seed);
		RobotCloud cloud;
		for (int i = 0; i < count; ++i)
		{
			const float x = robot_uniform(rng, -extent, extent);
			const float y = robot_uniform(rng, -extent, extent);
			const float z = robot_uniform(rng, -extent, extent);
			cloud.push_back({ x, y, z });
		}
		return cloud;
	}

	/// T(t) * Rz(rz) * Rx(rx)
	inline RobotMatrix robot_matrix(float rx, float rz, float tx, float ty, float tz)
	{
		const float cx = std::cos(rx), sx = std::sin(rx), cz = std::cos(rz), sz = std::sin(rz);
		return { cz, -sz * cx, sz * sx, tx, sz, cz * cx, -cz * sx, ty, 0, sx, cx, tz, 0, 0, 0, 1 };
	}

	// ------------------------------------------------------------------ DH matrices
	struct DhInput
	{
		float d, theta, a, alpha, value;
		bool prismatic;
	};

	inline std::vector<DhInput> robot_dh_cases()
	{
		std::vector<DhInput> cases{ { 0, 0, 0, 0, 0, false }, { 1, kRobotPi / 2, 2, kRobotPi / 2, 0, false }, { 0.5f, 0.25f, 1.5f, -kRobotPi / 2, 0.75f, false },
			{ 0.5f, 0.25f, 1.5f, -kRobotPi / 2, 0.75f, true } };
		Lcg rng(400);
		for (int i = 0; i < 12; ++i)
		{
			DhInput c{};
			c.d = robot_uniform(rng, -2, 2);
			c.theta = robot_uniform(rng, -3, 3);
			c.a = robot_uniform(rng, -2, 2);
			c.alpha = robot_uniform(rng, -3, 3);
			c.value = robot_uniform(rng, -1.5f, 1.5f);
			c.prismatic = i % 3 == 2;
			cases.push_back(c);
		}
		return cases;
	}

	// ------------------------------------------------------------------ kinematic chain
	struct LinkInput
	{
		std::string name;
		DhInput dh;
		int points; ///< -1: the link has no cloud
	};

	/// The chain order differs from the alphabetical order of the names (CUDA stores the links in a std::map).
	inline std::vector<LinkInput> robot_links(int convention)
	{
		std::vector<LinkInput> links{ { "base", {}, 4 }, { "shoulder", {}, 5 }, { "elbow", {}, -1 }, { "wrist", {}, 3 }, { "hand", {}, 6 }, { "tool", {}, 2 } };
		Lcg rng(500 + convention);
		for (std::size_t i = 0; i < links.size(); ++i)
		{
			DhInput& dh = links[i].dh;
			dh.d = robot_uniform(rng, -1, 1);
			dh.theta = robot_uniform(rng, -3, 3);
			dh.a = robot_uniform(rng, -1, 1);
			dh.alpha = robot_uniform(rng, -3, 3);
			dh.value = i == 3 ? 0.25f : 0.0f;
			dh.prismatic = i == 2 || i == 4;
		}
		return links;
	}

	inline RobotCloud robot_link_cloud(const LinkInput& link, std::size_t index, int variant)
	{
		return robot_random_cloud(600 + 7 * index + variant, link.points, 0.5f);
	}

	/// A new cloud of the link "hand" (index 4) with more points than the old one.
	inline RobotCloud robot_resized_link_cloud() { return robot_random_cloud(660, 11, 0.5f); }

	inline std::vector<RobotMatrix> robot_base_matrices()
	{
		return { { 0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1 }, robot_matrix(0.7f, -0.4f, -0.5f, 0.25f, 1.5f) };
	}

	/// One step of the chain sequence, applied in this order: joint values, base transformation, new cloud of a link.
	struct RobotStep
	{
		std::string label;
		std::vector<std::pair<std::string, float>> values;
		int base = -1;      ///< index into robot_base_matrices()
		std::string update; ///< link whose cloud is replaced (variant 1)
	};

	inline std::vector<std::pair<std::string, float>> robot_all_joints(uint64_t seed)
	{
		Lcg rng(seed);
		std::vector<std::pair<std::string, float>> values;
		for (const char* name : { "base", "shoulder", "elbow", "wrist", "hand", "tool" })
			values.emplace_back(name, robot_uniform(rng, -2, 2));
		return values;
	}

	inline std::vector<RobotStep> robot_steps()
	{
		std::vector<RobotStep> steps;
		steps.push_back({ "initial", {}, -1, "" });
		auto all = robot_all_joints(701);
		all.emplace_back("unknown_joint", 1.0f);
		steps.push_back({ "all", all, -1, "" });
		steps.push_back({ "wrist", { { "wrist", -1.25f } }, -1, "" });
		steps.push_back({ "base", {}, 0, "" });
		steps.push_back({ "shoulder", { { "shoulder", 0.875f } }, -1, "" });
		steps.push_back({ "cloud", {}, -1, "hand" });
		steps.push_back({ "tool", { { "tool", 1.125f } }, -1, "" });
		steps.push_back({ "base_and_all", robot_all_joints(702), 1, "" });
		return steps;
	}

	// ------------------------------------------------------------------ MetaPointCloud transformations
	inline std::vector<RobotCloud> robot_transform_clouds()
	{
		return { robot_random_cloud(800, 5, 5), {}, robot_random_cloud(802, 7, 5), robot_random_cloud(803, 3, 5) };
	}

	inline std::vector<RobotMatrix> robot_transforms()
	{
		return { robot_matrix(0.3f, 1.1f, 1, -2, 0.5f), robot_matrix(-1.7f, 0.2f, -3, 0, 4), robot_matrix(2.4f, -2.9f, 0.25f, 0.5f, -1) };
	}

	// ------------------------------------------------------------------ clouds that are added or change their size
	/// 0, 1: the clouds at the start; 2: a bigger one
	inline RobotCloud robot_grow_cloud(int which)
	{
		const int y[] = { 1, 5, 3 }, count[] = { 3, 2, 4 };
		RobotCloud cloud;
		for (int x = 0; x < count[which]; ++x)
			cloud.push_back({ 1.5f + x + 4 * (which == 1), y[which] + 0.5f, which + 1.5f });
		return cloud;
	}

	inline RobotMatrix robot_grow_shift() { return { 1, 0, 0, 2, 0, 1, 0, 3, 0, 0, 1, 1, 0, 0, 0, 1 }; }

	// ------------------------------------------------------------------ insertion into maps and lists
	inline RobotPoint robot_centre(int x, int y, int z) { return { x + 0.5f, y + 0.5f, z + 0.5f }; }

	inline RobotCloud robot_block(int x0, int x1, int y0, int y1, int z0, int z1, int duplicate_every)
	{
		RobotCloud cloud;
		int n = 0;
		for (int z = z0; z <= z1; ++z)
			for (int y = y0; y <= y1; ++y)
				for (int x = x0; x <= x1; ++x)
				{
					cloud.push_back(robot_centre(x, y, z));
					if (duplicate_every && ++n % duplicate_every == 0)
						cloud.push_back(robot_centre(x, y, z));
				}
		return cloud;
	}

	/// Five sub clouds: two overlapping blocks, an empty one, random points (and some outside the map if `outside`), a block that touches only the random points.
	/// With `duplicates` a voxel can occur several times within one sub cloud.
	inline std::vector<RobotCloud> robot_insert_clouds(bool duplicates, bool outside)
	{
		std::vector<RobotCloud> clouds{ robot_block(2, 5, 2, 4, 1, 2, duplicates ? 3 : 0), robot_block(4, 7, 3, 5, 2, 3, duplicates ? 4 : 0), {}, {},
			robot_block(10, 11, 8, 9, 4, 5, 0) };
		Lcg rng(900);
		std::set<std::array<uint32_t, 3>> used;
		for (int i = 0; i < 90; ++i)
		{
			const uint32_t x = 1 + rng.next() % 12, y = 1 + rng.next() % 10, z = rng.next() % 6;
			if (!duplicates && !used.insert({ x, y, z }).second)
				continue;
			clouds[3].push_back(robot_centre(static_cast<int>(x), static_cast<int>(y), static_cast<int>(z)));
		}
		if (outside)
		{
			clouds[3].push_back(robot_centre(16, 0, 0));
			clouds[3].push_back(robot_centre(0, 16, 0));
			clouds[3].push_back(robot_centre(0, 0, 8));
			clouds[3].push_back({ -0.5f, 1.5f, 1.5f });
		}
		return clouds;
	}

	/// For the probabilistic map: no voxel occurs twice in the whole cloud. CUDA updates a probabilistic voxel without atomics, so its result is not
	/// reproducible if several points of one call share a voxel.
	inline std::vector<RobotCloud> robot_disjoint_clouds()
	{
		auto clouds = robot_insert_clouds(false, true);
		std::set<RobotPoint> used;
		for (RobotCloud& cloud : clouds)
		{
			RobotCloud kept;
			for (const RobotPoint& p : cloud)
				if (used.insert(p).second)
					kept.push_back(p);
			cloud = kept;
		}
		return clouds;
	}

	inline std::vector<uint8_t> robot_insert_meanings() { return { 11, 12, 13, 14, 15 }; }
	/// For the probabilistic map: the meaning decides the update (occupied, swept volume, unknown).
	inline std::vector<uint8_t> robot_prob_meanings() { return { 1, 200, 100, 0, 130 }; }

	struct SelfCase
	{
		std::string label;
		std::vector<uint8_t> meanings;             ///< empty: default
		std::vector<std::vector<int>> mask_bits;   ///< empty: default, otherwise the bits of each mask
		bool duplicates = true;
		bool prefill = false; ///< the map holds meaning 100 in a block before the check
		int calls = 1;
	};

	inline RobotCloud robot_prefill() { return robot_block(6, 10, 4, 8, 3, 4, 0); }

	inline std::vector<SelfCase> robot_self_cases()
	{
		std::vector<int> all;
		for (int b = 1; b < 256; ++b)
			all.push_back(b);
		std::vector<SelfCase> cases;
		cases.push_back({ "default", {}, {} });
		cases.push_back({ "default_twice", {}, {}, true, false, 2 });
		cases.push_back({ "prefilled", {}, {}, true, true });
		// cloud 1 collides only with cloud 0 (bit 4), cloud 3 never, clouds 0 and 4 with the swept volume bits of the others
		cases.push_back({ "custom_masks", {}, { { 5, 6, 7, 8 }, { 4 }, { 4 }, {}, { 4, 5, 7 } } });
		cases.push_back({ "custom_meanings_unique", { 20, 21, 22, 23, 24 }, {}, false });
		cases.push_back({ "custom_meanings_duplicates", { 20, 21, 22, 23, 24 }, {}, true });
		// the second call finds the own meanings of the first one
		cases.push_back({ "custom_meanings_twice", { 20, 21, 22, 23, 24 }, {}, false, false, 2 });
		// meanings that are the default meanings of OTHER sub clouds
		cases.push_back({ "swapped_meanings", { 5, 4, 6, 8, 7 }, {}, false });
		return cases;
	}

	// ------------------------------------------------------------------ the whole pipeline: robot -> transformed clouds -> bit map with self collision check
	/// Quarter turns and integer lengths: the transformed points stay at voxel centres.
	inline std::vector<LinkInput> robot_grid_links()
	{
		return { { "base", { 1, 0, 2, kRobotPi / 2, 0, false }, 6 }, { "shoulder", { 0, kRobotPi / 2, 3, 0, 0, false }, 6 },
			{ "elbow", { 0, 0, 2, -kRobotPi / 2, 0, true }, 6 }, { "wrist", { 1, -kRobotPi / 2, 2, 0, 0, false }, 6 } };
	}

	inline RobotCloud robot_grid_cloud()
	{
		return { { -2.5f, 0.5f, 0.5f }, { -1.5f, 0.5f, 0.5f }, { -0.5f, 0.5f, 0.5f }, { 0.5f, 0.5f, 0.5f }, { 0.5f, -0.5f, 0.5f }, { 0.5f, 0.5f, -0.5f } };
	}

	inline RobotMatrix robot_grid_base() { return { 1, 0, 0, 6, 0, 1, 0, 6, 0, 0, 1, 3, 0, 0, 0, 1 }; }

	inline std::vector<std::vector<std::pair<std::string, float>>> robot_grid_configurations()
	{
		return { {}, { { "shoulder", kRobotPi }, { "elbow", 1 } }, { { "base", kRobotPi }, { "wrist", kRobotPi / 2 }, { "elbow", -2 } },
			{ { "base", -kRobotPi / 2 }, { "shoulder", -kRobotPi / 2 } } };
	}

	// ------------------------------------------------------------------ line formats
	inline std::string robot_floats(const std::string& label, const float* values, std::size_t count)
	{
		std::string line = "robot " + label;
		for (std::size_t i = 0; i < count; ++i)
		{
			char buffer[32];
			std::snprintf(buffer, sizeof buffer, " %.5f", values[i]);
			line += buffer;
		}
		return line;
	}

	/// One voxel of a map or list: coordinates and its values (set bits, occupancy or count). The entries are printed in the given order.
	struct RobotVoxel
	{
		uint32_t x, y, z;
		std::vector<int> values;
	};

	inline std::string robot_voxels(const std::string& label, const std::vector<RobotVoxel>& voxels)
	{
		std::string line = "robot " + label + " n=" + std::to_string(voxels.size());
		for (const RobotVoxel& v : voxels)
		{
			line += " " + std::to_string(v.x) + "," + std::to_string(v.y) + "," + std::to_string(v.z) + ":";
			for (std::size_t i = 0; i < v.values.size(); ++i)
				line += (i ? "." : "") + std::to_string(v.values[i]);
		}
		return line;
	}
}
