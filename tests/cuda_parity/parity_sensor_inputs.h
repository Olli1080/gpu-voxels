// Inputs and line formats of scenario 11 (CUDA GvlNTreeProb / GvlNTreeDet against the Vulkan Octree): the probabilistic tree and the point cloud insert with free
// space. Plain C++, shared by the CUDA dump (cuda_sensor_dump.cu) and the Vulkan test (tests/vulkan/test_cuda_parity_sensor.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "parity_octree_inputs.h"

namespace gvl_parity
{
	/// The voxels that are looked up after every step: all voxels of [0, kFindDim)^3 (x fastest).
	inline constexpr int kFindDim = 48;

	/// What a lookup returns.
	struct Found
	{
		uint32_t level;
		uint32_t status;
		int occupancy; ///< probabilistic tree only, 0 for the deterministic one
	};

	/// One cloud with its sensor pose: the points are in sensor coordinates, world = rotation * p + translation, `quarter_turns` rotates around z by 90 degrees
	/// steps (exact in float). Every world point is a voxel centre (translation .5, points whole numbers), so that rounding plays no role.
	struct SensorCloud
	{
		std::array<float, 3> translation;
		int quarter_turns;
		std::vector<std::array<float, 3>> points;
		uint32_t free_scale = 0;   ///< 0: the scale of the case
		uint32_t object_scale = 0; ///< 0: the scale of the case
	};

	struct SensorCase
	{
		const char* name;
		uint32_t free_scale;   ///< side of a free space cell in voxels (CUDA free_space_resolution / 1000)
		uint32_t object_scale; ///< the same for the object voxels
		std::vector<SensorCloud> clouds; ///< inserted one after the other into the same tree
	};

	/// The rotation of a cloud as a row major 4 x 4 matrix.
	inline std::array<float, 16> pose_matrix(const SensorCloud& cloud)
	{
		static const float cosines[4] = { 1, 0, -1, 0 };
		static const float sines[4] = { 0, 1, 0, -1 };
		const float c = cosines[cloud.quarter_turns & 3], s = sines[cloud.quarter_turns & 3];
		return { c, -s, 0, cloud.translation[0], s, c, 0, cloud.translation[1], 0, 0, 1, cloud.translation[2], 0, 0, 0, 1 };
	}

	/// `count` random points with whole coordinates in [-range, range] per axis, not the origin itself.
	inline std::vector<std::array<float, 3>> random_rays(uint64_t seed, int count, int range)
	{
		Lcg rng(seed);
		std::vector<std::array<float, 3>> points;
		while (static_cast<int>(points.size()) < count)
		{
			const int x = static_cast<int>(rng.next() % static_cast<uint32_t>(2 * range + 1)) - range;
			const int y = static_cast<int>(rng.next() % static_cast<uint32_t>(2 * range + 1)) - range;
			const int z = static_cast<int>(rng.next() % static_cast<uint32_t>(2 * range + 1)) - range;
			if (x != 0 || y != 0 || z != 0)
				points.push_back({ static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) });
		}
		return points;
	}

	inline std::vector<SensorCase> sensor_cases()
	{
		const std::array<float, 3> centre{ 20.5f, 20.5f, 20.5f };
		const SensorCloud one{ centre, 0, { { 10, 3, -5 } } };
		const SensorCloud few{ centre, 0, { { 14, 0, 0 }, { -14, 0, 0 }, { 0, 14, 0 }, { 0, 0, -14 }, { 9, 9, 9 } } };
		const SensorCloud cloud{ centre, 0, random_rays(121, 200, 15) };
		const SensorCloud turned{ { 24.5f, 18.5f, 22.5f }, 1, random_rays(122, 150, 12) };
		SensorCloud repeated{ centre, 0, {} };
		for (int i = 0; i < 3; ++i)
			repeated.points.push_back({ 8, 8, 0 }); // one voxel hit three times: the occupancy of the object voxel clamps
		repeated.points.push_back({ -8, 2, 6 });
		SensorCloud coarse{ turned.translation, 0, random_rays(123, 6, 12) }; // few rays: with many, CUDA's lost hits change what it packs from run to run
		coarse.free_scale = 4;
		coarse.object_scale = 4; // cubes of 4^3 voxels over the fine structure of the first cloud: here a soft and a hard insert differ
		return {
			{ "one_ray", 1, 1, { one } },
			{ "few_rays", 1, 1, { few } },
			{ "repeated", 1, 1, { repeated } },
			{ "cloud", 1, 1, { cloud } },
			{ "cloud_free4", 4, 1, { cloud } },
			{ "cloud_free2_object2", 2, 2, { cloud } },
			{ "two_poses", 1, 1, { cloud, turned } },
			{ "fine_then_coarse", 1, 1, { cloud, coarse } },
		};
	}

	/// Scenario 11d: one insert with more rays than CUDA's ray cast kernel has threads (2688 x 128 = 344064), so that a thread casts more than one ray (K49).
	/// A solid block of kLargeBlock^3 voxels at the origin gives the many rays; three far points have higher Morton codes, so their rays come last. Their way to the
	/// sensor is crossed by no other ray: the voxels of large_cloud_probes() are free exactly if those rays end at the sensor.
	inline constexpr int kLargeBlock = 71;
	inline constexpr std::array<int, 3> kLargeSensor{ 20, 200, 20 };
	inline constexpr std::array<std::array<int, 3>, 3> kLargeFar{ { { 200, 200, 20 }, { 20, 200, 200 }, { 200, 200, 200 } } };

	inline SensorCloud large_cloud()
	{
		SensorCloud cloud{ { kLargeSensor[0] + .5f, kLargeSensor[1] + .5f, kLargeSensor[2] + .5f }, 0, {} };
		const auto add = [&](int x, int y, int z) {
			cloud.points.push_back({ static_cast<float>(x - kLargeSensor[0]), static_cast<float>(y - kLargeSensor[1]), static_cast<float>(z - kLargeSensor[2]) });
		};
		for (int z = 0; z < kLargeBlock; ++z)
			for (int y = 0; y < kLargeBlock; ++y)
				for (int x = 0; x < kLargeBlock; ++x)
					add(x, y, z);
		for (const auto& p : kLargeFar)
			add(p[0], p[1], p[2]);
		return cloud;
	}

	/// A quarter, half and three quarters of the way from the sensor to every far point, and the far point itself (an object voxel).
	inline std::vector<std::array<int, 3>> large_cloud_probes()
	{
		std::vector<std::array<int, 3>> probes;
		for (const auto& p : kLargeFar)
			for (int quarter = 1; quarter <= 4; ++quarter)
				probes.push_back({ kLargeSensor[0] + (p[0] - kLargeSensor[0]) * quarter / 4, kLargeSensor[1] + (p[1] - kLargeSensor[1]) * quarter / 4,
					kLargeSensor[2] + (p[2] - kLargeSensor[2]) * quarter / 4 });
		return probes;
	}

	/// One probed voxel as text; STATIC_MAP / DYNAMIC_MAP are left out of the status. `kind` is "det" or "prob".
	inline std::string probe_line(const char* kind, const std::array<int, 3>& voxel, const Found& found)
	{
		char text[128];
		std::snprintf(text, sizeof text, "octprobe large_%s voxel=%d,%d,%d level=%u base=%u occ=%d", kind, voxel[0], voxel[1], voxel[2], found.level,
			found.status & 0x3fu, found.occupancy);
		return text;
	}

	/// Every third voxel per axis of a box around the whole large cloud (x fastest).
	inline std::vector<std::array<int, 3>> large_cloud_lattice()
	{
		std::vector<std::array<int, 3>> voxels;
		for (int z = 0; z < 208; z += 3)
			for (int y = 0; y < 208; y += 3)
				for (int x = 0; x < 208; x += 3)
					voxels.push_back({ x, y, z });
		return voxels;
	}

	/// The lookups of the lattice voxels as text. `unknown` (how many) and `known` (which ones) do not depend on how many hits a voxel received. `free`, `occupied`
	/// and `values` do in the probabilistic tree, where CUDA loses hits at random. The deterministic tree says it in the status bits, the probabilistic one in the
	/// occupancy (-128: unknown).
	inline std::string class_line(const char* kind, const std::vector<Found>& found)
	{
		const bool probabilistic = std::string(kind) == "prob";
		uint64_t known = 1469598103934665603ULL, values = known;
		const auto mix = [](uint64_t& h, uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
		uint32_t counts[3] = {};
		for (const Found& f : found)
		{
			const int c = probabilistic ? (f.occupancy == -128 ? 0 : f.occupancy > 0 ? 2 : 1) : ((f.status & 4) ? 2 : (f.status & 1) ? 1 : 0);
			++counts[c];
			mix(known, c != 0);
			mix(values, probabilistic ? static_cast<uint64_t>(f.occupancy + 128) : static_cast<uint64_t>(c));
		}
		char text[200];
		std::snprintf(text, sizeof text, "octclass large_%s unknown=%u known=%016llx free=%u occupied=%u values=%016llx", kind, counts[0],
			static_cast<unsigned long long>(known), counts[1], counts[2], static_cast<unsigned long long>(values));
		return text;
	}

	/// The lookups of all voxels of the find box as text: how many stop at each level, hashes of level / status / occupancy, and a histogram of the occupancy.
	inline std::string find_line(const std::string& label, const std::vector<Found>& found)
	{
		uint64_t level_hash = 1469598103934665603ULL, status_hash = level_hash, occupancy_hash = level_hash, base_hash = level_hash;
		const auto mix = [](uint64_t& h, uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
		uint32_t levels[16] = {};
		uint32_t histogram[256] = {};
		uint32_t statuses[256] = {};
		for (const Found& f : found)
		{
			mix(level_hash, f.level);
			mix(status_hash, f.status);
			mix(base_hash, f.status & 0x3f); // without STATIC_MAP / DYNAMIC_MAP
			mix(occupancy_hash, static_cast<uint64_t>(f.occupancy + 128));
			if (f.level < 16)
				++levels[f.level];
			++histogram[(f.occupancy + 128) & 255];
			++statuses[f.status & 255];
		}
		std::string text = "octfind " + label + " levels=";
		for (int l = 0; l < 16; ++l)
			if (levels[l])
				text += std::to_string(l) + ":" + std::to_string(levels[l]) + ",";
		char hashes[128];
		std::snprintf(hashes, sizeof hashes, " level=%016llx base=%016llx status=%016llx occ=%016llx", static_cast<unsigned long long>(level_hash),
			static_cast<unsigned long long>(base_hash), static_cast<unsigned long long>(status_hash), static_cast<unsigned long long>(occupancy_hash));
		text += hashes;
		text += " st=";
		for (int v = 0; v < 256; ++v)
			if (statuses[v])
				text += std::to_string(v) + ":" + std::to_string(statuses[v]) + ",";
		text += " values=";
		for (int v = 0; v < 256; ++v)
			if (histogram[v])
				text += std::to_string(v - 128) + ":" + std::to_string(histogram[v]) + ",";
		return text;
	}
}
