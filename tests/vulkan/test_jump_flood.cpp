// DistanceVoxelMap::jump_flood and differences against a host model written from the CUDA kernel (the comparison with CUDA itself is in
// test_cuda_parity_jfa.cpp).
#include "vulkan_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gpu_voxels/vulkan/DistanceVoxelMap.h>

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	constexpr int kUninit = 1023;

	struct Obstacle { int x, y, z; };
	Obstacle unpack(uint32_t w) { return { static_cast<int>(w & 1023u), static_cast<int>((w >> 10) & 1023u), static_cast<int>(w >> 20) }; }

	int squared(uint32_t word, int px, int py, int pz)
	{
		const Obstacle o = unpack(word);
		if (px == kUninit || py == kUninit || pz == kUninit || o.x == kUninit || o.y == kUninit || o.z == kUninit)
			return INT32_MAX;
		return (px - o.x) * (px - o.x) + (py - o.y) * (py - o.y) + (pz - o.z) * (pz - o.z);
	}

	/// kernelJumpFlood3D with the buffer swapping of DistanceVoxelMap::jumpFlood3D
	std::vector<uint32_t> model_jump_flood(std::vector<uint32_t> map, int dx, int dy, int dz)
	{
		const auto index = [&](int x, int y, int z) { return (static_cast<std::size_t>(z) * dy + y) * dx + x; };
		for (int step = (std::max({ dx, dy, dz }) + 1) / 2; step > 0; step /= 2)
		{
			std::vector<uint32_t> out(map.size());
			for (int z = 0; z < dz; ++z)
				for (int y = 0; y < dy; ++y)
					for (int x = 0; x < dx; ++x)
					{
						uint32_t best = map[index(x, y, z)];
						if (squared(best, x, y, z) == 0)
						{
							out[index(x, y, z)] = best;
							continue;
						}
						for (int sx = -step; sx <= step; sx += step)
							for (int sy = -step; sy <= step; sy += step)
								for (int sz = -step; sz <= step; sz += step)
								{
									const int nx = x + sx, ny = y + sy, nz = z + sz;
									if (nx < 0 || nx >= dx || ny < 0 || ny >= dy || nz < 0 || nz >= dz || (sx == 0 && sy == 0 && sz == 0))
										continue;
									const int current = squared(best, x, y, z);
									if (current == 0)
										continue;
									const uint32_t candidate = map[index(nx, ny, nz)];
									const Obstacle o = unpack(candidate);
									const int d = (x - o.x) * (x - o.x) + (y - o.y) * (y - o.y) + (z - o.z) * (z - o.z);
									if (o.x != kUninit && o.y != kUninit && o.z != kUninit && d < current)
										best = candidate;
								}
						out[index(x, y, z)] = best;
					}
			map = std::move(out);
		}
		return map;
	}
}

// Random maps with random content (obstacles, results of earlier runs, uninitialised voxels, obstacles that are not the voxel itself)
TEST_F(VulkanTest, JumpFloodMatchesTheHostModel)
{
	std::mt19937 rng(77);
	for (int trial = 0; trial < 40; ++trial)
	{
		const int dx = 2 * (1 + static_cast<int>(rng() % 10)), dy = 2 * (1 + static_cast<int>(rng() % 10)), dz = 1 + static_cast<int>(rng() % 12);
		DistanceVoxelMap map(ctx(), { static_cast<uint32_t>(dx), static_cast<uint32_t>(dy), static_cast<uint32_t>(dz) }, 1.0f);
		std::vector<uint32_t> words(static_cast<std::size_t>(dx) * dy * dz, DistanceVoxelMap::uninitialised_word());
		const int mode = trial % 4; // 0: only own-position obstacles, 1: also arbitrary valid obstacles, 2: also partly uninitialised coordinates,
		                            // 3: nothing but partly uninitialised obstacles (a neighbourhood without any valid obstacle)
		for (std::size_t i = 0; i < words.size(); ++i)
		{
			const uint32_t r = rng() % 100;
			if (mode == 3)
			{
				if (r < 8)
				{
					Coord3ui c{ rng() % dx, rng() % dy, rng() % dz };
					(rng() % 3 == 0 ? c.x : rng() % 2 ? c.y : c.z) = 1023u;
					words[i] = DistanceVoxelMap::pack(c);
				}
			}
			else if (r < 6)
				words[i] = DistanceVoxelMap::pack({ static_cast<uint32_t>(i % dx), static_cast<uint32_t>((i / dx) % dy), static_cast<uint32_t>(i / (static_cast<std::size_t>(dx) * dy)) });
			else if (mode >= 1 && r < 30)
				words[i] = DistanceVoxelMap::pack({ rng() % dx, rng() % dy, rng() % dz });
			else if (mode == 2 && r < 40)
			{
				Coord3ui c{ rng() % dx, rng() % dy, rng() % dz };
				(rng() % 3 == 0 ? c.x : rng() % 2 ? c.y : c.z) = 1023u; // one coordinate "uninitialised"
				words[i] = DistanceVoxelMap::pack(c);
			}
		}
		map.upload_words(words);
		map.jump_flood();
		const auto expected = model_jump_flood(words, dx, dy, dz);
		ASSERT_EQ(map.download_words(), expected) << "trial " << trial << " dims " << dx << " " << dy << " " << dz;
	}
}

TEST_F(VulkanTest, JumpFloodNeedsEvenXAndY)
{
	for (const Dim3ui dims : { Dim3ui{ 3, 4, 4 }, Dim3ui{ 4, 3, 4 }, Dim3ui{ 5, 5, 2 } })
	{
		DistanceVoxelMap map(ctx(), dims, 1.0f);
		const std::vector<Point3f> obstacle{ { 0.5f, 0.5f, 0.5f } };
		map.insert_point_cloud(obstacle);
		const auto before = map.download_words();
		EXPECT_THROW(map.jump_flood(), VulkanError);
		EXPECT_EQ(map.download_words(), before);
	}
	DistanceVoxelMap odd_z(ctx(), { 4, 4, 3 }, 1.0f);
	EXPECT_NO_THROW(odd_z.jump_flood());
}

// a voxel pair counts as the largest difference as soon as ONE coordinate of ONE of the obstacles is 1023
TEST_F(VulkanTest, DifferencesTreatEveryUninitialisedCoordinateAsMaximum)
{
	DistanceVoxelMap a(ctx(), { 2, 2, 1 }, 1.0f), b(ctx(), { 2, 2, 1 }, 1.0f);
	const std::vector<uint32_t> good(4, DistanceVoxelMap::pack({ 0, 0, 0 }));
	for (int side = 0; side < 2; ++side)
		for (int axis = 0; axis < 3; ++axis)
		{
			Coord3ui c{ 1, 1, 0 };
			(axis == 0 ? c.x : axis == 1 ? c.y : c.z) = 1023;
			std::vector<uint32_t> bad = good;
			bad[3] = DistanceVoxelMap::pack(c);
			a.upload_words(side == 0 ? bad : good);
			b.upload_words(side == 0 ? good : bad);
			const auto d = a.differences(b);
			EXPECT_EQ(d.count, 1u) << "side " << side << " axis " << axis;
			EXPECT_EQ(d.max_error, 2147483647.0) << "side " << side << " axis " << axis;
		}
}

// differences(): by hand
TEST_F(VulkanTest, DifferencesByHand)
{
	DistanceVoxelMap a(ctx(), { 4, 4, 1 }, 1.0f), b(ctx(), { 4, 4, 1 }, 1.0f);
	a.insert_point_cloud(std::vector<Point3f>{ { 0.5f, 0.5f, 0.5f } });
	b.insert_point_cloud(std::vector<Point3f>{ { 3.5f, 0.5f, 0.5f } });
	// nothing computed yet: only the obstacle voxels hold an obstacle, every other pair has an uninitialised side
	auto d = a.differences(b);
	EXPECT_EQ(d.count, 16u);
	EXPECT_EQ(d.max_error, 2147483647.0);
	a.compute_distances();
	b.compute_distances();
	d = a.differences(b);
	double sum = 0, largest = 0;
	uint32_t count = 0;
	for (int y = 0; y < 4; ++y)
		for (int x = 0; x < 4; ++x)
		{
			const double da = std::sqrt(static_cast<double>(x * x + y * y)), db = std::sqrt(static_cast<double>((x - 3) * (x - 3) + y * y));
			const double diff = std::fabs(da - db);
			sum += diff;
			largest = std::max(largest, diff);
			count += diff != 0 ? 1 : 0;
		}
	EXPECT_NEAR(d.sum, sum, 1e-12);
	EXPECT_EQ(d.count, count);
	EXPECT_EQ(d.max_error, largest);
	EXPECT_EQ(b.differences(a).count, count);
	EXPECT_NEAR(b.differences(a).sum, sum, 1e-12);
	const auto self = a.differences(a);
	EXPECT_EQ(self.count, 0u);
	EXPECT_EQ(self.sum, 0.0);
	// an uninitialised map against a computed one: every voxel differs by the largest distance
	DistanceVoxelMap empty(ctx(), { 4, 4, 1 }, 1.0f);
	const auto e = empty.differences(a);
	EXPECT_EQ(e.count, 16u);
	EXPECT_EQ(e.sum, 16.0 * 2147483647.0);
	// other dimensions
	DistanceVoxelMap other(ctx(), { 4, 4, 2 }, 1.0f);
	EXPECT_THROW((void)a.differences(other), VulkanError);
}
