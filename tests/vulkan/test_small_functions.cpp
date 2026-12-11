// The small functions added on 2026-12-11 against independent host models: centre of mass (voxel side lengths other than 1, the box bounds, sums beyond 32 bits,
// where CUDA wraps), clear_bits, bit map erosion, the geometry generators (input checks) and the distance map converter. The comparison with CUDA is in
// test_cuda_parity_small.cpp.
#include "vulkan_fixture.h"

#include <cmath>
#include <limits>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GeometryGeneration.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	struct Sums
	{
		uint64_t count = 0, x = 0, y = 0, z = 0;
	};

	/// The centre of mass of the occupied voxels in the box, computed on the host the way CUDA does it (float sums scaled by the side, divided by the count).
	std::optional<Point3f> model(const std::vector<Coord3ui>& occupied, Coord3ui lower, Coord3ui upper, float side)
	{
		Sums s;
		for (const Coord3ui& c : occupied)
			if (c.x >= lower.x && c.y >= lower.y && c.z >= lower.z && c.x < upper.x && c.y < upper.y && c.z < upper.z)
			{
				++s.count;
				s.x += c.x;
				s.y += c.y;
				s.z += c.z;
			}
		if (s.count == 0)
			return std::nullopt;
		const auto axis = [&](uint64_t sum) { return (static_cast<float>(sum) * side) / static_cast<float>(s.count); };
		return Point3f{ axis(s.x), axis(s.y), axis(s.z) };
	}

	void expect_same(const std::optional<Point3f>& actual, const std::optional<Point3f>& expected)
	{
		ASSERT_EQ(actual.has_value(), expected.has_value());
		if (expected)
		{
			EXPECT_EQ(actual->x, expected->x);
			EXPECT_EQ(actual->y, expected->y);
			EXPECT_EQ(actual->z, expected->z);
		}
	}
}

TEST_F(VulkanTest, CenterOfMassSideLengthsAndBounds)
{
	const Dim3ui dims{ 12, 9, 7 };
	for (const float side : { 1.0f, 0.25f, 0.1f, 0.0123f })
	{
		BitVoxelMap bit(ctx(), dims, side);
		ProbVoxelMap prob(ctx(), dims, side);
		BitVoxelList list(ctx(), dims, side);
		std::vector<Coord3ui> occupied;
		for (uint32_t i = 0; i < 90; ++i)
			occupied.push_back({ (i * 7) % dims.x, (i * 5 + 1) % dims.y, (i * 3 + 2) % dims.z });
		bit.insert_coordinate_list(occupied, 5);
		prob.insert_coordinate_list(occupied, 200); // occupied update: the voxels become >= 0
		list.insert_coordinate_list(occupied, 5);
		for (const auto& [lower, upper] : std::vector<std::pair<Coord3ui, Coord3ui>>{ { { 0, 0, 0 }, { 12, 9, 7 } }, { { 2, 1, 1 }, { 9, 6, 5 } }, { { 0, 0, 0 }, { 99, 99, 99 } },
			{ { 5, 5, 5 }, { 6, 6, 6 } }, { { 11, 8, 6 }, { 12, 9, 7 } }, { { 3, 3, 3 }, { 3, 9, 7 } }, { { 8, 0, 0 }, { 2, 9, 7 } } })
		{
			// the list holds every coordinate once (entries at the same voxel merge), the model works on the distinct voxels
			std::vector<Coord3ui> distinct = list.download_coordinates();
			expect_same(bit.center_of_mass(lower, upper), model(distinct, lower, upper, side));
			expect_same(prob.center_of_mass(lower, upper), model(distinct, lower, upper, side));
			expect_same(list.center_of_mass(lower, upper), model(distinct, lower, upper, side));
		}
		expect_same(bit.center_of_mass(), model(list.download_coordinates(), { 0, 0, 0 }, { dims.x, dims.y, dims.z }, side));
	}
}

TEST_F(VulkanTest, CenterOfMassOfAnEmptyMapAndOfUnknownVoxels)
{
	const Dim3ui dims{ 8, 8, 8 };
	BitVoxelMap bit(ctx(), dims, 1.0f);
	ProbVoxelMap prob(ctx(), dims, 1.0f);
	BitVoxelList list(ctx(), dims, 1.0f);
	EXPECT_FALSE(bit.center_of_mass().has_value());
	EXPECT_FALSE(prob.center_of_mass().has_value()); // all voxels unknown (-128)
	EXPECT_FALSE(list.center_of_mass().has_value());
	bit.insert_coordinate_list(std::vector<Coord3ui>{ { 3, 4, 5 } }, 0); // only the FREE bit: not occupied
	EXPECT_FALSE(bit.center_of_mass().has_value());
	bit.insert_coordinate_list(std::vector<Coord3ui>{ { 3, 4, 5 } }, 1);
	const auto c = bit.center_of_mass();
	ASSERT_TRUE(c.has_value());
	EXPECT_EQ(c->x, 3.0f);
	EXPECT_EQ(c->y, 4.0f);
	EXPECT_EQ(c->z, 5.0f);
	EXPECT_FALSE(bit.center_of_mass({ 4, 4, 5 }, { 8, 8, 8 }).has_value());
	EXPECT_FALSE(bit.center_of_mass({ 0, 0, 0 }, { 3, 8, 8 }).has_value()); // the upper bound is exclusive
}

// CUDA sums the coordinates in 32 bits: this map has a coordinate sum of 5.2e9 and the result there is wrong; here the sum has 64 bits
TEST_F(VulkanTest, CenterOfMassSumsBeyond32Bits)
{
	constexpr uint32_t n = 320;
	ProbVoxelMap prob(ctx(), Dim3ui{ n, n, n }, 0.5f);
	prob.upload_occupancy(std::vector<int8_t>(static_cast<std::size_t>(n) * n * n, 0)); // 0 is occupied for isOccupied(0.0f)
	const auto c = prob.center_of_mass();
	ASSERT_TRUE(c.has_value());
	const uint64_t sum = static_cast<uint64_t>(n) * n * (static_cast<uint64_t>(n) * (n - 1) / 2);
	ASSERT_GT(sum, uint64_t{ 1 } << 32);
	const float expected = (static_cast<float>(sum) * 0.5f) / static_cast<float>(static_cast<uint64_t>(n) * n * n);
	EXPECT_EQ(c->x, expected);
	EXPECT_EQ(c->y, expected);
	EXPECT_EQ(c->z, expected);
	EXPECT_NEAR(c->x, 0.5f * (n - 1) / 2.0f, 1e-3f); // the mean coordinate of a full cube
	// a box that holds a quarter of the map
	const auto part = prob.center_of_mass({ 0, 0, 0 }, { n / 2, n / 2, n });
	ASSERT_TRUE(part.has_value());
	EXPECT_NEAR(part->x, 0.5f * (n / 2 - 1) / 2.0f, 1e-3f);
	EXPECT_NEAR(part->z, 0.5f * (n - 1) / 2.0f, 1e-3f);
}

TEST_F(VulkanTest, ClearBitsKeepsTheOtherBits)
{
	BitVoxelMap map(ctx(), Dim3ui{ 4, 4, 4 }, 1.0f);
	map.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 }, { 2, 2, 2 } }, 5);
	map.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, 77);
	map.insert_coordinate_list(std::vector<Coord3ui>{ { 3, 0, 0 } }, 255);
	BitVector256 mask{};
	mask[5 / 32] |= 1u << (5 % 32);
	mask[255 / 32] |= 1u << (255 % 32);
	map.clear_bits(mask);
	const auto words = map.download_words();
	const auto bit = [&](uint64_t voxel, int b) { return ((words[voxel * 8 + b / 32] >> (b % 32)) & 1u) != 0; };
	const auto voxel = [](uint32_t x, uint32_t y, uint32_t z) { return BitVoxelMap::voxel_index(Dim3ui{ 4, 4, 4 }, { x, y, z }); };
	EXPECT_FALSE(bit(voxel(1, 1, 1), 5));
	EXPECT_TRUE(bit(voxel(1, 1, 1), 77));
	EXPECT_FALSE(bit(voxel(2, 2, 2), 5));
	EXPECT_FALSE(bit(voxel(3, 0, 0), 255));
	map.clear_bit(77);
	EXPECT_FALSE(map.download_words()[voxel(1, 1, 1) * 8 + 77 / 32] & (1u << (77 % 32)));
}

TEST_F(VulkanTest, BitMapErosionRules)
{
	// a 3x3x3 block in a 5x5x5 map: the centre has 26 occupied neighbours, a face centre 17, an edge 11, a corner 7 (of 26 / 17 / 11 / 7 inside the block)
	BitVoxelMap src(ctx(), Dim3ui{ 5, 5, 5 }, 1.0f), dst(ctx(), Dim3ui{ 5, 5, 5 }, 1.0f);
	std::vector<Coord3ui> block;
	for (uint32_t z = 1; z < 4; ++z)
		for (uint32_t y = 1; y < 4; ++y)
			for (uint32_t x = 1; x < 4; ++x)
				block.push_back({ x, y, z });
	src.insert_coordinate_list(block, 9);
	const auto kept = [&](float threshold)
	{
		src.erode_into(dst, threshold);
		const auto words = dst.download_words();
		uint32_t n = 0;
		for (std::size_t v = 0; v < words.size() / 8; ++v)
			n += (words[v * 8 + 9 / 32] >> (9 % 32)) & 1u;
		return n;
	};
	EXPECT_EQ(kept(0.0f), 27u); // erodes nothing
	EXPECT_EQ(kept(1.0f), 1u);  // only the centre has all neighbours occupied
	src.erode_lonely_into(dst);
	uint32_t lonely = 0;
	for (const uint32_t w : dst.download_words())
		lonely += w != 0 ? 1 : 0;
	EXPECT_EQ(lonely, 27u); // every voxel of the block has a neighbour
	// a 1x1x1 map: the voxel has no neighbours, CUDA computes 0 / 0 and keeps it
	BitVoxelMap one(ctx(), Dim3ui{ 1, 1, 1 }, 1.0f), one_dst(ctx(), Dim3ui{ 1, 1, 1 }, 1.0f);
	one.insert_coordinate_list(std::vector<Coord3ui>{ { 0, 0, 0 } }, 3);
	one.erode_into(one_dst, 1.0f);
	EXPECT_NE(one_dst.download_words()[0], 0u);
}

TEST_F(VulkanTest, GeometryGeneratorsRefuseInputsThatLoopForeverInCuda)
{
	namespace gg = gpu_voxels::vulkan::geometry_generation;
	const float nan = std::numeric_limits<float>::quiet_NaN();
	const float inf = std::numeric_limits<float>::infinity();
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, 0.0f), VulkanError);
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, -0.1f), VulkanError);
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, nan), VulkanError);
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { inf, 1, 1 }, 0.1f), VulkanError);
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1e9f, 1e9f, 1e9f }, 1.0f), VulkanError); // 10^27 points
	EXPECT_THROW((void)gg::create_box_of_points({ 1, 0, 0 }, { 0, 1, 1 }, 0.1f), VulkanError);        // lower bound above the upper bound
	EXPECT_THROW((void)gg::create_box_of_points({ 1e8f, 0, 0 }, { 1e8f + 100, 1, 1 }, 1.0f), VulkanError); // 1e8 + 1 == 1e8 in a float: endless in CUDA
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, 0.1f, 0.0f), VulkanError);
	EXPECT_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, 0.01f, 0.1f), VulkanError); // a step of round(0.1) = 0 voxels
	EXPECT_THROW((void)gg::create_sphere_of_points({ 0, 0, 0 }, 1.0f, 0.0f), VulkanError);
	EXPECT_THROW((void)gg::create_cylinder_of_points({ 0, 0, 0 }, 1.0f, 1.0f, 0.0f), VulkanError);
	EXPECT_THROW((void)gg::create_cylinder_of_points({ 1, 1, 1 }, 1.0f, 1.0f, 0.1f, -1.0f), VulkanError);
	EXPECT_THROW((void)gg::create_oriented_box({ { -1, 1, 1 }, { 0, 0, 0 }, { 0, 0, 0 } }, 0.5f), VulkanError);
	EXPECT_NO_THROW((void)gg::create_box_of_points({ 0, 0, 0 }, { 1, 1, 1 }, 0.5f));
}

TEST_F(VulkanTest, CylinderIsACylinder)
{
	namespace gg = gpu_voxels::vulkan::geometry_generation;
	// a long thin cylinder along z: every point is within the radius of the axis, and the end faces are full discs (K57: CUDA cut them off like a sphere)
	const Point3f centre{ 1.0f, 1.0f, 1.0f };
	const auto points = gg::create_cylinder_of_points(centre, 0.25f, 2.0f, 0.125f);
	ASSERT_FALSE(points.empty());
	std::size_t on_top_face = 0;
	for (const Point3f& p : points)
	{
		EXPECT_LE(std::hypot(p.x - centre.x, p.y - centre.y), 0.25f);
		EXPECT_GE(p.z, 0.0f);
		EXPECT_LE(p.z, 2.0f);
		on_top_face += p.z == 2.0f ? 1 : 0;
	}
	EXPECT_EQ(on_top_face, 13u); // the disc of radius 2 steps: 13 grid points
	EXPECT_EQ(points.size(), 13u * 17u);
}
