// Clone, dilated insert, list equality and matching voxels: the scenarios of the old CUDA test suite
// (packages/gpu_voxels/gpu_voxels/test/testing_voxelmap.cu: voxelmap_cloning, voxelmap_closing (dilated part);
//  testing_voxellist.cu: voxellist_cloning, voxellist_equals_function, bitvoxellist_findMatching_omit) on the Vulkan backend.
// The expectations are computed on the host from the specification (brute force), not by the code under test.
#include "vulkan_fixture.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <random>
#include <map>
#include <set>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/CoordinateDilation.h>
#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	constexpr Dim3ui kDims{ 16, 16, 16 };
	constexpr float kSide = 0.1f;

	uint64_t index_of(Dim3ui d, Coord3ui c) { return (static_cast<uint64_t>(c.z) * d.y + c.y) * d.x + c.x; }

	/// All coordinates of the box lo .. hi (inclusive) with the given strides.
	std::vector<Coord3ui> box(Coord3ui lo, Coord3ui hi, uint32_t step_x = 1, uint32_t step_y = 1, uint32_t step_z = 1)
	{
		std::vector<Coord3ui> out;
		for (uint32_t z = lo.z; z <= hi.z; z += step_z)
			for (uint32_t y = lo.y; y <= hi.y; y += step_y)
				for (uint32_t x = lo.x; x <= hi.x; x += step_x)
					out.push_back({ x, y, z });
		return out;
	}

	/// How many of the centres inside `d` have the voxel within Chebyshev distance 1 (the 3x3x3 neighbourhood).
	std::vector<uint32_t> dilation_cover_count(Dim3ui d, const std::vector<Coord3ui>& centres)
	{
		std::vector<uint32_t> cover(d.voxel_count(), 0);
		for (uint32_t z = 0; z < d.z; ++z)
			for (uint32_t y = 0; y < d.y; ++y)
				for (uint32_t x = 0; x < d.x; ++x)
					for (const Coord3ui& c : centres)
					{
						if (c.x >= d.x || c.y >= d.y || c.z >= d.z)
							continue;
						const auto near = [](uint32_t a, uint32_t b) { return a > b ? a - b <= 1 : b - a <= 1; };
						if (near(x, c.x) && near(y, c.y) && near(z, c.z))
							++cover[index_of(d, { x, y, z })];
					}
		return cover;
	}

	/// Occupancy after k occupied updates of one call (default sensor model +72, Accumulate: clamp(0 + 72 k) to 127), -128 for k = 0.
	int8_t expected_occupancy(uint32_t k)
	{
		return k == 0 ? ProbVoxelMap::kUnknown : static_cast<int8_t>(std::min<uint32_t>(127, 72u * k));
	}

	::testing::AssertionResult occupancy_equals(const ProbVoxelMap& map, const std::vector<int8_t>& expected)
	{
		const auto actual = map.download_occupancy();
		if (actual.size() != expected.size())
			return ::testing::AssertionFailure() << "size " << actual.size() << " vs " << expected.size();
		for (std::size_t i = 0; i < actual.size(); ++i)
			if (actual[i] != expected[i])
				return ::testing::AssertionFailure() << "voxel " << i << ": " << int(actual[i]) << " instead of " << int(expected[i]);
		return ::testing::AssertionSuccess();
	}

	std::vector<int8_t> occupancy_of_box(Dim3ui d, Coord3ui lo, Coord3ui hi, int8_t value)
	{
		std::vector<int8_t> out(d.voxel_count(), ProbVoxelMap::kUnknown);
		for (const Coord3ui& c : box(lo, hi))
			out[index_of(d, c)] = value;
		return out;
	}

	std::vector<Coord3ui> sorted(std::vector<Coord3ui> v)
	{
		std::sort(v.begin(), v.end(), [](const Coord3ui& a, const Coord3ui& b)
			{ return std::tie(a.z, a.y, a.x) < std::tie(b.z, b.y, b.x); });
		return v;
	}

	bool same_coordinates(const std::vector<Coord3ui>& a, const std::vector<Coord3ui>& b)
	{
		return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
			[](const Coord3ui& p, const Coord3ui& q) { return p.x == q.x && p.y == q.y && p.z == q.z; });
	}
}

// ---------------------------------------------------------------------------------------------------------------------
// dilation helper (host)
// ---------------------------------------------------------------------------------------------------------------------

TEST(CoordinateDilation, ExpandsTheNeighbourhoodInsideTheMapAndCountsCentresOutside)
{
	std::vector<Coord3ui> out;
	const std::vector<Coord3ui> centres{ { 5, 5, 5 }, { 0, 0, 0 }, { 3, 4, 0 }, { 4, 0, 0 }, { 99, 0, 0 } };
	const uint32_t outside = dilate_coordinates({ 5, 5, 5 }, centres, out);
	EXPECT_EQ(outside, 2u);       // (5,5,5) and (99,0,0) lie outside a 5x5x5 map
	// (0,0,0): 2x2x2 = 8, (3,4,0): 3x2x2 = 12, (4,0,0): 2x2x2 = 8
	EXPECT_EQ(out.size(), 28u);
	for (const Coord3ui& c : out)
		EXPECT_TRUE(c.x < 5 && c.y < 5 && c.z < 5);
}

// ---------------------------------------------------------------------------------------------------------------------
// dilated insert (voxelmap_closing, first two parts)
// ---------------------------------------------------------------------------------------------------------------------

TEST_F(VulkanTest, ProbMapNormalInsertOfABoxMarksOnlyTheBox)
{
	ProbVoxelMap map(ctx(), kDims, kSide);
	map.insert_coordinate_list(box({ 9, 9, 9 }, { 11, 11, 11 }), eBVM_OCCUPIED);
	EXPECT_TRUE(occupancy_equals(map, occupancy_of_box(kDims, { 9, 9, 9 }, { 11, 11, 11 }, 72)));
}

TEST_F(VulkanTest, ProbMapDilatedInsertOfABoxMarksTheBoxAndOneVoxelAround)
{
	// CUDA: occupied == (8 <= x <= 12 && 8 <= y <= 12 && 8 <= z <= 12)
	const auto centres = box({ 9, 9, 9 }, { 11, 11, 11 });
	ProbVoxelMap map(ctx(), kDims, kSide);
	EXPECT_EQ(map.insert_dilated_coordinate_list(centres, eBVM_OCCUPIED), 0u);

	const auto cover = dilation_cover_count(kDims, centres);
	std::vector<int8_t> expected(cover.size());
	for (std::size_t i = 0; i < cover.size(); ++i)
		expected[i] = expected_occupancy(cover[i]);
	EXPECT_TRUE(occupancy_equals(map, expected));

	// the legacy expectation as such (known voxels exactly in 8..12)
	const auto occupancy = map.download_occupancy();
	for (uint32_t z = 0; z < 16; ++z)
		for (uint32_t y = 0; y < 16; ++y)
			for (uint32_t x = 0; x < 16; ++x)
			{
				const bool inside = x >= 8 && x <= 12 && y >= 8 && y <= 12 && z >= 8 && z <= 12;
				ASSERT_EQ(occupancy[index_of(kDims, { x, y, z })] != ProbVoxelMap::kUnknown, inside) << x << "," << y << "," << z;
			}
}

TEST_F(VulkanTest, ProbMapDilatedInsertAtTheBorderIsClippedAndCountsCentresOutside)
{
	const std::vector<Coord3ui> centres{ { 0, 0, 0 }, { 15, 15, 15 }, { 7, 0, 15 }, { 16, 3, 3 }, { 3, 3, 4000 } };
	ProbVoxelMap map(ctx(), kDims, kSide);
	EXPECT_EQ(map.insert_dilated_coordinate_list(centres, eBVM_OCCUPIED), 2u);
	const auto cover = dilation_cover_count(kDims, centres);
	std::vector<int8_t> expected(cover.size());
	for (std::size_t i = 0; i < cover.size(); ++i)
		expected[i] = expected_occupancy(cover[i]);
	EXPECT_TRUE(occupancy_equals(map, expected));
}

TEST_F(VulkanTest, ProbMapDilatedInsertUpdatesAVoxelOncePerCentreAndSaturates)
{
	// Voxel (8,8,8) is in the neighbourhood of 27 centres: 27 * 72 saturates at 127; (8,8,7) lies in the one of 18 ... all as counted.
	const auto centres = box({ 7, 7, 7 }, { 9, 9, 9 });
	ProbVoxelMap map(ctx(), kDims, kSide);
	map.insert_dilated_coordinate_list(centres, eBVM_OCCUPIED);
	const auto occupancy = map.download_occupancy();
	EXPECT_EQ(occupancy[index_of(kDims, { 8, 8, 8 })], 127);
	EXPECT_EQ(occupancy[index_of(kDims, { 6, 6, 6 })], 72);   // only centre (7,7,7)
	EXPECT_EQ(occupancy[index_of(kDims, { 6, 6, 7 })], 127);  // centres (7,7,7) and (7,7,8): 144 saturates
}

TEST_F(VulkanTest, ProbMapDilatedInsertOfNoCoordinatesChangesNothing)
{
	ProbVoxelMap map(ctx(), kDims, kSide);
	EXPECT_EQ(map.insert_dilated_coordinate_list({}, eBVM_OCCUPIED), 0u);
	EXPECT_TRUE(occupancy_equals(map, std::vector<int8_t>(kDims.voxel_count(), ProbVoxelMap::kUnknown)));
}

TEST_F(VulkanTest, BitMapDilatedInsertMatchesTheBruteForceNeighbourhood)
{
	const std::vector<Coord3ui> centres{ { 9, 9, 9 }, { 10, 9, 9 }, { 0, 15, 7 }, { 15, 0, 0 }, { 16, 16, 16 } };
	BitVoxelMap map(ctx(), kDims, kSide);
	constexpr uint8_t kMeaning = 20; // word 0, bit 20
	EXPECT_EQ(map.insert_dilated_coordinate_list(centres, kMeaning), 1u);

	const auto cover = dilation_cover_count(kDims, centres);
	const auto words = map.download_words();
	for (std::size_t voxel = 0; voxel < cover.size(); ++voxel)
		for (uint32_t w = 0; w < BitVoxelMap::kWordsPerVoxel; ++w)
		{
			const uint32_t expected = (w == 0 && cover[voxel] > 0) ? (1u << kMeaning) : 0u;
			ASSERT_EQ(words[voxel * BitVoxelMap::kWordsPerVoxel + w], expected) << "voxel " << voxel << " word " << w;
		}
}

// ---------------------------------------------------------------------------------------------------------------------
// clone of maps (voxelmap_cloning)
// ---------------------------------------------------------------------------------------------------------------------

TEST_F(VulkanTest, ProbMapCloneCopiesAllVoxelsAndOverwritesTheOldOnes)
{
	ProbVoxelMap source(ctx(), kDims, kSide);
	source.insert_coordinate_list(box({ 9, 9, 9 }, { 11, 11, 11 }), eBVM_OCCUPIED);
	ProbVoxelMap target(ctx(), kDims, kSide);
	target.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, eBVM_OCCUPIED); // must disappear

	EXPECT_TRUE(target.clone(source));
	EXPECT_TRUE(occupancy_equals(target, occupancy_of_box(kDims, { 9, 9, 9 }, { 11, 11, 11 }, 72)));
	EXPECT_TRUE(occupancy_equals(source, occupancy_of_box(kDims, { 9, 9, 9 }, { 11, 11, 11 }, 72))); // the source is untouched

	// the copy is independent of the source
	source.clear_map();
	EXPECT_TRUE(occupancy_equals(target, occupancy_of_box(kDims, { 9, 9, 9 }, { 11, 11, 11 }, 72)));
	EXPECT_TRUE(target.clone(target)); // cloning itself is a no-op
	EXPECT_TRUE(occupancy_equals(target, occupancy_of_box(kDims, { 9, 9, 9 }, { 11, 11, 11 }, 72)));
}

TEST_F(VulkanTest, ProbMapCloneWithOtherSideLengthOrDimensionsChangesNothing)
{
	ProbVoxelMap source(ctx(), kDims, kSide);
	source.insert_coordinate_list(box({ 9, 9, 9 }, { 11, 11, 11 }), eBVM_OCCUPIED);
	const std::vector<int8_t> unknown(kDims.voxel_count(), ProbVoxelMap::kUnknown);

	ProbVoxelMap other_side(ctx(), kDims, 2 * kSide);
	EXPECT_FALSE(other_side.clone(source));
	EXPECT_TRUE(occupancy_equals(other_side, unknown));

	ProbVoxelMap other_dims(ctx(), { 16, 16, 17 }, kSide);
	EXPECT_FALSE(other_dims.clone(source));
	EXPECT_TRUE(occupancy_equals(other_dims, std::vector<int8_t>(other_dims.voxel_count(), ProbVoxelMap::kUnknown)));
}

TEST_F(VulkanTest, BitMapCloneCopiesAllVoxelsAndRefusesOtherGeometry)
{
	BitVoxelMap source(ctx(), kDims, kSide);
	source.insert_coordinate_list(box({ 2, 3, 4 }, { 5, 5, 5 }), 40);
	source.insert_coordinate_list(box({ 8, 8, 8 }, { 9, 9, 9 }), 200);
	BitVoxelMap target(ctx(), kDims, kSide);
	target.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, 7);

	EXPECT_TRUE(target.clone(source));
	EXPECT_EQ(target.download_words(), source.download_words());

	BitVoxelMap other_side(ctx(), kDims, 2 * kSide);
	EXPECT_FALSE(other_side.clone(source));
	EXPECT_EQ(other_side.download_words(), std::vector<uint32_t>(other_side.voxel_count() * BitVoxelMap::kWordsPerVoxel, 0u));
	BitVoxelMap other_dims(ctx(), { 17, 16, 16 }, kSide);
	EXPECT_FALSE(other_dims.clone(source));
}

TEST_F(VulkanTest, DistanceMapCloneCopiesVoxelsAndDistances)
{
	DistanceVoxelMap source(ctx(), kDims, kSide);
	source.insert_coordinate_list(std::vector<Coord3ui>{ { 3, 3, 3 }, { 12, 9, 5 } });
	source.compute_distances();
	DistanceVoxelMap target(ctx(), kDims, kSide);

	EXPECT_TRUE(target.clone(source));
	EXPECT_EQ(target.download_words(), source.download_words());
	EXPECT_EQ(target.squared_obstacle_distance({ 3, 3, 6 }), 9);
	EXPECT_EQ(target.squared_obstacle_distance({ 12, 9, 5 }), 0);

	DistanceVoxelMap other_side(ctx(), kDims, 2 * kSide);
	const auto before = other_side.download_words();
	EXPECT_FALSE(other_side.clone(source));
	EXPECT_EQ(other_side.download_words(), before);
}

// ---------------------------------------------------------------------------------------------------------------------
// lists: clone (voxellist_cloning) and equals (voxellist_equals_function)
// ---------------------------------------------------------------------------------------------------------------------

TEST_F(VulkanTest, BitListCloneCopiesTheEntriesAndRefusesOtherDimensions)
{
	const auto coordinates = box({ 9, 9, 9 }, { 11, 11, 11 });
	BitVoxelList list1(ctx(), kDims, kSide);
	list1.insert_coordinate_list(coordinates, eBVM_OCCUPIED);
	BitVoxelList list2(ctx(), kDims, kSide);
	list2.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, 9); // must disappear
	BitVoxelList list3(ctx(), { 32, 16, 16 }, kSide);

	EXPECT_TRUE(list2.clone(list1));
	EXPECT_EQ(list2.size(), coordinates.size());
	EXPECT_TRUE(same_coordinates(sorted(list2.download_coordinates()), sorted(coordinates)));
	EXPECT_EQ(list2.download_ids(), list1.download_ids());
	EXPECT_EQ(list2.download_voxel_words(), list1.download_voxel_words());
	EXPECT_TRUE(list2.equals(list1));

	EXPECT_FALSE(list3.clone(list1)); // dimensions differ: nothing is cloned
	EXPECT_TRUE(list3.empty());
	BitVoxelList other_side(ctx(), kDims, 2 * kSide);
	EXPECT_FALSE(other_side.clone(list1));
	EXPECT_TRUE(other_side.empty());

	// independent copy
	list1.clear();
	EXPECT_EQ(list2.size(), coordinates.size());
	// an empty source empties the target
	EXPECT_TRUE(list2.clone(list1));
	EXPECT_TRUE(list2.empty());
}

TEST_F(VulkanTest, CountingListCloneKeepsTheCountsAndListsOfOtherKindsAreRefused)
{
	CountingVoxelList source(ctx(), kDims, kSide);
	source.insert_coordinate_list(box({ 1, 1, 1 }, { 3, 3, 3 }), 0);
	source.insert_coordinate_list(box({ 2, 2, 2 }, { 3, 3, 3 }), 0); // counts 2 there
	CountingVoxelList target(ctx(), kDims, kSide);
	EXPECT_TRUE(target.clone(source));
	EXPECT_EQ(target.download_voxel_words(), source.download_voxel_words());
	EXPECT_TRUE(target.equals(source));

	BitVoxelList bit(ctx(), kDims, kSide);
	EXPECT_THROW(bit.clone(source), VulkanError);
	EXPECT_FALSE(bit.equals(source));
}

TEST_F(VulkanTest, ListEqualsComparesIdsCoordinatesAndPayload)
{
	const Dim3ui dims{ 40, 40, 40 };
	BitVoxelList list1(ctx(), dims, 1.0f);
	BitVoxelList list2(ctx(), dims, 1.0f);
	EXPECT_TRUE(list1.equals(list2)); // both empty
	for (BitVoxelList* list : { &list1, &list2 })
	{
		list->insert_coordinate_list(box({ 1, 1, 1 }, { 3, 3, 3 }), 11);
		list->insert_coordinate_list(box({ 2, 2, 2 }, { 4, 4, 4 }), 12);
	}
	EXPECT_TRUE(list1.equals(list2));
	EXPECT_TRUE(list1.equals(list1));

	// legacy: the same outlier voxel with different meanings
	list1.insert_coordinate_list(std::vector<Coord3ui>{ { 39, 39, 39 } }, 11);
	EXPECT_FALSE(list1.equals(list2)); // size differs
	list2.insert_coordinate_list(std::vector<Coord3ui>{ { 39, 39, 39 } }, 12);
	EXPECT_EQ(list1.size(), list2.size());
	EXPECT_FALSE(list1.equals(list2)); // same ids, other payload
	EXPECT_FALSE(list2.equals(list1));

	// same size, other ids
	BitVoxelList list3(ctx(), dims, 1.0f);
	BitVoxelList list4(ctx(), dims, 1.0f);
	list3.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 2, 3 } }, 5);
	list4.insert_coordinate_list(std::vector<Coord3ui>{ { 3, 2, 1 } }, 5);
	EXPECT_FALSE(list3.equals(list4));

	// other geometry
	BitVoxelList other_side(ctx(), dims, 2.0f);
	BitVoxelList other_dims(ctx(), { 40, 40, 41 }, 1.0f);
	EXPECT_FALSE(list1.equals(other_side));
	EXPECT_FALSE(BitVoxelList(ctx(), dims, 1.0f).equals(other_side)); // even if both are empty
	EXPECT_FALSE(BitVoxelList(ctx(), dims, 1.0f).equals(other_dims));
}

// ---------------------------------------------------------------------------------------------------------------------
// find_matching_voxels (bitvoxellist_findMatching_omit and the matching part of bitvoxellist_findMatchingVoxels)
// ---------------------------------------------------------------------------------------------------------------------

namespace
{
	constexpr Dim3ui kBig{ 500, 500, 200 };
	constexpr float kBigSide = 0.01f;

	struct MatchingScenario
	{
		std::vector<Coord3ui> line1, line2, line3; ///< the 40 + 30 + 20 voxels both lists share
		std::vector<Coord3ui> box1, box2;          ///< bloat that is in one list only
		std::vector<Coord3ui> shared;              ///< line1 + line2 + line3

		MatchingScenario()
		{
			// legacy points: x = j / count * 5.0 m at y = 1 / 2 / 3 m, z = 1 m with 1 cm voxels
			for (uint32_t j = 0; j < 40; ++j) line1.push_back({ j * 500 / 40, 100, 100 });
			for (uint32_t j = 0; j < 30; ++j) line2.push_back({ j * 500 / 30, 200, 100 });
			for (uint32_t j = 0; j < 20; ++j) line3.push_back({ j * 500 / 20, 300, 100 });
			box1 = box({ 210, 10, 150 }, { 489, 489, 189 }, 5, 5, 4);
			box2 = box({ 310, 350, 120 }, { 489, 489, 139 }, 5, 5, 4);
			for (const auto* line : { &line1, &line2, &line3 })
				shared.insert(shared.end(), line->begin(), line->end());
		}
	};
}

TEST_F(VulkanTest, BitListFindsTheMatchingVoxelsOfAnotherBitList)
{
	const MatchingScenario s;
	BitVoxelList list1(ctx(), kBig, kBigSide), list2(ctx(), kBig, kBigSide);
	list1.insert_coordinate_list(s.box1, 10);
	list1.insert_coordinate_list(s.line1, 11);
	list1.insert_coordinate_list(s.line2, 12);
	list1.insert_coordinate_list(s.line3, 13);
	list2.insert_coordinate_list(s.box2, 20);
	list2.insert_coordinate_list(s.line1, 21);
	list2.insert_coordinate_list(s.line2, 22);
	list2.insert_coordinate_list(s.line3, 23);
	ASSERT_GT(list1.size(), list2.size()); // as in the legacy test list1 is the longer one

	BitVoxelList matching1(ctx(), kBig, kBigSide), matching2(ctx(), kBig, kBigSide);
	list1.find_matching_voxels(list2, matching1, matching2);

	// 40 + 30 + 20 shared voxels in both results (the legacy count 90)
	EXPECT_EQ(matching1.size(), 90u);
	EXPECT_EQ(matching2.size(), 90u);
	EXPECT_EQ(matching1.download_ids(), matching2.download_ids());
	EXPECT_TRUE(same_coordinates(sorted(matching1.download_coordinates()), sorted(s.shared)));
	EXPECT_TRUE(same_coordinates(matching1.download_coordinates(), matching2.download_coordinates()));

	// every entry carries the payload of ITS source list: bits 11 / 12 / 13 from list1, 21 / 22 / 23 from list2
	std::map<uint64_t, std::pair<uint32_t, uint32_t>> meaning_by_id; // id -> (meaning in list1, meaning in list2)
	for (const auto& [line, m1, m2] : { std::tuple{ &s.line1, 11u, 21u }, std::tuple{ &s.line2, 12u, 22u }, std::tuple{ &s.line3, 13u, 23u } })
		for (const Coord3ui& c : *line)
			meaning_by_id[index_of(kBig, c)] = { m1, m2 };
	const auto ids = matching1.download_ids();
	const auto words1 = matching1.download_voxel_words();
	const auto words2 = matching2.download_voxel_words();
	for (std::size_t i = 0; i < ids.size(); ++i)
	{
		const auto [m1, m2] = meaning_by_id.at(ids[i]);
		for (uint32_t w = 0; w < BitVoxelMap::kWordsPerVoxel; ++w)
		{
			const uint32_t expect1 = (m1 / 32 == w) ? (1u << (m1 % 32)) : 0u;
			const uint32_t expect2 = (m2 / 32 == w) ? (1u << (m2 % 32)) : 0u;
			ASSERT_EQ(words1[i * 8 + w], expect1) << "entry " << i << " word " << w;
			ASSERT_EQ(words2[i * 8 + w], expect2) << "entry " << i << " word " << w;
		}
	}
	// the inputs are untouched
	EXPECT_EQ(list1.size(), s.box1.size() + 90);
	EXPECT_EQ(list2.size(), s.box2.size() + 90);

	// the same with the roles swapped: the results swap as well
	BitVoxelList swapped1(ctx(), kBig, kBigSide), swapped2(ctx(), kBig, kBigSide);
	list2.find_matching_voxels(list1, swapped1, swapped2);
	EXPECT_TRUE(swapped1.equals(matching2));
	EXPECT_TRUE(swapped2.equals(matching1));
}

TEST_F(VulkanTest, BitListFindsTheMatchingVoxelsOfACountingList)
{
	const MatchingScenario s;
	BitVoxelList list1(ctx(), kBig, kBigSide);
	CountingVoxelList list2(ctx(), kBig, kBigSide);
	list1.insert_coordinate_list(s.box1, 10);
	list1.insert_coordinate_list(s.line1, 11);
	list1.insert_coordinate_list(s.line2, 12);
	list1.insert_coordinate_list(s.line3, 13);
	list2.insert_coordinate_list(s.box2, 0);
	list2.insert_coordinate_list(s.shared, 0);

	BitVoxelList matching(ctx(), kBig, kBigSide);
	list1.find_matching_voxels(list2, matching);
	EXPECT_EQ(matching.size(), 90u); // legacy: 90, for omit_coords 0 and 1 alike
	EXPECT_TRUE(same_coordinates(sorted(matching.download_coordinates()), sorted(s.shared)));
	EXPECT_EQ(list1.size(), s.box1.size() + 90); // input untouched

	// a result list that already holds entries is replaced
	list1.find_matching_voxels(list2, matching);
	EXPECT_EQ(matching.size(), 90u);
}

TEST_F(VulkanTest, FindMatchingVoxelsWithEmptyOrDisjointListsGivesEmptyResults)
{
	BitVoxelList list1(ctx(), kDims, kSide), list2(ctx(), kDims, kSide), matching1(ctx(), kDims, kSide), matching2(ctx(), kDims, kSide);
	list1.find_matching_voxels(list2, matching1, matching2);
	EXPECT_TRUE(matching1.empty() && matching2.empty());

	list1.insert_coordinate_list(box({ 0, 0, 0 }, { 3, 3, 3 }), 5);
	list2.insert_coordinate_list(box({ 8, 8, 8 }, { 9, 9, 9 }), 6);
	matching1.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, 5); // is replaced by the (empty) result
	list1.find_matching_voxels(list2, matching1, matching2);
	EXPECT_TRUE(matching1.empty() && matching2.empty());

	// complete overlap: the results equal the input lists
	BitVoxelList copy(ctx(), kDims, kSide);
	EXPECT_TRUE(copy.clone(list1));
	list1.find_matching_voxels(copy, matching1, matching2);
	EXPECT_TRUE(matching1.equals(list1));
	EXPECT_TRUE(matching2.equals(list1));
}

TEST_F(VulkanTest, FindMatchingVoxelsRejectsAliasedAndForeignLists)
{
	BitVoxelList list1(ctx(), kDims, kSide), list2(ctx(), kDims, kSide), out1(ctx(), kDims, kSide), out2(ctx(), kDims, kSide);
	EXPECT_THROW(list1.find_matching_voxels(list2, out1, out1), VulkanError);
	EXPECT_THROW(list1.find_matching_voxels(list2, list1, out2), VulkanError);
	EXPECT_THROW(list1.find_matching_voxels(list2, out1, list2), VulkanError);

	// matching a list with itself is allowed and gives the list itself twice
	list1.insert_coordinate_list(box({ 0, 0, 0 }, { 2, 2, 2 }), 5);
	list1.find_matching_voxels(list1, out1, out2);
	EXPECT_TRUE(out1.equals(list1));
	EXPECT_TRUE(out2.equals(list1));
}

// ---------------------------------------------------------------------------------------------------------------------
// Erosion and closing (testing_voxelmap.cu: voxelmap_closing, closed + lonely part)
// ---------------------------------------------------------------------------------------------------------------------

namespace
{
	/// Specification of CUDA kernelErode, written down independently of the shader: the neighbours are the 26 voxels around inside
	/// the map, a voxel is cleared (unknown) if float(occupied) / total < erode_threshold, otherwise it is copied.
	std::vector<int8_t> erode_reference(Dim3ui d, const std::vector<int8_t>& in, float erode_threshold, float occupied_threshold)
	{
		std::vector<int8_t> out(in.size());
		for (int z = 0; z < static_cast<int>(d.z); ++z)
			for (int y = 0; y < static_cast<int>(d.y); ++y)
				for (int x = 0; x < static_cast<int>(d.x); ++x)
				{
					uint32_t total = 0, occupied = 0;
					for (int dz = -1; dz <= 1; ++dz)
						for (int dy = -1; dy <= 1; ++dy)
							for (int dx = -1; dx <= 1; ++dx)
							{
								const int nx = x + dx, ny = y + dy, nz = z + dz;
								if ((dx == 0 && dy == 0 && dz == 0) || nx < 0 || ny < 0 || nz < 0 || nx >= static_cast<int>(d.x) ||
									ny >= static_cast<int>(d.y) || nz >= static_cast<int>(d.z))
									continue;
								++total;
								if (static_cast<float>(in[index_of(d, { uint32_t(nx), uint32_t(ny), uint32_t(nz) })]) >= occupied_threshold)
									++occupied;
							}
					const uint64_t i = index_of(d, { uint32_t(x), uint32_t(y), uint32_t(z) });
					const bool clear = static_cast<float>(occupied) / total < erode_threshold; // 0 / 0 = NaN: never smaller
					out[i] = clear ? ProbVoxelMap::kUnknown : in[i];
				}
		return out;
	}

	bool occupied_at(const ProbVoxelMap& map, Dim3ui d, uint32_t x, uint32_t y, uint32_t z, const std::vector<int8_t>& occupancy)
	{
		(void)map;
		return static_cast<float>(occupancy[index_of(d, { x, y, z })]) >= 0.0f; // CUDA isOccupied(0.0f)
	}
}

TEST_F(VulkanTest, ProbMapClosedInsertOfABoxGivesTheBoxAgain)
{
	// CUDA voxelmap_closing: dilation to 8..12, erosion with threshold 1.0 leaves exactly the original box 9..11
	const auto centres = box({ 9, 9, 9 }, { 11, 11, 11 });
	ProbVoxelMap map(ctx(), kDims, kSide);
	EXPECT_EQ(map.insert_closed_coordinate_list(centres, eBVM_OCCUPIED, 1.0f), 0u);
	const auto occupancy = map.download_occupancy();
	for (uint32_t z = 0; z < 16; ++z)
		for (uint32_t y = 0; y < 16; ++y)
			for (uint32_t x = 0; x < 16; ++x)
			{
				const bool inside = x >= 9 && x <= 11 && y >= 9 && y <= 11 && z >= 9 && z <= 11;
				ASSERT_EQ(occupied_at(map, kDims, x, y, z, occupancy), inside) << x << "," << y << "," << z;
			}

	// the voxels that survive keep the value of the dilated map (number of covering centres, saturated), the others are unknown
	const auto cover = dilation_cover_count(kDims, centres);
	std::vector<int8_t> dilated(cover.size());
	for (std::size_t i = 0; i < cover.size(); ++i)
		dilated[i] = expected_occupancy(cover[i]);
	EXPECT_TRUE(occupancy_equals(map, erode_reference(kDims, dilated, 1.0f, 0.0f)));
}

TEST_F(VulkanTest, ProbMapLonelyErosionRemovesVoxelsWithoutOccupiedNeighbours)
{
	// CUDA voxelmap_closing: a box of points two voxels apart (6, 8, 10, 12) has no occupied neighbours at all
	const auto sparse = box({ 6, 6, 6 }, { 12, 12, 12 }, 2, 2, 2);
	ProbVoxelMap src(ctx(), kDims, kSide), dest(ctx(), kDims, kSide);
	src.insert_coordinate_list(sparse, eBVM_OCCUPIED);
	src.erode_lonely_into(dest);
	const auto occupancy = dest.download_occupancy();
	for (uint32_t i = 0; i < occupancy.size(); ++i)
		ASSERT_LT(occupancy[i], 0) << "voxel " << i;
	EXPECT_TRUE(occupancy_equals(dest, std::vector<int8_t>(kDims.voxel_count(), ProbVoxelMap::kUnknown)));

	// the source is untouched
	std::vector<int8_t> expected(kDims.voxel_count(), ProbVoxelMap::kUnknown);
	for (const Coord3ui& c : sparse)
		expected[index_of(kDims, c)] = 72;
	EXPECT_TRUE(occupancy_equals(src, expected));

	// two neighbouring voxels support each other, a third one far away is removed
	ProbVoxelMap src2(ctx(), kDims, kSide), dest2(ctx(), kDims, kSide);
	src2.insert_coordinate_list(std::vector<Coord3ui>{ { 4, 4, 4 }, { 5, 5, 5 }, { 10, 2, 9 } }, eBVM_OCCUPIED);
	src2.erode_lonely_into(dest2);
	std::vector<int8_t> expected2(kDims.voxel_count(), ProbVoxelMap::kUnknown);
	expected2[index_of(kDims, { 4, 4, 4 })] = 72;
	expected2[index_of(kDims, { 5, 5, 5 })] = 72;
	EXPECT_TRUE(occupancy_equals(dest2, expected2));
}

TEST_F(VulkanTest, ProbMapErodeIntoMatchesTheBruteForceReferenceForManyThresholds)
{
	// A map of unknown, free and occupied voxels with a non-cubic shape so that index mix-ups show up.
	const Dim3ui d{ 7, 5, 9 };
	std::mt19937 rng(12345);
	std::vector<int8_t> values(d.voxel_count());
	for (auto& v : values)
	{
		const uint32_t r = rng() % 10;
		v = r < 2 ? ProbVoxelMap::kUnknown : r < 5 ? static_cast<int8_t>(-(1 + int(rng() % 100))) : static_cast<int8_t>(1 + int(rng() % 127));
	}
	values[0] = 0; // exactly the CUDA threshold 0
	values[1] = 127;
	values[2] = -127;

	const float erode_thresholds[] = { 0.0f, FLT_EPSILON, 0.1f, 0.5f, 0.6f, 12.0f / 26.0f, 1.0f / 3.0f, 0.9f, 1.0f, 2.0f };
	const float occupied_thresholds[] = { 0.0f, 1.0f, 50.0f, -10.0f, 127.0f, 127.5f, -200.0f };
	ProbVoxelMap src(ctx(), d, kSide);
	src.upload_occupancy(values);
	for (const float erode : erode_thresholds)
		for (const float occupied : occupied_thresholds)
		{
			ProbVoxelMap dest(ctx(), d, kSide);
			dest.upload_occupancy(std::vector<int8_t>(d.voxel_count(), 5)); // must be replaced completely
			src.erode_into(dest, erode, occupied);
			EXPECT_TRUE(occupancy_equals(dest, erode_reference(d, values, erode, occupied))) << "erode " << erode << " occupied " << occupied;
		}
	EXPECT_TRUE(occupancy_equals(src, values));
}

TEST_F(VulkanTest, ProbMapErodeIntoOfAOneVoxelMapKeepsTheVoxel)
{
	// no neighbours: CUDA divides 0 / 0 = NaN, which is never smaller than the threshold
	const Dim3ui d{ 1, 1, 1 };
	ProbVoxelMap src(ctx(), d, kSide), dest(ctx(), d, kSide);
	src.upload_occupancy(std::vector<int8_t>{ 42 });
	src.erode_into(dest, 1.0f);
	EXPECT_TRUE(occupancy_equals(dest, std::vector<int8_t>{ 42 }));
}

TEST_F(VulkanTest, ProbMapErodeIntoRefusesItselfAndOtherDimensions)
{
	ProbVoxelMap src(ctx(), kDims, kSide), other_dims(ctx(), Dim3ui{ 16, 16, 15 }, kSide);
	EXPECT_THROW(src.erode_into(src, 0.5f), VulkanError);
	EXPECT_THROW(src.erode_into(other_dims, 0.5f), VulkanError);
	EXPECT_THROW(src.erode_lonely_into(other_dims), VulkanError);
}

TEST_F(VulkanTest, ProbMapClosedInsertReplacesTheOldContentAndCountsCentresOutside)
{
	const std::vector<Coord3ui> centres{ { 3, 3, 3 }, { 4, 3, 3 }, { 3, 4, 3 }, { 40, 3, 3 } };
	ProbVoxelMap map(ctx(), kDims, kSide);
	map.upload_occupancy(std::vector<int8_t>(kDims.voxel_count(), 90)); // CUDA overwrites everything, nothing is merged
	EXPECT_EQ(map.insert_closed_coordinate_list(centres, eBVM_OCCUPIED, 0.25f, 0.0f), 1u);

	const std::vector<Coord3ui> inside{ centres[0], centres[1], centres[2] };
	const auto cover = dilation_cover_count(kDims, inside);
	std::vector<int8_t> dilated(cover.size());
	for (std::size_t i = 0; i < cover.size(); ++i)
		dilated[i] = expected_occupancy(cover[i]);
	const auto expected = erode_reference(kDims, dilated, 0.25f, 0.0f);
	EXPECT_TRUE(occupancy_equals(map, expected));
	EXPECT_NE(std::count_if(expected.begin(), expected.end(), [](int8_t v) { return v != ProbVoxelMap::kUnknown; }), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// collideCountingPerMeaning (testing_voxellist.cu: bitvoxellist_findMatchingVoxels, collide_bitvoxellist_with_countingpermeaning_bitvoxellist)
// ---------------------------------------------------------------------------------------------------------------------

TEST_F(VulkanTest, CountingPerMeaningOfTheMatchingScenarioInBothOrders)
{
	const MatchingScenario s;
	BitVoxelList list1(ctx(), kBig, kBigSide), list2(ctx(), kBig, kBigSide);
	list1.insert_coordinate_list(s.box1, 10);
	list1.insert_coordinate_list(s.line1, 11);
	list1.insert_coordinate_list(s.line2, 12);
	list1.insert_coordinate_list(s.line3, 13);
	list2.insert_coordinate_list(s.box2, 20);
	list2.insert_coordinate_list(s.line1, 21);
	list2.insert_coordinate_list(s.line2, 22);
	list2.insert_coordinate_list(s.line3, 23);

	const auto first = list1.collide_counting_per_meaning(list2);
	EXPECT_EQ(first.total, 90u);
	EXPECT_EQ(first.per_meaning[11], 40u);
	EXPECT_EQ(first.per_meaning[12], 30u);
	EXPECT_EQ(first.per_meaning[13], 20u);
	EXPECT_EQ(first.per_meaning[21] + first.per_meaning[22] + first.per_meaning[23], 0u);
	EXPECT_EQ(first.per_meaning[10] + first.per_meaning[20], 0u);

	const auto second = list2.collide_counting_per_meaning(list1);
	EXPECT_EQ(second.total, 90u);
	EXPECT_EQ(second.per_meaning[21], 40u);
	EXPECT_EQ(second.per_meaning[22], 30u);
	EXPECT_EQ(second.per_meaning[23], 20u);
	EXPECT_EQ(second.per_meaning[11] + second.per_meaning[12] + second.per_meaning[13], 0u);
	EXPECT_EQ(second.per_meaning[10] + second.per_meaning[20], 0u);

	// total is the sum of the per meaning counts, and nothing is changed
	for (const auto& r : { first, second })
	{
		uint64_t sum = 0;
		for (const uint32_t c : r.per_meaning)
			sum += c;
		EXPECT_EQ(sum, r.total);
	}
	EXPECT_EQ(list1.size(), s.box1.size() + 90u);
}

TEST_F(VulkanTest, CountingPerMeaningAgainstACountingListAndForEntriesWithSeveralMeanings)
{
	BitVoxelList bits(ctx(), kDims, kSide);
	CountingVoxelList counts(ctx(), kDims, kSide);
	bits.insert_coordinate_list(box({ 0, 0, 0 }, { 3, 0, 0 }), 5);   // 4 voxels with meaning 5
	bits.insert_coordinate_list(box({ 2, 0, 0 }, { 5, 0, 0 }), 200); // 2, 3 carry 5 and 200
	bits.insert_coordinate_list(box({ 4, 0, 0 }, { 5, 0, 0 }), 255); // the last meaning
	counts.insert_coordinate_list(box({ 3, 0, 0 }, { 8, 0, 0 }), 1);
	const auto r = bits.collide_counting_per_meaning(counts); // common: x = 3, 4, 5
	EXPECT_EQ(r.per_meaning[5], 1u);                           // x = 3 only
	EXPECT_EQ(r.per_meaning[200], 3u);
	EXPECT_EQ(r.per_meaning[255], 2u);                         // x = 4, 5
	EXPECT_EQ(r.total, 6u);
	BitVoxelList other_dims(ctx(), Dim3ui{ 16, 16, 15 }, kSide);
	EXPECT_THROW((void)bits.collide_counting_per_meaning(other_dims), VulkanError);
}

TEST_F(VulkanTest, CountingPerMeaningOfSweptVolumesAgainstAnObstacleMatchesTheLegacyExpectations)
{
	// testing_voxellist.cu: 3x3x3-ish obstacle, 50 swept volume boxes (meaning 4 + i) on the diagonal, side length 1
	const Dim3ui dims{ 89, 123, 74 };
	const auto box_points = [](Point3f lo, Point3f hi, float delta)
	{
		std::vector<Point3f> points;
		for (float x = lo.x; x <= hi.x; x += delta)
			for (float y = lo.y; y <= hi.y; y += delta)
				for (float z = lo.z; z <= hi.z; z += delta)
					points.push_back({ x, y, z });
		return points;
	};
	const std::vector<std::vector<Point3f>> obstacle_cloud{ box_points({ 8, 8, 8 }, { 11, 11, 11 }, 0.1f) };
	std::vector<std::vector<Point3f>> swept_clouds;
	std::vector<uint8_t> swept_meanings;
	for (int i = 0; i < 50; ++i)
	{
		const float p = (30 - 0) * 0.02f * i + 0;
		swept_clouds.push_back(box_points({ p, p, p }, { p + 2.5f, p + 2.5f, p + 2.5f }, 0.1f));
		swept_meanings.push_back(static_cast<uint8_t>(eBVM_SWEPT_VOLUME_START + i));
	}
	MetaPointCloud obstacle_meta(ctx(), obstacle_cloud);
	MetaPointCloud swept_meta(ctx(), swept_clouds);
	BitVoxelList obstacle(ctx(), dims, 1.0f), swept(ctx(), dims, 1.0f);
	obstacle.insert_meta_point_cloud(obstacle_meta, eBVM_OCCUPIED);
	swept.insert_meta_point_cloud(swept_meta, swept_meanings);

	const auto result = swept.collide_counting_per_meaning(obstacle);

	// legacy: "(Meaning|Collisions) (14|1) (15|8) (16|8) (17|27) (18|27) (19|27) (20|8) (21|1) (22|1)", 108 collisions
	std::map<uint32_t, uint32_t> hit;
	for (uint32_t m = 0; m < 256; ++m)
		if (result.per_meaning[m] > 0)
			hit[m] = result.per_meaning[m];
	const std::map<uint32_t, uint32_t> legacy{ { 14, 1 }, { 15, 8 }, { 16, 8 }, { 17, 27 }, { 18, 27 }, { 19, 27 }, { 20, 8 }, { 21, 1 }, { 22, 1 } };
	EXPECT_EQ(hit, legacy);
	EXPECT_EQ(result.total, 108u);

	// independent reference: voxel sets of the points, intersected on the host
	const auto voxels_of = [&](const std::vector<Point3f>& pts)
	{
		std::set<uint64_t> v;
		for (const Point3f& p : pts)
			v.insert(index_of(dims, { uint32_t(std::floor(p.x)), uint32_t(std::floor(p.y)), uint32_t(std::floor(p.z)) }));
		return v;
	};
	const auto obstacle_voxels = voxels_of(obstacle_cloud[0]);
	std::map<uint32_t, uint32_t> expected;
	for (int i = 0; i < 50; ++i)
		for (const uint64_t v : voxels_of(swept_clouds[i]))
			if (obstacle_voxels.count(v))
				++expected[eBVM_SWEPT_VOLUME_START + i];
	EXPECT_EQ(hit, expected);
}
