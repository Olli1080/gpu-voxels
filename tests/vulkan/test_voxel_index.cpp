// Legacy test case `offset` of testing_voxelmap.cu (getVoxelIndexSigned): the linear index of a three-dimensional offset, with the five values of the
// legacy test (hand-calculated there as -30, 256, -749, -267, 689). On top: the property the helper is used for (index plus offset = index of the
// shifted voxel while that voxel is inside the map, checked against the three-dimensional arithmetic for every voxel and offset of a small map), the
// border wrap that makes the sum wrong outside (K40), and values beyond 32 bit where CUDA overflows.
#include <gtest/gtest.h>

#include <cstdint>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelIndex.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

using namespace gpu_voxels::vulkan;

TEST(VoxelIndexSigned, LegacyOffsetCase)
{
	const Dim3ui sdim{ 15, 16, 17 };
	EXPECT_EQ(voxel_index_signed(sdim, { 0, -2, 0 }), -30) << "negative offset -30";
	EXPECT_EQ(voxel_index_signed(sdim, { 1, 1, 1 }), 256) << "positive offset 256";
	EXPECT_EQ(voxel_index_signed(sdim, { 1, -2, -3 }), -749) << "negative offset -749";
	EXPECT_EQ(voxel_index_signed(sdim, { 3, -2, -1 }), -267) << "negative offset -267";
	EXPECT_EQ(voxel_index_signed(sdim, { -1, -2, 3 }), 689) << "positive offset 689";
	EXPECT_EQ(voxel_index_signed(sdim, {}), 0);
}

TEST(VoxelIndexSigned, IsTheSumOfTheUnsignedIndexAndTheOffsetWhileTheShiftedVoxelIsInside)
{
	const Dim3ui dims{ 5, 6, 7 };
	uint64_t inside_cases = 0, wrapped_cases = 0;
	for (int z = 0; z < 7; ++z)
		for (int y = 0; y < 6; ++y)
			for (int x = 0; x < 5; ++x)
				for (int oz = -2; oz <= 2; ++oz)
					for (int oy = -2; oy <= 2; ++oy)
						for (int ox = -2; ox <= 2; ++ox)
						{
							const int tx = x + ox, ty = y + oy, tz = z + oz;
							const int64_t linear = int64_t(BitVoxelMap::voxel_index(dims, { uint32_t(x), uint32_t(y), uint32_t(z) })) + voxel_index_signed(dims, { ox, oy, oz });
							const bool inside = tx >= 0 && tx < 5 && ty >= 0 && ty < 6 && tz >= 0 && tz < 7;
							if (inside)
							{
								++inside_cases;
								ASSERT_EQ(linear, int64_t(BitVoxelMap::voxel_index(dims, { uint32_t(tx), uint32_t(ty), uint32_t(tz) })))
									<< "voxel " << x << "," << y << "," << z << " offset " << ox << "," << oy << "," << oz;
							}
							else if (linear >= 0 && linear < int64_t(dims.voxel_count()))
								++wrapped_cases; // the sum names an existing voxel, but not the shifted one (it does not exist)
						}
	EXPECT_GT(inside_cases, 0u);
	EXPECT_GT(wrapped_cases, 0u) << "outside the map the linear sum wraps into another row or slice";
	// One case by hand: voxel (4, 0, 0) moved by +1 in x leaves the map, the sum 4 + 1 = 5 is the index of voxel (0, 1, 0).
	EXPECT_EQ(int64_t(BitVoxelMap::voxel_index(dims, { 4, 0, 0 })) + voxel_index_signed(dims, { 1, 0, 0 }), int64_t(BitVoxelMap::voxel_index(dims, { 0, 1, 0 })));
}

TEST(VoxelIndexSigned, ValuesBeyond32BitDoNotOverflow)
{
	EXPECT_EQ(voxel_index_signed({ 100000, 100000, 1 }, { 0, 50000, 0 }), 5000000000LL) << "CUDA int32_t overflows here";
	EXPECT_EQ(voxel_index_signed({ 65536, 65536, 2 }, { 0, 0, -1 }), -4294967296LL);
	EXPECT_EQ(voxel_index_signed({ 3, 4, 5 }, { -2147483647 - 1, 0, 0 }), -2147483648LL);
}
