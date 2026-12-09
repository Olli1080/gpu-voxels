// Swept volume id shift and windowed type collision: the scenarios of the old CUDA test suite
// (testing_bitvector.cu: bitvector_bitshift; testing_voxelmap.cu: collision_bitshift, bitvoxelmap_bitshift;
//  testing_voxellist.cu: bitvoxellist_bitshift_collision) on the Vulkan backend.
// The reference is a literal host port of the CUDA functions performLeftShift and bitMarginCollisionCheck
// (helpers/BitVector.cuhpp, with their 64-bit sliding buffer), not the bit-wise formulation of the shaders.
#include "vulkan_fixture.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	using Bytes = std::array<uint8_t, 32>;

	Bytes to_bytes(const BitVector256& words)
	{
		Bytes bytes{};
		std::memcpy(bytes.data(), words.data(), bytes.size());
		return bytes;
	}

	BitVector256 to_words(const Bytes& bytes)
	{
		BitVector256 words{};
		std::memcpy(words.data(), bytes.data(), bytes.size());
		return words;
	}

	bool get_bit(const BitVector256& v, uint32_t bit) { return (v[bit >> 5] >> (bit & 31)) & 1u; }
	void set_bit(BitVector256& v, uint32_t bit) { v[bit >> 5] |= 1u << (bit & 31); }
	bool is_zero(const BitVector256& v) { return std::all_of(v.begin(), v.end(), [](uint32_t w) { return w == 0; }); }

	/// CUDA performLeftShift(BitVector<256>&, shift_size), literally.
	BitVector256 cuda_left_shift(const BitVector256& in, uint8_t shift_size)
	{
		Bytes bytes = to_bytes(in);
		uint64_t buffer = 0;
		for (uint32_t byte_idx = 0; byte_idx < 8; ++byte_idx)
			buffer += static_cast<uint64_t>(bytes[byte_idx]) << (byte_idx * 8);
		for (uint32_t byte_idx = 0; byte_idx < 256 / 8; ++byte_idx)
		{
			uint8_t new_byte = static_cast<uint8_t>(buffer >> shift_size);
			if (byte_idx == 0)
				new_byte = new_byte & 0b11110000;
			bytes[byte_idx] = new_byte;
			buffer = buffer >> 8;
			if ((byte_idx + 8) < (256 / 8))
				buffer += static_cast<uint64_t>(bytes[byte_idx + 8]) << 56;
		}
		return to_words(bytes);
	}

	/// CUDA bitMarginCollisionCheck(v1, v2, &collisions, margin, sv_offset = 0), literally. `collisions` is overwritten byte by byte.
	bool cuda_margin_collision(const BitVector256& w1, const BitVector256& w2, BitVector256& collisions_out, uint8_t margin)
	{
		const Bytes v1 = to_bytes(w1);
		const Bytes v2 = to_bytes(w2);
		Bytes collisions{};
		uint64_t buffer = 0;
		const size_t buffer_half = 4 * 8;
		for (uint32_t byte_nr = 0; byte_nr < 4; ++byte_nr)
		{
			uint8_t input_byte = v2[byte_nr];
			if (byte_nr == 0)
				input_byte = input_byte & 0b11110000;
			buffer += static_cast<uint64_t>(input_byte) << (buffer_half + static_cast<uint64_t>(byte_nr) * 8);
		}
		for (uint32_t i = eBVM_SWEPT_VOLUME_START; i < 254; i += 8)
		{
			uint8_t byte = 0;
			uint64_t byte_1 = static_cast<uint64_t>(v1[i >> 3]) << (buffer_half - margin);
			for (size_t bitshift_size = 0; bitshift_size <= 2u * margin; ++bitshift_size)
			{
				byte = static_cast<uint8_t>(byte | ((byte_1 & buffer) >> (buffer_half - margin + bitshift_size)));
				byte_1 = byte_1 << 1;
			}
			collisions[i >> 3] = byte;
			buffer = buffer >> 8;
			if (i < 256 - buffer_half)
				buffer += static_cast<uint64_t>(v2[(i + buffer_half) >> 3]) << 56;
		}
		collisions_out = to_words(collisions);
		return !is_zero(collisions_out);
	}

	/// A random bit vector: a few bits anywhere (the low four, FREE .. UNKNOWN, with a small probability).
	BitVector256 random_vector(std::mt19937& rng)
	{
		BitVector256 v{};
		const uint32_t bits = rng() % 7;
		for (uint32_t i = 0; i < bits; ++i)
			set_bit(v, rng() % 10 == 0 ? rng() % 4 : rng() % 256);
		return v;
	}

	/// A vector whose bits lie near the bits of `base` (moved by -35 .. 35), so that windows of different size decide.
	BitVector256 nearby_vector(const BitVector256& base, std::mt19937& rng)
	{
		BitVector256 v{};
		for (uint32_t bit = 0; bit < 256; ++bit)
			if (get_bit(base, bit))
			{
				const int moved = static_cast<int>(bit) + static_cast<int>(rng() % 71) - 35;
				if (moved >= 0 && moved < 256 && rng() % 4 != 0)
					set_bit(v, static_cast<uint32_t>(moved));
			}
		if (rng() % 5 == 0)
			set_bit(v, rng() % 256);
		return v;
	}

	std::vector<uint32_t> flatten(const std::vector<BitVector256>& vectors)
	{
		std::vector<uint32_t> words;
		for (const auto& v : vectors)
			words.insert(words.end(), v.begin(), v.end());
		return words;
	}

	BitVector256 vector_of_voxel(const std::vector<uint32_t>& words, std::size_t voxel)
	{
		BitVector256 v{};
		std::copy_n(words.begin() + voxel * 8, 8, v.begin());
		return v;
	}

	constexpr Dim3ui kSmall{ 6, 6, 6 }; // 216 voxels
}

TEST_F(VulkanTest, ShiftLeftOfASingleVoxelMatchesTheLegacyExpectations)
{
	// CUDA bitvector_bitshift for shifts 3 and 13
	for (const uint8_t shift : { 3, 13 })
	{
		BitVoxelMap map(ctx(), Dim3ui{ 1, 1, 1 }, 1.0f);
		BitVector256 v{};
		for (uint32_t bit : { 0u, 1u, 2u, 3u, 4u, 14u, 24u, 254u, 255u })
			set_bit(v, bit); // FREE, OCCUPIED, COLLISION, UNKNOWN, SV_START, SV_START + 10, SV_START + 20, SV_END, UNDEFINED
		map.upload_words(v);
		EXPECT_TRUE(map.shift_left_sweptvolume_ids(shift));
		const auto words = map.download_words();
		BitVector256 r{};
		std::copy(words.begin(), words.end(), r.begin());

		for (uint32_t bit = 0; bit < 4; ++bit)
			EXPECT_FALSE(get_bit(r, bit)) << "bit " << bit << " must be gone";
		for (uint32_t bit : { 4u, 14u, 24u, 254u, 255u })
			if (bit != 255u - shift && bit != 254u - shift && bit != 24u - shift && bit != 14u - shift && bit != 4u - shift)
				EXPECT_FALSE(get_bit(r, bit)) << "the original bit " << bit << " must not be set any more (shift " << int(shift) << ")";
		if (24 - shift > 3) // eBVM_SWEPT_VOLUME_START + 20 - shift > eBVM_UNKNOWN
			EXPECT_TRUE(get_bit(r, 24 - shift));
		else
			EXPECT_FALSE(get_bit(r, 24 - shift));
		EXPECT_TRUE(get_bit(r, 254 - shift));
		EXPECT_TRUE(get_bit(r, 255 - shift));
		EXPECT_EQ(r, cuda_left_shift(v, shift));
	}
}

TEST_F(VulkanTest, ShiftLeftMatchesTheCudaPortForEveryShiftAndRandomVectors)
{
	std::mt19937 rng(777);
	std::vector<BitVector256> vectors(kSmall.voxel_count());
	for (auto& v : vectors)
	{
		v = random_vector(rng);
		for (uint32_t extra = 0; extra < 20; ++extra) // denser, so that all words carry bits
			if (rng() % 2)
				set_bit(v, rng() % 256);
	}
	vectors[0] = BitVector256{ 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
	BitVoxelMap map(ctx(), kSmall, 1.0f);
	for (uint32_t shift = 0; shift <= 56; ++shift)
	{
		map.upload_words(flatten(vectors));
		ASSERT_TRUE(map.shift_left_sweptvolume_ids(static_cast<uint8_t>(shift)));
		const auto words = map.download_words();
		for (std::size_t i = 0; i < vectors.size(); ++i)
			ASSERT_EQ(vector_of_voxel(words, i), cuda_left_shift(vectors[i], static_cast<uint8_t>(shift))) << "voxel " << i << " shift " << shift;
	}
}

TEST_F(VulkanTest, ShiftLeftAbove56ChangesNothing)
{
	std::mt19937 rng(5);
	std::vector<BitVector256> vectors(kSmall.voxel_count());
	for (auto& v : vectors)
		v = random_vector(rng);
	BitVoxelMap map(ctx(), kSmall, 1.0f);
	map.upload_words(flatten(vectors));
	EXPECT_FALSE(map.shift_left_sweptvolume_ids(57));
	EXPECT_FALSE(map.shift_left_sweptvolume_ids(255));
	EXPECT_EQ(map.download_words(), flatten(vectors));

	BitVoxelList list(ctx(), kSmall, 1.0f);
	list.insert_coordinate_list(std::vector<Coord3ui>{ { 1, 1, 1 } }, 30);
	const auto before = list.download_bit_vectors();
	EXPECT_FALSE(list.shift_left_sweptvolume_ids(57));
	EXPECT_EQ(list.download_bit_vectors(), before);
}

TEST_F(VulkanTest, WindowedTypeCollisionOfNearbySweptVolumeIdsMatchesTheLegacyExpectations)
{
	// CUDA collision_bitshift: eight voxels with id type_1 in map_1, the same voxels with id i in map_2, window 20
	const Dim3ui dims{ 8, 8, 8 };
	BitVoxelMap map_1(ctx(), dims, 1.0f), map_2(ctx(), dims, 1.0f);
	std::vector<Point3f> points;
	for (float x : { 2.f, 3.f })
		for (float y : { 2.f, 3.f })
			for (float z : { 2.f, 3.f })
				points.push_back({ x, y, z });
	const uint32_t type_1 = eBVM_SWEPT_VOLUME_START + 40;
	map_1.insert_point_cloud(points, static_cast<uint8_t>(type_1));
	const uint32_t window = 20;
	BitVector256 types{};
	for (uint32_t i = type_1 - window - 9; i <= type_1 + window + 9; ++i)
	{
		map_2.clear_map();
		map_2.insert_point_cloud(points, static_cast<uint8_t>(i));
		const auto result = map_1.collide_with_types(map_2, window);
		for (std::size_t w = 0; w < 8; ++w)
			types[w] |= result.types[w];
		if (result.count > 0)
		{
			BitVector256 only_other_bits = types;
			only_other_bits[type_1 >> 5] &= ~(1u << (type_1 & 31));
			EXPECT_TRUE(is_zero(only_other_bits)) << "i = " << i;
		}
		if (i < type_1 - window || i > type_1 + window)
			EXPECT_EQ(result.count, 0u) << "i = " << i;
		else
			EXPECT_EQ(result.count, points.size()) << "i = " << i;
	}
}

TEST_F(VulkanTest, ShiftedSweptVolumeIdsCollideWithTheirOriginalIds)
{
	// CUDA bitvoxelmap_bitshift: the same voxels with id 54 - shift in map_1 and id 54 shifted by `shift` in map_2, window 1
	const Dim3ui dims{ 5, 5, 5 };
	BitVoxelMap map_1(ctx(), dims, 1.0f), map_2(ctx(), dims, 1.0f);
	const std::vector<Point3f> points{ { 0.3f, 0.3f, 0.3f }, { 1.3f, 1.3f, 1.3f }, { 2.3f, 2.3f, 2.3f }, { 3.3f, 3.3f, 3.3f } };
	const uint32_t shift_start = 50;
	const uint32_t type_int = eBVM_SWEPT_VOLUME_START + shift_start;
	for (uint32_t shift = 0; shift < shift_start + eBVM_SWEPT_VOLUME_START - 5; ++shift)
	{
		map_1.clear_map();
		map_2.clear_map();
		map_2.insert_point_cloud(points, static_cast<uint8_t>(type_int));
		map_1.insert_point_cloud(points, static_cast<uint8_t>(type_int - shift));
		ASSERT_TRUE(map_2.shift_left_sweptvolume_ids(static_cast<uint8_t>(shift)));
		const auto result = map_1.collide_with_types(map_2, 1);
		EXPECT_EQ(result.count, points.size()) << "shift " << shift;
	}
}

TEST_F(VulkanTest, WindowedTypeCollisionMatchesTheCudaPortForRandomVectorsAndAllWindows)
{
	std::mt19937 rng(2024);
	BitVoxelMap map_1(ctx(), kSmall, 1.0f), map_2(ctx(), kSmall, 1.0f);
	uint32_t windows_with_collisions = 0;
	for (uint32_t window = 0; window <= 32; ++window)
	{
		std::vector<BitVector256> v1(kSmall.voxel_count()), v2(kSmall.voxel_count());
		for (std::size_t i = 0; i < v1.size(); ++i)
		{
			v1[i] = random_vector(rng);
			v2[i] = rng() % 5 < 3 ? nearby_vector(v1[i], rng) : random_vector(rng);
		}
		map_1.upload_words(flatten(v1));
		map_2.upload_words(flatten(v2));

		uint32_t expected_count = 0;
		BitVector256 expected_types{};
		std::vector<BitVector256> expected_v1 = v1;
		for (std::size_t i = 0; i < v1.size(); ++i)
		{
			BitVector256 collided{};
			if (cuda_margin_collision(v1[i], v2[i], collided, static_cast<uint8_t>(window)))
			{
				++expected_count;
				for (std::size_t w = 0; w < 8; ++w)
					expected_types[w] |= collided[w];
				set_bit(expected_v1[i], eBVM_COLLISION);
			}
		}
		const auto result = map_1.collide_with_types(map_2, window);
		EXPECT_EQ(result.count, expected_count) << "window " << window;
		EXPECT_EQ(result.types, expected_types) << "window " << window;
		EXPECT_EQ(map_1.download_words(), flatten(expected_v1)) << "window " << window; // eBVM_COLLISION marks, nothing else
		EXPECT_EQ(map_2.download_words(), flatten(v2)) << "window " << window;         // the other map is untouched
		if (expected_count > 0)
			++windows_with_collisions;
	}
	EXPECT_GT(windows_with_collisions, 20u); // the vectors are made so that the comparison is not trivially "no collisions"
}

TEST_F(VulkanTest, WindowedTypeCollisionKeepsTheCudaQuirkThatTheLowFourBitsOfTheFirstVoxelTakePart)
{
	// v1 has UNKNOWN (bit 3), v2 has swept volume id 5: with a window of 2 they are within reach, with 1 they are not,
	// without a window the low bits never collide.
	BitVoxelMap map_1(ctx(), Dim3ui{ 1, 1, 1 }, 1.0f), map_2(ctx(), Dim3ui{ 1, 1, 1 }, 1.0f);
	BitVector256 v1{}, v2{};
	set_bit(v1, eBVM_UNKNOWN);
	set_bit(v2, 5);
	BitVector256 collided{};
	ASSERT_TRUE(cuda_margin_collision(v1, v2, collided, 2));
	ASSERT_FALSE(cuda_margin_collision(v1, v2, collided, 1));
	for (const uint32_t window : { 0u, 1u, 2u, 3u })
	{
		map_1.upload_words(v1);
		map_2.upload_words(v2);
		const auto result = map_1.collide_with_types(map_2, window);
		EXPECT_EQ(result.count, window >= 2 ? 1u : 0u) << "window " << window;
	}
	// and the other way round the low bits of v2 are masked
	map_1.upload_words(v2);
	map_2.upload_words(v1);
	EXPECT_EQ(map_1.collide_with_types(map_2, 5).count, 0u);
}

TEST_F(VulkanTest, WindowedTypeCollisionRefusesWindowsAbove32AndItself)
{
	BitVoxelMap map_1(ctx(), kSmall, 1.0f), map_2(ctx(), kSmall, 1.0f), other_dims(ctx(), Dim3ui{ 5, 6, 6 }, 1.0f);
	EXPECT_THROW(map_1.collide_with_types(map_2, 33), VulkanError);
	EXPECT_THROW(map_1.collide_with_types(map_1, 1), VulkanError);
	EXPECT_THROW(map_1.collide_with_types(other_dims, 1), VulkanError);
	EXPECT_NO_THROW(map_1.collide_with_types(map_2, 32));
}

TEST_F(VulkanTest, ListBitcheckAfterAShiftMatchesTheLegacyExpectations)
{
	// CUDA bitvoxellist_bitshift_collision: one voxel, window 1
	const Dim3ui dims{ 5, 5, 5 };
	BitVoxelList list_1(ctx(), dims, 1.0f), list_2(ctx(), dims, 1.0f);
	const std::vector<Point3f> points{ { 0.3f, 0.3f, 0.3f } };
	const uint32_t shift_start = 50;
	const uint32_t type_int = eBVM_SWEPT_VOLUME_START + shift_start;
	for (uint32_t shift = 0; shift < shift_start + eBVM_SWEPT_VOLUME_START - 5; ++shift)
	{
		list_1.clear();
		list_2.clear();
		list_2.insert_point_cloud(points, static_cast<uint8_t>(type_int));
		list_1.insert_point_cloud(points, static_cast<uint8_t>(type_int - shift));
		ASSERT_TRUE(list_2.shift_left_sweptvolume_ids(static_cast<uint8_t>(shift)));
		EXPECT_EQ(list_1.collide_with_bitcheck(list_2, 1), 1u) << "shift " << shift;
	}
}

TEST_F(VulkanTest, ListBitcheckMatchesTheCudaPortForRandomListsAndAllMargins)
{
	std::mt19937 rng(99);
	const Dim3ui dims{ 12, 12, 12 };
	BitVoxelList list_1(ctx(), dims, 1.0f), list_2(ctx(), dims, 1.0f);
	uint32_t margins_with_collisions = 0;

	// ids 0 .. 1727; list_1 has the ids with i % 3 != 0, list_2 the ids with i % 2 == 0 (common: the ids with i % 2 == 0 and i % 3 != 0)
	std::vector<BitVector256> v1(dims.voxel_count()), v2(dims.voxel_count());
	for (std::size_t i = 0; i < v1.size(); ++i)
	{
		v1[i] = random_vector(rng);
		v2[i] = rng() % 5 < 3 ? nearby_vector(v1[i], rng) : random_vector(rng);
	}
	for (uint32_t meaning = 0; meaning < 256; ++meaning)
	{
		std::vector<Coord3ui> c1, c2;
		for (uint32_t id = 0; id < v1.size(); ++id)
		{
			const Coord3ui c{ id % dims.x, (id / dims.x) % dims.y, id / (dims.x * dims.y) };
			if (id % 3 != 0 && get_bit(v1[id], meaning))
				c1.push_back(c);
			if (id % 2 == 0 && get_bit(v2[id], meaning))
				c2.push_back(c);
		}
		if (!c1.empty())
			list_1.insert_coordinate_list(c1, static_cast<uint8_t>(meaning));
		if (!c2.empty())
			list_2.insert_coordinate_list(c2, static_cast<uint8_t>(meaning));
	}
	for (uint32_t margin = 0; margin <= 32; ++margin)
	{
		uint32_t expected = 0;
		for (uint32_t id = 0; id < v1.size(); ++id)
		{
			if (id % 3 == 0 || id % 2 != 0)
				continue;
			// voxels without any bit are not in the lists
			if (is_zero(v1[id]) || is_zero(v2[id]))
				continue;
			BitVector256 collided{};
			const bool hit = margin == 0 ? [&] { for (int w = 0; w < 8; ++w) if (v1[id][w] & v2[id][w]) return true; return false; }()
										 : cuda_margin_collision(v1[id], v2[id], collided, static_cast<uint8_t>(margin));
			expected += hit ? 1 : 0;
		}
		EXPECT_EQ(list_1.collide_with_bitcheck(list_2, margin), expected) << "margin " << margin;
		if (expected > 0)
			++margins_with_collisions;
	}
	EXPECT_GT(margins_with_collisions, 20u);
}

TEST_F(VulkanTest, ListBitcheckWithoutMarginCountsEveryCommonBitAndWithMarginOnlySweptVolumeIds)
{
	// CUDA: margin 0 uses BitvectorCollision (AND of all 256 bits), margin > 0 the windowed check, which ignores bits 0..3 of the other list
	const Dim3ui dims{ 4, 4, 4 };
	BitVoxelList list_1(ctx(), dims, 1.0f), list_2(ctx(), dims, 1.0f);
	const std::vector<Coord3ui> coord{ { 1, 2, 3 } };
	list_1.insert_coordinate_list(coord, eBVM_OCCUPIED);
	list_2.insert_coordinate_list(coord, eBVM_OCCUPIED);
	EXPECT_EQ(list_1.collide_with_bitcheck(list_2, 0), 1u);
	EXPECT_EQ(list_1.collide_with_bitcheck(list_2, 1), 0u);

	// empty lists, other ids, and the lists are not modified
	BitVoxelList empty(ctx(), dims, 1.0f), elsewhere(ctx(), dims, 1.0f);
	elsewhere.insert_coordinate_list(std::vector<Coord3ui>{ { 0, 0, 0 } }, eBVM_OCCUPIED);
	EXPECT_EQ(list_1.collide_with_bitcheck(empty, 0), 0u);
	EXPECT_EQ(empty.collide_with_bitcheck(list_1, 3), 0u);
	EXPECT_EQ(list_1.collide_with_bitcheck(elsewhere, 0), 0u);
	EXPECT_EQ(list_1.size(), 1u);
	EXPECT_EQ(list_2.size(), 1u);

	EXPECT_THROW((void)list_1.collide_with_bitcheck(list_2, 33), VulkanError);
	BitVoxelList other_dims(ctx(), Dim3ui{ 4, 4, 5 }, 1.0f);
	EXPECT_THROW((void)list_1.collide_with_bitcheck(other_dims, 0), VulkanError);
}
