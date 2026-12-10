// CUDA parity, scenario 13: the counting voxel list and the clone of the voxel maps against CUDA. The lines were printed by tests/cuda_parity/cuda_counting_dump.cu
// (the same inputs from tests/cuda_parity/parity_counting_inputs.h) into golden/counting_cuda.txt.
#include "vulkan_fixture.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_counting_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "counting_cuda.txt");
		std::vector<std::string> lines;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			if (text.rfind(prefix, 0) == 0)
				lines.push_back(text);
		}
		return lines;
	}

	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan)
	{
		ASSERT_FALSE(vulkan.empty());
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
			if (cuda[i] != vulkan[i] && different++ < 40)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		EXPECT_EQ(different, 0u);
	}

	Dim3ui to_dims(const std::array<uint32_t, 3>& d) { return { d[0], d[1], d[2] }; }

	std::vector<Point3f> to_points(const gvl_parity::CountPoints& in)
	{
		std::vector<Point3f> points;
		for (const auto& p : in)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	std::vector<gvl_parity::CountEntry> entries(const CountingVoxelList& list)
	{
		const auto ids = list.download_ids();
		const auto coords = list.download_coordinates();
		const auto counts = list.download_counts();
		std::vector<gvl_parity::CountEntry> out;
		for (std::size_t i = 0; i < ids.size(); ++i)
			out.push_back({ ids[i], coords[i].x, coords[i].y, coords[i].z, static_cast<int>(counts[i]) });
		return out;
	}
}

TEST_F(VulkanTest, CudaParityCountingList)
{
	const Dim3ui dims = to_dims(gvl_parity::kCountDims);
	std::vector<std::string> mine;
	const auto print = [&](const std::string& label, const CountingVoxelList& list) { mine.push_back(gvl_parity::count_line(label, entries(list))); };
	const auto counting = [&](const gvl_parity::CountPoints& points) {
		CountingVoxelList list(ctx(), dims, 1.0f);
		list.insert_point_cloud(to_points(points), eBVM_OCCUPIED);
		return list;
	};
	const auto bits = [&](const gvl_parity::CountPoints& points) {
		BitVoxelList list(ctx(), dims, 1.0f);
		list.insert_point_cloud(to_points(points), eBVM_OCCUPIED);
		return list;
	};
	const auto filled = [&] {
		CountingVoxelList list = counting(gvl_parity::count_first_insert());
		list.insert_point_cloud(to_points(gvl_parity::count_second_insert()), eBVM_OCCUPIED);
		return list;
	};

	{
		CountingVoxelList list = counting(gvl_parity::count_first_insert());
		print("first_insert", list);
		list.insert_point_cloud(to_points(gvl_parity::count_second_insert()), eBVM_OCCUPIED);
		print("second_insert", list);
		std::vector<Coord3ui> coords;
		for (const auto& p : gvl_parity::count_other_points())
			coords.push_back({ static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2]) });
		CountingVoxelList by_coords = filled();
		by_coords.insert_coordinate_list(coords, eBVM_OCCUPIED);
		print("coordinate_insert", by_coords);
	}

	const BitVoxelList bit_list = bits(gvl_parity::count_bit_points());
	for (const int t : gvl_parity::count_thresholds())
	{
		CountingVoxelList removed = filled();
		removed.remove_underpopulated(static_cast<int8_t>(t));
		print("underpopulated t=" + std::to_string(t), removed);
		mine.push_back("count collide t=" + std::to_string(t) + " collisions=" + std::to_string(filled().collide_with(bit_list, static_cast<int8_t>(t))));
	}

	for (const auto& o : gvl_parity::count_offsets())
	{
		CountingVoxelList merged = filled();
		merged.merge(counting(gvl_parity::count_other_points()), { o[0], o[1], o[2] });
		print("merge_counting " + gvl_parity::offset_label(o) + " ok=1", merged);
		CountingVoxelList with_bits = filled();
		with_bits.merge(bits(gvl_parity::count_bit_points()), { o[0], o[1], o[2] });
		print("merge_bits " + gvl_parity::offset_label(o) + " ok=1", with_bits);
	}

	{
		CountingVoxelList difference = filled();
		difference.subtract(counting(gvl_parity::count_other_points()));
		print("subtract_counting", difference);
		print("subtract_counting_offset", filled()); // CUDA rejects the offset and removes nothing; Vulkan has no such parameter
		CountingVoxelList minus_nothing = filled();
		minus_nothing.subtract(counting({}));
		print("subtract_counting_empty", minus_nothing);
		CountingVoxelList minus_itself = filled();
		minus_itself.subtract(filled());
		print("subtract_counting_same", minus_itself);

		CountingVoxelList minus_bits = filled();
		minus_bits.subtract_from_counting_list(bit_list);
		print("subtract_bits", minus_bits);
	}

	{
		const CountingVoxelList source = filled();
		CountingVoxelList target = counting(gvl_parity::count_bit_points());
		const auto equals = [&](const std::string& label, bool value) { mine.push_back("count equals " + label + "=" + (value ? "1" : "0")); };
		equals("before", target.equals(source));
		EXPECT_TRUE(target.clone(source));
		print("cloned", target);
		equals("cloned", target.equals(source));
		{
			// the same voxels, one of them counted once more: only the counts differ
			CountingVoxelList once_more = filled();
			once_more.insert_point_cloud(to_points({ gvl_parity::count_centre(0, 15, 7) }), eBVM_OCCUPIED);
			equals("other_count", once_more.equals(source));
			mine.back() += " size=" + std::to_string(once_more.size());
		}
		target.insert_point_cloud(to_points({ gvl_parity::count_centre(1, 1, 1) }), eBVM_OCCUPIED);
		print("cloned_then_insert", target);
		print("source_afterwards", source);
		equals("after_insert", target.equals(source));
		CountingVoxelList other_dims(ctx(), { 16, 16, 4 }, 1.0f);
		other_dims.insert_point_cloud(to_points({ gvl_parity::count_centre(2, 2, 2) }), eBVM_OCCUPIED);
		EXPECT_FALSE(other_dims.clone(source));
		print("clone_refused", other_dims);
	}
	compare(read_lines("count "), mine);
}

TEST_F(VulkanTest, CudaParityMapClone)
{
	std::vector<std::string> mine;
	const auto words_line = [&](const std::string& label, const std::vector<uint32_t>& words) {
		mine.push_back(gvl_parity::clone_line(label, words.data(), words.size() * sizeof(uint32_t)));
	};
	const Dim3ui dims = to_dims(gvl_parity::kCloneDims), other = to_dims(gvl_parity::kCloneOtherDims);
	const auto points = [&](uint64_t seed, const std::array<uint32_t, 3>& d) { return to_points(gvl_parity::clone_points(seed, d)); };

	{
		const auto make = [&](Dim3ui d, const std::array<uint32_t, 3>& a, uint64_t seed) {
			BitVoxelMap map(ctx(), d, 1.0f);
			map.insert_point_cloud(points(seed, a), eBVM_OCCUPIED);
			return map;
		};
		const BitVoxelMap source = make(dims, gvl_parity::kCloneDims, 311);
		BitVoxelMap target = make(dims, gvl_parity::kCloneDims, 312);
		words_line("bitmap target_before", target.download_words());
		EXPECT_TRUE(target.clone(source));
		words_line("bitmap target_cloned", target.download_words());
		words_line("bitmap source", source.download_words());
		BitVoxelMap refused = make(other, gvl_parity::kCloneOtherDims, 313);
		EXPECT_FALSE(refused.clone(source));
		words_line("bitmap refused", refused.download_words());
	}
	{
		const auto make = [&](Dim3ui d, const std::array<uint32_t, 3>& a, uint64_t seed) {
			ProbVoxelMap map(ctx(), d, 1.0f);
			map.insert_point_cloud(points(seed, a), eBVM_OCCUPIED);
			return map;
		};
		const auto line = [&](const std::string& label, const ProbVoxelMap& map) {
			const auto values = map.download_occupancy();
			mine.push_back(gvl_parity::clone_line(label, values.data(), values.size()));
		};
		const ProbVoxelMap source = make(dims, gvl_parity::kCloneDims, 311);
		ProbVoxelMap target = make(dims, gvl_parity::kCloneDims, 312);
		line("probmap target_before", target);
		EXPECT_TRUE(target.clone(source));
		line("probmap target_cloned", target);
		line("probmap source", source);
		ProbVoxelMap refused = make(other, gvl_parity::kCloneOtherDims, 313);
		EXPECT_FALSE(refused.clone(source));
		line("probmap refused", refused);
	}
	{
		const auto make = [&](Dim3ui d, const std::array<uint32_t, 3>& a, uint64_t seed) {
			DistanceVoxelMap map(ctx(), d, 1.0f);
			map.insert_point_cloud(points(seed, a));
			map.compute_distances(DistanceAlgorithm::ParallelBanding);
			return map;
		};
		const DistanceVoxelMap source = make(dims, gvl_parity::kCloneDims, 311);
		DistanceVoxelMap target = make(dims, gvl_parity::kCloneDims, 312);
		words_line("distmap target_before", target.download_words());
		EXPECT_TRUE(target.clone(source));
		words_line("distmap target_cloned", target.download_words());
		words_line("distmap source", source.download_words());
		DistanceVoxelMap refused = make(other, gvl_parity::kCloneOtherDims, 313);
		EXPECT_FALSE(refused.clone(source));
		words_line("distmap refused", refused.download_words());
	}
	compare(read_lines("clone "), mine);
}
