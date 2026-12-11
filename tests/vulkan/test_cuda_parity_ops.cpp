// CUDA parity, scenarios 6 and 7 (functions added on 2026-12-09): bit map shift and windowed type collision, probabilistic map erosion, dilation and
// closing. The Vulkan results are compared with the lines the CUDA library printed (tests/cuda_parity/cuda_ops_dump.cu, golden/ops_cuda.txt; the same
// inputs from tests/cuda_parity/parity_ops_inputs.h). A difference is a real finding: the test reports every differing line.
#include "vulkan_fixture.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelIndex.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_ops_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& name, const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / name);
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

	void insert(GpuVoxels& gvl, const char* map, const std::vector<gvl_parity::PointSet>& sets)
	{
		for (const auto& set : sets)
		{
			std::vector<Point3f> points;
			for (const auto& p : set.points)
				points.push_back({ p[0], p[1], p[2] });
			ASSERT_TRUE(gvl.insert_point_cloud_into_map(points, map, static_cast<uint8_t>(set.meaning)));
		}
	}

	uint64_t bit_map_hash(const BitVoxelMap& map)
	{
		const auto words = map.download_words();
		std::vector<std::vector<int>> voxels;
		for (std::size_t v = 0; v + BitVoxelMap::kWordsPerVoxel <= words.size(); v += BitVoxelMap::kWordsPerVoxel)
		{
			std::vector<int> bits;
			for (int b = 0; b < 256; ++b)
				if ((words[v + b / 32] >> (b % 32)) & 1u)
					bits.push_back(b);
			voxels.push_back(bits);
		}
		return gvl_parity::hash_bit_map(voxels);
	}

	std::vector<int> occupancies(const ProbVoxelMap& map)
	{
		std::vector<int> out;
		for (const int8_t v : map.download_occupancy())
			out.push_back(v);
		return out;
	}

	std::vector<Coord3ui> to_coordinates(const gvl_parity::CoordinateSet& set)
	{
		std::vector<Coord3ui> out;
		for (const auto& c : set.coordinates)
			out.push_back({ c[0], c[1], c[2] });
		return out;
	}

	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan)
	{
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		// A golden line ending in " UNSTABLE" is a call whose CUDA result differs from run to run (a race between kernel threads that update the same voxel
		// without atomics, measured: 8 different results in 9 runs); only the label in front is compared.
		const std::string unstable = " UNSTABLE";
		const auto is_unstable = [&](const std::string& line) { return line.size() > unstable.size() && line.compare(line.size() - unstable.size(), unstable.size(), unstable) == 0; };
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
		{
			const bool same = is_unstable(cuda[i]) ? vulkan[i].rfind(cuda[i].substr(0, cuda[i].size() - unstable.size()), 0) == 0 : vulkan[i] == cuda[i];
			if (!same && different++ < 20)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		}
		EXPECT_EQ(different, 0u);
	}

	std::vector<gvl_parity::ListEntry> list_entries(const BitVoxelList& list)
	{
		const auto coordinates = list.download_coordinates();
		const auto vectors = list.download_bit_vectors();
		std::vector<gvl_parity::ListEntry> entries;
		for (std::size_t e = 0; e < coordinates.size(); ++e)
		{
			std::vector<int> bits;
			for (int b = 0; b < 256; ++b)
				if ((vectors[e][b / 32] >> (b % 32)) & 1u)
					bits.push_back(b);
			entries.push_back({ coordinates[e].x, coordinates[e].y, coordinates[e].z, bits });
		}
		return entries;
	}

	BitVoxelList& fresh_list(GpuVoxels& gvl, const char* name, const std::vector<gvl_parity::PointSet>& sets)
	{
		gvl.del_map(name);
		EXPECT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, name), nullptr);
		insert(gvl, name, sets);
		return *gvl.get_map(name)->as<BitVoxelList>();
	}

	constexpr Dim3ui kDims{ gvl_parity::kDim, gvl_parity::kDim, gvl_parity::kDim };
}

// Scenario 6a: shiftLeftSweptVolumeIDs
TEST_F(VulkanTest, CudaParityBitShift)
{
	std::vector<std::string> mine;
	for (const int shift : gvl_parity::shift_sizes())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "shift"), nullptr);
		insert(gvl, "shift", gvl_parity::bit_map_sets());
		auto& map = *gvl.get_map("shift")->as<BitVoxelMap>();
		ASSERT_EQ(map.shift_left_sweptvolume_ids(static_cast<uint8_t>(shift)), shift <= 56); // above 56 both libraries log an error and change nothing
		mine.push_back(gvl_parity::shift_line(shift, bit_map_hash(map)));
	}
	compare(read_lines("ops_cuda.txt", "bitshift "), mine);
}

// Scenario 6b: collisionCheckBitvector with SVCollider(1.0, window)
TEST_F(VulkanTest, CudaParityWindowedTypeCollision)
{
	std::vector<std::string> mine;
	for (const uint32_t window : gvl_parity::window_sizes())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "wa"), nullptr);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "wb"), nullptr);
		insert(gvl, "wa", gvl_parity::map_sets(false, 0));
		insert(gvl, "wb", gvl_parity::map_sets(false, 1));
		auto& a = *gvl.get_map("wa")->as<BitVoxelMap>();
		const auto& b = *gvl.get_map("wb")->as<BitVoxelMap>();
		const BitVoxelMap::TypeCollision result = a.collide_with_types(b, window);
		std::vector<int> types;
		for (int bit = 0; bit < 256; ++bit)
			if ((result.types[bit / 32] >> (bit % 32)) & 1u)
				types.push_back(bit);
		mine.push_back(gvl_parity::window_line(window, result.count, types, bit_map_hash(a)));
	}
	compare(read_lines("ops_cuda.txt", "window "), mine);

	// meanings whose bit distances are 0, 1, 2 and 32 (window_sets)
	std::vector<std::string> close;
	for (const uint32_t window : gvl_parity::window_sizes())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "wc"), nullptr);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "wd"), nullptr);
		insert(gvl, "wc", gvl_parity::window_sets(0));
		insert(gvl, "wd", gvl_parity::window_sets(1));
		auto& c = *gvl.get_map("wc")->as<BitVoxelMap>();
		const auto& d = *gvl.get_map("wd")->as<BitVoxelMap>();
		const BitVoxelMap::TypeCollision result = c.collide_with_types(d, window);
		std::vector<int> types;
		for (int bit = 0; bit < 256; ++bit)
			if ((result.types[bit / 32] >> (bit % 32)) & 1u)
				types.push_back(bit);
		close.push_back(gvl_parity::window_line(window, result.count, types, bit_map_hash(c), true));
	}
	compare(read_lines("ops_cuda.txt", "winclose "), close);
}

// Scenario 7a: erodeInto / erodeLonelyInto. CUDA's erode() handed the two thresholds to kernelErode(occupied_threshold, erode_threshold) in the wrong order
// (erode_threshold first): the unmodified library (golden/ops_cuda_unfixed_erode.txt) erodes nothing for occ = 0 and everything for occ >= 1, whatever the erosion
// threshold. `swapped` runs Vulkan with the two thresholds crossed, which must reproduce that file exactly; the fixed library (golden/ops_cuda.txt) must equal Vulkan as it is.
void check_erosion(Context& context, bool swapped)
{
	GpuVoxels gvl(context);
	gvl.initialize(kDims, 1.0f);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "erode_src"), nullptr);
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "erode_dst"), nullptr);
	insert(gvl, "erode_src", gvl_parity::erosion_sets());
	const ProbVoxelMap& src = *gvl.get_map("erode_src")->as<ProbVoxelMap>();
	ProbVoxelMap& dst = *gvl.get_map("erode_dst")->as<ProbVoxelMap>();
	std::vector<std::string> mine;
	mine.push_back(gvl_parity::prob_line("erode source", occupancies(src)));
	for (const float occupied : gvl_parity::occupied_thresholds())
	{
		for (const float erode : gvl_parity::erode_thresholds())
		{
			if (swapped)
				src.erode_into(dst, occupied, erode);
			else
				src.erode_into(dst, erode, occupied);
			mine.push_back(gvl_parity::prob_line("erode thr=" + std::to_string(erode) + " occ=" + std::to_string(occupied), occupancies(dst)));
		}
		if (swapped)
			src.erode_into(dst, occupied, 1.1920929e-07f); // erodeLonelyInto(dest, occupied) = erodeInto(dest, FLT_EPSILON, occupied), crossed
		else
			src.erode_lonely_into(dst, occupied);
		mine.push_back(gvl_parity::prob_line("erode lonely occ=" + std::to_string(occupied), occupancies(dst)));
	}
	compare(read_lines(swapped ? "ops_cuda_unfixed_erode.txt" : "ops_cuda.txt", "prob erode "), mine);
}

TEST_F(VulkanTest, CudaParityProbMapErosion) { check_erosion(ctx(), false); }
TEST_F(VulkanTest, CudaParityProbMapErosionUnfixedCuda) { check_erosion(ctx(), true); }

// Scenario 7b: insertDilatedCoordinateList
TEST_F(VulkanTest, CudaParityProbMapDilation)
{
	std::vector<std::string> mine;
	for (const auto& set : gvl_parity::coordinate_sets())
		for (const int meaning : gvl_parity::dilate_meanings())
		{
			ProbVoxelMap map(ctx(), kDims, 1.0f);
			map.insert_dilated_coordinate_list(to_coordinates(set), static_cast<uint8_t>(meaning));
			mine.push_back(gvl_parity::prob_line("dilate " + set.name + " meaning=" + std::to_string(meaning), occupancies(map)));
		}
	compare(read_lines("ops_cuda.txt", "prob dilate "), mine);
}

// Scenario 7c: insertClosedCoordinateList (the same crossed thresholds in the unmodified CUDA library, see above)
void check_closing(Context& context, bool swapped)
{
	std::vector<std::string> mine;
	for (const auto& set : gvl_parity::coordinate_sets())
		for (const auto& c : gvl_parity::closing_calls())
		{
			ProbVoxelMap map(context, kDims, 1.0f);
			if (swapped)
				map.insert_closed_coordinate_list(to_coordinates(set), 1, c.occupied_threshold, c.erode_threshold);
			else
				map.insert_closed_coordinate_list(to_coordinates(set), 1, c.erode_threshold, c.occupied_threshold);
			mine.push_back(gvl_parity::prob_line("closed " + set.name + " erode=" + std::to_string(c.erode_threshold) + " occ=" + std::to_string(c.occupied_threshold), occupancies(map)));
		}
	compare(read_lines(swapped ? "ops_cuda_unfixed_erode.txt" : "ops_cuda.txt", "prob closed "), mine);
}

TEST_F(VulkanTest, CudaParityProbMapClosing) { check_closing(ctx(), false); }
TEST_F(VulkanTest, CudaParityProbMapClosingUnfixedCuda) { check_closing(ctx(), true); }

// Scenario 8a: TemplateVoxelList::equals / clone
TEST_F(VulkanTest, CudaParityListEquals)
{
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::equals_cases())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		BitVoxelList& first = fresh_list(gvl, "eq1", c.first);
		BitVoxelList* second = nullptr;
		if (c.clone)
		{
			ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "eq2"), nullptr);
			second = gvl.get_map("eq2")->as<BitVoxelList>();
			ASSERT_TRUE(second->clone(first));
		}
		else
			second = &fresh_list(gvl, "eq2", c.second);
		mine.push_back(gvl_parity::equals_line(c.name, first.equals(*second)));
	}
	compare(read_lines("ops_cuda.txt", "listeq "), mine);
}

// Scenario 8b/c/d: findMatchingVoxels (bit x bit), collideCountingPerMeaning, collideWithBitcheck
TEST_F(VulkanTest, CudaParityListMatchingCountingBitcheck)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	BitVoxelList& a = fresh_list(gvl, "ma", gvl_parity::list_sets());
	BitVoxelList& b = fresh_list(gvl, "mb", gvl_parity::merge_target_sets());
	BitVoxelList first(ctx(), kDims, 1.0f), second(ctx(), kDims, 1.0f);
	a.find_matching_voxels(b, first, second);
	compare(read_lines("ops_cuda.txt", "listmatch "), { gvl_parity::matching_line(list_entries(first), list_entries(second)) });

	const BitVoxelList::MeaningCollisions counted = a.collide_counting_per_meaning(b);
	compare(read_lines("ops_cuda.txt", "listcount "), { gvl_parity::counting_line(counted.total, std::vector<uint64_t>(counted.per_meaning.begin(), counted.per_meaning.end())) });

	std::vector<std::string> bitcheck;
	for (const int margin : gvl_parity::bitcheck_margins())
		bitcheck.push_back(gvl_parity::bitcheck_line(margin, a.collide_with_bitcheck(b, static_cast<uint32_t>(margin))));
	compare(read_lines("ops_cuda.txt", "listbitcheck "), bitcheck);

	// lists on the same coordinates and meanings 0, 1, 2, 3, 5, 6, 8, 9 bits apart (bitcheck_near_sets)
	BitVoxelList& na = fresh_list(gvl, "na", gvl_parity::bitcheck_near_sets(0));
	BitVoxelList& nb = fresh_list(gvl, "nb", gvl_parity::bitcheck_near_sets(1));
	std::vector<std::string> near_bits;
	for (const int margin : gvl_parity::bitcheck_margins())
		near_bits.push_back(gvl_parity::bitcheck_line(margin, na.collide_with_bitcheck(nb, static_cast<uint32_t>(margin)), true));
	compare(read_lines("ops_cuda.txt", "listbitcheck_near "), near_bits);
}

// Scenario 8f: collideWithTypes(list x list), added to Vulkan on 2026-12-11
TEST_F(VulkanTest, CudaParityListCollideWithTypes)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	std::vector<std::string> mine;
	const auto line = [&](const std::string& name, const BitVoxelList& a, const BitVoxelList& b) {
		const BitVoxelList::TypeCollision result = a.collide_with_types(b);
		mine.push_back(gvl_parity::list_types_line(name, result.count, result.types));
	};
	BitVoxelList& a = fresh_list(gvl, "ta", gvl_parity::list_sets());
	BitVoxelList& b = fresh_list(gvl, "tb", gvl_parity::merge_target_sets());
	line("a_b", a, b);
	line("b_a", b, a);
	line("a_a2", a, fresh_list(gvl, "ta2", gvl_parity::list_sets()));
	BitVoxelList& na = fresh_list(gvl, "tna", gvl_parity::bitcheck_near_sets(0));
	BitVoxelList& nb = fresh_list(gvl, "tnb", gvl_parity::bitcheck_near_sets(1));
	line("near", na, nb);
	line("near_reversed", nb, na);
	line("with_empty", a, fresh_list(gvl, "tempty", {}));
	line("empty_with", fresh_list(gvl, "tempty2", {}), a);
	line("disjoint", fresh_list(gvl, "tfa", { gvl_parity::PointSet{ 3, { { 1.5f, 1.5f, 1.5f }, { 2.5f, 1.5f, 1.5f } } } }),
		fresh_list(gvl, "tfb", { gvl_parity::PointSet{ 4, { { 8.5f, 8.5f, 8.5f } } } }));
	line("high_bits", fresh_list(gvl, "tha", { gvl_parity::PointSet{ 250, { { 3.5f, 3.5f, 3.5f }, { 4.5f, 3.5f, 3.5f } } } }),
		fresh_list(gvl, "thb", { gvl_parity::PointSet{ 231, { { 3.5f, 3.5f, 3.5f }, { 9.5f, 3.5f, 3.5f } } } }));
	compare(read_lines("ops_cuda.txt", "listtypes "), mine);

	// nothing is marked and the lists are unchanged
	EXPECT_EQ(gvl_parity::hash_entries(list_entries(a)), gvl_parity::hash_entries(list_entries(fresh_list(gvl, "ta3", gvl_parity::list_sets()))));
	const BitVoxelList other_dimensions(ctx(), { kDims.x + 1, kDims.y, kDims.z }, 1.0f);
	EXPECT_THROW((void)a.collide_with_types(other_dimensions), VulkanError);
}

// Scenario 8e: shiftLeftSweptVolumeIDs of a list
TEST_F(VulkanTest, CudaParityListShift)
{
	std::vector<std::string> mine;
	for (const int shift : gvl_parity::list_shift_sizes())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		BitVoxelList& list = fresh_list(gvl, "ls", gvl_parity::list_sets());
		EXPECT_EQ(list.shift_left_sweptvolume_ids(static_cast<uint8_t>(shift)), shift <= 56);
		mine.push_back(gvl_parity::list_shift_line(shift, list_entries(list)));
	}
	compare(read_lines("ops_cuda.txt", "listshift "), mine);
}

// Scenario 9: getVoxelIndexSigned (CUDA int32_t) against voxel_index_signed (64 bit, equal while the value fits into 32 bit)
TEST_F(VulkanTest, CudaParityVoxelIndexSigned)
{
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::index_cases())
		mine.push_back(gvl_parity::index_line(c, voxel_index_signed({ c.dimensions[0], c.dimensions[1], c.dimensions[2] }, { c.offset[0], c.offset[1], c.offset[2] })));
	compare(read_lines("ops_cuda.txt", "index "), mine);
}
