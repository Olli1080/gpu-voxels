// CUDA parity, scenario 14 (the small functions added on 2026-12-11): centre of mass, clearBit / clearBits, bit map erosion and closing. The Vulkan results are
// compared with the lines the CUDA library printed (tests/cuda_parity/cuda_small_dump.cu, golden/small_cuda.txt; the same inputs from
// tests/cuda_parity/parity_small_inputs.h). A difference is a real finding: the test reports every differing line.
#include "vulkan_fixture.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/DistanceMapConverter.h>
#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/GeometryGeneration.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_small_inputs.h"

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
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
			if (vulkan[i] != cuda[i] && different++ < 20)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		EXPECT_EQ(different, 0u);
	}

	std::string com_text(const char* kind, const std::string& box, const std::optional<Point3f>& c)
	{
		return c ? gvl_parity::com_line(kind, box, true, c->x, c->y, c->z) : gvl_parity::com_line(kind, box, false, 0, 0, 0);
	}

	BitVoxelMap& fresh_bit_map(GpuVoxels& gvl, const char* name, const std::vector<gvl_parity::PointSet>& sets)
	{
		gvl.del_map(name);
		EXPECT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, name), nullptr);
		insert(gvl, name, sets);
		return *gvl.get_map(name)->as<BitVoxelMap>();
	}

	constexpr Dim3ui kDims{ gvl_parity::kDim, gvl_parity::kDim, gvl_parity::kDim };
}

// Scenario 14a: getCenterOfMass(lower, upper), bit-for-bit
TEST_F(VulkanTest, CudaParityCenterOfMass)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	const BitVoxelMap& bit = fresh_bit_map(gvl, "com_bit", gvl_parity::bit_map_sets());
	ASSERT_NE(gvl.add_map(MT_PROBAB_VOXELMAP, "com_prob"), nullptr);
	insert(gvl, "com_prob", gvl_parity::prob_map_sets());
	const ProbVoxelMap& prob = *gvl.get_map("com_prob")->as<ProbVoxelMap>();
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "com_list"), nullptr);
	insert(gvl, "com_list", gvl_parity::list_sets());
	const BitVoxelList& list = *gvl.get_map("com_list")->as<BitVoxelList>();
	ASSERT_NE(gvl.add_map(MT_COUNTING_VOXELLIST, "com_count"), nullptr);
	insert(gvl, "com_count", gvl_parity::list_sets());
	const CountingVoxelList& counting = *gvl.get_map("com_count")->as<CountingVoxelList>();

	std::vector<std::string> mine;
	for (const auto& box : gvl_parity::com_boxes())
	{
		const Coord3ui lower{ box.lower[0], box.lower[1], box.lower[2] }, upper{ box.upper[0], box.upper[1], box.upper[2] };
		mine.push_back(com_text("bit", box.name, bit.center_of_mass(lower, upper)));
		mine.push_back(com_text("prob", box.name, prob.center_of_mass(lower, upper)));
		mine.push_back(com_text("bitlist", box.name, list.center_of_mass(lower, upper)));
		mine.push_back(com_text("countlist", box.name, counting.center_of_mass(lower, upper)));
	}
	mine.push_back(com_text("bit", "default", bit.center_of_mass()));
	mine.push_back(com_text("prob", "default", prob.center_of_mass()));
	mine.push_back(com_text("bitlist", "default", list.center_of_mass()));
	compare(read_lines("small_cuda.txt", "com "), mine);
}

// Scenario 14b: clearBits(mask), clearBit(index)
TEST_F(VulkanTest, CudaParityClearBits)
{
	std::vector<std::string> mine;
	const auto masks = gvl_parity::clear_masks();
	for (std::size_t m = 0; m < masks.size(); ++m)
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		BitVoxelMap& map = fresh_bit_map(gvl, "clear", gvl_parity::bit_map_sets());
		BitVector256 mask{};
		for (const int b : masks[m])
			mask[b / 32] |= 1u << (b % 32);
		map.clear_bits(mask);
		mine.push_back(gvl_parity::clear_line("mask " + std::to_string(m), bit_map_hash(map)));
	}
	for (const int b : gvl_parity::clear_single_bits())
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(kDims, 1.0f);
		BitVoxelMap& map = fresh_bit_map(gvl, "clear", gvl_parity::bit_map_sets());
		map.clear_bit(static_cast<uint32_t>(b));
		mine.push_back(gvl_parity::clear_line("bit " + std::to_string(b), bit_map_hash(map)));
	}
	compare(read_lines("small_cuda.txt", "clear "), mine);

	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	BitVoxelMap& map = fresh_bit_map(gvl, "clear", gvl_parity::bit_map_sets());
	EXPECT_THROW(map.clear_bit(256), VulkanError);
}

// Scenario 14c: erodeInto / erodeLonelyInto / insertDilatedCoordinateList / insertClosedCoordinateList of a bit map
TEST_F(VulkanTest, CudaParityBitMapErosionAndClosing)
{
	GpuVoxels gvl(ctx());
	gvl.initialize(kDims, 1.0f);
	BitVoxelMap& src = fresh_bit_map(gvl, "bit_erode_src", gvl_parity::bit_erosion_sets());
	ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELMAP, "bit_erode_dst"), nullptr);
	BitVoxelMap& dst = *gvl.get_map("bit_erode_dst")->as<BitVoxelMap>();
	std::vector<std::string> mine;
	mine.push_back(gvl_parity::bit_hash_line("source", bit_map_hash(src)));
	for (const float thr : gvl_parity::bit_erode_thresholds())
	{
		src.erode_into(dst, thr);
		mine.push_back(gvl_parity::bit_hash_line("thr=" + std::to_string(thr), bit_map_hash(dst)));
	}
	src.erode_lonely_into(dst);
	mine.push_back(gvl_parity::bit_hash_line("lonely", bit_map_hash(dst)));
	for (const auto& set : gvl_parity::coordinate_sets())
		for (const int meaning : gvl_parity::dilate_meanings())
		{
			BitVoxelMap dilated(ctx(), kDims, 1.0f);
			dilated.insert_dilated_coordinate_list(to_coordinates(set), static_cast<uint8_t>(meaning));
			mine.push_back(gvl_parity::bit_hash_line("dilate " + set.name + " meaning=" + std::to_string(meaning), bit_map_hash(dilated)));
			for (const float thr : { 0.0f, 0.1f, 0.5f, 1.0f })
			{
				BitVoxelMap& closed = fresh_bit_map(gvl, "bit_closed", gvl_parity::bit_erosion_sets()); // the old content is replaced
				closed.insert_closed_coordinate_list(to_coordinates(set), static_cast<uint8_t>(meaning), thr);
				mine.push_back(gvl_parity::bit_hash_line("closed " + set.name + " meaning=" + std::to_string(meaning) + " erode=" + std::to_string(thr), bit_map_hash(closed)));
			}
		}
	compare(read_lines("small_cuda.txt", "biterode "), mine);

	// the destination must be another map of the same size
	EXPECT_THROW(src.erode_into(src, 0.5f), VulkanError);
	BitVoxelMap other(ctx(), Dim3ui{ 8, 8, 8 }, 1.0f);
	EXPECT_THROW(src.erode_into(other, 0.5f), VulkanError);
}

namespace
{
	std::vector<uint32_t> words_of(const std::vector<Point3f>& points)
	{
		std::vector<uint32_t> words;
		for (const Point3f& p : points)
			for (const float v : { p.x, p.y, p.z })
				words.push_back(gvl_parity::float_bits(v));
		return words;
	}

	std::vector<uint32_t> words_of(const std::vector<Coord3ui>& coordinates)
	{
		std::vector<uint32_t> words;
		for (const Coord3ui& c : coordinates)
			for (const uint32_t v : { c.x, c.y, c.z })
				words.push_back(v);
		return words;
	}

	void add_geo(std::vector<std::string>& lines, const std::string& what, const std::vector<Point3f>& points) { lines.push_back(gvl_parity::geo_line(what, points.size(), words_of(points))); }
	void add_geo(std::vector<std::string>& lines, const std::string& what, const std::vector<Coord3ui>& coordinates) { lines.push_back(gvl_parity::geo_line(what, coordinates.size(), words_of(coordinates))); }

	Point3f p3(const std::array<float, 3>& a) { return { a[0], a[1], a[2] }; }
}

// Scenario 14d: GeometryGeneration (boxes, spheres, cylinders, equidistant points, checkerboard): bit for bit. The cylinder lines are those of the CUDA library after
// the fix of K57 (golden/small_cuda_unfixed_cylinder.txt holds the original: its "cylinder" was a sphere cut off at the end faces).
TEST_F(VulkanTest, CudaParityGeometryGeneration)
{
	namespace gg = gpu_voxels::vulkan::geometry_generation;
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::box_cases())
	{
		add_geo(mine, "boxf " + c.name, gg::create_box_of_points(p3(c.min), p3(c.max), c.delta));
		add_geo(mine, "boxu " + c.name, gg::create_box_of_points(p3(c.min), p3(c.max), c.delta, c.side));
	}
	for (const auto& c : gvl_parity::box_cases_negative())
		add_geo(mine, "boxf " + c.name, gg::create_box_of_points(p3(c.min), p3(c.max), c.delta));
	for (const auto& c : gvl_parity::sphere_cases())
	{
		add_geo(mine, "spheref " + c.name, gg::create_sphere_of_points(p3(c.center), c.radius, c.delta));
		add_geo(mine, "sphereu " + c.name, gg::create_sphere_of_points(p3(c.center), c.radius, c.delta, c.side));
	}
	for (const auto& c : gvl_parity::sphere_cases_negative())
		add_geo(mine, "spheref " + c.name, gg::create_sphere_of_points(p3(c.center), c.radius, c.delta));
	for (const auto& c : gvl_parity::cylinder_cases())
	{
		add_geo(mine, "cylinderf " + c.name, gg::create_cylinder_of_points(p3(c.center), c.radius, c.length, c.delta));
		add_geo(mine, "cylinderu " + c.name, gg::create_cylinder_of_points(p3(c.center), c.radius, c.length, c.delta, c.side));
	}
	for (const auto& c : gvl_parity::grid_cases())
	{
		const Coord3ui max{ c.max_coords[0], c.max_coords[1], c.max_coords[2] };
		add_geo(mine, "equidistant " + c.name, gg::create_equidistant_points_in_box(c.max_points, max, c.side));
		const auto board = gg::create_non_overlapping_3d_checkerboard(c.max_points, max, c.side);
		add_geo(mine, "black " + c.name, board.black);
		add_geo(mine, "white " + c.name, board.white);
	}
	compare(read_lines("small_cuda.txt", "geo "), mine);
}

// Scenario 14e: createOrientedBoxEdges / createOrientedBox. The rotation is computed differently (CUDA: a quaternion, here its matrix), so the points are compared
// with a tolerance of a few float steps instead of bit for bit.
TEST_F(VulkanTest, CudaParityOrientedBox)
{
	namespace gg = gpu_voxels::vulkan::geometry_generation;
	const auto cuda = read_lines("small_cuda.txt", "obox ");
	ASSERT_FALSE(cuda.empty());
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::oriented_cases())
	{
		const gg::OrientedBoxParams params{ p3(c.dim), p3(c.center), p3(c.rot) };
		for (const bool solid : { false, true })
		{
			const auto points = solid ? gg::create_oriented_box(params, c.spacing) : gg::create_oriented_box_edges(params, c.spacing);
			const std::string label = std::string(solid ? "solid " : "edges ") + c.name;
			mine.push_back("obox " + label + " n=" + std::to_string(points.size()));
			for (std::size_t i = 0; i < points.size(); ++i)
			{
				char text[200];
				std::snprintf(text, sizeof text, "obox %s %zu %.9g %.9g %.9g", label.c_str(), i, static_cast<double>(points[i].x), static_cast<double>(points[i].y), static_cast<double>(points[i].z));
				mine.push_back(text);
			}
		}
	}
	ASSERT_EQ(mine.size(), cuda.size());
	std::size_t different = 0;
	for (std::size_t i = 0; i < mine.size(); ++i)
	{
		bool same = true;
		if (mine[i].find(" n=") != std::string::npos)
			same = mine[i] == cuda[i];
		else
		{
			std::istringstream a(mine[i]), b(cuda[i]);
			std::string ta, tb;
			for (int token = 0; token < 3 && same; ++token) // "obox", kind, case
				same = (a >> ta) && (b >> tb) && ta == tb;
			std::size_t ia = 0, ib = 0;
			same = same && (a >> ia) && (b >> ib) && ia == ib;
			for (int axis = 0; axis < 3 && same; ++axis)
			{
				float va = 0, vb = 0;
				same = (a >> va) && (b >> vb) && std::fabs(va - vb) <= 2e-6f * (1.0f + std::fabs(vb));
			}
		}
		if (!same && different++ < 20)
			ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << mine[i];
	}
	EXPECT_EQ(different, 0u);
}

// Scenario 14f: distance_map_converter::extract_given_distances (the free space of a distance map as a bit list)
TEST_F(VulkanTest, CudaParityDistanceMapConverter)
{
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::distance_cases())
	{
		if (!gvl_parity::distance_query_case(c.name))
			continue;
		const Dim3ui dims{ c.dims[0], c.dims[1], c.dims[2] };
		DistanceVoxelMap map(ctx(), dims, 1.0f);
		std::vector<Point3f> points;
		for (const auto& p : c.points)
			points.push_back({ p[0], p[1], p[2] });
		map.insert_point_cloud(points);
		map.compute_distances(DistanceAlgorithm::Exact); // the squared distances are those of the parallel banding of CUDA (scenario 12)
		for (const auto& range : gvl_parity::converter_ranges())
		{
			BitVoxelList result(ctx(), dims, 1.0f);
			const std::size_t returned = gpu_voxels::vulkan::distance_map_converter::extract_given_distances(map, static_cast<int8_t>(range[0]), static_cast<int8_t>(range[1]), result);
			const auto coordinates = result.download_coordinates();
			const auto vectors = result.download_bit_vectors();
			std::vector<gvl_parity::ListEntry> entries;
			for (std::size_t e = 0; e < coordinates.size(); ++e)
			{
				std::vector<int> bits;
				for (int b = 0; b < 256; ++b)
					if ((vectors[e][b / 32] >> (b % 32)) & 1u)
						bits.push_back(b);
				entries.push_back({ coordinates[e].x, coordinates[e].y, coordinates[e].z, bits });
			}
			mine.push_back(gvl_parity::converter_line(c.name, range[0], range[1], returned, entries));
			EXPECT_EQ(result.size(), returned);
		}
	}
	compare(read_lines("small_cuda.txt", "distconv "), mine);

	// the list must match the map
	DistanceVoxelMap map(ctx(), Dim3ui{ 8, 8, 8 }, 1.0f);
	BitVoxelList wrong_dims(ctx(), Dim3ui{ 8, 8, 4 }, 1.0f), wrong_side(ctx(), Dim3ui{ 8, 8, 8 }, 0.5f);
	EXPECT_THROW(gpu_voxels::vulkan::distance_map_converter::extract_given_distances(map, 0, 5, wrong_dims), VulkanError);
	EXPECT_THROW(gpu_voxels::vulkan::distance_map_converter::extract_given_distances(map, 0, 5, wrong_side), VulkanError);
}
