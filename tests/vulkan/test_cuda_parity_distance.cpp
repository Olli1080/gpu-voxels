// CUDA parity, scenario 12: the distance map against CUDA voxelmap::DistanceVoxelMap. The lines were printed by tests/cuda_parity/cuda_distance_dump.cu (the same
// inputs from tests/cuda_parity/parity_distance_inputs.h) into golden/distance_cuda.txt.
#include "vulkan_fixture.h"

#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>

#include "../cuda_parity/parity_distance_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_lines(const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "distance_cuda.txt");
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

	/// Removes " name=value" from a line.
	std::string without(std::string line, const std::string& name)
	{
		const std::size_t from = line.find(" " + name + "=");
		if (from == std::string::npos)
			return line;
		const std::size_t to = line.find(' ', from + 1);
		return line.erase(from, to == std::string::npos ? std::string::npos : to - from);
	}

	/// Compares line by line; the fields named in `ignored` are removed from both sides first.
	void compare(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan, const std::vector<std::string>& ignored = {})
	{
		ASSERT_FALSE(vulkan.empty());
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
		{
			std::string expected = cuda[i], actual = vulkan[i];
			for (const std::string& name : ignored)
			{
				expected = without(expected, name);
				actual = without(actual, name);
			}
			if (expected != actual && different++ < 40)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		}
		EXPECT_EQ(different, 0u);
	}

	Dim3ui to_dims(const std::array<uint32_t, 3>& d) { return { d[0], d[1], d[2] }; }

	std::vector<Point3f> to_points(const gvl_parity::DistPoints& in)
	{
		std::vector<Point3f> points;
		for (const auto& p : in)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	std::vector<int32_t> squared_of(const DistanceVoxelMap& map)
	{
		std::vector<uint32_t> indices(map.voxel_count());
		for (uint32_t i = 0; i < indices.size(); ++i)
			indices[i] = i;
		return map.squared_distances(indices);
	}

	std::string line_of(const std::string& label, const gvl_parity::DistBands& bands, const DistanceVoxelMap& map)
	{
		return gvl_parity::distance_line(label, bands, squared_of(map), map.download_words());
	}

	bool vulkan_accepts(const std::array<uint32_t, 3>& dims, const gvl_parity::DistBands& b) { return b[0] == 1 || dims[2] / b[0] >= 2; }
}

// Scenario 12a: the Vulkan port of the parallel banding algorithm with CUDA's band counts: every squared distance and every stored obstacle is the same
TEST_F(VulkanTest, CudaParityDistanceParallelBanding)
{
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::distance_cases())
		for (const auto& bands : c.bands)
		{
			DistanceVoxelMap map(ctx(), to_dims(c.dims), 1.0f);
			map.insert_point_cloud(to_points(c.points));
			map.compute_distances(DistanceAlgorithm::ParallelBanding, { bands[0], bands[1], bands[2] });
			mine.push_back(line_of(std::string("distmap ") + c.name, bands, map));
		}
	compare(read_lines("distmap "), mine);
}

// Scenario 12a: the exact separable algorithm gives the same squared distances; among equally near obstacles it may store another one
TEST_F(VulkanTest, CudaParityDistanceExact)
{
	std::vector<std::string> mine;
	for (const auto& c : gvl_parity::distance_cases())
		for (const auto& bands : c.bands)
		{
			DistanceVoxelMap map(ctx(), to_dims(c.dims), 1.0f);
			map.insert_point_cloud(to_points(c.points));
			map.compute_distances(DistanceAlgorithm::Exact);
			mine.push_back(line_of(std::string("distmap ") + c.name, bands, map));
		}
	compare(read_lines("distmap "), mine, { "words" });
}

// Scenario 12a: batch and single voxel queries and extract_distances
TEST_F(VulkanTest, CudaParityDistanceQueries)
{
	std::vector<std::string> queries, extracted;
	for (const auto& c : gvl_parity::distance_cases())
	{
		if (!gvl_parity::distance_query_case(c.name))
			continue;
		DistanceVoxelMap map(ctx(), to_dims(c.dims), 1.0f);
		map.insert_point_cloud(to_points(c.points));
		const auto& bands = c.bands.front();
		map.compute_distances(DistanceAlgorithm::ParallelBanding, { bands[0], bands[1], bands[2] });

		const std::vector<uint32_t> indices = gvl_parity::distance_query_indices(c.dims);
		std::vector<int32_t> single_squared, single;
		for (const uint32_t i : indices)
		{
			const Coord3ui p{ i % c.dims[0], (i / c.dims[0]) % c.dims[1], i / (c.dims[0] * c.dims[1]) };
			single_squared.push_back(map.squared_obstacle_distance(p));
			single.push_back(map.obstacle_distance(p));
		}
		const std::string head = std::string("distquery ") + c.name + " ";
		queries.push_back(head + "batch_sq=" + gvl_parity::values_text(map.squared_distances(indices)));
		queries.push_back(head + "batch=" + gvl_parity::values_text(map.distances(indices)));
		queries.push_back(head + "single_sq=" + gvl_parity::values_text(single_squared));
		queries.push_back(head + "single=" + gvl_parity::values_text(single));
		for (const int radius : gvl_parity::distance_radii())
			extracted.push_back(gvl_parity::extract_line(c.name, radius, map.extract_distances(radius)));
	}
	compare(read_lines("distquery "), queries);
	compare(read_lines("distextract "), extracted);
}

// Scenario 12b: what the insert paths store
TEST_F(VulkanTest, CudaParityDistanceInserts)
{
	const Dim3ui dims = to_dims(gvl_parity::kDistInsertDims);
	const std::vector<gvl_parity::DistPoints> clouds = gvl_parity::distance_insert_clouds();
	std::vector<std::string> mine;
	{
		DistanceVoxelMap map(ctx(), dims, 1.0f);
		for (const auto& cloud : clouds)
			map.insert_point_cloud(to_points(cloud));
		mine.push_back(gvl_parity::insert_line("points", map.download_words()));
	}
	{
		std::vector<std::vector<Point3f>> subclouds;
		for (const auto& cloud : clouds)
			subclouds.push_back(to_points(cloud));
		const MetaPointCloud meta(ctx(), subclouds);
		DistanceVoxelMap map(ctx(), dims, 1.0f);
		map.insert_meta_point_cloud(meta);
		mine.push_back(gvl_parity::insert_line("meta", map.download_words()));
	}
	{
		GpuVoxels gvl(ctx());
		gvl.initialize(dims, 1.0f);
		ASSERT_NE(gvl.add_map(MT_DISTANCE_VOXELMAP, "distances"), nullptr);
		ASSERT_NE(gvl.add_map(MT_BITVECTOR_VOXELLIST, "list"), nullptr);
		gvl.get_map("list")->insert_point_cloud(to_points(clouds[0]), eBVM_OCCUPIED);
		gvl.get_map("distances")->insert_point_cloud(to_points({ gvl_parity::voxel_centre(1, 2, 3) }), eBVM_OCCUPIED);
		gvl.get_map("distances")->merge(*gvl.get_map("list"));
		mine.push_back(gvl_parity::insert_line("list", gvl.get_map("distances")->as<DistanceVoxelMap>()->download_words()) + " merged=1");
	}
	{
		ProbVoxelMap prob(ctx(), dims, 1.0f);
		for (const auto& set : gvl_parity::distance_prob_sets())
			prob.insert_point_cloud(to_points(set.points), static_cast<uint8_t>(set.meaning));
		for (const float threshold : gvl_parity::distance_thresholds())
		{
			DistanceVoxelMap map(ctx(), dims, 1.0f);
			map.insert_point_cloud(to_points({ gvl_parity::voxel_centre(1, 2, 3) }));
			map.merge_occupied(prob, threshold);
			char label[32];
			std::snprintf(label, sizeof label, "prob_threshold=%.2f", threshold);
			mine.push_back(gvl_parity::insert_line(label, map.download_words()));
		}
	}
	compare(read_lines("distinsert "), mine);
}

// Scenario 12c: inputs on which CUDA was wrong until 2026-12-10 (K26), and one that the fix must not change (mergeOccupied with a z offset). Vulkan's answer is checked against a brute force search, and the recorded run of the fixed
// CUDA code has to give the same. Vulkan rejects bands of one layer, so that input is computed with the exact algorithm and only the distances are compared.
TEST_F(VulkanTest, CudaParityDistanceFixedCuda)
{
	const std::vector<std::string> cuda = read_lines("distfixed ");
	std::size_t i = 0;
	for (const auto& s : gvl_parity::distance_regressions())
	{
		SCOPED_TRACE(s.name);
		ASSERT_LT(i, cuda.size());
		gvl_parity::DistPoints first = s.first;
		for (auto& p : first)
			p[2] += static_cast<float>(s.offset_z);
		gvl_parity::DistPoints obstacles = first;
		obstacles.insert(obstacles.end(), s.second.begin(), s.second.end());

		DistanceVoxelMap map(ctx(), to_dims(s.dims), 1.0f);
		map.insert_point_cloud(to_points(first));
		const bool banded = vulkan_accepts(s.dims, s.bands);
		const auto compute = [&] {
			map.compute_distances(banded ? DistanceAlgorithm::ParallelBanding : DistanceAlgorithm::Exact, { s.bands[0], s.bands[1], s.bands[2] });
		};
		compute();
		if (!s.second.empty())
		{
			map.insert_point_cloud(to_points(s.second));
			compute();
		}
		const std::vector<int32_t> squared = squared_of(map);
		std::size_t wrong = 0;
		for (uint32_t v = 0; v < squared.size(); ++v)
		{
			const int x = static_cast<int>(v % s.dims[0]), y = static_cast<int>((v / s.dims[0]) % s.dims[1]), z = static_cast<int>(v / (s.dims[0] * s.dims[1]));
			int32_t nearest = DistanceVoxelMap::kMaxObstacleDistance;
			for (const auto& o : obstacles)
			{
				const int dx = x - static_cast<int>(o[0]), dy = y - static_cast<int>(o[1]), dz = z - static_cast<int>(o[2]);
				nearest = std::min(nearest, dx * dx + dy * dy + dz * dz);
			}
			wrong += squared[v] != nearest;
		}
		EXPECT_EQ(wrong, 0u);
		const std::string mine = gvl_parity::distance_line(std::string("distfixed ") + s.name, s.bands, squared, map.download_words());
		compare({ cuda[i] }, { mine }, banded ? std::vector<std::string>{} : std::vector<std::string>{ "words" });
		++i;
	}
	EXPECT_EQ(i, cuda.size());
}

namespace
{
	/// The value of " name=" in a dump line.
	std::string field_of(const std::string& line, const std::string& name)
	{
		const std::size_t from = line.find(" " + name + "=");
		if (from == std::string::npos)
			return {};
		const std::size_t start = from + name.size() + 2;
		return line.substr(start, line.find(' ', start) - start);
	}
}

// Scenario 12d (K26 (c), (d)): band counts and map sizes at the edge of what CUDA's parallelBanding3D documents. Every case was computed by CUDA with { 1, 1, 1 } and with the bands under test.
// Until 2026-12-18 CUDA was silently wrong for an m2 that is no power of two and for maps with dim_x != dim_y or dim_x not a multiple of a block size (golden/distance_limits_cuda_unfixed.txt, one case
// not even repeatable); it is right for large and odd m3. Fixed CUDA reverts such an m2 to 1 and computes nothing for such a map (it logs an error, the map keeps its obstacles).
// Vulkan is right on every size, throws for m2 that is no power of two and for m3 above 16 (the work group is 64 x m3 threads).
TEST_F(VulkanTest, CudaParityDistanceLimits)
{
	const std::vector<std::string> cuda = read_lines("distlimit ");
	std::vector<std::string> unfixed;
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "distance_limits_cuda_unfixed.txt");
		for (std::string text; std::getline(in, text);)
			unfixed.push_back(text);
	}
	ASSERT_EQ(unfixed.size(), cuda.size());
	const std::set<std::string> cuda_rejects_size{ "x_not_y", "y_not_x", "x_96", "x_100" };
	const std::set<std::string> cuda_was_wrong_with_bands{ "m2_three", "m2_six", "m2_twelve" };
	const std::set<std::string> vulkan_throws{ "m2_three", "m2_six", "m2_twelve", "m3_thirty_two", "m3_sixty_four" };
	std::size_t i = 0;
	for (const auto& l : gvl_parity::distance_limits())
	{
		SCOPED_TRACE(l.name);
		ASSERT_LT(i + 1, cuda.size());
		const gvl_parity::DistPoints cloud = gvl_parity::random_obstacles(l.seed, l.count, l.dims);

		DistanceVoxelMap map(ctx(), to_dims(l.dims), 1.0f);
		map.insert_point_cloud(to_points(cloud));
		map.compute_distances(DistanceAlgorithm::ParallelBanding, { 1, 1, 1 });
		const std::vector<int32_t> squared = squared_of(map);
		std::size_t wrong = 0;
		for (uint32_t v = 0; v < squared.size(); ++v)
		{
			const int x = static_cast<int>(v % l.dims[0]), y = static_cast<int>((v / l.dims[0]) % l.dims[1]), z = static_cast<int>(v / (l.dims[0] * l.dims[1]));
			int32_t nearest = DistanceVoxelMap::kMaxObstacleDistance;
			for (const auto& o : cloud)
			{
				const int dx = x - static_cast<int>(o[0]), dy = y - static_cast<int>(o[1]), dz = z - static_cast<int>(o[2]);
				nearest = std::min(nearest, dx * dx + dy * dy + dz * dz);
			}
			wrong += squared[v] != nearest;
		}
		EXPECT_EQ(wrong, 0u) << "Vulkan against a brute force search";
		const std::string mine = gvl_parity::distance_line("distlimit", { 1, 1, 1 }, squared, map.download_words());
		const std::string mine_sq = field_of(mine, "sq");

		const std::string& cuda_ones = cuda[i];
		const std::string& cuda_bands = cuda[i + 1];
		const std::string& old_ones = unfixed[i];
		const std::string& old_bands = unfixed[i + 1];
		i += 2;
		if (cuda_rejects_size.count(l.name))
		{
			// fixed CUDA: distances are not computed, only the obstacles are there
			EXPECT_EQ(field_of(cuda_ones, "max"), "0") << cuda_ones;
			EXPECT_NE(field_of(cuda_ones, "uninit"), "0") << cuda_ones;
			EXPECT_EQ(cuda_ones, cuda_bands);
			// the unfixed code ran and was wrong (y_not_x differs from run to run)
			EXPECT_NE(field_of(old_ones, "sq"), mine_sq) << "unfixed CUDA is expected to be wrong here:\n" << old_ones;
		}
		else
		{
			EXPECT_EQ(field_of(cuda_ones, "sq"), mine_sq) << cuda_ones;
			EXPECT_EQ(field_of(old_ones, "sq"), mine_sq) << old_ones;
		}

		DistanceVoxelMap banded(ctx(), to_dims(l.dims), 1.0f);
		banded.insert_point_cloud(to_points(cloud));
		if (vulkan_throws.count(l.name))
		{
			EXPECT_THROW(banded.compute_distances(DistanceAlgorithm::ParallelBanding, { l.bands[0], l.bands[1], l.bands[2] }), VulkanError);
			// fixed CUDA reverts m2 to 1 (same distances as with { 1, 1, 1 }); a limit of the port, not an error of CUDA, for m3
			EXPECT_EQ(field_of(cuda_bands, "sq"), mine_sq) << cuda_bands;
			if (cuda_was_wrong_with_bands.count(l.name))
				EXPECT_NE(field_of(old_bands, "sq"), mine_sq) << "unfixed CUDA is expected to be wrong here:\n" << old_bands;
		}
		else if (!cuda_rejects_size.count(l.name))
		{
			banded.compute_distances(DistanceAlgorithm::ParallelBanding, { l.bands[0], l.bands[1], l.bands[2] });
			const std::string line = gvl_parity::distance_line("distlimit", l.bands, squared_of(banded), banded.download_words());
			EXPECT_EQ(field_of(cuda_bands, "sq"), field_of(line, "sq")) << cuda_bands;
		}
	}
	EXPECT_EQ(i, cuda.size());
}
