// CUDA parity, scenario 17 (2026-12-17): DistanceVoxelMap::jumpFlood3D and differences3D. The lines were printed by tests/cuda_parity/cuda_jfa_dump.cu (the
// same inputs from tests/cuda_parity/parity_jfa_inputs.h) into golden/jfa_cuda.txt.
#include "vulkan_fixture.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/DistanceVoxelMap.h>

#include "../cuda_parity/parity_jfa_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	std::vector<std::string> read_golden()
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "jfa_cuda.txt");
		std::vector<std::string> lines;
		for (std::string text; std::getline(in, text);)
		{
			if (!text.empty() && text.back() == '\r')
				text.pop_back();
			if (!text.empty())
				lines.push_back(text);
		}
		return lines;
	}

	std::string without(std::string line, const std::string& name)
	{
		const std::size_t from = line.find(" " + name + "=");
		if (from == std::string::npos)
			return line;
		const std::size_t to = line.find(' ', from + 1);
		return line.erase(from, to == std::string::npos ? std::string::npos : to - from);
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

	std::string map_line(const std::string& label, const DistanceVoxelMap& map)
	{
		return gvl_parity::distance_line(label, { 0, 0, 0 }, squared_of(map), map.download_words());
	}

	struct Fixture
	{
		Context& ctx;
		std::vector<std::string> lines;
		std::vector<bool> words_matter; ///< lines where only the squared distances are compared (the obstacle of a tie may differ)

		std::unique_ptr<DistanceVoxelMap> make(const gvl_parity::DistCase& c) const
		{
			auto map = std::make_unique<DistanceVoxelMap>(ctx, to_dims(c.dims), 1.0f);
			map->insert_point_cloud(to_points(c.points));
			return map;
		}
		void add(const std::string& line, bool words = true)
		{
			lines.push_back(line);
			words_matter.push_back(words);
		}
		void diff(const std::string& label, const DistanceVoxelMap& a, const DistanceVoxelMap& b)
		{
			const auto d = a.differences(b);
			add(gvl_parity::jfa_diff_line(label, d.sum, d.count, d.max_error));
		}
	};

	bool same_diff(const std::string& cuda, const std::string& mine)
	{
		double sum_a, max_a, sum_b, max_b;
		unsigned count_a, count_b;
		if (std::sscanf(cuda.c_str(), "%*s %*s %*s sum=%lf count=%u max=%lf", &sum_a, &count_a, &max_a) != 3)
			return false;
		// the label has two words ("jfadiff exact_pba empty"): sscanf skips three tokens
		if (std::sscanf(mine.c_str(), "%*s %*s %*s sum=%lf count=%u max=%lf", &sum_b, &count_b, &max_b) != 3)
			return false;
		const double tolerance = 1e-12 * std::max(std::fabs(sum_a), 1.0);
		return count_a == count_b && max_a == max_b && std::fabs(sum_a - sum_b) <= tolerance;
	}
}

TEST_F(VulkanTest, CudaParityJumpFloodAndDifferences)
{
	const auto cuda = read_golden();
	ASSERT_FALSE(cuda.empty());
	Fixture f{ ctx(), {}, {} };
	for (const auto& c : gvl_parity::distance_cases())
	{
		const std::string name = c.name;
		auto jfa = f.make(c);
		jfa->jump_flood();
		f.add(map_line("jfa " + name, *jfa));
		jfa->jump_flood();
		f.add(map_line("jfa_again " + name, *jfa));
		auto once = f.make(c);
		once->jump_flood();

		auto exact = f.make(c);
		exact->compute_distances(DistanceAlgorithm::Exact);
		f.add(map_line("exactmap " + name, *exact), false); // an exact distance map can store another obstacle among equally near ones
		auto pba = f.make(c);
		pba->compute_distances(DistanceAlgorithm::ParallelBanding, { 1, 1, 1 });
		DistanceVoxelMap empty(ctx(), to_dims(c.dims), 1.0f);
		f.diff("exact_pba " + name, *exact, *pba);
		f.diff("exact_jfa " + name, *exact, *once);
		f.diff("jfa_exact " + name, *once, *exact);
		f.diff("jfa_pba " + name, *once, *pba);
		f.diff("jfa_jfa " + name, *once, *once);
		f.diff("empty_jfa " + name, empty, *once);

		if (gvl_parity::jfa_refine_case(name))
		{
			auto refined = f.make(c);
			refined->compute_distances(DistanceAlgorithm::ParallelBanding, { 1, 1, 1 });
			refined->jump_flood();
			f.add(map_line("jfa_after_pba " + name, *refined));
			auto refined_exact = f.make(c);
			refined_exact->compute_distances(DistanceAlgorithm::Exact);
			refined_exact->jump_flood();
			f.add(map_line("jfa_after_exact " + name, *refined_exact), false);
		}
	}
	for (const auto& c : gvl_parity::jfa_extra_cases())
	{
		const std::string name = c.name;
		auto jfa = f.make(c);
		if (c.dims[0] % 2 != 0 || c.dims[1] % 2 != 0)
			EXPECT_THROW(jfa->jump_flood(), VulkanError); // CUDA logs an error and leaves the map as it is
		else
			jfa->jump_flood();
		f.add(map_line("jfa " + name, *jfa));
		auto exact = f.make(c);
		exact->compute_distances(DistanceAlgorithm::Exact);
		f.add(map_line("exactmap " + name, *exact), false);
		f.diff("exact_jfa " + name, *exact, *jfa);
	}

	ASSERT_EQ(f.lines.size(), cuda.size());
	std::size_t different = 0;
	for (std::size_t i = 0; i < cuda.size(); ++i)
	{
		bool same;
		if (cuda[i].rfind("jfadiff ", 0) == 0)
			same = same_diff(cuda[i], f.lines[i]);
		else if (f.words_matter[i])
			same = cuda[i] == f.lines[i];
		else
			same = without(cuda[i], "words") == without(f.lines[i], "words");
		if (!same && different++ < 30)
			ADD_FAILURE() << "line " << i << "\n  CUDA:   " << cuda[i] << "\n  Vulkan: " << f.lines[i];
	}
	EXPECT_EQ(different, 0u);
}
