// CUDA parity, scenario 15: DH robot, MetaPointCloud transformations, insertion of meta clouds, self collision check. The lines were printed by
// tests/cuda_parity/cuda_robot_dump.cu (the same inputs from tests/cuda_parity/parity_robot_inputs.h) into golden/robot_cuda.txt.
// Floating point results are compared with a tolerance, everything else exactly.
#include "vulkan_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/BitVoxelMap.h>
#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/KinematicChain.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/Morton.h>
#include <gpu_voxels/vulkan/Octree.h>
#include <gpu_voxels/vulkan/ProbVoxelMap.h>
#include <gpu_voxels/vulkan/VoxelList.h>

#include "../cuda_parity/parity_octree_inputs.h"
#include "../cuda_parity/parity_robot_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;
using namespace gvl_parity;

namespace
{
	std::vector<std::string> read_lines(const std::string& prefix)
	{
		std::ifstream in(std::filesystem::path(GVL_TEST_PARITY_DIR) / "robot_cuda.txt");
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

	/// Same words, numbers within `tolerance`.
	bool close(const std::string& a, const std::string& b, double tolerance = 1e-4)
	{
		std::istringstream first(a), second(b);
		std::string x, y;
		while (true)
		{
			const bool more_x = static_cast<bool>(first >> x), more_y = static_cast<bool>(second >> y);
			if (!more_x || !more_y)
				return more_x == more_y;
			char* end_x = nullptr;
			char* end_y = nullptr;
			const double u = std::strtod(x.c_str(), &end_x), v = std::strtod(y.c_str(), &end_y);
			const bool numbers = end_x == x.c_str() + x.size() && end_y == y.c_str() + y.size();
			if (numbers ? std::fabs(u - v) > tolerance : x != y)
				return false;
		}
	}

	void compare_close(const std::vector<std::string>& cuda, const std::vector<std::string>& vulkan)
	{
		ASSERT_FALSE(vulkan.empty());
		ASSERT_EQ(vulkan.size(), cuda.size()) << "golden file missing or incomplete: " << GVL_TEST_PARITY_DIR;
		std::size_t different = 0;
		for (std::size_t i = 0; i < vulkan.size(); ++i)
			if (!close(cuda[i], vulkan[i]) && different++ < 40)
				ADD_FAILURE() << "Vulkan differs from CUDA:\nCUDA:   " << cuda[i] << "\nVulkan: " << vulkan[i];
		EXPECT_EQ(different, 0u);
	}

	/// "x,y,z:b.b" entries of a map line
	std::map<std::string, std::set<std::string>> voxels_of(const std::string& line)
	{
		std::map<std::string, std::set<std::string>> voxels;
		std::istringstream words(line);
		for (std::string word; words >> word;)
			if (const auto colon = word.find(':'); colon != std::string::npos)
			{
				std::istringstream values(word.substr(colon + 1));
				for (std::string value; std::getline(values, value, '.');)
					voxels[word.substr(0, colon)].insert(value);
			}
		return voxels;
	}

	/// Both lines have the same voxels and every value of `part` is in `whole`.
	void expect_contained(const std::string& part, const std::string& whole)
	{
		const auto a = voxels_of(part), b = voxels_of(whole);
		ASSERT_EQ(a.size(), b.size());
		for (const auto& [voxel, values] : a)
		{
			ASSERT_TRUE(b.count(voxel)) << voxel;
			EXPECT_TRUE(std::includes(b.at(voxel).begin(), b.at(voxel).end(), values.begin(), values.end())) << voxel;
		}
	}

	std::vector<Point3f> to_points(const RobotCloud& in)
	{
		std::vector<Point3f> points;
		for (const auto& p : in)
			points.push_back({ p[0], p[1], p[2] });
		return points;
	}

	std::vector<std::vector<Point3f>> to_clouds(const std::vector<RobotCloud>& in)
	{
		std::vector<std::vector<Point3f>> clouds;
		for (const auto& cloud : in)
			clouds.push_back(to_points(cloud));
		return clouds;
	}

	Matrix4f to_matrix(const RobotMatrix& in)
	{
		Matrix4f m;
		for (int r = 0; r < 4; ++r)
			for (int c = 0; c < 4; ++c)
				m(r, c) = in[r * 4 + c];
		return m;
	}

	std::string matrix_line(const std::string& label, const Matrix4f& m)
	{
		return robot_floats(label, m.m.data(), 12);
	}

	void add_clouds(std::vector<std::string>& lines, const std::string& label, const MetaPointCloud& cloud)
	{
		for (uint32_t k = 0; k < cloud.num_clouds(); ++k)
		{
			std::vector<float> values;
			for (const Point3f& p : cloud.download_cloud(k))
				values.insert(values.end(), { p.x, p.y, p.z });
			lines.push_back(robot_floats(label + " cloud=" + std::to_string(k), values.data(), values.size()));
		}
	}

	DHParameters to_dh(const DhInput& c)
	{
		return { c.d, c.theta, c.a, c.alpha, c.value, c.prismatic ? DHJointType::Prismatic : DHJointType::Revolute };
	}

	struct Chain
	{
		std::vector<LinkInput> links;
		std::unique_ptr<KinematicChain> chain;

		Chain(Context& context, DHConvention convention, std::vector<LinkInput> inputs, bool grid = false, const Matrix4f& base = Matrix4f::identity())
			: links(std::move(inputs))
		{
			std::vector<LinkSpec> specs;
			for (std::size_t i = 0; i < links.size(); ++i)
			{
				LinkSpec spec;
				spec.name = links[i].name;
				spec.dh = to_dh(links[i].dh);
				if (links[i].points >= 0)
					spec.cloud = to_points(grid ? robot_grid_cloud() : robot_link_cloud(links[i], i, 0));
				specs.push_back(std::move(spec));
			}
			chain = std::make_unique<KinematicChain>(context, convention, specs, base);
		}

		void set(const std::vector<std::pair<std::string, float>>& values)
		{
			std::map<std::string, float> map;
			for (const auto& [name, value] : values)
				map[name] = value;
			chain->set_configuration(map);
		}

		void update(const std::string& link)
		{
			for (std::size_t i = 0; i < links.size(); ++i)
				if (links[i].name == link)
					chain->update_link_cloud(link, to_points(robot_link_cloud(links[i], i, 1)));
		}

		void add_transforms(std::vector<std::string>& lines, const std::string& label)
		{
			for (std::size_t i = 0; i <= links.size(); ++i)
				lines.push_back(matrix_line(label + " T" + std::to_string(i), chain->transform(i)));
		}
	};

	std::vector<int> bits_of(const uint32_t* words)
	{
		std::vector<int> bits;
		for (int b = 0; b < 256; ++b)
			if ((words[b / 32] >> (b % 32)) & 1u)
				bits.push_back(b);
		return bits;
	}

	Dim3ui dims() { return { kRobotDims[0], kRobotDims[1], kRobotDims[2] }; }

	RobotVoxel at(std::size_t index, std::vector<int> values)
	{
		return { static_cast<uint32_t>(index % kRobotDims[0]), static_cast<uint32_t>(index / kRobotDims[0] % kRobotDims[1]),
			static_cast<uint32_t>(index / kRobotDims[0] / kRobotDims[1]), std::move(values) };
	}

	std::string bit_map_line(const std::string& label, const BitVoxelMap& map)
	{
		const auto words = map.download_words();
		std::vector<RobotVoxel> voxels;
		for (std::size_t i = 0; i < words.size() / 8; ++i)
			if (const auto bits = bits_of(words.data() + 8 * i); !bits.empty())
				voxels.push_back(at(i, bits));
		return robot_voxels(label, voxels);
	}

	std::string self_result_line(const std::string& label, const BitVoxelMap::SelfCollisionResult& result)
	{
		return robot_voxels(label, { { result.colliding ? 1u : 0u, 0, 0, bits_of(result.colliding_meanings.data()) } });
	}

	template<class List>
	std::string list_line(const std::string& label, const List& list)
	{
		const auto coords = list.download_coordinates();
		std::vector<RobotVoxel> voxels;
		for (std::size_t i = 0; i < coords.size(); ++i)
			voxels.push_back({ coords[i].x, coords[i].y, coords[i].z, {} });
		if constexpr (std::is_same_v<List, CountingVoxelList>)
		{
			const auto counts = list.download_counts();
			for (std::size_t i = 0; i < coords.size(); ++i)
				voxels[i].values = { counts[i] };
		}
		else
		{
			const auto words = list.download_voxel_words();
			for (std::size_t i = 0; i < coords.size(); ++i)
				voxels[i].values = bits_of(words.data() + 8 * i);
		}
		return robot_voxels(label, voxels);
	}

	template<class List>
	void list_inserts(Context& context, std::vector<std::string>& lines, const std::string& name)
	{
		const MetaPointCloud cloud(context, to_clouds(robot_insert_clouds(true, true)));
		const auto meanings = robot_insert_meanings();
		{
			List list(context, dims(), 1.0f);
			list.insert_meta_point_cloud(cloud, uint8_t(40));
			lines.push_back(list_line("list " + name + " single", list));
			list.insert_meta_point_cloud(cloud, meanings);
			lines.push_back(list_line("list " + name + " single_then_per_cloud", list));
		}
		{
			List list(context, dims(), 1.0f);
			list.insert_meta_point_cloud(cloud, meanings);
			lines.push_back(list_line("list " + name + " per_cloud", list));
		}
	}

	std::vector<std::string> self_lines(Context& context, const SelfCase& c)
	{
		std::vector<std::string> lines;
		const MetaPointCloud cloud(context, to_clouds(robot_insert_clouds(c.duplicates, true)));
		BitVoxelMap map(context, dims(), 1.0f);
		if (c.prefill)
			map.insert_point_cloud(to_points(robot_prefill()), uint8_t(100));
		std::vector<BitVector256> masks;
		for (const auto& bits : c.mask_bits)
		{
			BitVector256 mask{};
			for (const int b : bits)
				mask[b / 32] |= 1u << (b % 32);
			masks.push_back(mask);
		}
		for (int call = 0; call < c.calls; ++call)
		{
			const auto result = map.insert_meta_point_cloud_with_self_collision_check(cloud, c.meanings, masks);
			lines.push_back(self_result_line("self " + c.label + std::to_string(call) + " result", result));
			lines.push_back(bit_map_line("self " + c.label + std::to_string(call) + " map", map));
		}
		return lines;
	}
}

// Scenario 15a: the DH matrices of both conventions and the chain over a sequence of joint, base and cloud changes
TEST_F(VulkanTest, CudaParityRobotKinematics)
{
	std::vector<std::string> lines;
	const auto cases = robot_dh_cases();
	for (std::size_t i = 0; i < cases.size(); ++i)
	{
		lines.push_back(matrix_line("dh classic " + std::to_string(i), dh_matrix(DHConvention::Classic, to_dh(cases[i]))));
		lines.push_back(matrix_line("dh craigs " + std::to_string(i), dh_matrix(DHConvention::Craigs, to_dh(cases[i]))));
	}
	compare_close(read_lines("robot dh "), lines);

	// CUDA getConfiguration returns the joint value PLUS the DH offset of the joint (theta or d); configuration() returns the value that was set.
	std::vector<std::string> cuda;
	lines.clear();
	for (const auto& [convention, name] : { std::pair{ DHConvention::Classic, "classic" }, std::pair{ DHConvention::Craigs, "craigs" } })
	{
		Chain robot_chain(ctx(), convention, robot_links(convention == DHConvention::Craigs ? 1 : 0));
		for (const RobotStep& step : robot_steps())
		{
			robot_chain.set(step.values);
			if (step.base >= 0)
				robot_chain.chain->set_base_transformation(to_matrix(robot_base_matrices()[step.base]));
			if (!step.update.empty())
				robot_chain.update(step.update);
			const std::string label = std::string("chain ") + name + " " + step.label;
			robot_chain.add_transforms(lines, label);
			add_clouds(lines, label, robot_chain.chain->transformed_clouds());
			auto values = robot_chain.chain->configuration();
			std::vector<float> flat;
			for (const LinkInput& l : robot_chain.links)
				flat.push_back(values[l.name] + (l.dh.prismatic ? l.dh.d : l.dh.theta));
			lines.push_back(robot_floats(label + " configuration", flat.data(), flat.size()));
		}
	}
	compare_close(read_lines("robot chain "), lines);
}

// Scenario 15b: call orders in which CUDA returns outdated results (K53); the Vulkan chain recomputes everything
TEST_F(VulkanTest, CudaParityRobotCallOrder)
{
	const auto links = robot_links(0);
	const auto first = robot_all_joints(701), second = robot_all_joints(702);
	const std::size_t n = links.size();
	std::vector<std::string> lines;
	{
		Chain c(ctx(), DHConvention::Classic, links);
		c.set(first);
		(void)c.chain->transformed_clouds();
		c.set(second);
		(void)c.chain->transform(1);
		lines.push_back(matrix_line("order partial_get T6", c.chain->transform(n)));
		add_clouds(lines, "order partial_get", c.chain->transformed_clouds());
	}
	{
		Chain c(ctx(), DHConvention::Classic, links);
		c.set(first);
		(void)c.chain->transformed_clouds();
		c.set(second);
		(void)c.chain->transform(0);
		lines.push_back(matrix_line("order get_base T6", c.chain->transform(n)));
		add_clouds(lines, "order get_base", c.chain->transformed_clouds());
	}
	{
		Chain c(ctx(), DHConvention::Classic, links);
		c.set(first);
		(void)c.chain->transformed_clouds();
		c.set({ { "shoulder", 0.875f } });
		c.update("hand");
		add_clouds(lines, "order update_after_set", c.chain->transformed_clouds());
	}
	{
		Chain c(ctx(), DHConvention::Classic, links);
		c.update("hand");
		add_clouds(lines, "order update_first", c.chain->transformed_clouds());
	}
	{
		Chain c(ctx(), DHConvention::Classic, links);
		c.set({ { "shoulder", links[1].dh.theta } });
		lines.push_back(matrix_line("order value_equals_offset T6", c.chain->transform(n)));
	}

	const auto cuda = read_lines("robot order ");
	ASSERT_EQ(lines.size(), cuda.size());
	std::string differing;
	for (std::size_t i = 0; i < lines.size(); ++i)
		if (!close(cuda[i], lines[i]))
		{
			std::istringstream words(lines[i]);
			std::string robot_word, order_word, name, what;
			words >> robot_word >> order_word >> name >> what;
			differing += name + " " + what + ";";
		}
	// K53: partial_get and get_base - getTransform marks all transforms as computed although it computed only a part; update_after_set and
	// update_first - updatePointcloud moves the "from here on outdated" mark of the clouds backwards; value_equals_offset - setConfiguration compares
	// the new value with the value PLUS the DH offset and ignores the call.
	EXPECT_EQ(differing, "partial_get T6;partial_get cloud=2;partial_get cloud=3;partial_get cloud=4;get_base T6;get_base cloud=1;get_base cloud=2;"
		"get_base cloud=3;get_base cloud=4;update_after_set cloud=2;update_first cloud=1;update_first cloud=2;value_equals_offset T6;")
		<< "lines in which CUDA differs";
}

// Scenario 15c: transformations of sub clouds
TEST_F(VulkanTest, CudaParityMetaCloudTransforms)
{
	const auto clouds = to_clouds(robot_transform_clouds());
	std::vector<Matrix4f> m;
	for (const auto& t : robot_transforms())
		m.push_back(to_matrix(t));
	const MetaPointCloud source(ctx(), clouds);
	std::vector<std::string> lines;
	{
		MetaPointCloud out = source.make_like();
		source.transform_sub_cloud(2, m[0], out);
		add_clouds(lines, "transform sub", out);
	}
	{
		MetaPointCloud out = source.make_like();
		source.transform_sub_clouds(std::vector<SubCloudTransform>{ { 0, m[1] }, { 3, m[2] } }, out);
		add_clouds(lines, "transform list", out);
	}
	{
		MetaPointCloud out = source.make_like();
		source.transform_sub_clouds(std::vector<SubCloudTransform>{ { 1, m[1] }, { 2, m[0] } }, out);
		add_clouds(lines, "transform start", out);
	}
	{
		MetaPointCloud copy(ctx(), clouds);
		copy.transform_self_sub_cloud(3, m[1]);
		add_clouds(lines, "transform self_sub", copy);
	}
	{
		// CUDA transform() of the whole cloud crashes (K56): the reference is every sub cloud transformed on its own with the same matrix
		MetaPointCloud out = source.make_like();
		source.transform(m[0], out);
		add_clouds(lines, "transform all", out);
		MetaPointCloud copy(ctx(), clouds);
		copy.transform_self(m[0]);
		add_clouds(lines, "transform all_self", copy);
	}
	compare_close(read_lines("robot transform "), lines);
}

// Scenario 15d: insertion of a meta cloud into the maps, the lists and the octree
TEST_F(VulkanTest, CudaParityMetaCloudInserts)
{
	const MetaPointCloud cloud(ctx(), to_clouds(robot_insert_clouds(true, true)));
	std::vector<std::string> lines;
	{
		BitVoxelMap map(ctx(), dims(), 1.0f);
		map.insert_meta_point_cloud(cloud, uint8_t(40));
		lines.push_back(bit_map_line("map bit_single", map));
	}
	{
		BitVoxelMap map(ctx(), dims(), 1.0f);
		map.insert_meta_point_cloud(cloud, robot_insert_meanings());
		lines.push_back(bit_map_line("map bit_per_cloud", map));
		// CUDA inserts all sub clouds in one kernel without atomics and loses meanings where two sub clouds meet (K55): the reference is the CUDA
		// result of one call per sub cloud, and the result of the single call must not contain anything that is missing here.
		lines.push_back(bit_map_line("map bit_one_call_each", map));
	}
	const MetaPointCloud disjoint(ctx(), to_clouds(robot_disjoint_clouds()));
	for (const bool per_cloud : { false, true })
	{
		ProbVoxelMap map(ctx(), dims(), 1.0f);
		for (int repeat = 0; repeat < 2; ++repeat)
		{
			if (per_cloud)
				map.insert_meta_point_cloud(disjoint, robot_prob_meanings());
			else
				map.insert_meta_point_cloud(disjoint, uint8_t(1));
			const auto occupancy = map.download_occupancy();
			std::vector<RobotVoxel> voxels;
			for (std::size_t i = 0; i < occupancy.size(); ++i)
				if (occupancy[i] != -128)
					voxels.push_back(at(i, { occupancy[i] }));
			lines.push_back(robot_voxels(std::string("map prob_") + (per_cloud ? "per_cloud" : "single") + std::to_string(repeat), voxels));
		}
	}
	{
		DistanceVoxelMap map(ctx(), dims(), 1.0f);
		map.clear_map();
		map.insert_meta_point_cloud(cloud);
		const auto obstacles = map.download_obstacles();
		std::vector<RobotVoxel> voxels;
		for (std::size_t i = 0; i < obstacles.size(); ++i)
		{
			const RobotVoxel v = at(i, {});
			if (obstacles[i].x == v.x && obstacles[i].y == v.y && obstacles[i].z == v.z)
				voxels.push_back(v);
		}
		lines.push_back(robot_voxels("map distance_obstacles", voxels));
	}
	auto cuda_maps = read_lines("robot map ");
	ASSERT_GE(cuda_maps.size(), 3u);
	ASSERT_EQ(lines.size(), cuda_maps.size());
	expect_contained(cuda_maps[1], lines[1]);
	cuda_maps.erase(cuda_maps.begin() + 1);
	lines.erase(lines.begin() + 1);
	compare(cuda_maps, lines);

	lines.clear();
	list_inserts<BitVoxelList>(ctx(), lines, "bit");
	list_inserts<CountingVoxelList>(ctx(), lines, "counting");
	compare(read_lines("robot list "), lines);

	Octree tree(ctx(), OctreeKind::Deterministic, 1.0f);
	const MetaPointCloud inside(ctx(), to_clouds(robot_insert_clouds(true, false)));
	tree.insert_meta_point_cloud(inside);
	std::vector<uint8_t> occupied(256, 0);
	for (int s = 0; s < 256; ++s)
		occupied[s] = (s & 4) ? 1 : 0;
	OctreeExtractOptions options;
	options.status_selection = occupied;
	std::vector<OctCube> cubes;
	for (const OctreeCube& cube : tree.extract(options))
	{
		const auto c = morton::decode60(cube.id << (3u * cube.level));
		cubes.push_back({ 1u << cube.level, c.x, c.y, c.z });
	}
	compare(read_lines("robot octree "), { "robot " + octcubes_line("occupied", cubes) });
}

// Scenario 15e: self collision check
TEST_F(VulkanTest, CudaParitySelfCollision)
{
	// With custom meanings and default masks CUDA masks out bit 4 + k instead of the meaning of sub cloud k (K54).
	std::string differing;
	for (const SelfCase& c : robot_self_cases())
	{
		const auto lines = self_lines(ctx(), c);
		const auto cuda = read_lines("robot self " + c.label);
		// "default" is also a prefix of "default_twice"
		std::vector<std::string> own;
		for (const std::string& line : cuda)
		{
			const std::size_t start = std::string("robot self " + c.label).size();
			if (line.size() > start && line[start] >= '0' && line[start] <= '9')
				own.push_back(line);
		}
		ASSERT_EQ(own.size(), lines.size()) << c.label;
		// "prefilled": several threads of CUDA add bits to the one result variable without atomics (K22), a run can miss one
		if (c.label == "prefilled")
		{
			expect_contained(own[0], lines[0]);
			own[0] = lines[0];
		}
		if (own != lines)
			differing += c.label + ";";
	}
	EXPECT_EQ(differing, "custom_meanings_twice;swapped_meanings;") << "cases in which CUDA differs";
}

// Scenario 15f: robot -> transformed clouds -> bit map with self collision check
TEST_F(VulkanTest, CudaParityRobotPipeline)
{
	Chain c(ctx(), DHConvention::Classic, robot_grid_links(), true, to_matrix(robot_grid_base()));
	const auto configurations = robot_grid_configurations();
	BitVoxelMap map(ctx(), dims(), 1.0f);
	std::vector<std::string> transforms, voxels, cuda_transforms, cuda_voxels;
	for (std::size_t i = 0; i < configurations.size(); ++i)
	{
		c.set(configurations[i]);
		c.add_transforms(transforms, "pipeline " + std::to_string(i));
		map.clear_map();
		const auto result = map.insert_meta_point_cloud_with_self_collision_check(c.chain->transformed_clouds(), {}, {});
		voxels.push_back(self_result_line("pipeline " + std::to_string(i) + " result", result));
		voxels.push_back(bit_map_line("pipeline " + std::to_string(i) + " map", map));
	}
	for (const std::string& line : read_lines("robot pipeline "))
		(line.find(" result ") != std::string::npos || line.find(" map ") != std::string::npos ? cuda_voxels : cuda_transforms).push_back(line);
	compare_close(cuda_transforms, transforms);
	compare(cuda_voxels, voxels);
}
