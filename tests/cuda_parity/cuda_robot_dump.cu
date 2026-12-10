// CUDA parity, scenario 15: DH robot (KinematicChain), MetaPointCloud transformations, insertion of meta clouds into maps, lists and the octree, self collision check.
// Inputs: parity_robot_inputs.h. The output is stored in tests/cuda_parity/golden/robot_cuda.txt and compared by tests/vulkan/test_cuda_parity_robot.cpp.
// Usage: cuda_robot_dump <scratch directory for .xyz files> [whole | grow] > robot_cuda.txt
// "whole" (MetaPointCloud::transform of all sub clouds) and "grow" (clouds that are added or change their size) are separate runs because they can crash.
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <list>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/helpers/MetaPointCloud.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/octree/GvlNTree.h>
#include <gpu_voxels/robot/dh_robot/KinematicChain.h>
#include <gpu_voxels/voxellist/VoxelList.h>
#include <gpu_voxels/voxelmap/VoxelMap.h>

#include "parity_octree_inputs.h"
#include "parity_robot_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	std::filesystem::path scratch;

	std::vector<Vector3f> to_points(const RobotCloud& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	std::vector<std::vector<Vector3f>> to_clouds(const std::vector<RobotCloud>& in)
	{
		std::vector<std::vector<Vector3f>> clouds;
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

	void print_matrix(const std::string& label, const Matrix4f& m)
	{
		float values[12];
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 4; ++c)
				values[r * 4 + c] = m(r, c);
		std::printf("%s\n", robot_floats(label, values, 12).c_str());
	}

	void print_clouds(const std::string& label, const MetaPointCloud& cloud)
	{
		MetaPointCloud& writable = const_cast<MetaPointCloud&>(cloud);
		writable.syncToHost();
		for (uint16_t k = 0; k < cloud.getNumberOfPointclouds(); ++k)
		{
			std::vector<float> values;
			for (const Vector3f& p : cloud.getPointCloud(k))
				values.insert(values.end(), { p.x(), p.y(), p.z() });
			std::printf("%s\n", robot_floats(label + " cloud=" + std::to_string(k), values.data(), values.size()).c_str());
		}
	}

	/// A MetaPointCloud whose sub clouds have names: only the file constructor sets names without using addCloud.
	MetaPointCloud named_clouds(const std::vector<LinkInput>& links, bool grid)
	{
		std::vector<std::string> files, names;
		for (std::size_t i = 0; i < links.size(); ++i)
		{
			if (links[i].points < 0)
				continue;
			const std::string file = (scratch / ("robot_" + links[i].name + ".xyz")).string();
			std::FILE* out = std::fopen(file.c_str(), "w");
			if (!out)
			{
				std::fprintf(stderr, "cannot write %s\n", file.c_str());
				std::exit(1);
			}
			for (const auto& p : grid ? robot_grid_cloud() : robot_link_cloud(links[i], i, 0))
				std::fprintf(out, "%.9g %.9g %.9g\n", p[0], p[1], p[2]);
			std::fclose(out);
			files.push_back(file);
			names.push_back(links[i].name);
		}
		return MetaPointCloud(files, names, std::filesystem::path());
	}

	template<robot::DHConvention convention>
	struct Chain
	{
		std::vector<LinkInput> links;
		std::unique_ptr<robot::KinematicChain<convention>> chain;

		explicit Chain(std::vector<LinkInput> inputs, bool grid = false, const Matrix4f& base = Matrix4f::Identity()) : links(std::move(inputs))
		{
			std::vector<std::string> names;
			std::vector<robot::DHParameters<convention>> parameters;
			for (const LinkInput& l : links)
			{
				names.push_back(l.name);
				parameters.emplace_back(l.dh.d, l.dh.theta, l.dh.a, l.dh.alpha, l.dh.value, l.dh.prismatic ? robot::PRISMATIC : robot::REVOLUTE);
			}
			chain = std::make_unique<robot::KinematicChain<convention>>(names, parameters, named_clouds(links, grid), base);
		}

		void set(const std::vector<std::pair<std::string, float>>& values)
		{
			robot::JointValueMap map;
			for (const auto& [name, value] : values)
				map[name] = value;
			chain->setConfiguration(map);
		}

		void update(const std::string& link)
		{
			for (std::size_t i = 0; i < links.size(); ++i)
				if (links[i].name == link)
					chain->updatePointcloud(link, to_points(robot_link_cloud(links[i], i, 1)));
		}

		void print_transforms(const std::string& label)
		{
			// the end effector first: CUDA only recomputes what the requested index needs but marks everything as computed
			(void)chain->getTransform(links.size());
			for (std::size_t i = 0; i <= links.size(); ++i)
				print_matrix(label + " T" + std::to_string(i), chain->getTransform(i));
		}

		void print_state(const std::string& label)
		{
			print_transforms(label);
			print_clouds(label, *chain->getTransformedClouds());
			robot::JointValueMap values;
			chain->getConfiguration(values);
			std::vector<float> flat;
			for (const LinkInput& l : links)
				flat.push_back(values[l.name]);
			std::printf("%s\n", robot_floats(label + " configuration", flat.data(), flat.size()).c_str());
		}
	};

	void dh_matrices()
	{
		const auto cases = robot_dh_cases();
		for (std::size_t i = 0; i < cases.size(); ++i)
		{
			const DhInput& c = cases[i];
			const auto type = c.prismatic ? robot::PRISMATIC : robot::REVOLUTE;
			Matrix4f m;
			robot::DHParameters<robot::CLASSIC>(c.d, c.theta, c.a, c.alpha, c.value, type).convertDHtoM(m);
			print_matrix("dh classic " + std::to_string(i), m);
			robot::DHParameters<robot::CRAIGS>(c.d, c.theta, c.a, c.alpha, c.value, type).convertDHtoM(m);
			print_matrix("dh craigs " + std::to_string(i), m);
		}
	}

	template<robot::DHConvention convention>
	void chain_sequence(const std::string& name)
	{
		Chain<convention> robot_chain(robot_links(convention));
		for (const RobotStep& step : robot_steps())
		{
			robot_chain.set(step.values);
			if (step.base >= 0)
				robot_chain.chain->setBaseTransformation(to_matrix(robot_base_matrices()[step.base]));
			if (!step.update.empty())
				robot_chain.update(step.update);
			robot_chain.print_state("chain " + name + " " + step.label);
		}
	}

	/// Call orders in which the incremental bookkeeping of the CUDA chain matters.
	void call_orders()
	{
		using C = Chain<robot::CLASSIC>;
		const auto links = robot_links(robot::CLASSIC);
		const auto first = robot_all_joints(701), second = robot_all_joints(702);
		const std::size_t n = links.size();
		{
			C c(links);
			c.set(first);
			(void)c.chain->getTransformedClouds();
			c.set(second);
			(void)c.chain->getTransform(1);
			print_matrix("order partial_get T6", c.chain->getTransform(n));
			print_clouds("order partial_get", *c.chain->getTransformedClouds());
		}
		{
			C c(links);
			c.set(first);
			(void)c.chain->getTransformedClouds();
			c.set(second);
			(void)c.chain->getTransform(0);
			print_matrix("order get_base T6", c.chain->getTransform(n));
			print_clouds("order get_base", *c.chain->getTransformedClouds());
		}
		{
			C c(links);
			c.set(first);
			(void)c.chain->getTransformedClouds();
			c.set({ { "shoulder", 0.875f } });
			c.update("hand");
			print_clouds("order update_after_set", *c.chain->getTransformedClouds());
		}
		{
			C c(links);
			c.update("hand");
			print_clouds("order update_first", *c.chain->getTransformedClouds());
		}
		{
			// the joint value that equals the DH offset of the joint (shoulder is revolute, its value is 0)
			C c(links);
			c.set({ { "shoulder", links[1].dh.theta } });
			print_matrix("order value_equals_offset T6", c.chain->getTransform(n));
		}
	}

	void transformations()
	{
		const auto clouds = to_clouds(robot_transform_clouds());
		std::vector<Matrix4f> m;
		for (const auto& t : robot_transforms())
			m.push_back(to_matrix(t));
		const MetaPointCloud source(clouds);
		std::vector<uint32_t> sizes;
		for (const auto& c : clouds)
			sizes.push_back(static_cast<uint32_t>(c.size()));
		{
			MetaPointCloud out(sizes);
			source.transformSubCloud(2, m[0], out);
			print_clouds("transform sub", out);
		}
		{
			MetaPointCloud out(sizes);
			source.transformSubClouds(std::list<std::tuple<uint16_t, Matrix4f>>{ { uint16_t(0), m[1] }, { uint16_t(3), m[2] } }, out);
			print_clouds("transform list", out);
		}
		{
			MetaPointCloud out(sizes);
			source.transformSubClouds(uint16_t(1), std::vector<Matrix4f>{ m[1], m[0] }, out);
			print_clouds("transform start", out);
		}
		{
			MetaPointCloud copy(clouds);
			copy.transformSelfSubCloud(3, m[1]);
			print_clouds("transform self_sub", copy);
		}
		{
			// every sub cloud with the same matrix: what transform() of the whole cloud is meant to do (it crashes, see the mode "whole")
			MetaPointCloud out(sizes);
			source.transformSubClouds(uint16_t(0), std::vector<Matrix4f>{ m[0], m[0], m[0], m[0] }, out);
			print_clouds("transform all", out);
			print_clouds("transform all_self", out);
		}
	}

	void whole_transformations()
	{
		const auto clouds = to_clouds(robot_transform_clouds());
		const Matrix4f m = to_matrix(robot_transforms()[0]);
		std::vector<uint32_t> sizes;
		for (const auto& c : clouds)
			sizes.push_back(static_cast<uint32_t>(c.size()));
		{
			const MetaPointCloud source(clouds);
			MetaPointCloud out(sizes);
			source.transform(m, out);
			print_clouds("transform whole", out);
		}
		{
			MetaPointCloud copy(clouds);
			copy.transformSelf(m);
			print_clouds("transform whole_self", copy);
		}
	}

	// ------------------------------------------------------------------ maps and lists
	std::shared_ptr<voxelmap::BitVectorVoxelMap> bit_map()
	{
		return std::make_shared<voxelmap::BitVectorVoxelMap>(Vector3ui(kRobotDims[0], kRobotDims[1], kRobotDims[2]), 1.0f, MT_BITVECTOR_VOXELMAP);
	}

	std::vector<int> set_bits(const BitVector<BIT_VECTOR_LENGTH>& bits)
	{
		std::vector<int> out;
		for (int b = 0; b < 256; ++b)
			if (bits.getBit(b))
				out.push_back(b);
		return out;
	}

	std::size_t voxel_count() { return std::size_t(kRobotDims[0]) * kRobotDims[1] * kRobotDims[2]; }

	RobotVoxel at(std::size_t index, std::vector<int> values)
	{
		return { static_cast<uint32_t>(index % kRobotDims[0]), static_cast<uint32_t>(index / kRobotDims[0] % kRobotDims[1]),
			static_cast<uint32_t>(index / kRobotDims[0] / kRobotDims[1]), std::move(values) };
	}

	void print_bit_map(const std::string& label, voxelmap::BitVectorVoxelMap& map)
	{
		std::vector<BitVectorVoxel> host(voxel_count());
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(host.data()), map.getDeviceDataPtr(), host.size() * sizeof(BitVectorVoxel), cudaMemcpyDeviceToHost));
		std::vector<RobotVoxel> voxels;
		for (std::size_t i = 0; i < host.size(); ++i)
			if (const auto bits = set_bits(host[i].bitVector()); !bits.empty())
				voxels.push_back(at(i, bits));
		std::printf("%s\n", robot_voxels(label, voxels).c_str());
	}

	std::vector<BitVoxelMeaning> to_meanings(const std::vector<uint8_t>& in)
	{
		std::vector<BitVoxelMeaning> meanings;
		for (const uint8_t m : in)
			meanings.push_back(static_cast<BitVoxelMeaning>(m));
		return meanings;
	}

	void maps()
	{
		const MetaPointCloud cloud(to_clouds(robot_insert_clouds(true, true)));
		{
			auto map = bit_map();
			map->insertMetaPointCloud(cloud, static_cast<BitVoxelMeaning>(40));
			print_bit_map("map bit_single", *map);
		}
		{
			auto map = bit_map();
			map->insertMetaPointCloud(cloud, to_meanings(robot_insert_meanings()));
			print_bit_map("map bit_per_cloud", *map);
		}
		{
			// the same sub clouds, one call each: the kernel of one call for all sub clouds loses meanings of voxels that two sub clouds share (K55)
			auto map = bit_map();
			const auto clouds = to_clouds(robot_insert_clouds(true, true));
			for (std::size_t k = 0; k < clouds.size(); ++k)
			{
				const MetaPointCloud single(std::vector<std::vector<Vector3f>>{ clouds[k] });
				if (!clouds[k].empty())
					map->insertMetaPointCloud(single, static_cast<BitVoxelMeaning>(robot_insert_meanings()[k]));
			}
			print_bit_map("map bit_one_call_each", *map);
		}
		const MetaPointCloud disjoint(to_clouds(robot_disjoint_clouds()));
		for (const bool per_cloud : { false, true })
		{
			auto map = std::make_shared<voxelmap::ProbVoxelMap>(Vector3ui(kRobotDims[0], kRobotDims[1], kRobotDims[2]), 1.0f, MT_PROBAB_VOXELMAP);
			for (int repeat = 0; repeat < 2; ++repeat)
			{
				if (per_cloud)
					map->insertMetaPointCloud(disjoint, to_meanings(robot_prob_meanings()));
				else
					map->insertMetaPointCloud(disjoint, eBVM_OCCUPIED);
				std::vector<ProbabilisticVoxel> host(voxel_count());
				HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
				HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(host.data()), map->getDeviceDataPtr(), host.size() * sizeof(ProbabilisticVoxel), cudaMemcpyDeviceToHost));
				std::vector<RobotVoxel> voxels;
				for (std::size_t i = 0; i < host.size(); ++i)
					if (static_cast<int>(host[i].getOccupancy()) != static_cast<int>(UNKNOWN_PROBABILITY))
						voxels.push_back(at(i, { static_cast<int>(host[i].getOccupancy()) }));
				std::printf("%s\n", robot_voxels(std::string("map prob_") + (per_cloud ? "per_cloud" : "single") + std::to_string(repeat), voxels).c_str());
			}
		}
		{
			auto map = std::make_shared<voxelmap::DistanceVoxelMap>(Vector3ui(kRobotDims[0], kRobotDims[1], kRobotDims[2]), 1.0f, MT_DISTANCE_VOXELMAP);
			map->clearMap();
			map->insertMetaPointCloud(cloud, eBVM_OCCUPIED);
			std::vector<DistanceVoxel> host(voxel_count());
			HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
			HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(host.data()), map->getVoidDeviceDataPtr(), host.size() * sizeof(DistanceVoxel), cudaMemcpyDeviceToHost));
			std::vector<RobotVoxel> voxels;
			for (std::size_t i = 0; i < host.size(); ++i)
			{
				const RobotVoxel v = at(i, {});
				if (host[i].getObstacle() == Vector3ui(v.x, v.y, v.z))
					voxels.push_back(v);
			}
			std::printf("%s\n", robot_voxels("map distance_obstacles", voxels).c_str());
		}
	}

	template<class List>
	void print_list(const std::string& label, List& list)
	{
		const std::size_t size = list.getDimensions().x();
		using Voxel = std::remove_pointer_t<decltype(list.getDeviceDataPtr())>;
		std::vector<Vector3ui> coords(size);
		std::vector<Voxel> data(size);
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		if (size)
		{
			HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(coords.data()), list.getDeviceCoordPtr(), size * sizeof(Vector3ui), cudaMemcpyDeviceToHost));
			HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(data.data()), list.getDeviceDataPtr(), size * sizeof(Voxel), cudaMemcpyDeviceToHost));
		}
		std::vector<RobotVoxel> voxels;
		for (std::size_t i = 0; i < size; ++i)
		{
			std::vector<int> values;
			if constexpr (requires { data[i].count(); })
				values = { static_cast<int>(data[i].count()) };
			else
				values = set_bits(data[i].bitVector());
			voxels.push_back({ coords[i].x(), coords[i].y(), coords[i].z(), values });
		}
		std::printf("%s\n", robot_voxels(label, voxels).c_str());
	}

	template<class List>
	void list_inserts(const std::string& name, MapType type)
	{
		const MetaPointCloud cloud(to_clouds(robot_insert_clouds(true, true)));
		const Vector3ui dims(kRobotDims[0], kRobotDims[1], kRobotDims[2]);
		{
			List list(dims, 1.0f, type);
			list.insertMetaPointCloud(cloud, static_cast<BitVoxelMeaning>(40));
			print_list("list " + name + " single", list);
			list.insertMetaPointCloud(cloud, to_meanings(robot_insert_meanings()));
			print_list("list " + name + " single_then_per_cloud", list);
		}
		{
			List list(dims, 1.0f, type);
			list.insertMetaPointCloud(cloud, to_meanings(robot_insert_meanings()));
			print_list("list " + name + " per_cloud", list);
		}
	}

	void self_collisions()
	{
		for (const SelfCase& c : robot_self_cases())
		{
			const MetaPointCloud cloud(to_clouds(robot_insert_clouds(c.duplicates, true)));
			auto map = bit_map();
			if (c.prefill)
				map->insertPointCloud(to_points(robot_prefill()), static_cast<BitVoxelMeaning>(100));
			std::vector<BitVector<BIT_VECTOR_LENGTH>> masks;
			for (const auto& bits : c.mask_bits)
			{
				BitVector<BIT_VECTOR_LENGTH> mask;
				for (const int b : bits)
					mask.setBit(b);
				masks.push_back(mask);
			}
			for (int call = 0; call < c.calls; ++call)
			{
				BitVector<BIT_VECTOR_LENGTH> colliding;
				const bool result = map->insertMetaPointCloudWithSelfCollisionCheck(&cloud, to_meanings(c.meanings), masks, &colliding);
				std::vector<RobotVoxel> summary{ { result ? 1u : 0u, 0, 0, set_bits(colliding) } };
				std::printf("%s\n", robot_voxels("self " + c.label + std::to_string(call) + " result", summary).c_str());
				print_bit_map("self " + c.label + std::to_string(call) + " map", *map);
			}
		}
	}

	void pipeline()
	{
		Chain<robot::CLASSIC> c(robot_grid_links(), true, to_matrix(robot_grid_base()));
		const auto configurations = robot_grid_configurations();
		auto map = bit_map();
		for (std::size_t i = 0; i < configurations.size(); ++i)
		{
			c.set(configurations[i]);
			c.print_transforms("pipeline " + std::to_string(i));
			map->clearMap();
			BitVector<BIT_VECTOR_LENGTH> colliding;
			const bool result = map->insertMetaPointCloudWithSelfCollisionCheck(c.chain->getTransformedClouds(), {}, {}, &colliding);
			std::vector<RobotVoxel> summary{ { result ? 1u : 0u, 0, 0, set_bits(colliding) } };
			std::printf("%s\n", robot_voxels("pipeline " + std::to_string(i) + " result", summary).c_str());
			print_bit_map("pipeline " + std::to_string(i) + " map", *map);
		}
	}

	/// The octree stores occupancy only; CUDA inserts every sub cloud with the first meaning.
	void octree()
	{
		GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
		gvl->initialize(kRobotDims[0], kRobotDims[1], kRobotDims[2], 1.0f);
		gvl->addMap(MT_BITVECTOR_OCTREE, "tree");
		auto* tree = gvl->getMap("tree")->as<NTree::GvlNTreeDet>();
		const MetaPointCloud cloud(to_clouds(robot_insert_clouds(true, false)));
		tree->insertMetaPointCloud(cloud, eBVM_OCCUPIED);

		std::vector<uint8_t> occupied(256, 0);
		for (int s = 0; s < 256; ++s)
			occupied[s] = (s & 4) ? 1 : 0;
		uint8_t* d_selection = nullptr;
		HANDLE_CUDA_ERROR(cudaMalloc(&d_selection, 256));
		HANDLE_CUDA_ERROR(cudaMemcpy(d_selection, occupied.data(), 256, cudaMemcpyHostToDevice));
		thrust::device_vector<Cube>* d_cubes = nullptr;
		tree->extractCubes(d_cubes, d_selection, 0);
		thrust::host_vector<Cube> cubes = *d_cubes;
		delete d_cubes;
		HANDLE_CUDA_ERROR(cudaFree(d_selection));
		std::vector<OctCube> out;
		for (const Cube& c : cubes)
			out.push_back({ c.m_side_length, c.m_position.x(), c.m_position.y(), c.m_position.z() });
		std::printf("robot %s\n", octcubes_line("occupied", out).c_str());
	}

	/// Clouds that are added later or change their size: the voxels the device copy then has.
	void grow()
	{
		const RobotCloud a = robot_block(1, 3, 1, 1, 1, 1, 0), b = robot_block(5, 6, 5, 5, 2, 2, 0), bigger = robot_block(1, 4, 3, 3, 3, 3, 0);
		{
			MetaPointCloud cloud(std::vector<std::vector<Vector3f>>{ to_points(a), to_points(b) });
			cloud.updatePointCloud(uint16_t(0), to_points(bigger), true);
			auto map = bit_map();
			map->insertMetaPointCloud(cloud, to_meanings({ 11, 12 }));
			print_bit_map("grow resized", *map);
		}
		{
			MetaPointCloud cloud(std::vector<std::vector<Vector3f>>{ to_points(a) });
			cloud.addCloud(to_points(b), true);
			auto map = bit_map();
			map->insertMetaPointCloud(cloud, to_meanings({ 11, 12 }));
			print_bit_map("grow added", *map);
		}
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	icl_core::logging::initialize(argc, argv);
	if (argc < 2)
	{
		std::fprintf(stderr, "usage: cuda_robot_dump <scratch directory> [whole | grow]\n");
		return 1;
	}
	scratch = argv[1];
	const std::string mode = argc > 2 ? argv[2] : "";
	if (mode == "whole")
	{
		whole_transformations();
		return 0;
	}
	if (mode == "grow")
	{
		grow();
		return 0;
	}

	dh_matrices();
	chain_sequence<robot::CLASSIC>("classic");
	chain_sequence<robot::CRAIGS>("craigs");
	call_orders();
	transformations();
	maps();
	list_inserts<voxellist::BitVectorVoxelList>("bit", MT_BITVECTOR_VOXELLIST);
	list_inserts<voxellist::CountingVoxelList>("counting", MT_COUNTING_VOXELLIST);
	self_collisions();
	pipeline();
	octree();
	return 0;
}
