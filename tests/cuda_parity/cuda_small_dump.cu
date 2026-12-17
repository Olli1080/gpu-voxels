// CUDA parity, scenario 14: the small functions added on 2026-12-11 (inputs: parity_small_inputs.h).
// The output is stored in tests/cuda_parity/golden/small_cuda.txt and compared by tests/vulkan/test_cuda_parity_small.cpp.
// Usage: cuda_small_dump > small_cuda.txt
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/GeometryGeneration.h>
#include <gpu_voxels/helpers_highlevel/DistanceMapConverter.h>
#include <gpu_voxels/voxelmap/DistanceVoxelMap.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>

#include "parity_small_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	void insert(GpuVoxelsSharedPtr& gvl, const char* map, const std::vector<PointSet>& sets)
	{
		for (const PointSet& set : sets)
		{
			std::vector<Vector3f> points;
			for (const auto& p : set.points)
				points.emplace_back(p[0], p[1], p[2]);
			if (!gvl->insertPointCloudIntoMap(points, map, BitVoxelMeaning(set.meaning)))
				std::fprintf(stderr, "insert into %s failed\n", map);
		}
	}

	std::vector<int> set_bits(const BitVectorVoxel& voxel)
	{
		std::vector<int> bits;
		for (int b = 0; b < 256; ++b)
			if (voxel.bitVector().getBit(b))
				bits.push_back(b);
		return bits;
	}

	uint64_t bit_map_hash(voxelmap::BitVectorVoxelMap* map)
	{
		const size_t n = static_cast<size_t>(kDim) * kDim * kDim;
		std::vector<BitVectorVoxel> host(n);
		HANDLE_CUDA_ERROR(cudaMemcpy(host.data(), map->getDeviceDataPtr(), n * sizeof(BitVectorVoxel), cudaMemcpyDeviceToHost));
		std::vector<std::vector<int>> voxels;
		for (const BitVectorVoxel& v : host)
			voxels.push_back(set_bits(v));
		return hash_bit_map(voxels);
	}

	std::vector<Vector3ui> to_vectors(const CoordinateSet& set)
	{
		std::vector<Vector3ui> out;
		for (const auto& c : set.coordinates)
			out.emplace_back(c[0], c[1], c[2]);
		return out;
	}

	voxelmap::BitVectorVoxelMap* fresh_bit_map(GpuVoxelsSharedPtr& gvl, const char* name, const std::vector<PointSet>& sets)
	{
		gvl->delMap(name);
		gvl->addMap(MT_BITVECTOR_VOXELMAP, name);
		insert(gvl, name, sets);
		return gvl->getMap(name)->as<voxelmap::BitVectorVoxelMap>();
	}

	std::vector<uint32_t> words_of(const std::vector<Vector3f>& points)
	{
		std::vector<uint32_t> words;
		for (const Vector3f& p : points)
			for (const float v : { p.x(), p.y(), p.z() })
				words.push_back(float_bits(v));
		return words;
	}

	std::vector<uint32_t> words_of(const std::vector<Vector3ui>& coordinates)
	{
		std::vector<uint32_t> words;
		for (const Vector3ui& c : coordinates)
			for (const uint32_t v : { c.x(), c.y(), c.z() })
				words.push_back(v);
		return words;
	}

	void print_geo(const std::string& what, const std::vector<Vector3f>& points)
	{
		std::printf("%s\n", geo_line(what, points.size(), words_of(points)).c_str());
	}

	void print_geo(const std::string& what, const std::vector<Vector3ui>& coordinates)
	{
		std::printf("%s\n", geo_line(what, coordinates.size(), words_of(coordinates)).c_str());
	}

	void print_points(const std::string& label, const thrust::host_vector<Vector3f>& points)
	{
		std::printf("obox %s n=%zu\n", label.c_str(), points.size());
		for (size_t i = 0; i < points.size(); ++i)
			std::printf("obox %s %zu %.9g %.9g %.9g\n", label.c_str(), i, static_cast<double>(points[i].x()), static_cast<double>(points[i].y()), static_cast<double>(points[i].z()));
	}

	std::vector<ListEntry> list_entries(voxellist::BitVectorVoxelList& list)
	{
		const size_t n = list.getDimensions().x();
		thrust::host_vector<Vector3ui> coords;
		list.copyCoordsToHost(coords);
		std::vector<BitVectorVoxel> voxels(n);
		if (n > 0)
			HANDLE_CUDA_ERROR(cudaMemcpy(voxels.data(), list.getDeviceDataPtr(), n * sizeof(BitVectorVoxel), cudaMemcpyDeviceToHost));
		std::vector<ListEntry> entries;
		for (size_t i = 0; i < n; ++i)
			entries.push_back({ coords[i].x(), coords[i].y(), coords[i].z(), set_bits(voxels[i]) });
		return entries;
	}

	void print_com(const char* kind, const Box& box, const Vector3f& c)
	{
		std::printf("%s\n", com_line(kind, box.name, !std::isnan(c.x()), c.x(), c.y(), c.z()).c_str());
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kDim, kDim, kDim, 1.0f);

	// 14a: getCenterOfMass(lower, upper) of a bit map, a probabilistic map and the two list types
	{
		auto* bit = fresh_bit_map(gvl, "com_bit", bit_map_sets());
		gvl->delMap("com_prob");
		gvl->addMap(MT_PROBAB_VOXELMAP, "com_prob");
		insert(gvl, "com_prob", prob_map_sets());
		auto* prob = gvl->getMap("com_prob")->as<voxelmap::ProbVoxelMap>();
		gvl->delMap("com_list");
		gvl->addMap(MT_BITVECTOR_VOXELLIST, "com_list");
		insert(gvl, "com_list", list_sets());
		auto* list = gvl->getMap("com_list")->as<voxellist::BitVectorVoxelList>();
		gvl->delMap("com_count");
		gvl->addMap(MT_COUNTING_VOXELLIST, "com_count");
		insert(gvl, "com_count", list_sets());
		auto* counting = gvl->getMap("com_count")->as<voxellist::CountingVoxelList>();
		thrust::host_vector<Vector3ui> list_coords, counting_coords;
		list->copyCoordsToHost(list_coords);
		counting->copyCoordsToHost(counting_coords);
		const auto any_inside = [](const thrust::host_vector<Vector3ui>& coords, const Box& box)
		{
			for (const Vector3ui& c : coords)
				if (c.x() >= box.lower[0] && c.y() >= box.lower[1] && c.z() >= box.lower[2] && c.x() < box.upper[0] && c.y() < box.upper[1] && c.z() < box.upper[2])
					return true;
			return false;
		};
		for (const Box& box : com_boxes())
		{
			const Vector3ui lower(box.lower[0], box.lower[1], box.lower[2]), upper(box.upper[0], box.upper[1], box.upper[2]);
			print_com("bit", box, bit->getCenterOfMass(lower, upper));
			print_com("prob", box, prob->getCenterOfMass(lower, upper));
			// the list functions return an uninitialised vector when nothing is inside: not called then
			if (any_inside(list_coords, box))
				print_com("bitlist", box, list->getCenterOfMass(lower, upper));
			else
				print_com("bitlist", box, Vector3f(NAN, NAN, NAN));
			if (any_inside(counting_coords, box))
				print_com("countlist", box, counting->getCenterOfMass(lower, upper));
			else
				print_com("countlist", box, Vector3f(NAN, NAN, NAN));
		}
		print_com("bit", { "default", {}, {} }, bit->getCenterOfMass());
		print_com("prob", { "default", {}, {} }, prob->getCenterOfMass());
		print_com("bitlist", { "default", {}, {} }, list->getCenterOfMass());
	}

	// 14b: clearBits(mask) and clearBit(index) on a fresh bit map
	{
		const auto masks = clear_masks();
		for (std::size_t m = 0; m < masks.size(); ++m)
		{
			auto* map = fresh_bit_map(gvl, "clear", bit_map_sets());
			BitVector<256> mask;
			for (const int b : masks[m])
				mask.setBit(b);
			map->clearBits(mask);
			std::printf("%s\n", clear_line("mask " + std::to_string(m), bit_map_hash(map)).c_str());
		}
		for (const int b : clear_single_bits())
		{
			auto* map = fresh_bit_map(gvl, "clear", bit_map_sets());
			map->clearBit(b);
			std::printf("%s\n", clear_line("bit " + std::to_string(b), bit_map_hash(map)).c_str());
		}
	}

	// 14c: erodeInto / erodeLonelyInto of a bit map, insertClosedCoordinateList
	{
		auto* src = fresh_bit_map(gvl, "bit_erode_src", bit_erosion_sets());
		std::printf("%s\n", bit_hash_line("source", bit_map_hash(src)).c_str());
		gvl->delMap("bit_erode_dst");
		gvl->addMap(MT_BITVECTOR_VOXELMAP, "bit_erode_dst");
		auto* dst = gvl->getMap("bit_erode_dst")->as<voxelmap::BitVectorVoxelMap>();
		for (const float thr : bit_erode_thresholds())
		{
			src->erodeInto(*dst, thr);
			std::printf("%s\n", bit_hash_line("thr=" + std::to_string(thr), bit_map_hash(dst)).c_str());
		}
		src->erodeLonelyInto(*dst);
		std::printf("%s\n", bit_hash_line("lonely", bit_map_hash(dst)).c_str());

		for (const CoordinateSet& set : coordinate_sets())
			for (const int meaning : dilate_meanings())
			{
				auto* map = fresh_bit_map(gvl, "bit_dilate", {});
				map->insertDilatedCoordinateList(to_vectors(set), BitVoxelMeaning(meaning));
				std::printf("%s\n", bit_hash_line("dilate " + set.name + " meaning=" + std::to_string(meaning), bit_map_hash(map)).c_str());
				for (const float thr : { 0.0f, 0.1f, 0.5f, 1.0f })
				{
					auto* closed = fresh_bit_map(gvl, "bit_closed", bit_erosion_sets()); // the old content is replaced
					closed->insertClosedCoordinateList(to_vectors(set), BitVoxelMeaning(meaning), thr, 0.0f);
					std::printf("%s\n", bit_hash_line("closed " + set.name + " meaning=" + std::to_string(meaning) + " erode=" + std::to_string(thr), bit_map_hash(closed)).c_str());
				}
			}
	}

	// 14d: GeometryGeneration
	{
		const auto v3 = [](const std::array<float, 3>& a) { return Vector3f(a[0], a[1], a[2]); };
		const auto boxes = box_cases();
		for (const BoxCase& c : boxes)
		{
			print_geo("boxf " + c.name, geometry_generation::createBoxOfPoints(v3(c.min), v3(c.max), c.delta));
			print_geo("boxu " + c.name, geometry_generation::createBoxOfPoints(v3(c.min), v3(c.max), c.delta, c.side));
		}
		for (const BoxCase& c : box_cases_negative())
			print_geo("boxf " + c.name, geometry_generation::createBoxOfPoints(v3(c.min), v3(c.max), c.delta));
		for (const SolidCase& c : sphere_cases())
		{
			print_geo("spheref " + c.name, geometry_generation::createSphereOfPoints(v3(c.center), c.radius, c.delta));
			print_geo("sphereu " + c.name, geometry_generation::createSphereOfPoints(v3(c.center), c.radius, c.delta, c.side));
		}
		for (const SolidCase& c : sphere_cases_negative())
			print_geo("spheref " + c.name, geometry_generation::createSphereOfPoints(v3(c.center), c.radius, c.delta));
		for (const SolidCase& c : cylinder_cases())
		{
			print_geo("cylinderf " + c.name, geometry_generation::createCylinderOfPoints(v3(c.center), c.radius, c.length, c.delta));
			print_geo("cylinderu " + c.name, geometry_generation::createCylinderOfPoints(v3(c.center), c.radius, c.length, c.delta, c.side));
		}
		for (const OrientedCase& c : oriented_cases())
		{
			const OrientedBoxParams params{ v3(c.dim), v3(c.center), v3(c.rot) };
			PointCloud edges, solid;
			geometry_generation::createOrientedBoxEdges(params, c.spacing, edges);
			geometry_generation::createOrientedBox(params, c.spacing, solid);
			print_points("edges " + c.name, edges.getPoints());
			print_points("solid " + c.name, solid.getPoints());
		}
		for (const GridCase& c : grid_cases())
		{
			std::vector<Vector3f> points, black, white;
			geometry_generation::createEquidistantPointsInBox(c.max_points, Vector3ui(c.max_coords[0], c.max_coords[1], c.max_coords[2]), c.side, points);
			geometry_generation::createNonOverlapping3dCheckerboard(c.max_points, Vector3ui(c.max_coords[0], c.max_coords[1], c.max_coords[2]), c.side, black, white);
			print_geo("equidistant " + c.name, points);
			print_geo("black " + c.name, black);
			print_geo("white " + c.name, white);
		}
	}

	// 14f: DistanceMapConverter::extract_given_distances
	for (const DistCase& c : distance_cases())
	{
		if (!distance_query_case(c.name))
			continue;
		voxelmap::DistanceVoxelMap map(Vector3ui(c.dims[0], c.dims[1], c.dims[2]), 1.0f, MT_DISTANCE_VOXELMAP);
		map.clearMap();
		std::vector<Vector3f> points;
		for (const auto& p : c.points)
			points.emplace_back(p[0], p[1], p[2]);
		map.insertPointCloud(points, eBVM_OCCUPIED);
		map.parallelBanding3D(c.bands[0][0], c.bands[0][1], c.bands[0][2]);
		for (const auto& range : converter_ranges())
		{
			voxellist::BitVectorVoxelList result(Vector3ui(c.dims[0], c.dims[1], c.dims[2]), 1.0f, MT_BITVECTOR_VOXELLIST);
			const size_t returned = distance_map_converter::extract_given_distances(map, static_cast<free_space_t>(range[0]), static_cast<free_space_t>(range[1]), result);
			std::printf("%s\n", converter_line(c.name, range[0], range[1], returned, list_entries(result)).c_str());
		}
	}
	return 0;
}
