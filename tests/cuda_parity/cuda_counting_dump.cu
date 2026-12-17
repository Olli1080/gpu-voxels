// CUDA parity, scenario 13: voxellist::CountingVoxelList and the clone of the bit, probabilistic and distance voxel maps. Inputs: parity_counting_inputs.h.
// The output is stored in tests/cuda_parity/golden/counting_cuda.txt and compared by tests/vulkan/test_cuda_parity_counting.cpp.
// Usage: cuda_counting_dump > counting_cuda.txt
#include <cstdio>
#include <iostream>
#include <memory>
#include <vector>

#include <gpu_voxels/helpers/cuda_datatypes.hpp>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/voxellist/VoxelList.h>
#include <gpu_voxels/voxelmap/VoxelMap.h>

#include "parity_counting_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	using CountingList = voxellist::CountingVoxelList;
	using BitList = voxellist::BitVectorVoxelList;

	Vector3ui to_dims(const std::array<uint32_t, 3>& d) { return Vector3ui(d[0], d[1], d[2]); }

	std::vector<Vector3f> to_points(const CountPoints& in)
	{
		std::vector<Vector3f> points;
		for (const auto& p : in)
			points.emplace_back(p[0], p[1], p[2]);
		return points;
	}

	std::shared_ptr<CountingList> counting(const CountPoints& points)
	{
		auto list = std::make_shared<CountingList>(to_dims(kCountDims), 1.0f, MT_COUNTING_VOXELLIST);
		if (!points.empty())
			list->insertPointCloud(to_points(points), eBVM_OCCUPIED);
		return list;
	}

	std::shared_ptr<BitList> bits(const CountPoints& points)
	{
		auto list = std::make_shared<BitList>(to_dims(kCountDims), 1.0f, MT_BITVECTOR_VOXELLIST);
		list->insertPointCloud(to_points(points), eBVM_OCCUPIED);
		return list;
	}

	/// first insert + second insert: the list most operations work on
	std::shared_ptr<CountingList> filled()
	{
		auto list = counting(count_first_insert());
		list->insertPointCloud(to_points(count_second_insert()), eBVM_OCCUPIED);
		return list;
	}

	std::vector<CountEntry> entries(CountingList& list)
	{
		const std::size_t size = list.getDimensions().x();
		std::vector<MapVoxelID> ids(size);
		std::vector<Vector3ui> coords(size);
		std::vector<CountingVoxel> voxels(size);
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		if (size)
		{
			HANDLE_CUDA_ERROR(cudaMemcpy(ids.data(), list.getDeviceIdPtr(), size * sizeof(MapVoxelID), cudaMemcpyDeviceToHost));
			HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(coords.data()), list.getDeviceCoordPtr(), size * sizeof(Vector3ui), cudaMemcpyDeviceToHost));
			HANDLE_CUDA_ERROR(cudaMemcpy(static_cast<void*>(voxels.data()), list.getDeviceDataPtr(), size * sizeof(CountingVoxel), cudaMemcpyDeviceToHost));
		}
		std::vector<CountEntry> out;
		for (std::size_t i = 0; i < size; ++i)
			out.push_back({ ids[i], coords[i].x(), coords[i].y(), coords[i].z(), static_cast<int>(voxels[i].count()) });
		return out;
	}

	void print(const std::string& label, CountingList& list) { std::printf("%s\n", count_line(label, entries(list)).c_str()); }

	void lists()
	{
		auto list = counting(count_first_insert());
		print("first_insert", *list);
		list->insertPointCloud(to_points(count_second_insert()), eBVM_OCCUPIED);
		print("second_insert", *list);
		{
			std::vector<Vector3ui> coords;
			for (const auto& p : count_other_points())
				coords.emplace_back(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2]));
			auto by_coords = filled();
			by_coords->insertCoordinateList(coords, eBVM_OCCUPIED);
			print("coordinate_insert", *by_coords);
		}

		auto bit_list = bits(count_bit_points());
		for (const int t : count_thresholds())
		{
			auto removed = filled();
			removed->remove_underpopulated(static_cast<int8_t>(t));
			print("underpopulated t=" + std::to_string(t), *removed);
			std::printf("count collide t=%d collisions=%zu\n", t, filled()->collideWith(bit_list.get(), static_cast<float>(t), Vector3i(0, 0, 0)));
		}

		for (const auto& o : count_offsets())
		{
			auto merged = filled();
			const bool ok = merged->merge(GpuVoxelsMapSharedPtr(counting(count_other_points())), Vector3i(o[0], o[1], o[2]));
			print("merge_counting " + offset_label(o) + " ok=" + std::to_string(ok), *merged);
			auto with_bits = filled();
			const bool ok_bits = with_bits->merge(GpuVoxelsMapSharedPtr(bits(count_bit_points())), Vector3i(o[0], o[1], o[2]));
			print("merge_bits " + offset_label(o) + " ok=" + std::to_string(ok_bits), *with_bits);
		}

		{
			auto difference = filled();
			difference->subtract(counting(count_other_points()).get(), Vector3i(0, 0, 0));
			print("subtract_counting", *difference);
			auto with_offset = filled();
			with_offset->subtract(counting(count_other_points()).get(), Vector3i(1, 0, 0)); // offsets are rejected: nothing happens
			print("subtract_counting_offset", *with_offset);
			auto minus_nothing = filled();
			minus_nothing->subtract(counting({}).get(), Vector3i(0, 0, 0));
			print("subtract_counting_empty", *minus_nothing);
			auto minus_itself = filled();
			minus_itself->subtract(filled().get(), Vector3i(0, 0, 0));
			print("subtract_counting_same", *minus_itself);
			auto minus_bits = filled();
			minus_bits->subtractFromCountingVoxelList(bit_list.get(), Vector3i(0, 0, 0));
			print("subtract_bits", *minus_bits);
		}

		{
			auto source = filled();
			auto target = counting(count_bit_points());
			std::printf("count equals before=%d\n", target->equals(*source) ? 1 : 0);
			target->clone(*source);
			print("cloned", *target);
			std::printf("count equals cloned=%d\n", target->equals(*source) ? 1 : 0);
			{
				// the same voxels, one of them counted once more: only the counts differ
				auto once_more = filled();
				once_more->insertPointCloud(to_points({ count_centre(0, 15, 7) }), eBVM_OCCUPIED);
				std::printf("count equals other_count=%d size=%u\n", once_more->equals(*source) ? 1 : 0, once_more->getDimensions().x());
			}
			target->insertPointCloud(to_points({ count_centre(1, 1, 1) }), eBVM_OCCUPIED);
			print("cloned_then_insert", *target);
			print("source_afterwards", *source);
			std::printf("count equals after_insert=%d\n", target->equals(*source) ? 1 : 0);
			CountingList other_dims(to_dims({ 16, 16, 4 }), 1.0f, MT_COUNTING_VOXELLIST);
			other_dims.insertPointCloud(to_points({ count_centre(2, 2, 2) }), eBVM_OCCUPIED);
			other_dims.clone(*source);
			print("clone_refused", other_dims);
		}
	}

	template<typename Map>
	void print_map(const std::string& label, Map& map, std::size_t voxel_bytes)
	{
		std::vector<uint8_t> raw(map.getVoxelMapSize() * voxel_bytes);
		HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
		HANDLE_CUDA_ERROR(cudaMemcpy(raw.data(), map.getVoidDeviceDataPtr(), raw.size(), cudaMemcpyDeviceToHost));
		std::printf("%s\n", clone_line(label, raw.data(), raw.size()).c_str());
	}

	template<typename Map>
	void clone_map(const std::string& name, MapType type, std::size_t voxel_bytes, void (*prepare)(Map&))
	{
		const auto make = [&](const std::array<uint32_t, 3>& dims, uint64_t seed) {
			auto map = std::make_shared<Map>(to_dims(dims), 1.0f, type);
			map->clearMap();
			map->insertPointCloud(to_points(clone_points(seed, dims)), eBVM_OCCUPIED);
			prepare(*map);
			return map;
		};
		auto source = make(kCloneDims, 311);
		auto target = make(kCloneDims, 312);
		print_map(name + " target_before", *target, voxel_bytes);
		target->clone(*source);
		print_map(name + " target_cloned", *target, voxel_bytes);
		print_map(name + " source", *source, voxel_bytes);
		auto refused = make(kCloneOtherDims, 313);
		refused->clone(*source);
		print_map(name + " refused", *refused, voxel_bytes);
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);

	lists();
	clone_map<voxelmap::BitVectorVoxelMap>("bitmap", MT_BITVECTOR_VOXELMAP, 32, [](voxelmap::BitVectorVoxelMap&) {});
	clone_map<voxelmap::ProbVoxelMap>("probmap", MT_PROBAB_VOXELMAP, 1, [](voxelmap::ProbVoxelMap&) {});
	clone_map<voxelmap::DistanceVoxelMap>("distmap", MT_DISTANCE_VOXELMAP, 4, [](voxelmap::DistanceVoxelMap& map) { map.parallelBanding3D(); });
	return 0;
}
