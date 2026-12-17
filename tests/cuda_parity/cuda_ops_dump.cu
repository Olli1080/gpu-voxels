// CUDA parity, scenarios 6 and 7: bit map shift and windowed type collision, probabilistic map erosion, dilation and closing (inputs: parity_ops_inputs.h).
// The output is stored in tests/cuda_parity/golden/ops_cuda.txt and compared by tests/vulkan/test_cuda_parity_ops.cpp.
// Usage: cuda_ops_dump > ops_cuda.txt
#include <cfloat>
#include <cstdio>
#include <iostream>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>
#include <gpu_voxels/voxel/SVCollider.h>
#include <gpu_voxels/voxelmap/kernels/VoxelMapOperations.h>

#include "parity_ops_inputs.h"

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

	std::vector<int> occupancies(voxelmap::ProbVoxelMap* map)
	{
		const size_t n = static_cast<size_t>(kDim) * kDim * kDim;
		std::vector<ProbabilisticVoxel> host(n);
		HANDLE_CUDA_ERROR(cudaMemcpy(host.data(), map->getDeviceDataPtr(), n * sizeof(ProbabilisticVoxel), cudaMemcpyDeviceToHost));
		std::vector<int> out;
		for (const ProbabilisticVoxel& v : host)
			out.push_back(static_cast<int>(v.getOccupancy()));
		return out;
	}

	/// The entries of a bit list in list order.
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

	voxellist::BitVectorVoxelList* fresh_list(GpuVoxelsSharedPtr& gvl, const char* name, const std::vector<PointSet>& sets)
	{
		gvl->delMap(name);
		gvl->addMap(MT_BITVECTOR_VOXELLIST, name);
		insert(gvl, name, sets);
		return gvl->getMap(name)->as<voxellist::BitVectorVoxelList>();
	}

	std::vector<Vector3ui> to_vectors(const CoordinateSet& set)
	{
		std::vector<Vector3ui> out;
		for (const auto& c : set.coordinates)
			out.emplace_back(c[0], c[1], c[2]);
		return out;
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(kDim, kDim, kDim, 1.0f);

	// scenario 6a: shiftLeftSweptVolumeIDs on a fresh bit map (content of scenario 1)
	for (const int shift : shift_sizes())
	{
		gvl->delMap("shift");
		gvl->addMap(MT_BITVECTOR_VOXELMAP, "shift");
		insert(gvl, "shift", bit_map_sets());
		auto* map = gvl->getMap("shift")->as<voxelmap::BitVectorVoxelMap>();
		map->shiftLeftSweptVolumeIDs(static_cast<uint8_t>(shift));
		std::printf("%s\n", shift_line(shift, bit_map_hash(map)).c_str());
	}

	// scenario 6b: windowed type collision of two bit maps (contents of scenario 3), fresh maps for every window
	for (const uint32_t window : window_sizes())
	{
		for (const char* name : { "wa", "wb" })
		{
			gvl->delMap(name);
			gvl->addMap(MT_BITVECTOR_VOXELMAP, name);
		}
		insert(gvl, "wa", map_sets(false, 0));
		insert(gvl, "wb", map_sets(false, 1));
		auto* a = gvl->getMap("wa")->as<voxelmap::BitVectorVoxelMap>();
		auto* b = gvl->getMap("wb")->as<voxelmap::BitVectorVoxelMap>();
		BitVectorVoxel types;
		const size_t count = a->collisionCheckBitvector(b, SVCollider(1.0f, window), types.bitVector());
		std::printf("%s\n", window_line(window, count, set_bits(types), bit_map_hash(a)).c_str());

		// the same with meanings whose bit distances are 0, 1, 2 and 32 (window_sets)
		for (const char* name : { "wc", "wd" })
		{
			gvl->delMap(name);
			gvl->addMap(MT_BITVECTOR_VOXELMAP, name);
		}
		insert(gvl, "wc", window_sets(0));
		insert(gvl, "wd", window_sets(1));
		auto* c = gvl->getMap("wc")->as<voxelmap::BitVectorVoxelMap>();
		auto* d = gvl->getMap("wd")->as<voxelmap::BitVectorVoxelMap>();
		BitVectorVoxel close_types;
		const size_t close_count = c->collisionCheckBitvector(d, SVCollider(1.0f, window), close_types.bitVector());
		std::printf("%s\n", window_line(window, close_count, set_bits(close_types), bit_map_hash(c), true).c_str());
	}

	// scenario 7a: erodeInto and erodeLonelyInto of the probabilistic map of scenario 1
	gvl->addMap(MT_PROBAB_VOXELMAP, "erode_src");
	insert(gvl, "erode_src", erosion_sets());
	{
		auto* src = gvl->getMap("erode_src")->as<voxelmap::ProbVoxelMap>();
		std::printf("%s\n", prob_line("erode source", occupancies(src)).c_str());
		gvl->addMap(MT_PROBAB_VOXELMAP, "erode_dst");
		auto* dst = gvl->getMap("erode_dst")->as<voxelmap::ProbVoxelMap>();
		for (const float occupied : occupied_thresholds())
		{
			for (const float erode : erode_thresholds())
			{
				src->erodeInto(*dst, erode, occupied);
				std::printf("%s\n", prob_line("erode thr=" + std::to_string(erode) + " occ=" + std::to_string(occupied), occupancies(dst)).c_str());
			}
			src->erodeLonelyInto(*dst, occupied);
			std::printf("%s\n", prob_line("erode lonely occ=" + std::to_string(occupied), occupancies(dst)).c_str());
		}
	}

	// scenario 7b: insertDilatedCoordinateList on a fresh map
	for (const CoordinateSet& set : coordinate_sets())
		for (const int meaning : dilate_meanings())
		{
			gvl->delMap("dilate");
			gvl->addMap(MT_PROBAB_VOXELMAP, "dilate");
			auto* map = gvl->getMap("dilate")->as<voxelmap::ProbVoxelMap>();
			map->insertDilatedCoordinateList(to_vectors(set), BitVoxelMeaning(meaning));
			std::printf("%s\n", prob_line("dilate " + set.name + " meaning=" + std::to_string(meaning), occupancies(map)).c_str());
		}

	// scenario 7c: insertClosedCoordinateList (dilation, then erosion into the map itself; the old content is replaced)
	for (const CoordinateSet& set : coordinate_sets())
		for (const ClosingCall& c : closing_calls())
		{
			gvl->delMap("closed");
			gvl->addMap(MT_PROBAB_VOXELMAP, "closed");
			auto* map = gvl->getMap("closed")->as<voxelmap::ProbVoxelMap>();
			map->insertClosedCoordinateList(to_vectors(set), BitVoxelMeaning(1), c.erode_threshold, c.occupied_threshold);
			std::printf("%s\n", prob_line("closed " + set.name + " erode=" + std::to_string(c.erode_threshold) + " occ=" + std::to_string(c.occupied_threshold), occupancies(map)).c_str());
		}

	// scenario 8a: equals / clone of bit lists
	for (const EqualsCase& c : equals_cases())
	{
		auto* first = fresh_list(gvl, "eq1", c.first);
		voxellist::BitVectorVoxelList* second = nullptr;
		if (c.clone)
		{
			gvl->delMap("eq2");
			gvl->addMap(MT_BITVECTOR_VOXELLIST, "eq2");
			second = gvl->getMap("eq2")->as<voxellist::BitVectorVoxelList>();
			second->clone(*first);
		}
		else
			second = fresh_list(gvl, "eq2", c.second);
		std::printf("%s\n", equals_line(c.name, first->equals(*second)).c_str());
	}

	// scenario 8b: findMatchingVoxels (bit x bit, coordinates kept)
	{
		auto* a = fresh_list(gvl, "ma", list_sets());
		auto* b = fresh_list(gvl, "mb", merge_target_sets());
		voxellist::BitVectorVoxelList first(Vector3ui(kDim, kDim, kDim), 1.0f, MT_BITVECTOR_VOXELLIST), second(Vector3ui(kDim, kDim, kDim), 1.0f, MT_BITVECTOR_VOXELLIST);
		a->findMatchingVoxels(b, 0, Vector3i::Zero(), &first, &second, false);
		std::printf("%s\n", matching_line(list_entries(first), list_entries(second)).c_str());

		// scenario 8c: collideCountingPerMeaning (bit list as the other list)
		std::vector<size_t> per_meaning(256, 0);
		const size_t total = a->collideCountingPerMeaning(gvl->getMap("mb"), per_meaning);
		std::printf("%s\n", counting_line(total, std::vector<uint64_t>(per_meaning.begin(), per_meaning.end())).c_str());

		// scenario 8d: collideWithBitcheck
		for (const int margin : bitcheck_margins())
			std::printf("%s\n", bitcheck_line(margin, a->collideWithBitcheck(b, static_cast<uint8_t>(margin))).c_str());

		// the same with lists on the same coordinates and meanings 0, 1, 2, 3, 5, 6, 8, 9 bits apart (bitcheck_near_sets)
		auto* na = fresh_list(gvl, "na", bitcheck_near_sets(0));
		auto* nb = fresh_list(gvl, "nb", bitcheck_near_sets(1));
		for (const int margin : bitcheck_margins())
			std::printf("%s\n", bitcheck_line(margin, na->collideWithBitcheck(nb, static_cast<uint8_t>(margin)), true).c_str());
	}

	// scenario 8f: collideWithTypes(list x list): both orders of the lists of 8b, the lists of 8d (same coordinates), lists without a common voxel and an empty list
	{
		const auto types_line = [&](const std::string& name, voxellist::BitVectorVoxelList* a, voxellist::BitVectorVoxelList* b) {
			BitVectorVoxel types;
			const size_t count = a->collideWithTypes(b, types, 1.0f);
			std::array<uint32_t, 8> words{};
			for (int bit = 0; bit < 256; ++bit)
				if (types.bitVector().getBit(bit))
					words[bit / 32] |= 1u << (bit % 32);
			std::printf("%s\n", list_types_line(name, count, words).c_str());
		};
		auto* a = fresh_list(gvl, "ta", list_sets());
		auto* b = fresh_list(gvl, "tb", merge_target_sets());
		types_line("a_b", a, b);
		types_line("b_a", b, a);
		types_line("a_a2", a, fresh_list(gvl, "ta2", list_sets())); // an identical list (a list with itself would lock one mutex twice)
		auto* na = fresh_list(gvl, "tna", bitcheck_near_sets(0));
		auto* nb = fresh_list(gvl, "tnb", bitcheck_near_sets(1));
		types_line("near", na, nb);
		types_line("near_reversed", nb, na);
		types_line("with_empty", a, fresh_list(gvl, "tempty", {}));
		types_line("empty_with", fresh_list(gvl, "tempty2", {}), a);
		auto* far_a = fresh_list(gvl, "tfa", { PointSet{ 3, { { 1.5f, 1.5f, 1.5f }, { 2.5f, 1.5f, 1.5f } } } });
		auto* far_b = fresh_list(gvl, "tfb", { PointSet{ 4, { { 8.5f, 8.5f, 8.5f } } } });
		types_line("disjoint", far_a, far_b);
		// meanings in the last word of the bit vector (224 .. 255), one shared voxel
		types_line("high_bits", fresh_list(gvl, "tha", { PointSet{ 250, { { 3.5f, 3.5f, 3.5f }, { 4.5f, 3.5f, 3.5f } } } }),
			fresh_list(gvl, "thb", { PointSet{ 231, { { 3.5f, 3.5f, 3.5f }, { 9.5f, 3.5f, 3.5f } } } }));
	}

	// scenario 8e: shiftLeftSweptVolumeIDs of a list
	for (const int shift : list_shift_sizes())
	{
		auto* list = fresh_list(gvl, "ls", list_sets());
		list->shiftLeftSweptVolumeIDs(static_cast<uint8_t>(shift));
		std::printf("%s\n", list_shift_line(shift, list_entries(*list)).c_str());
	}

	// scenario 9: getVoxelIndexSigned
	for (const IndexCase& c : index_cases())
		std::printf("%s\n", index_line(c, voxelmap::getVoxelIndexSigned(Vector3ui(c.dimensions[0], c.dimensions[1], c.dimensions[2]), Vector3i(c.offset[0], c.offset[1], c.offset[2]))).c_str());
	gvl.reset();
	return 0;
}
