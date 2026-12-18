// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Dense 3D map of BitVoxel<256> on the Vulkan backend (slice S1 of the migration plan).
 *
 * Semantics follow the CUDA classes voxelmap::BitVoxelMap / TemplateVoxelMap<BitVectorVoxel>
 * (kernelInsertGlobalPointCloud, kernelInsertCoordinateTuples, kernelClearVoxelMap, kernelCollideVoxelMapsDebug).
 * Documented deviations from CUDA are listed in Agent/knowledge_base/architecture/vulkan_bit_voxel_map.md.
 */
#ifndef GPU_VOXELS_VULKAN_BIT_VOXEL_MAP_H_INCLUDED
#define GPU_VOXELS_VULKAN_BIT_VOXEL_MAP_H_INCLUDED

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <gpu_voxels/vulkan/CommandBatch.h>
#include <gpu_voxels/vulkan/ComputePipeline.h>
#include <gpu_voxels/vulkan/Context.h>
#include <gpu_voxels/vulkan/DeviceBuffer.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	class VoxelListBase;
	class ProbVoxelMap;

	class BitVoxelMap
	{
	public:
		static constexpr uint32_t kBitLength = 256;
		static constexpr uint32_t kWordsPerVoxel = kBitLength / 32;
		static constexpr uint32_t kBytesPerVoxel = kBitLength / 8;

		/// All voxels start as zero (eBVM_FREE state, nothing set).
		/// \throws VulkanError for empty dimensions, dimensions above 2^24 per axis, or a map larger than
		///         maxStorageBufferRange (maps are bound as one buffer; range binding is not implemented yet)
		BitVoxelMap(Context& context, Dim3ui dimensions, float voxel_side_length);

		[[nodiscard]] Context& context() const { return context_; }
		[[nodiscard]] Dim3ui dimensions() const { return dimensions_; }
		[[nodiscard]] float voxel_side_length() const { return voxel_side_length_; }
		[[nodiscard]] uint64_t voxel_count() const { return dimensions_.voxel_count(); }
		[[nodiscard]] uint64_t memory_usage_bytes() const { return voxel_count() * kBytesPerVoxel; }

		/// Sets every voxel to zero.
		void clear_map();
		/// Clears one meaning (bit) in all voxels.
		void clear_bit_voxel_meaning(uint8_t meaning);
		/// CUDA clearBit(bit_index): the same for a bit index. \throws VulkanError for an index above 255 (undefined in CUDA)
		void clear_bit(uint32_t bit_index);
		/// CUDA clearBits(bits): voxel &= ~bits in every voxel.
		void clear_bits(const BitVector256& bits);

		/// CUDA erodeInto: writes into `dest` (replacing all its voxels) a copy of this map in which every voxel is empty (all bits zero) whose
		/// share of occupied neighbours is below `erode_threshold`. The neighbours are the 26 voxels around it inside the map (fewer at the
		/// borders); a voxel is occupied if any bit except eBVM_FREE is set (CUDA BitVoxel::isOccupied; its `occupied_threshold` parameter is
		/// ignored for bit voxels, so it does not exist here). 0.0 erodes nothing, 1.0 erodes every voxel with an empty neighbour. A voxel
		/// without neighbours (1x1x1 map) is kept. \throws VulkanError if `dest` is this map, belongs to another context or has other dimensions
		void erode_into(BitVoxelMap& dest, float erode_threshold) const;
		/// CUDA erodeLonelyInto: erode_into(dest, FLT_EPSILON), i.e. only voxels without occupied neighbours go.
		void erode_lonely_into(BitVoxelMap& dest) const;
		/// CUDA insertClosedCoordinateList: dilates the coordinates into a fresh empty buffer map (insert_dilated_coordinate_list) and erodes
		/// that buffer INTO THIS MAP; as in CUDA this replaces all voxels of this map. \return number of coordinates outside the map
		uint32_t insert_closed_coordinate_list(std::span<const Coord3ui> coordinates, uint8_t meaning, float erode_threshold);

		/// CUDA getCenterOfMass(lower, upper): the mean position (coordinate sum * voxel side length / count, in metres) of the occupied voxels
		/// (any bit except eBVM_FREE) in the box lower <= c < upper. Nothing if there is none (CUDA: NaN). Deviation: the coordinate sums
		/// have 64 bits (CUDA 32 bits, they wrap for large maps).
		[[nodiscard]] std::optional<Point3f> center_of_mass(Coord3ui lower, Coord3ui upper) const;
		/// The same for the whole map.
		[[nodiscard]] std::optional<Point3f> center_of_mass() const;

		/// CUDA voxelmap::extract_visual_voxels (CullHiddenVoxels): the coordinates of the occupied voxels (any bit except eBVM_FREE) that do not have an
		/// occupied voxel on all six sides, in ascending voxel index. A face at the border of the map counts as open. (CUDA tested the upper faces with
		/// `c < dim - 2` until 2026-12-18, K60; fixed there, so both agree.)
		/// \throws VulkanError for a map with more than 2^24 voxels (the limit of the scan)
		[[nodiscard]] std::vector<Coord3ui> extract_visual_voxels() const;

		/// CUDA clone: copies all voxels of `other` into this map (device to device).
		/// \return false (error logged, this map unchanged, as in CUDA) if the dimensions or the voxel side length differ
		/// \throws VulkanError if `other` belongs to another context
		bool clone(const BitVoxelMap& other);

		/// Inserts each point into voxel floor(p / voxel_side_length) with the given meaning.
		/// \return number of points that were not inserted because they lie outside the map
		///         (negative or too large coordinates, NaN, inf)
		uint32_t insert_point_cloud(std::span<const Point3f> points, uint8_t meaning);
		/// Inserts voxel coordinates. \return number of coordinates outside the map.
		uint32_t insert_coordinate_list(std::span<const Coord3ui> coordinates, uint8_t meaning);
		/// CUDA insertDilatedCoordinateList: inserts the meaning into the 3x3x3 neighbourhood (inside the map) of every
		/// coordinate (see CoordinateDilation.h). \return number of coordinates outside the map (their neighbourhood is skipped).
		uint32_t insert_dilated_coordinate_list(std::span<const Coord3ui> coordinates, uint8_t meaning);

		/// Inserts all sub clouds of a MetaPointCloud with the same meaning. \return number of points outside the map.
		uint32_t insert_meta_point_cloud(const MetaPointCloud& cloud, uint8_t meaning);
		/// Sub cloud k is inserted with meanings[k] (one meaning per sub cloud). \return number of points outside the map.
		uint32_t insert_meta_point_cloud(const MetaPointCloud& cloud, std::span<const uint8_t> meanings);

		struct SelfCollisionResult
		{
			bool colliding = false;               ///< any sub cloud hit voxels of another (unmasked) sub cloud
			BitVector256 colliding_meanings{};    ///< meanings involved in self collisions
			uint32_t points_outside = 0;
		};

		/// Inserts the sub clouds one after the other and detects collisions between them
		/// (CUDA insertMetaPointCloudWithSelfCollisionCheck).
		/// \param meanings empty: meaning of sub cloud k = eBVM_SWEPT_VOLUME_START + k, otherwise one meaning per sub cloud
		/// \param masks    empty: every sub cloud collides with everything except itself and eBVM_COLLISION, otherwise
		///                one 256-bit mask per sub cloud (bits that count as collision partners)
		/// The result does not depend on thread scheduling as long as no mask contains the own meaning bit of its sub
		/// cloud or eBVM_COLLISION (true for the default masks); otherwise it depends on the insertion order, like in CUDA.
		SelfCollisionResult insert_meta_point_cloud_with_self_collision_check(const MetaPointCloud& cloud,
			std::span<const uint8_t> meanings = {}, std::span<const BitVector256> masks = {});

		/// Voxel-wise collision with another map of the same dimensions. A voxel is occupied if any bit except
		/// eBVM_FREE is set; the voxels where both maps are occupied collide.
		/// Side effect (as in CUDA): colliding voxels of *this* map get the eBVM_COLLISION bit.
		/// \return number of colliding voxels
		/// `offset` (CUDA collideWith(map, threshold, offset)): voxel c of `other` meets voxel c + offset of this map, per axis; a voxel
		/// that would leave the map does not collide. An offset of a whole axis or more collides nothing.
		/// \throws VulkanError if the dimensions differ or `other` is this map
		uint32_t collide_with(const BitVoxelMap& other, Offset3i offset = {});

		/// Result of collide_with_types().
		struct TypeCollision
		{
			uint32_t count = 0;                                ///< number of colliding voxels
			std::array<uint32_t, kWordsPerVoxel> types{};      ///< OR of the colliding bits (bit i = meaning i)
		};

		/// Type-aware collision (CUDA collideWithTypes with SVCollider, window 0): two voxels collide when they share
		/// a bit >= 4, i.e. any meaning except FREE / OCCUPIED / COLLISION / UNKNOWN; `types` aggregates the shared bits.
		/// Side effect (as in CUDA): colliding voxels of *this* map get the eBVM_COLLISION bit.
/// Not implemented: sv_offset (not reachable through the CUDA public API).
		TypeCollision collide_with_types(const BitVoxelMap& other);
		/// The same with an SVCollider window size (CUDA collisionCheckBitvector with SVCollider(threshold, window)): a bit of this map collides if
		/// a bit >= 4 of the other voxel lies within `window` ids of it (see shaders/bit_margin.glsl for the exact rule, including the quirk
		/// that the bits 0..3 of this voxel take part when window > 0); `types` holds the colliding bits of THIS map. window 0 = the overload above.
		/// \throws VulkanError if window > 32 (the 64-bit buffer of CUDA; undefined there)
		TypeCollision collide_with_types(const BitVoxelMap& other, uint32_t window);

		/// CUDA shiftLeftSweptVolumeIDs: in every voxel the swept volume ids move down by `shift_size` (bit g becomes bit g + shift_size, 0 beyond
		/// bit 255) and the bits 0..3 are cleared. A shift above 56 is refused as in CUDA: error log, nothing changes, returns false.
		bool shift_left_sweptvolume_ids(uint8_t shift_size);

		/// CUDA merge(VoxelList) without offset: inserts the coordinates of every list entry with eBVM_OCCUPIED (the payload
		/// of the list is ignored, as in CUDA). \return number of coordinates outside this map
		uint32_t merge_voxel_list(const VoxelListBase& list);

		/// Collision with a probabilistic map of the same dimensions (CUDA DefaultCollider(Bit, Prob)): this voxel has a bit
		/// except FREE and the other voxel is >= ProbVoxelMap::probability_from_float(threshold) (CUDA default 1.0 -> 127).
		/// Side effect (as in CUDA): colliding voxels of *this* map get eBVM_COLLISION. \return number of colliding voxels
		/// `offset` as above: voxel c of `other` meets voxel c + offset of this map.
		uint32_t collide_with(const ProbVoxelMap& other, float threshold = 1.0f, Offset3i offset = {});

		/// Copies voxel words to the host: `voxel_count` voxels starting at `first_voxel`, kWordsPerVoxel words each.
		/// Bit i of a voxel is bit (i % 32) of word (i / 32).
		[[nodiscard]] std::vector<uint32_t> download_words(uint64_t first_voxel = 0, uint64_t voxel_count = UINT64_MAX) const;

		/// Replaces all voxels by `words` (voxel_count() * kWordsPerVoxel words, the layout of download_words()).
		/// 	hrows VulkanError for another number of words; the map is unchanged then
		void upload_words(std::span<const uint32_t> words);

		/// Device buffer with the voxels (kWordsPerVoxel words each) for other Vulkan code; read-only for callers.
		[[nodiscard]] const DeviceBuffer& voxel_buffer() const { return voxels_; }

		/// Linear voxel index (CUDA getVoxelIndexUnsigned): z * dim_x * dim_y + y * dim_x + x.
		[[nodiscard]] static uint64_t voxel_index(Dim3ui dimensions, Coord3ui c)
		{
			return (static_cast<uint64_t>(c.z) * dimensions.y + c.y) * dimensions.x + c.x;
		}

	private:
		struct Kernels;

		Context& context_;
		Dim3ui dimensions_;
		float voxel_side_length_;
		DeviceBuffer voxels_;
		DeviceBuffer scratch_counter_; ///< one uint32: outside / collision counter
		std::shared_ptr<Kernels> kernels_;
	};
}

#endif
