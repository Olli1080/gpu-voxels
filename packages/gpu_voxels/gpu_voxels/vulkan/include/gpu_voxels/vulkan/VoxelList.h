// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Sparse voxel lists on the Vulkan backend (slice S4 of the migration plan).
 *
 * A list holds entries (voxel id, voxel coordinates, voxel payload) sorted by id and unique in the id, like the CUDA
 * classes voxellist::BitVoxelList / CountingVoxelList (TemplateVoxelList). The id is the linear voxel index of the
 * reference map (z * dx * dy + y * dx + x). Every insertion appends the new entries, then drops entries outside the
 * reference map (remove_out_of_bounds) and merges entries with equal ids (make_unique): bit vectors are OR-ed, counting
 * voxels are added (wrapping like int8_t).
 *
 * Documented deviations from CUDA are listed in Agent/knowledge_base/architecture/vulkan_voxel_lists.md.
 */
#ifndef GPU_VOXELS_VULKAN_VOXEL_LIST_H_INCLUDED
#define GPU_VOXELS_VULKAN_VOXEL_LIST_H_INCLUDED

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/Context.h>
#include <gpu_voxels/vulkan/DeviceBuffer.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/Primitives.h>
#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan
{
	class BitVoxelMap;
	class CountingVoxelList;
	class ProbVoxelMap;

	/// Behaviour shared by all list types. Not instantiable; use BitVoxelList or CountingVoxelList.
	class VoxelListBase
	{
	public:
		/// Voxel payload of a list.
		enum class Kind : uint32_t
		{
			Bit = 0,      ///< BitVoxel<256>: 8 words, bit i = meaning i
			Counting = 1  ///< CountingVoxel: one int8 count (stored sign extended in one word)
		};

		/// Maximum number of entries (limit of the sort primitive, Primitives::kMaxSortElements). Insertions that would exceed it throw.
		static constexpr uint32_t kMaxEntries = Primitives::kMaxSortElements;

		~VoxelListBase();
		VoxelListBase(const VoxelListBase&) = delete;
		VoxelListBase& operator=(const VoxelListBase&) = delete;
		VoxelListBase(VoxelListBase&&) noexcept;
		VoxelListBase& operator=(VoxelListBase&&) noexcept;

		[[nodiscard]] Kind kind() const { return kind_; }
		[[nodiscard]] Context& context() const { return *context_; }
		/// Dimensions of the reference map (ids / coordinates refer to it).
		[[nodiscard]] Dim3ui reference_dimensions() const { return dimensions_; }
		[[nodiscard]] float voxel_side_length() const { return voxel_side_length_; }
		/// Number of entries.
		[[nodiscard]] uint32_t size() const;
		[[nodiscard]] bool empty() const { return size() == 0; }
		/// Bytes of the three entry arrays (ids, coordinates, payload) for the current size.
		[[nodiscard]] uint64_t memory_usage_bytes() const;

		/// Removes all entries.
		void clear();

		/// CUDA clone: replaces the entries of this list by those of `other` (device to device).
		/// \return false (error logged, this list unchanged, as in CUDA) if the reference dimensions or the voxel side length differ
		/// \throws VulkanError if `other` belongs to another context or is a list of another kind (a compile error in CUDA)
		bool clone(const VoxelListBase& other);

		/// CUDA equals: both lists are of the same kind, have the same reference dimensions and voxel side length, and hold the
		/// same entries (ids, coordinates, payload). Compares on the host and downloads only when the sizes match.
		[[nodiscard]] bool equals(const VoxelListBase& other) const;

		/// Sorts the entries by id and merges entries with equal ids (done by every insert_*; public for completeness).
		void make_unique();

		/// Inserts each point as voxel floor(p / voxel_side_length) with the given meaning (counting lists: count 1,
		/// the meaning is ignored). Points outside the reference map (negative, too large, NaN, inf) are dropped.
		/// \return number of dropped points
		uint32_t insert_point_cloud(std::span<const Point3f> points, uint8_t meaning);
		/// Inserts voxel coordinates. \return number of coordinates outside the reference map (dropped).
		uint32_t insert_coordinate_list(std::span<const Coord3ui> coordinates, uint8_t meaning);
		/// All sub clouds with the same meaning. \return number of dropped points.
		uint32_t insert_meta_point_cloud(const MetaPointCloud& cloud, uint8_t meaning);
		/// Sub cloud k uses meanings[k] (one meaning per sub cloud). \return number of dropped points.
		uint32_t insert_meta_point_cloud(const MetaPointCloud& cloud, std::span<const uint8_t> meanings);

		/// CUDA getCenterOfMass(lower, upper): the mean position (coordinate sum * voxel side length / count, in metres) of the entries whose
		/// coordinates lie in the box lower <= c < upper. Nothing if there is none (CUDA logs it and returns an uninitialised vector).
		/// Computed on the host from the downloaded coordinates; the sums have 64 bits (CUDA 32 bits, they wrap for large lists).
		[[nodiscard]] std::optional<Point3f> center_of_mass(Coord3ui lower, Coord3ui upper) const;
		/// The same for all entries (the box is the reference map).
		[[nodiscard]] std::optional<Point3f> center_of_mass() const;

		// ---- host access (blocking copies) ----
		[[nodiscard]] std::vector<uint32_t> download_ids() const;
		[[nodiscard]] std::vector<Coord3ui> download_coordinates() const;
		/// Payload words: 8 words per entry for Bit lists (bit i of an entry is bit i % 32 of word i / 32), one word per
		/// entry (the sign extended count) for Counting lists.
		[[nodiscard]] std::vector<uint32_t> download_voxel_words() const;

		/// Replaces all entries. The entries must be valid: ids strictly ascending, every id the linear index of its coordinates, coordinates inside
		/// the reference map, `payload` of words-per-entry words each (bit lists 8, counting lists one sign extended int8 per entry).
		/// \throws VulkanError for anything else; the list is unchanged then
		void assign_entries(std::span<const uint32_t> ids, std::span<const Coord3ui> coordinates, std::span<const uint32_t> payload);
		/// The reason why assign_entries would refuse these entries for a list of `kind` with these reference dimensions, empty if they are valid.
		[[nodiscard]] static std::optional<std::string> entries_problem(Dim3ui reference_dimensions, Kind kind, std::span<const uint32_t> ids,
			std::span<const Coord3ui> coordinates, std::span<const uint32_t> payload);

		// ---- device access for other Vulkan code ----
		/// Buffers hold at least `size()` entries (ids: 1 word, coordinates: 3 words, payload: words per entry).
		[[nodiscard]] const DeviceBuffer& ids_buffer() const;
		[[nodiscard]] const DeviceBuffer& coordinates_buffer() const;
		[[nodiscard]] const DeviceBuffer& voxel_buffer() const;

	protected:
		VoxelListBase(Context& context, Dim3ui reference_dimensions, float voxel_side_length, Kind kind);

		/// Removes the entries whose id is contained in `other` (same reference dimensions required).
		void subtract_entries_of(const VoxelListBase& other);
		/// Replaces the entries of `result` by the entries of this list whose id is contained in `other` (ids, coordinates and payload of
		/// this list). `result` must have the kind of this list and the same reference dimensions.
		/// \throws VulkanError for another context, other reference dimensions or kind, or if `result` is this list or `other`
		void extract_common_entries(const VoxelListBase& other, VoxelListBase& result) const;
		/// Entries of this list whose id is in `other`; if `threshold` is set only counting voxels >= *threshold count.
		/// Marks nothing. \return number of such entries
uint32_t count_common_entries(const VoxelListBase& other, const int8_t* threshold) const;
		/// Number of entries of this (bit) list whose id is in `other` (a bit list) and whose bit vectors collide: margin 0 any common bit, otherwise
		/// the windowed check of shaders/bit_margin.glsl. Marks nothing.
		uint32_t count_bit_collisions(const VoxelListBase& other, uint32_t margin) const;
		/// shaders/bit_voxel_shift.comp on the bit vectors of all entries (shift <= 56, checked by the callers).
		void shift_bit_vectors(uint32_t shift);
		/// Removes the entries of a Counting list with count < threshold.
		void remove_counts_below(int8_t threshold);
		/// The three collisions of a bit list with a map (shader list_collide.comp); `map_voxels` is the voxel buffer of a BitVoxelMap
		/// or ProbVoxelMap with the reference dimensions. Colliding entries get eBVM_COLLISION.
		enum class MapCollisionMode : uint32_t { Default = 0, Types = 1, TypeMask = 2 };
		struct MapCollision
		{
			uint32_t count = 0;
			BitVector256 types{}; ///< Types mode: OR of the bits of the colliding entries
		};
		/// \param level Default mode with a probabilistic map: collides if occupancy >= level; \param threshold the other modes: float(occupancy) >= threshold
		/// \param mask TypeMask mode only. Entries whose moved voxel lies outside the map never collide.
		/// \throws VulkanError for a counting list or other dimensions
		MapCollision collide_with_map(const DeviceBuffer& map_voxels, Dim3ui map_dimensions, bool probabilistic, MapCollisionMode mode,
			Offset3i offset, int32_t level, float threshold, const BitVector256* mask);
		/// Bit lists: appends all occupied voxels of the map (payload copied), then make_unique().
		uint32_t append_occupied_voxels(const BitVoxelMap& map);
		/// Appends the entries of `other` moved by `offset` (host side: the entries of `other` are downloaded), then make_unique().
		/// Payload: bit list from bit list: copied; bit list from counting list: no bits; counting list from counting list: the counts;
		/// counting list from bit list: count 0 (all as CUDA). `meaning` (bit lists only) replaces the payload of the new entries by that one bit.
		/// \return number of entries of `other` whose moved voxel lies outside the reference map (dropped)
		/// \throws VulkanError for another context or other reference dimensions or voxel side length, or `&other == this`
		uint32_t merge_entries(const VoxelListBase& other, Offset3i offset, std::optional<uint8_t> meaning);

	private:
		struct Impl;

		Context* context_;
		Dim3ui dimensions_;
		float voxel_side_length_;
		Kind kind_;
		std::unique_ptr<Impl> impl_;
	};

	/// Sparse BitVoxel<256> list (CUDA voxellist::BitVoxelList<256>).
	class BitVoxelList : public VoxelListBase
	{
	public:
		/// \param reference_dimensions dimensions of the map the ids refer to; the number of voxels must be below 2^32
		///        and every axis at most 2^24
		BitVoxelList(Context& context, Dim3ui reference_dimensions, float voxel_side_length);

		/// Number of entries whose id also occurs in `other` (CUDA collideWith(list), no offset).
[[nodiscard]] uint32_t collide_with(const BitVoxelList& other) const;

		/// CUDA collideWithBitcheck (zero offset): number of entries whose id occurs in `other` and whose two bit vectors collide. `margin` 0: any
		/// common bit (CUDA BitvectorCollision, all 256 bits); margin > 0: a bit collides with the bits of `other` >= 4 within `margin` ids
		/// (CUDA bitMarginCollisionCheck, see shaders/bit_margin.glsl; the bits 0..3 of this list's entries take part). Marks nothing.
		/// Deviation: the CUDA `offset` parameter does not exist.
		/// \throws VulkanError for another context or reference dimensions, or margin > 32
		[[nodiscard]] uint32_t collide_with_bitcheck(const BitVoxelList& other, uint32_t margin = 0) const;
		/// CUDA shiftLeftSweptVolumeIDs for the entries of the list (bit g becomes bit g + shift_size, bits 0..3 cleared; see BitVoxelMap).
		/// A shift above 56: error log, nothing changes, returns false.
		bool shift_left_sweptvolume_ids(uint8_t shift_size);

		/// CUDA findMatchingVoxels (zero offset): `matching_this` receives the entries of this list whose id occurs in `other`,
		/// `matching_other` the entries of `other` whose id occurs in this list; every entry keeps the payload of its source list.
		/// Deviations from CUDA: the parameters `margin` (ignored there) and `offset` (an error there unless zero) do not exist, and
		/// `omit_coords` does not exist either: the entries of a Vulkan list always carry their coordinates.
		/// \throws VulkanError for another context or reference dimensions, or if an output list is this list, `other` or the other output
		void find_matching_voxels(const BitVoxelList& other, BitVoxelList& matching_this, BitVoxelList& matching_other) const;
/// Same for a counting list: `matching` receives the entries of this list whose id occurs in `other`.
		void find_matching_voxels(const CountingVoxelList& other, BitVoxelList& matching) const;

		/// Result of collide_counting_per_meaning().
		struct MeaningCollisions
		{
			uint64_t total = 0;					   ///< sum over all colliding entries of the number of set bits (CUDA: the return value)
			std::array<uint32_t, 256> per_meaning{};  ///< for every meaning: number of colliding entries of this list that carry it
		};
		/// CUDA collideCountingPerMeaning (zero offset): the entries of this list whose id occurs in `other` collide; every set bit of such an entry
		/// counts for its meaning. Deviations: the counts are returned in a fresh struct (CUDA adds to a caller's vector), there is no `offset`
		/// (CUDA: error and an undefined result unless zero), and other map types are not accepted (CUDA: error, returns SIZE_MAX).
		/// Marks nothing. \throws VulkanError for another context or reference dimensions
		[[nodiscard]] MeaningCollisions collide_counting_per_meaning(const BitVoxelList& other) const;
		[[nodiscard]] MeaningCollisions collide_counting_per_meaning(const CountingVoxelList& other) const;
		/// Collision with a bit map of the reference dimensions (CUDA collideWith(BitVoxelMap) with the DefaultCollider): the entry's voxel has a
		/// bit besides eBVM_FREE and so does the map voxel at the entry's coordinates + `offset`. Side effect (as in CUDA): colliding entries
		/// get the eBVM_COLLISION bit. An offset moves the coordinates in three dimensions, an entry that would leave the map does not collide
		/// (CUDA adds the offset to the linear index, which wraps across rows and slices).
		/// \return number of collisions
		/// \throws VulkanError if the map dimensions or the context differ
		uint32_t collide_with(const BitVoxelMap& map, Offset3i offset = {});
		/// Same with a probabilistic map (CUDA DefaultCollider(Bit, Prob)): the map voxel collides if its occupancy is at least
		/// ProbVoxelMap::probability_from_float(threshold) (CUDA default 1.0 -> 127).
		uint32_t collide_with(const ProbVoxelMap& map, float threshold = 1.0f, Offset3i offset = {});

		/// Result of collide_with_types() / collide_with_type_mask().
		struct TypeCollision
		{
			uint32_t count = 0;        ///< number of colliding entries
			BitVector256 types{};      ///< OR of the bits of the colliding entries (before eBVM_COLLISION was added)
		};
		/// CUDA collideWithTypes(list) (zero offset: an offset is an error there): entries whose id occurs in both lists collide. `count` is the number of
		/// such entries of this list; `types` the OR of the bit vectors of those entries in **both** lists. Marks nothing. The two lists are matched
		/// with find_matching_voxels() and OR-ed on the host (a download of the matching entries). Deviation: no `threshold` / `offset` parameters.
		/// \throws VulkanError for another context or reference dimensions
		[[nodiscard]] TypeCollision collide_with_types(const BitVoxelList& other) const;
		/// CUDA collideWithTypes(map): entries whose map voxel is occupied collide, whatever their own voxel holds. A bit map voxel is occupied with
		/// any bit besides FREE (`threshold` is ignored, as in CUDA); a probabilistic voxel if float(occupancy) >= threshold, **without** the
		/// conversion of collide_with(): the default 1.0 means occupancy >= 1, not 127. Offset and marking as in collide_with().
		TypeCollision collide_with_types(const BitVoxelMap& map, float threshold = 1.0f, Offset3i offset = {});
		TypeCollision collide_with_types(const ProbVoxelMap& map, float threshold = 1.0f, Offset3i offset = {});
		/// CUDA collideWithTypeMask(map): as collide_with_types, and an entry only collides if its voxel has a bit that is also set in
		/// `types_to_check` (an empty mask collides with nothing). Marking as above. The count is 32 bit (CUDA sums uint16 per block).
		uint32_t collide_with_type_mask(const BitVoxelMap& map, const BitVector256& types_to_check, float threshold = 1.0f, Offset3i offset = {});
		uint32_t collide_with_type_mask(const ProbVoxelMap& map, const BitVector256& types_to_check, float threshold = 1.0f, Offset3i offset = {});
		/// Removes the entries whose id occurs in `other` (CUDA subtract).
		void subtract(const BitVoxelList& other);
		/// Appends every occupied voxel of `map` (payload copied; OR-ed into entries that already exist). No CUDA
		/// counterpart; replaces the map scan that CUDA does in extractCubes for the viewer.
		/// \return number of voxels appended
		uint32_t insert_occupied_voxels(const BitVoxelMap& map);

		/// CUDA merge of a bit list / counting list / bit map into this list (new entries are OR-ed into existing ones).
		/// \return number of entries dropped because their moved voxel lies outside (0 for a map)
		uint32_t merge(const BitVoxelList& other, Offset3i offset = {}, std::optional<uint8_t> new_meaning = std::nullopt);
		uint32_t merge(const CountingVoxelList& other, Offset3i offset = {}, std::optional<uint8_t> new_meaning = std::nullopt);
		/// The occupied voxels of the map (same dimensions); `new_meaning` replaces their bits. CUDA applies an offset to the ids after the
		/// copy, which is not a shift of the voxels, so there is none here.
		uint32_t merge(const BitVoxelMap& other, std::optional<uint8_t> new_meaning = std::nullopt);

		/// One 256-bit vector per entry.
		[[nodiscard]] std::vector<BitVector256> download_bit_vectors() const;
	};

	/// Sparse counting list (CUDA voxellist::CountingVoxelList; int8 counts).
	class CountingVoxelList : public VoxelListBase
	{
	public:
		CountingVoxelList(Context& context, Dim3ui reference_dimensions, float voxel_side_length);

		/// Number of entries with count >= threshold whose id occurs in `other` (CUDA collideWith(BitVoxelList)).
		[[nodiscard]] uint32_t collide_with(const BitVoxelList& other, int8_t threshold) const;
		/// Removes the entries with count < threshold.
		void remove_underpopulated(int8_t threshold);
		/// Removes the entries whose id occurs in `other`.
		void subtract(const CountingVoxelList& other);
		/// Removes the entries whose id occurs in the bit list (CUDA subtractFromCountingVoxelList).
		void subtract_from_counting_list(const BitVoxelList& other);

		/// CUDA merge: entries of another counting list keep their counts, entries of a bit list get count 0; counts of equal ids are added
		/// (wrapping like int8_t). \return number of entries dropped (moved outside the reference map)
		uint32_t merge(const CountingVoxelList& other, Offset3i offset = {});
		uint32_t merge(const BitVoxelList& other, Offset3i offset = {});

		[[nodiscard]] std::vector<int8_t> download_counts() const;
	};
}

#endif
