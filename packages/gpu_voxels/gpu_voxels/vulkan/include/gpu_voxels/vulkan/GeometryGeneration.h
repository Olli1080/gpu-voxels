// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  Point and coordinate generators for simple solids (CUDA gpu_voxels/helpers/GeometryGeneration.h): boxes, spheres, cylinders, oriented boxes, an
 *         equidistant grid and a non overlapping checkerboard. Host side only; the results go into the insert functions of maps and lists.
 *
 * The points are generated like CUDA does it: every axis is walked from its lower bound in steps of `delta` with a float that is incremented (not
 * multiplied), as long as it is <= the upper bound, and the box is walked z fastest. Documented deviations from CUDA are listed in
 * Agent/knowledge_base/architecture/vulkan_geometry_generation.md.
 */
#ifndef GPU_VOXELS_VULKAN_GEOMETRY_GENERATION_H_INCLUDED
#define GPU_VOXELS_VULKAN_GEOMETRY_GENERATION_H_INCLUDED

#include <cstddef>
#include <vector>

#include <gpu_voxels/vulkan/vulkan_types.h>

namespace gpu_voxels::vulkan::geometry_generation
{
	/// CUDA OrientedBoxParams.
	struct OrientedBoxParams
	{
		Point3f dim;    ///< half the side length
		Point3f center; ///< centre of the box
		Point3f rot;    ///< rotation (roll, pitch, yaw): the box is rotated by yaw * pitch * roll (CUDA createFromRPY), then moved to the centre
	};

	/// CUDA createOrientedBoxEdges: points on the 12 edges (spacing along each edge; the corner points occur several times, as in CUDA).
	/// \throws VulkanError for a spacing that is not positive and finite or a dim that is negative or not finite
	[[nodiscard]] std::vector<Point3f> create_oriented_box_edges(const OrientedBoxParams& params, float spacing);
	/// CUDA createOrientedBox: a dense solid box.
	[[nodiscard]] std::vector<Point3f> create_oriented_box(const OrientedBoxParams& params, float spacing);

	/// CUDA createBoxOfPoints(min, max, delta): points min + i * delta ... up to max (inclusive).
	/// \throws VulkanError if min > max on an axis (CUDA: exception "Invalid range"), for a delta that is not positive and finite (CUDA: endless loop),
	///         or for a box with more than 2^28 points
	[[nodiscard]] std::vector<Point3f> create_box_of_points(Point3f min, Point3f max, float delta);
	/// CUDA createBoxOfPoints(min, max, delta, voxel_side_length): the voxel coordinates floor(max(min, 0) / side) .. ceil(max / side) in steps of
	/// round(delta / side) voxels. Deviation: a negative max is taken as 0 (the conversion to unsigned is undefined in CUDA); a step of 0 voxels
	/// (delta below half a voxel, an endless loop in CUDA) throws.
	[[nodiscard]] std::vector<Coord3ui> create_box_of_points(Point3f min, Point3f max, float delta, float voxel_side_length);

	/// CUDA createSphereOfPoints: the points of the grid over the bounding box (centre -/+ radius) whose distance to the centre is <= radius.
	[[nodiscard]] std::vector<Point3f> create_sphere_of_points(Point3f center, float radius, float delta);
	/// The same as voxel coordinates round(p / side) (negative values: 0 instead of the undefined conversion of CUDA). Not de-duplicated, as in CUDA.
	[[nodiscard]] std::vector<Coord3ui> create_sphere_of_points(Point3f center, float radius, float delta, float voxel_side_length);

	/// CUDA createCylinderOfPoints: the points of the grid over the box (centre -/+ (radius, radius, length_along_z / 2)) whose distance to the axis through
	/// the centre (parallel to z) is <= radius. Deviation: CUDA measured the distance to the centre POINT (three dimensional) and so returned a sphere
	/// cut off at the end faces; that is known issue K57 and was fixed in CUDA too (2026-12-11).
	[[nodiscard]] std::vector<Point3f> create_cylinder_of_points(Point3f center, float radius, float length_along_z, float delta);
	/// The same as voxel coordinates: the grid runs over floor(c / side - r) .. ceil(c / side + r) voxels (r = (radius, radius, length / 2) / side) in steps of
	/// round(delta / side), and a coordinate is kept if its distance to the axis through round(c / side) is <= radius / side. Deviation as above (K57,
	/// which also truncated the distance to whole voxels in CUDA); negative bounds are taken as 0.
	[[nodiscard]] std::vector<Coord3ui> create_cylinder_of_points(Point3f center, float radius, float length_along_z, float delta, float voxel_side_length);

	/// CUDA createEquidistantPointsInBox: at most `max_nr_points` voxel centres (2 * i + 0.5) * side_length, one voxel apart in every direction, for
	/// i < (max_coords - 1) / 2 per axis, z fastest.
	[[nodiscard]] std::vector<Point3f> create_equidistant_points_in_box(std::size_t max_nr_points, Coord3ui max_coords, float side_length);

	struct Checkerboard
	{
		std::vector<Point3f> black;
		std::vector<Point3f> white;
	};
	/// CUDA createNonOverlapping3dCheckerboard: black points as above, white points at (2 * i + 1.5) * side_length (the diagonally next voxel); the two sets
	/// never share a voxel of a map with this side length.
	[[nodiscard]] Checkerboard create_non_overlapping_3d_checkerboard(std::size_t max_nr_points, Coord3ui max_coords, float side_length);
}

#endif
