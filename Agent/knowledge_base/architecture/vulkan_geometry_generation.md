# Vulkan geometry generation (points of simple solids)

Header [GeometryGeneration.h](../../../packages/gpu_voxels/gpu_voxels/vulkan/include/gpu_voxels/vulkan/GeometryGeneration.h), source `src/GeometryGeneration.cpp`, namespace `gpu_voxels::vulkan::geometry_generation`. Status: **Parity** with CUDA `helpers/GeometryGeneration.h` ([comparison](../../Analysis/2026-12-11_cuda_parity_small.md): boxes, spheres, cylinders, equidistant points and checkerboard bit for bit, oriented boxes within 2e-6), host side only.

| CUDA | Vulkan | Note |
|---|---|---|
| `createBoxOfPoints(min, max, delta)` | `create_box_of_points(Point3f, Point3f, float)` | grid from `min` in steps of `delta`, `<= max`, a float that is incremented, z fastest |
| `createBoxOfPoints(.., voxel_side_length)` | `create_box_of_points(.., float side)` -> `Coord3ui` | `floor(max(min, 0) / side)` .. `ceil(max / side)`, step `round(delta / side)` |
| `createSphereOfPoints` (2 forms) | `create_sphere_of_points` | distance `sqrt(x*x + (y*y + z*z))` like Eigen; coordinates = `round(p / side)`, not de-duplicated |
| `createCylinderOfPoints` (2 forms) | `create_cylinder_of_points` | distance to the axis (K57 fixed in CUDA too) |
| `createOrientedBox`, `createOrientedBoxEdges` | `create_oriented_box`, `create_oriented_box_edges` -> `std::vector<Point3f>` | rotation yaw * pitch * roll (`createFromRPY`) as a matrix, then the centre is added; edge corners occur several times |
| `createEquidistantPointsInBox`, `createNonOverlapping3dCheckerboard` | `create_equidistant_points_in_box`, `create_non_overlapping_3d_checkerboard` (-> `Checkerboard {black, white}`) | return values instead of output parameters |

Deviations (all where CUDA loops forever, crashes or is undefined): a spacing that is not positive and finite, a bound that is not finite, a coordinate so large that `x + spacing == x`, a step of 0 voxels and more than 2^28 points throw `VulkanError`; a lower bound above the upper bound throws (CUDA: `std::exception`); negative bounds of the coordinate forms are 0 (CUDA: undefined conversion); the float to unsigned conversion is clamped. K57: CUDA's "cylinder" was a sphere cut off at the end faces, fixed in CUDA on 2026-12-11.

Tests: `CudaParityGeometryGeneration`, `CudaParityOrientedBox` (against CUDA), `GeometryGeneratorsRefuseInputsThatLoopForeverInCuda`, `CylinderIsACylinder`.
