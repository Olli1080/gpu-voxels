# CUDA parity of the small functions: centre of mass, clearBit(s), bit map erosion, geometry, DistanceMapConverter

- **Date:** 2026-12-11
- **Question:** The five "small gaps" of the [API inventory](2026-12-11_api_inventory.md) (rows 4 to 8): can Vulkan do what CUDA does, and does it give the same results? (user: "ok" to "die fünf kleinen Lücken der Reihe nach nachrüsten und jeweils gegen CUDA vergleichen")
- **Scope / non-goals:** `getCenterOfMass` of bit maps, probabilistic maps, bit lists and counting lists; `clearBit` / `clearBits`; `erodeInto`, `erodeLonelyInto`, `insertDilatedCoordinateList`, `insertClosedCoordinateList` of the **bit** map; `GeometryGeneration` (box, sphere, cylinder as points and as voxel coordinates, oriented box, equidistant points, checkerboard); `distance_map_converter::extract_given_distances`. Not covered: `getCenterOfMass` of a distance map (CUDA: "not implemented", returns nothing), sums beyond 32 bits against CUDA (CUDA wraps), negative coordinates in the coordinate generators (undefined in CUDA).
- **Status:** final. GTX 1060 (sm_61), CUDA 12.8, one build; Vulkan on the GTX 1060 and the Intel UHD 770.

## Method
As in the pages before ([method](2026-11-03_cuda_parity.md)): shared inputs [parity_small_inputs.h](../../tests/cuda_parity/parity_small_inputs.h), CUDA program [cuda_small_dump.cu](../../tests/cuda_parity/cuda_small_dump.cu) (5 runs, identical), golden [small_cuda.txt](../../tests/cuda_parity/golden/small_cuda.txt) (823 lines), Vulkan test [test_cuda_parity_small.cpp](../../tests/vulkan/test_cuda_parity_small.cpp). Floats are compared **bit for bit** (the line holds the hex of the float); only the oriented box (CUDA: a quaternion, Vulkan: its matrix) is compared with a tolerance of 2e-6 relative. Tests against host models that do not need CUDA: [test_small_functions.cpp](../../tests/vulkan/test_small_functions.cpp).

## Results
| Function | Lines | Result |
|---|---|---|
| `getCenterOfMass(lower, upper)` bit map, prob. map, bit list, counting list; 8 boxes (whole map, inner box, corner, slab, wall, box beyond the map, box without voxels, inverted box) + default | 35 | **Equal to CUDA** (bit for bit) on both GPUs |
| `clearBits(mask)` (8 masks incl. all bits and the last bit word), `clearBit(index)` (10 indices) | 18 | **Equal** |
| bit map `erodeInto` (7 thresholds), `erodeLonelyInto`, `insertDilatedCoordinateList` (4 sets x 3 meanings, also meaning 0), `insertClosedCoordinateList` (4 thresholds) | 69 | **Equal** (the dilation of a bit map had no CUDA comparison before) |
| boxes (float and coordinates), spheres, cylinders, equidistant points, checkerboard | 54 | **Equal** after K57 was fixed in CUDA (below) |
| oriented box and its edges (3 boxes, 1 aligned) | 597 | **Equal** within 2e-6 |
| `extract_given_distances` (5 distance maps x 10 ranges) | 50 | **Equal** (count, ids, coordinates, bits) |

## Findings
- **K57 (CUDA, fixed): `createCylinderOfPoints` made a sphere cut off at the end faces.** Both versions measured the distance to the centre *point* (`(center - point).norm()`, three dimensional) instead of to the axis. The doc says "radius of the circle lying in the xy-plane". With the example (radius 0.1, length 0.2) the "cylinder" was a sphere (4160 points against 4161 of the sphere itself); a long cylinder (r 0.2, length 0.6) had 30 points instead of 77. The coordinate version had a second error: `centerCoords - point` is an unsigned vector and `Eigen::norm()` of an integer vector truncates the root to whole voxels, so voxels up to one voxel beyond the radius were kept. **Fix:** the distance in the xy-plane as a float, in both versions ([GeometryGeneration.cu](../../packages/gpu_voxels/gpu_voxels/helpers/src/GeometryGeneration.cu)). The original output is kept in [small_cuda_unfixed_cylinder.txt](../../tests/cuda_parity/golden/small_cuda_unfixed_cylinder.txt) (10 lines). **This changes the output of the CUDA example `GeometryGeneration` (its cylinder was a sphere).** Vulkan implements the documented behaviour from the start.
- **Eigen's `norm()` of a Vector3f adds `x*x + (y*y + z*z)`** (unrolled reduction); the sphere test only agrees with CUDA when the generator does the same (mutant G1; the first inputs did not tell the two orders apart, a search found three spheres whose surface passes through grid points: 105, 910 and 114 points in CUDA, 107, 909 and 110 with the other order).
- **Empty results differ:** CUDA's `getCenterOfMass` of a map returns NaN (0 / 0) when no voxel is inside the box, of a list an uninitialised vector (the function logs and returns `{}`). Vulkan returns `std::optional<Point3f>` (nothing). The CUDA dump does not call the list version for an empty box.
- **CUDA sums the coordinates in 32 bits** (`Vector3ui`): a full map of 320^3 voxels (coordinate sum 5.2e9) wraps there. Vulkan sums in 64 bits ([test](../../tests/vulkan/test_small_functions.cpp) `CenterOfMassSumsBeyond32Bits`, the carry is tested at the level of the group totals).
- **CUDA loops forever** for a spacing of 0 or NaN, for a coordinate so large that `x + spacing == x`, and throws `std::exception("Invalid range")` for a lower bound above the upper bound; Vulkan throws `VulkanError` in all these cases and for more than 2^28 points. A negative `max` / centre in the coordinate generators is undefined in CUDA (float to unsigned); Vulkan clamps to 0.
- **BitVoxel erosion:** `BitVoxel::isOccupied(float)` ignores the threshold (any bit except `eBVM_FREE`), so the Vulkan `erode_into(dest, erode_threshold)` has no `occupied_threshold`. A bit voxel that is eroded becomes empty (all bits 0).
- The converter: `extract_distances` with a radius of 0 gives 0 to 127, so the swept volume bits (4 + distance) never reach the cap at 255 / `eBVM_UNDEFINED`; the code is there but cannot be reached.

## Verification
- **Mutation check:** 33 mutants of the new shaders and host code ([small_functions.json](../../tools/mutation/specs/small_functions.json)): **33 mutants, 33 killed**: the centre of mass (FREE bit, occupancy 0, both bounds, lost carry of the 64 bit sum, reduction, order of scale and division, empty rule, default box, list bound), `clear_bits` / `clear_bit`, erosion (threshold rule, border, FREE bit, nothing erased, lonely threshold, closing threshold), geometry (summation order, upper bound, cylinder distance in 3D, coordinate radius, step rounding, ceil, round, oriented box sign, checkerboard) and the converter (bound, swept volume offset, occupied bit, one bit too many, count). First run: 31 of 33; G1 and G5 survived, were closed by new inputs (the sphere search above and a box with delta / side = 1.8) and killed on the second run.
- Surviving or equivalent mutants and what they mean: none left. Not covered by a mutant on purpose: the 32-bit carry inside a thread or a work group (the per-thread and per-group sums cannot exceed 2^32 at the sizes the tests use; only the carry at the global add is exercised) and mutants that would loop forever (spacing 0).
- Full ctest: 512 of 512 passed (3 skipped: `ExampleTest.Collisions`, `ExampleTest.CountingVoxelList`, `PointCloudFiles.PcdModelFiles`), 850 s.

## Open
- Sums beyond 32 bits are not compared with CUDA (CUDA is wrong there). `getCenterOfMass` of the distance map does not exist in CUDA either.
- The oriented box is compared with a tolerance, not bit for bit.
