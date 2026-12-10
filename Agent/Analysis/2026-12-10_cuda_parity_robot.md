# CUDA parity: DH robot, MetaPointCloud, meta cloud insertion, self collision (2026-12-10)

**Question:** does the Vulkan robot side (slice S2) give the results of the CUDA classes?
**Answer:** yes; **no Vulkan error found**. CUDA had errors on this side (K53 - K56 and the lost result bits of K22), all measured here and **fixed on the same day**; the reference file now holds the results of the fixed CUDA code.

## Method
GTX 1060 (CUDA 12.8) and GTX 1060 + UHD 770 (Vulkan). `tests/cuda_parity/parity_robot_inputs.h` (shared inputs), `cuda_robot_dump.cu` (CUDA), reference `golden/robot_cuda.txt`, `tests/vulkan/test_cuda_parity_robot.cpp` (7 cases, scenario 15). 20 CUDA runs give the same output. Numbers with 5 decimals compared within 1e-4, everything else exactly.

## Compared and equal
- DH matrices of both conventions (16 parameter sets, revolute and prismatic).
- `KinematicChain`, 6 links (one without cloud), both conventions, over joint changes, base changes and a new link cloud: all frames, all transformed points, the configuration; further call orders and link clouds that change their size (K53, K56).
- `MetaPointCloud` transformation of one sub cloud, of a list of sub clouds, from a start index, in place, empty sub cloud included, the whole cloud. Clouds that are added or resized: host and device copy.
- Insertion of a meta cloud (overlapping, empty and out-of-map sub clouds) into bit map, probabilistic map (inserted twice), distance map (obstacles, also CUDA's variant with meanings per sub cloud), bit list and counting list (one meaning, one per sub cloud, twice into one list), deterministic octree.
- Self collision check: default meanings and masks (also twice and into a filled map), custom masks, custom meanings with default masks.
- Robot to map: grid-friendly chain in 4 configurations, transformed clouds into a bit map with self collision check.

## CUDA errors found and fixed (Vulkan already did what is evidently meant)
| K | What was wrong (measured before the fix) | Fix |
|---|---|---|
| K53 | `KinematicChain`: `getTransform(i)` computed up to `i` but marked everything computed (later frames and clouds outdated); `updatePointcloud` moved the "outdated from here" mark backwards; `setConfiguration` compared the new value with value + DH offset and could ignore it; `getConfiguration` returned value + offset | the mark follows what was computed; marks only move to earlier links; `KinematicLink::getJointValue` returns the value that was set. **`getConfiguration` / `getRobotConfiguration` give other numbers than before** for joints with a DH offset |
| K54 | self collision with custom meanings and default masks excluded bit `4 + k`: links collided with themselves | the own meaning of the sub cloud is excluded (no change for default meanings) |
| K55 | `insertMetaPointCloud` with meanings per sub cloud lost meanings of shared voxels (38 of 40 runs) | one kernel launch per sub cloud (bit, probabilistic, distance map) |
| K22 | self collision lost result bits (13 of 40 runs) | the threads collect their bits and add them with `atomicOr`; voxel bits are set atomically too |
| K56 | `transform` / `transformSelf` of the whole cloud crashed (`0xC0000409`); resizing a sub cloud or `addCloud` left other sub clouds zero on the device, `addCloud` also left dangling host pointers; a link cloud of another size was never transformed (read from the code: the target kept the old size) | correct end iterator; `MetaPointCloud::reallocate` keeps host and device copy of the unchanged sub clouds; the chain resizes its target |

`BitVector::reduceAtomic` is wrong as well (casts a byte value to a pointer) and has no caller; it was not touched.

## Differences that are not CUDA errors
- The octree takes occupancy only: CUDA inserts every sub cloud with the first meaning, Vulkan throws for meanings it cannot store (compared with `eBVM_OCCUPIED`).
- Distance maps accept `eBVM_OCCUPIED` only; any other meaning resets the voxel in CUDA, Vulkan throws.

## Reproducibility
Probabilistic maps are fed without duplicate voxels: CUDA updates them without atomics (not changed).

## Mutation check
`tools/mutation/specs/robot_parity.json` (16 mutants of the Vulkan kernels and classes): **all 16 caught**, before and after the fixes.

## Gap of the port closed (2026-12-10)
At first `update_cloud` / `update_link_cloud` refused another number of points and there was no `add_cloud`, so the references were clouds built with the final content. Now `MetaPointCloud::update_cloud` accepts any size and `add_cloud` appends a sub cloud: new buffer, unchanged sub clouds copied on the GPU, the chain rebuilds its target. `CudaParityMetaCloudResize` performs the operations of the dump and equals CUDA. `tools/mutation/specs/meta_cloud_resize.json`: 9 of 9 mutants caught. Cloud names stay absent in Vulkan (the chain and the facade address links).

## Not compared
The `GpuVoxels` facade robot calls (wrappers of the compared calls), loading link clouds from files other than `.xyz` on the CUDA side, `transformSubClouds` with more than 5 sub clouds, large clouds, the URDF robot (not ported).
