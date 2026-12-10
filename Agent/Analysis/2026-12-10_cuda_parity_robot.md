# CUDA parity: DH robot, MetaPointCloud, meta cloud insertion, self collision (2026-12-10)

**Question:** does the Vulkan robot side (slice S2) give the results of the CUDA classes?
**Answer:** yes for every comparison in which CUDA itself is correct and reproducible; **no Vulkan error found**. CUDA has several errors on this side (K53 - K56), all measured here, **none fixed yet**.

## Method
GTX 1060 (CUDA 12.8) and GTX 1060 + UHD 770 (Vulkan). `tests/cuda_parity/parity_robot_inputs.h` (shared inputs), `cuda_robot_dump.cu` (CUDA), reference `golden/robot_cuda.txt`, `tests/vulkan/test_cuda_parity_robot.cpp` (6 cases, scenario 15). Numbers with 5 decimals compared within 1e-4, everything else exactly.

## Compared and equal
- DH matrices of both conventions (16 parameter sets, revolute and prismatic).
- `KinematicChain`, 6 links (one without cloud), both conventions, over joint changes, base changes and a new link cloud: all frames, all transformed points. Call order in the dump: `getTransform(end)` first (see K53).
- `MetaPointCloud` transformation of one sub cloud, of a list of sub clouds, from a start index, in place, empty sub cloud included. Whole-cloud `transform` against CUDA's per-sub-cloud call (K56).
- Insertion of a meta cloud (overlapping, empty and out-of-map sub clouds) into bit map, probabilistic map (inserted twice), distance map (obstacles), bit list and counting list (one meaning, one per sub cloud, twice into one list), deterministic octree.
- Self collision check: default meanings and masks (also twice and into a filled map), custom masks, custom meanings with default masks in the first call.
- Robot to map: grid-friendly chain in 4 configurations, transformed clouds into a bit map with self collision check.

## CUDA errors found (Vulkan does what is evidently meant)
| K | What | Measured |
|---|---|---|
| K53 | `KinematicChain` bookkeeping: (a) `getTransform(i)` computes up to `i` but marks everything computed, so later frames **and clouds** are those of the previous configuration; (b) `updatePointcloud` sets the "clouds outdated from here" mark to that link even if an earlier one was outdated; (c) `setConfiguration` compares the new value with value **+ DH offset** and ignores a call where they happen to be equal; (d) `getConfiguration` returns value + offset, not the value that was set | (a) - (c): 13 lines differ in `CudaParityRobotCallOrder`; (c) also hit the first version of the pipeline inputs by accident; (d): `CudaParityRobotKinematics` adds the offsets to the Vulkan values |
| K54 | Self collision with **custom meanings and default masks** masks bit `4 + k` instead of the meaning of sub cloud `k`: a link collides with itself on the next call (and, depending on thread timing, within one call) | cases `custom_meanings_twice`, `swapped_meanings` |
| K55 | `insertMetaPointCloud` with one meaning per sub cloud into a **bit map**: one kernel for all sub clouds, `setBit` without atomics; a voxel shared by two sub clouds can lose a meaning | meanings missing in 38 of 40 runs; the exact reference is one CUDA call per sub cloud |
| K22 | self collision result bits lost for the same reason | one bit missing in 13 of 40 runs |
| K56 | `MetaPointCloud::transform` / `transformSelf` (whole cloud) **crash** (exit code `0xC0000409`); `updatePointCloud` with another size leaves the other sub clouds zero on the device; `addCloud` loses the earlier clouds on the device and leaves the host pointers dangling | modes `whole` and `grow` of the dump (not part of the reference file): the lost points all appear at voxel (0, 0, 0) |

`transform` is reachable from user code only; `addCloud` is used by the URDF robot (`robot_link.cpp`).

## Differences that are not CUDA errors
- The octree takes occupancy only: CUDA inserts every sub cloud with the first meaning, Vulkan throws for meanings it cannot store (compared with `eBVM_OCCUPIED`).
- Vulkan `update_cloud` / `update_link_cloud` refuse another number of points and there is no `add_cloud`. CUDA offers both (K56: broken on the device); `updateRobotPart` documents that the size may differ. **Open gap of the port.**

## Reproducibility of the reference
Two CUDA lines depend on thread timing (K55, K22); the test accepts any of their outcomes (subset of the Vulkan bits). Probabilistic maps are fed without duplicate voxels, because CUDA updates them without atomics too.

## Mutation check
`tools/mutation/specs/robot_parity.json` (16 mutants of the Vulkan kernels and classes): **all 16 caught** by the six cases.

## Not compared
The `GpuVoxels` facade robot calls (wrappers of the compared calls), loading link clouds from files other than `.xyz` on the CUDA side, `transformSubClouds` with more than 5 sub clouds, large clouds, the URDF robot (not ported).
