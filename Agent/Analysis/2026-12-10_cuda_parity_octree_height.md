# CUDA parity of the octree (extraction, collisions) and of HeightMapLoader

- **Date:** 2026-12-10
- **Question:** Does the Vulkan octree extract the same nodes and count the same collisions as the CUDA octree, and does `load_height_map` return the same cloud as `HeightMapLoader`? Follow-up of [2026-12-09_cuda_parity_ops.md](2026-12-09_cuda_parity_ops.md) (user: "weiter").
- **Scope / non-goals:** deterministic octree (`GvlNTreeDet`): point cloud inserts, `extractCubes`, `collideWith` / `collideWithTypes`. Not covered: the probabilistic octree, the sensor insert with free space, `rebuild`, `find`, collisions below the full resolution (`resolution_level` > 0).
- **Status:** final

## Method
As in the pages before: shared plain C++ inputs, a CUDA program that prints one line per call, a golden file, a Vulkan test that compares line by line.

| Scenario | Inputs | CUDA program | Golden | Vulkan test |
|---|---|---|---|---|
| 9 octree | [parity_octree_inputs.h](../../tests/cuda_parity/parity_octree_inputs.h) | [cuda_octree_dump.cu](../../tests/cuda_parity/cuda_octree_dump.cu) | [octree_cuda.txt](../../tests/cuda_parity/golden/octree_cuda.txt) | [test_cuda_parity_octree.cpp](../../tests/vulkan/test_cuda_parity_octree.cpp) |
| 10 height map | [parity_height_inputs.h](../../tests/cuda_parity/parity_height_inputs.h) | [cuda_height_dump.cu](../../tests/cuda_parity/cuda_height_dump.cu) | [height_cuda.txt](../../tests/cuda_parity/golden/height_cuda.txt) | [test_cuda_parity_height.cpp](../../tests/vulkan/test_cuda_parity_height.cpp) |

CUDA build: user-directory toolkit, sm_61, Release ([build_system.md](../knowledge_base/architecture/build_system.md)); run on the GTX 1060.

## Evidence (all **measured**)
1. Octree dump: 38 lines, identical in 8 runs.
2. Extraction (16 lines): after each of 4 inserts into one tree (an aligned 8-cube, scattered voxels, a far cluster, a later insert), for the status selections "occupied" (bit 4 of the status byte) and "all" and `min_level` 0 and 2: cube count, count per level and a hash of (side, position) are equal. Up to 5342 cubes.
3. Collisions (22 lines): bit map, bit map with types, probabilistic map, bit list, bit list with types, each at the offsets (0,0,0), (1,0,0), (2,-1,3), (-4,5,0); tree x tree; Morton list: counts and type bits equal. The probabilistic probes include voxels with exactly 49, 50 and 51 (the threshold is 50 on both sides).
4. Height map (8 calls: bottom only, ranges, offsets, bottom + ceiling, empty range, one level, no maps): the same number of points in the same order, with identical float bit patterns.

## Findings
1. **No difference found** between Vulkan and CUDA in scenarios 9 and 10 (confidence high for these inputs; one GPU).
2. The CUDA octree rejects every meaning except `eBVM_OCCUPIED` with a logged error and inserts nothing. The Vulkan `insert_point_cloud` documents its own rule (also `eBVM_FREE`, other meanings throw); that difference is deliberate and not part of the comparison.
3. Traps in my own inputs, found by the checks and fixed before recording: inserts with other meanings were silently rejected by CUDA (stages did not change); the probabilistic box with meaning 40 was meant to be occupied but gets 40 - 129 = -89.

## Mutation check
Mutants run against the parity tests of this page **alone** (`tools/mutation/mutate_spec.py`).
- Octree (`octree_parity.json`, 9 mutants): first run 6 killed. The survivor O1 (map threshold exclusive) was an input gap, closed with the 49 / 50 / 51 boxes; **second run 7 of 9 killed**. Alive: O3 (a probe below zero is not ignored: only differs where Vulkan deviates from CUDA on purpose) and O5 (`dim_x` for the y index: equivalent for a cube shaped map).
- Height map (the mutants H1 - H14 of `voxel_index_height_map.json`): 8 killed in the first run; H3 (ranges merged across a gap of one height) was an input gap, closed with the gap pixels and rerun alone: killed. Alive, not comparable with CUDA: H5, H6 (error cases where CUDA goes on without the map), H10 (ceiling map alone: CUDA reads uninitialised sizes), H11, H12 (point cap and overflow guards that only Vulkan has). They are covered by `test_height_map.cpp`. O1 - O4 of that file concern `voxel_index_signed`, which these tests do not touch.

## What was NOT verified
- The probabilistic octree, `insertPointCloudWithFreespaceCalculation`, `rebuild`, `find`, `resolution_level` > 0, offsets that move probes across the 2^14 border (Vulkan ignores such probes, CUDA wraps them, a documented difference).
- The status bytes themselves: CUDA's `Cube` has none; they are checked only through the status selection.
- Height map images other than 8 bit greyscale PGM; the error cases (Vulkan reports an error where CUDA goes on without the map, as documented).
- Only one CUDA GPU (sm_61).

## Recommendation / decision needed
None. The probabilistic octree with the sensor pipeline was compared afterwards ([2026-12-10_cuda_parity_sensor.md](2026-12-10_cuda_parity_sensor.md)); next candidate: the distance maps.

## Promoted knowledge
[vulkan_octree_build.md](../knowledge_base/architecture/vulkan_octree_build.md) and [vulkan_octree_collision.md](../knowledge_base/architecture/vulkan_octree_collision.md) (parity notes), [vulkan_gpu_voxels_files.md](../knowledge_base/architecture/vulkan_gpu_voxels_files.md), [current_state.md](../project_state/current_state.md).
