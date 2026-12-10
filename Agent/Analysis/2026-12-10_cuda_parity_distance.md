# CUDA parity of the distance map

- **Date:** 2026-12-10
- **Question:** Does the Vulkan `DistanceVoxelMap` store and answer the same as CUDA's `voxelmap::DistanceVoxelMap`? (user: "Ja, vergleichen")
- **Scope / non-goals:** `parallelBanding3D`, distance queries, `extract_distances`, the insert paths (point cloud, meta cloud, merge of a bit list, `mergeOccupied`). Not covered: `exactDistances3D`, `jumpFlood3D`, `differences3D`, `init_floodfill` (not ported), offsets.
- **Status:** final

## Method
As in the pages before: shared inputs [parity_distance_inputs.h](../../tests/cuda_parity/parity_distance_inputs.h), CUDA program [cuda_distance_dump.cu](../../tests/cuda_parity/cuda_distance_dump.cu), golden [distance_cuda.txt](../../tests/cuda_parity/golden/distance_cuda.txt), Vulkan test [test_cuda_parity_distance.cpp](../../tests/vulkan/test_cuda_parity_distance.cpp). A map line holds the number of uninitialised voxels, the largest squared distance and a hash of **all** squared distances and of **all** stored voxel words (which obstacle each voxel points to). CUDA build: user-directory toolkit, sm_61, Release, GTX 1060.

CUDA's PBA is only valid for `dim_x == dim_y`, multiples of 64 (K26), so the maps are 64, 128, 192 and 960 voxels wide, 1 to 64 high.

## Evidence (all **measured**)
1. 96 golden lines, identical in three runs.
2. **Distances:** 34 runs (15 obstacle sets, up to four band settings m1 / m2 / m3): Vulkan `ParallelBanding` with the same bands and Vulkan `Exact` give CUDA's squared distance in every voxel.
3. **Stored obstacles, first run:** in four obstacle sets Vulkan stored another obstacle than CUDA in some voxels, always at the **same** distance: `random300` 8 of 262144, `walls` 64, `big` 10, `wide` 3. After finding 1 below: all words equal, for every band setting.
4. Queries (batch and single, squared and rooted) at 26 positions of five maps, and `extract_distances` for the radii 0, 1, 3, 10, 33, 100: equal.
5. Inserts (8 lines): point cloud and meta cloud with points outside the map, merge of a bit voxel list, `mergeOccupied` with the thresholds 0, 0.5, 0.7, 0.9, 1: the same stored words.
6. Vulkan after the change: all 31 distance tests pass on the GTX 1060 and on the UHD 770, validation layer on. `DistancePbaPerformanceReport` (128 x 96 x 80, three runs per GPU) shows no difference beyond the scatter between runs.

## Findings
1. **Vulkan could pick the other of two equally near obstacles (K50, fixed).** The PBA shaders compared the bisector intersections as `float` quotients. CUDA's division is correctly rounded, so an intersection that is exactly a voxel stays exact; a shader division may be off (2.5 ULP in the Vulkan specification) and then the tie falls the other way. The shaders now compare exact integer fractions (`pba_intersection`, `pba_fraction_less` with 64 bit products in [pba_common.glsl](../../packages/gpu_voxels/gpu_voxels/vulkan/shaders/pba_common.glsl)). Confidence high: all words equal CUDA, and mutant P1 (float division again) is caught.
2. **Three suspected CUDA errors are real (K26, CUDA not changed).** Vulkan's answer was checked against a brute force search in the same test.

| Input | CUDA | correct (Vulkan) |
|---|---|---|
| 64 x 64 x 1022, one obstacle at z = 520, `m1` 1 or 2 | 1 024 000 voxels (the top 250 layers) have no obstacle | every voxel has it |
| 64 x 64 x 32, two obstacles in one column, `m1 = 32` (one layer per band) | largest squared distance 7089 | 6828 |
| 64 x 64 x 32, three obstacles, compute, three more, compute again without `clearMap` | largest squared distance 676 | 1563 |

The last row means that CUDA reports voxels as nearer to an obstacle than they are: after the second run there are obstacles where none was inserted (**inferred** from phase 2, which takes the y coordinate from the voxel position).

## Mutation check
- `tools/mutation/specs/distance_parity.json` (6 mutants of the new comparisons and of `extract_distances`), run against the parity tests and `DistancePbaKeepsObstaclesAtLargeCoordinates`: all killed. P3 (32 bit products) is caught only by that test (2 x 1022 x 1022 voxels), because CUDA's square maps do not reach the overflow in reasonable memory.
- The mutants B, MG and D of `mutate8.py` (phase 2, band merging, phase 3): 15 mutants, 12 killed on the GTX 1060. Alive: MG1 (lower bound of the kept counter) and D3 (shared state published by the first row), both recorded as result-equivalent since the port; D4 (barrier removed) is a race that does not show on the GTX 1060 and is killed on the UHD 770.

## What was NOT verified
- CUDA's `m2` that is no power of two and maps that are not square (K26 c, d): read in the code, not run.
- Only one CUDA GPU (sm_61). The old float comparison was not run on the UHD 770.
- Kept differences that are deliberate and not compared: Vulkan throws for meanings other than occupied and for invalid band counts; `mergeOccupied` has no offset.

## Recommendation / decision needed
Whether to fix the three CUDA errors of finding 2 (as K47 - K49 were) is the user's call; none of them affects the Vulkan code.

## Promoted knowledge
[vulkan_distance_map.md](../knowledge_base/architecture/vulkan_distance_map.md), [known_issues.md](../knowledge_base/known_issues.md) (K26, K50), [current_state.md](../project_state/current_state.md).
