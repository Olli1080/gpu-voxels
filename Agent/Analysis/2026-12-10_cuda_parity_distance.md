# CUDA parity of the distance map

- **Date:** 2026-12-10
- **Question:** Does the Vulkan `DistanceVoxelMap` store and answer the same as CUDA's `voxelmap::DistanceVoxelMap`? (user: "Ja, vergleichen")
- **Scope / non-goals:** `parallelBanding3D`, distance queries, `extract_distances`, the insert paths (point cloud, meta cloud, merge of a bit list, `mergeOccupied`). Not covered: `exactDistances3D`, `jumpFlood3D`, `differences3D`, `init_floodfill` (not ported), offsets.
- **Status:** final

## Method
As in the pages before: shared inputs [parity_distance_inputs.h](../../tests/cuda_parity/parity_distance_inputs.h), CUDA program [cuda_distance_dump.cu](../../tests/cuda_parity/cuda_distance_dump.cu), golden [distance_cuda.txt](../../tests/cuda_parity/golden/distance_cuda.txt), Vulkan test [test_cuda_parity_distance.cpp](../../tests/vulkan/test_cuda_parity_distance.cpp). A map line holds the number of uninitialised voxels, the largest squared distance and a hash of **all** squared distances and of **all** stored voxel words (which obstacle each voxel points to). CUDA build: user-directory toolkit, sm_61, Release, GTX 1060.

CUDA's PBA is only valid for `dim_x == dim_y`, multiples of 64 (K26), so the maps are 64, 128, 192 and 960 voxels wide, 1 to 64 high.

## Evidence (all **measured**)
1. 102 golden lines, identical in three runs (96 in the first recording; the cases of finding 2 were extended when CUDA was fixed, the other 92 lines are unchanged by the fix).
2. **Distances:** 34 runs (15 obstacle sets, up to four band settings m1 / m2 / m3): Vulkan `ParallelBanding` with the same bands and Vulkan `Exact` give CUDA's squared distance in every voxel.
3. **Stored obstacles, first run:** in four obstacle sets Vulkan stored another obstacle than CUDA in some voxels, always at the **same** distance: `random300` 8 of 262144, `walls` 64, `big` 10, `wide` 3. After finding 1 below: all words equal, for every band setting.
4. Queries (batch and single, squared and rooted) at 26 positions of five maps, and `extract_distances` for the radii 0, 1, 3, 10, 33, 100: equal.
5. Inserts (8 lines): point cloud and meta cloud with points outside the map, merge of a bit voxel list, `mergeOccupied` with the thresholds 0, 0.5, 0.7, 0.9, 1: the same stored words.
6. Vulkan after the change: all 31 distance tests pass on the GTX 1060 and on the UHD 770, validation layer on. `DistancePbaPerformanceReport` (128 x 96 x 80, three runs per GPU) shows no difference beyond the scatter between runs.

## Findings
1. **Vulkan could pick the other of two equally near obstacles (K50, fixed).** The PBA shaders compared the bisector intersections as `float` quotients. CUDA's division is correctly rounded, so an intersection that is exactly a voxel stays exact; a shader division may be off (2.5 ULP in the Vulkan specification) and then the tie falls the other way. The shaders now compare exact integer fractions (`pba_intersection`, `pba_fraction_less` with 64 bit products in [pba_common.glsl](../../packages/gpu_voxels/gpu_voxels/vulkan/shaders/pba_common.glsl)). Confidence high: all words equal CUDA, and mutant P1 (float division again) is caught.
2. **Three suspected CUDA errors were real (K26, fixed 2026-12-10; user: "Ja, beheben").** Vulkan's answer was checked against a brute force search in the same test.

| Input | CUDA before | correct (Vulkan, and CUDA now) |
|---|---|---|
| 64 x 64 x 1022, one obstacle at z = 520, `m1` 1 or 2 | 1 024 000 voxels (the top 250 layers) have no obstacle | every voxel has it |
| 64 x 64 x 32, two obstacles in one column, `m1 = 32` (one layer per band) | largest squared distance 7089 | 6828 |
| 64 x 64 x 32, three obstacles, compute, three more, compute again without `clearMap` | largest squared distance 676: voxels reported nearer to an obstacle than they are | 1563 |

## The fix in CUDA
- **Tall maps:** phase 1 (flood, inter band, update) treats "uninitialised" as infinitely far (`devicePBAdistanceZ` in `VoxelMapOperationsPBA.hpp`), no longer as the coordinate 1023.
- **One layer per band:** `parallelBanding3D` reverts such an `m1` to 1 with a warning, as it already did for an `m1` that does not divide the height. Vulkan rejects the same input with an exception.
- **Computing again:** before phase 1 every voxel that points to **another voxel holding its own obstacle** is reset (`resetComputedDistance` in `DistanceVoxelMap.h`): that is what an earlier `parallelBanding3D`, `jumpFlood3D` or `exactDistances3D` leaves. The rule is narrower than Vulkan's (every voxel not pointing to itself), so that `mergeOccupied` with an offset keeps working. Not covered: an obstacle that was removed again without `clearMap` (CUDA has no such operation; inserting a meaning other than occupied logs an error and unmarks the voxel).

**Measured after the fix:** the ten inputs of scenario 12c (the three above, more bands, an obstacle low in a tall map, 40 + 40 obstacles, a first computation by jump flood and by the exact brute force, `mergeOccupied` with a z offset) give Vulkan's distances and, except for the one-layer input (Vulkan computes it with `Exact`), Vulkan's stored obstacles. `mergeOccupied` with four offsets followed by `parallelBanding3D` gives byte for byte the same result as the unfixed code. Runtime on 256 x 256 x 128 (GTX 1060, median of 41, three runs): 6.8 - 7.4 ms before, 7.0 - 7.5 ms after.

**Seen on the way (not changed):** `mergeOccupied` with an offset has no effect in x and y: the offsets (5,7,0), (1,0,0) and (60,0,0) give identical results. Each pass of the algorithm replaces the coordinate of its axis by the voxel position (**inferred** from the code). Vulkan has no offset.

## Band counts and sizes at the limits (K26 (c), (d)), run 2026-12-18
`cuda_distance_dump` section 12d (`distance_limits()`, 12 cases, each computed with `{ 1, 1, 1 }` and with the bands under test), golden lines `distlimit ...`, test `CudaParityDistanceLimits` (passes on the GTX 1060 and the UHD 770). Vulkan's distances are checked against a brute force search first.

| Input (CUDA, GTX 1060) | CUDA result |
|---|---|
| `m2` = 3, 6, 12 on 192 x 192 x 16 (divides the size, no power of two) | **wrong** (largest squared distance 33 766 instead of 453, 35 342 instead of 602, 37 509 instead of 605), silently |
| `m2` = 64 (power of two) | right |
| `m3` = 3 (192 x 192), 32 and 64 (64 x 64) | right |
| 128 x 64 x 16 (dim_x != dim_y) | **wrong** even with `{ 1, 1, 1 }`: a quarter of the voxels stay uninitialised |
| 64 x 128 x 16 | **wrong and not repeatable** (two runs of the same input differ) |
| 96 x 96 x 16 and 100 x 100 x 16 (dim_x no multiple of 64) | **wrong**: a third / over a third of the voxels uninitialised |
| 32 x 32 x 16 | right (the error log only says "must be divisible by 64") |

The cause of the `m2` case is the merge loop `for (band_count = m2; band_count > 1; band_count /= 2)`: it only merges pairs, so a band count that is no power of two leaves bands unmerged (**inferred** from the code, not traced). The size cases come from the layout of the kernels (`m_dim.x` is used for both axes); CUDA logs "dimX and dimY must be equal; ... divisible by 64" and runs on (the `return` is commented out).

Vulkan is right on every size, throws for `m2` that is no power of two and for `m3` above 16 (a limit of the port: the work group is 64 x `m3` threads; CUDA computes `m3` = 32 and 64 correctly). **Fixed in CUDA 2026-12-18 (user: "Ja, beheben")** in `DistanceVoxelMap::parallelBanding3D`: an `m2` that is no power of two is reverted to 1 with a warning (like the other band counts); a map with dim_x != dim_y, or dim_x no multiple of a block size (m1, m2, m3 as passed, at most dim) or of `PBA_TILE_DIM` (16), is rejected with an error and **the distances are not computed** (the map keeps its obstacles; the commented `return` of the old check is active, and the rule is the real one instead of "multiple of 64": 32 x 32 was right and stays accepted). Callers in the repository use 256 x 256 x n and powers of two. Measured after the fix (`golden/distance_cuda.txt`, lines `distlimit`, repeatable): the three `m2` cases equal the `{ 1, 1, 1 }` result, the four rejected sizes keep only their obstacles (`max=0`), everything else in the dump and in `cuda_jfa_dump` is identical to the golden files. The old behaviour is pinned in `golden/distance_limits_cuda_unfixed.txt` (`CudaParityDistanceLimits` checks that Vulkan differs from it). Vulkan computes every size; CUDA now refuses the non-square ones: a deliberate difference.

Mutation check of the fix (each part taken back alone, `cuda_distance_dump` rebuilt, `distlimit` lines compared): without the `m2` rule 3 lines differ, without the `return` of the size check 8: both killed.


## Mutation check
- `tools/mutation/specs/distance_parity.json` (6 mutants of the new comparisons and of `extract_distances`), run against the parity tests and `DistancePbaKeepsObstaclesAtLargeCoordinates`: all killed. P3 (32 bit products) is caught only by that test (2 x 1022 x 1022 voxels), because CUDA's square maps do not reach the overflow in reasonable memory.
- The mutants B, MG and D of `mutate8.py` (phase 2, band merging, phase 3): 15 mutants, 12 killed on the GTX 1060. Alive: MG1 (lower bound of the kept counter) and D3 (shared state published by the first row), both recorded as result-equivalent since the port; D4 (barrier removed) is a race that does not show on the GTX 1060 and is killed on the UHD 770.

## Mutation check of the CUDA fix
Each part taken back alone, `cuda_distance_dump` rebuilt and compared with the golden file (10 mutants): 8 killed. The first run killed 5; the two inputs `tall_map_low_obstacle` and `merged_with_z_offset` closed the gaps. Alive and harmless: the plain difference for the obstacle **above** a voxel (flood backward pass and inter band step for the top voxel), which can never be farther away than the value 1023.

## What was NOT verified
- CUDA's `m2` that is no power of two and maps that are not square (K26 c, d): **run and fixed in CUDA on 2026-12-18**, see below. Not run: the CUDA unit tests (`ctest`), a `m3` above 64.
- Only one CUDA GPU (sm_61). The old float comparison of Vulkan was not run on the UHD 770.
- The legacy test `testing_distance.cu` is not part of the build (dead ICMAKER CMake) and was not run.
- Kept differences that are deliberate and not compared: Vulkan throws for meanings other than occupied and for invalid band counts; `mergeOccupied` has no offset.

## Recommendation / decision needed
None.

## Promoted knowledge
[vulkan_distance_map.md](../knowledge_base/architecture/vulkan_distance_map.md), [known_issues.md](../knowledge_base/known_issues.md) (K26, K50), [current_state.md](../project_state/current_state.md).
