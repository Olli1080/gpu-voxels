# CUDA parity of jumpFlood3D and differences3D (distance map)

- **Date:** 2026-12-17
- **Question:** Inventory row 9 ([API inventory](2026-12-11_api_inventory.md)): can Vulkan do what CUDA's `DistanceVoxelMap::jumpFlood3D` and `differences3D` do, with the same results? (user: "Ja, nachruesten", after reading the CUDA code on the same day)
- **Scope / non-goals:** `jumpFlood3D` (approximate nearest obstacle by jump flooding) and `differences3D` (comparison of two distance maps). Also compared on the way: CUDA `exactDistances3D` against the Vulkan `Exact` algorithm (squared distances only). **Not ported:** `init_floodfill` (an orphan: no caller, no flood fill uses its result; see below), `fill_pba_uninit` (a `thrust::fill`; `clear_map()` does it), the `debug` and `logging_reinit` arguments (performance monitor output).
- **Status:** final. GTX 1060 (sm_61), CUDA 12.8; Vulkan on the GTX 1060 and the Intel UHD 770.

## Method
As in the pages before ([method](2026-11-03_cuda_parity.md)): inputs [parity_jfa_inputs.h](../../tests/cuda_parity/parity_jfa_inputs.h) (the 15 maps of the [distance parity](2026-12-10_cuda_parity_distance.md) plus 7 more: odd x / y / z, 2x2x2, 4x2x1, 2x64x5, 96x40x7), CUDA program [cuda_jfa_dump.cu](../../tests/cuda_parity/cuda_jfa_dump.cu) (5 runs, identical), golden [jfa_cuda.txt](../../tests/cuda_parity/golden/jfa_cuda.txt) (162 lines), Vulkan test [test_cuda_parity_jfa.cpp](../../tests/vulkan/test_cuda_parity_jfa.cpp). A map line holds hashes of all squared distances and of all stored obstacles (`words`). A `jfadiff` line holds sum, count and largest error of `differences3D`: count and largest error are compared exactly, the sum with a relative tolerance of 1e-12 (CUDA adds in the order of a parallel reduction, Vulkan in index order). Model test without CUDA: [test_jump_flood.cpp](../../tests/vulkan/test_jump_flood.cpp) (a host re-implementation of the kernel on 40 random maps with random content).

## Results
| What | Lines | Result |
|---|---|---|
| `jumpFlood3D` on 22 maps (all obstacle positions, all words) | 22 | **Equal to CUDA**, every squared distance and every stored obstacle, on both GPUs |
| `jumpFlood3D` run twice on its own result | 15 | **Equal** (it is not idempotent: `random300`, `dense`, `big`, `wide`, `odd_height`, `huge` change in the second run) |
| `jumpFlood3D` on the result of `parallelBanding3D` / of the exact algorithm | 6 | **Equal** (it keeps what the map holds) |
| odd `dim_x` or `dim_y` | 2 | CUDA logs "dimX and dimY cannot be odd numbers" and leaves the map as it is; **Vulkan throws `VulkanError`**, the map is unchanged too |
| `differences3D` of exact / PBA / jump flood / empty maps, in both orders | 97 | **Equal** (count and largest error exact, sum within 1e-12) |
| `exactDistances3D` against Vulkan `compute_distances(Exact)` | 22 | **Equal squared distances** (the stored obstacle of a tie may differ, so `words` are not compared) |

## Findings
- **Jump flooding is far from exact on this schedule.** The step starts at `(max(dim) + 1) / 2` and is halved; a voxel looks at the 26 neighbours at that distance only. Compared with the exact distances ([golden](../../tests/cuda_parity/golden/jfa_cuda.txt), `jfadiff exact_jfa`): `random300` 35 voxels differ (largest error 0.69 voxel), `dense` 105 (0.76), `big` 59 (0.78), `odd_height` 10 (0.57), but **`wide` (192 x 192 x 16) 29 427 voxels (33.6 voxels), `huge` (960 x 960 x 2) 6 899 (183.6), `rect` (96 x 40 x 7) 2 602 (13.9)**: on maps that are much shorter in z than in x and y the big steps cannot reach neighbours in z and obstacles are lost. This is what CUDA does; Vulkan copies it. Use `compute_distances()` when exact distances are needed.
- **`jump_flood()` keeps the content of the map** (CUDA: obstacle = a voxel with its own position, everything else is whatever the map holds), unlike `compute_distances()`, which resets every voxel that is not an obstacle. On an uninitialised map it only moves the obstacles it finds.
- **`differences3D` in CUDA is partly debug code:** it copies both maps to the host before it computes anything (two full copies, unused unless `debug > 1`), takes `&*m_dev_data.end()` (dereferencing the end iterator; works only because nothing is read through it), and does not check that `other` has the same dimensions (a larger one is read too short, a smaller one out of bounds). Vulkan works on the downloaded words once and throws for other dimensions. A voxel pair with an uninitialised obstacle (any of the six coordinates 1023) counts as a difference of 2 147 483 647, so comparing with an empty map gives `count = voxels`, `sum = voxels * 2147483647` (equal in CUDA and Vulkan, bit for bit: the sum of integers below 2^53 does not depend on the order).
- **`init_floodfill` was not ported:** it only turns an int8 distance buffer into an int16 "Manhattan distance" buffer (`<= robot_radius` becomes `MANHATTAN_DISTANCE_TOO_CLOSE`, everything else `..._UNINITIALIZED`). Nothing in the repository calls it, no flood fill reads its output. It is easy to add if a flood fill ever arrives.
- **Vulkan needs a second buffer of the map size** during `jump_flood()` (as CUDA does with its temporary buffer).

## Verification
- **Mutation check:** 23 mutants of the shader and the host code ([jump_flood.json](../../tools/mutation/specs/jump_flood.json)): **23 mutants, 23 killed** (first step, tie order in x and z, strictness of the tie, the three uninitialised-coordinate checks of a candidate, neighbour bounds in x, y and z, result copied back, number of steps, odd x and odd y, and in `differences`: both maps' coordinate checks, absolute value, count, largest error, sum, position, dimension check, square root). First run: 20 of 23; J3 to J5 (a candidate with one coordinate 1023 is accepted) survived because the random maps always had a valid obstacle nearby; the fourth kind of random map in the model test (nothing but partly uninitialised obstacles) killed them. One mutant was dropped as equivalent: an obstacle voxel that does not stop the search copies itself anyway, because the distance 0 stops every update. 40 random maps of the model test: [test_jump_flood.cpp](../../tests/vulkan/test_jump_flood.cpp).
- Full ctest: 523 of 523 passed (518 before plus 5 new cases; 3 skipped as before: `ExampleTest.Collisions`, `ExampleTest.CountingVoxelList`, `PointCloudFiles.PcdModelFiles`), 629 s.
- `python tools/check_docs.py`: 86 files, 0 problems

## Open
- The sum of `differences()` is added in index order, CUDA's in the order of its reduction: equal to 1e-12, not bit for bit.
- Maps with 960 voxels per axis x 960 x 2 take about one second in the parity test; a map of 1000^3 voxels would need 8 GB for the two buffers (the usual limit of the map applies).
