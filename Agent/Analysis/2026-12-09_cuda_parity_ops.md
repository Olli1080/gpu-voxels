# CUDA parity of the functions added on 2026-12-09

- **Date:** 2026-12-09
- **Question:** Do the Vulkan functions added today (bit map shift, windowed type collision, prob. map erosion / dilation / closing, list equals / clone / findMatching / countingPerMeaning / bitcheck / shift, `getVoxelIndexSigned`) give the same results as the CUDA library? User request: "jetzt cuda parität".
- **Scope / non-goals:** the functions above, on one CUDA machine (GTX 1060, sm_61). Not covered: `HeightMapLoader`, `DepthCamera`, `KinectV2`, the counting-list variants of `bitcheck` and the octree functions (no CUDA counterpart compared yet).
- **Status:** final (findings K47 fixed in CUDA; one input class marked unstable)

## Method
Same method as [2026-11-03_cuda_parity.md](2026-11-03_cuda_parity.md): one plain C++ header with the inputs ([parity_ops_inputs.h](../../tests/cuda_parity/parity_ops_inputs.h)), a CUDA program that prints one line per call ([cuda_ops_dump.cu](../../tests/cuda_parity/cuda_ops_dump.cu)), the recorded output ([golden/ops_cuda.txt](../../tests/cuda_parity/golden/ops_cuda.txt)), and Vulkan tests that compute the same lines and compare them one by one ([test_cuda_parity_ops.cpp](../../tests/vulkan/test_cuda_parity_ops.cpp), 11 new tests `VulkanTest.CudaParity*`).

This machine has no admin rights for an installer and no CUDA toolkit (checked: no `nvcc`, no registry entry, none in WSL). The toolkit was therefore assembled **in the user directory** from NVIDIA's redistributable archives (`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`: nvcc, cudart, cccl, nvrtc, libcurand, ... merged into `C:\Users\zahn\cuda-12.8.1`), nothing is installed system wide. Build route and why:
- Ninja + Visual Studio 2022 toolset 14.44 (CUDA 12.8 rejects the 14.51 toolset that comes with VS 2026), `GVL_CUDA_ARCHITECTURES=61` for the GTX 1060, Release.
- `build/cuda-rel` is a normal CMake build of the CUDA targets, `cuda_ops_dump` is the new target in `tests/cuda_parity/CMakeLists.txt` (`CUDA_SEPARABLE_COMPILATION ON`).

## Evidence
1. **measured** First nvlink error on sm_61: `BitVector<256>::operator|` (device function from `BitVector.cu`) needs 65 registers, the kernel `kernelCollideWithVoxelMap` is limited to 64 by `__launch_bounds__(1024)`. Not a parity problem but the CUDA library did not link for this GPU. Fix: `set_source_files_properties(src/BitVector.cu PROPERTIES COMPILE_OPTIONS "-maxrregcount=64")` in `helpers/CMakeLists.txt`. (`__forceinline__` failed because the definition lives only in `BitVector.cu`.)
2. **measured** The existing `cuda_collisions_dump` (scenarios 1 - 5) was built with this toolchain and run on the GTX 1060: its 944 lines are **identical** to the recording made on the RTX 4090 (`golden/collisions_cuda.txt`). So recordings from the two GPUs are interchangeable, which is what this whole method relies on.
3. **measured** `cuda_ops_dump` on the GTX 1060, 9 + 30 runs: 204 lines. Two lines are not stable (see finding 2); everything else is bit-identical in every run.
4. **measured** Result of the 19 `VulkanTest.CudaParity*` tests (8 old + 11 new): all pass.

## Findings
1. **K47 - CUDA `erode()` passed its thresholds in the wrong order (confidence high).** `TemplateVoxelMap::erode(dest, src, erode_threshold, occupied_threshold)` called `kernelErode(..., erode_threshold, occupied_threshold)`, but the kernel is declared `(..., occupied_threshold, erode_threshold)`. Effect in the unmodified library: with `occupied_threshold = 0` every neighbour counts as occupied, nothing is eroded; with `occupied_threshold >= 1` the erosion threshold (compared as `occupied/total < erode_threshold`, i.e. 0..1) is the occupancy limit and the "erosion threshold" is the occupied threshold 0..127, so every voxel is cleared; whatever the thresholds. `erodeLonelyInto` and `insertClosedCoordinateList` inherit it. This is the same kind of finding as K39 - K44: the first Vulkan run differed (Vulkan did what the parameters say), CUDA was the one that was wrong. **Fixed in CUDA** (call corrected, the library compiles and the dump was recorded again); the old behaviour is recorded as [golden/ops_cuda_unfixed_erode.txt](../../tests/cuda_parity/golden/ops_cuda_unfixed_erode.txt) and Vulkan reproduces it exactly when the thresholds are crossed (`CudaParityProbMapErosionUnfixedCuda`, `...ClosingUnfixedCuda`), so the claim "this is what the unmodified library did" stays testable.
2. **CUDA's probabilistic dilation was not deterministic (confidence high); since 2026-12-18 it is** (atomic voxel updates, [page](2026-12-18_cuda_parity_concurrent_updates.md): four runs identical, the two blob lines in the golden file are no longer `UNSTABLE` and Vulkan equals them). `insertDilatedCoordinateList` on the "blob" input (many overlapping 3x3x3 neighbourhoods) gave 8 different results in 9 runs in one session and a different line (2 variants in 30 runs) in another. Several threads update the same `ProbabilisticVoxel` with a plain read-modify-write, no atomics (the same class as K42 `DuplicatePointsInOneCall`, where we decided to keep Vulkan's deterministic behaviour). The two blob lines are marked `UNSTABLE` in the golden file; the tests then compare only the label. All other dilation inputs are bit-identical in 39 runs and equal to Vulkan.
3. **Equal to CUDA (confidence high, GTX 1060, one build):** bit map shift (`shiftLeftSweptVolumeIDs`, shifts 0, 1, 3, 4, 8, 13, 32, 56), windowed type collision (`collisionCheckBitvector` with `SVCollider(1.0, window)`, windows 0, 1, 2, 3, 4, 5, 8, 20, 31, 32, for two data sets: spread-out meanings and meanings with bit distances 0, 1, 2 and 32), prob. map erosion (4 occupied thresholds + the fractional 0.5 and 49.5, 6 erosion thresholds, lonely), prob. map closing, list `equals` / `clone`, `findMatchingVoxels` (first / second list), `collideCountingPerMeaning`, `collideWithBitcheck` margins 0, 1, 2, 5, 8, list shift, `getVoxelIndexSigned`.
4. **Test strength (measured).** The 23 mutants of `erode_closing`, `bit_shift_window` and `clone_dilate_match` were run against the parity tests alone; see "Mutation check" below.

## Mutation check
`python tools/mutation/mutate_spec.py 'VulkanTest.CudaParity*' tools/mutation/specs/<spec>.json`: the existing mutants of the three specs, run against the **parity tests alone** (the original tests of the functions are not run).
- First run: 23 mutants, 9 survived. Three were gaps of the inputs and are closed: fractional `occupied` thresholds (0.5, 49.5), window sizes 3, 4, 31 and a second data set with bit distances 0, 1, 2, 32 (`window_sets`), shift sizes 57 and 64, and a list pair whose bitcheck count grows with the margin (`bitcheck_near_sets`: 6, 12, 18, 30, 42 for margins 0, 1, 2, 5, 8; the first lists gave 2 for every margin).
- `bit_shift_window` again: **9 of 10 killed**. Survivor W6 ("list margin 0 uses the window path") is equivalent: a window of width 0 computes the same as the plain path.
- Still alive, not observable by a comparison with CUDA output, they stay covered by the original tests of the functions: E5 (`y` index uses `dim_x`; the parity maps are cubes), M2 (bit map `clone` copies half; `clone` of a bit map is not part of the CUDA output), M6 (the dilated insert forgets the outside count; not printed), E2 (`floor` for the occupied threshold; equal results on these inputs).

## What was NOT verified
- One CUDA GPU (sm_61, GTX 1060, Release). The RTX 4090 recording of scenarios 1 - 5 equals it (evidence 2), the new scenarios were not recorded on the 4090.
- Added 2026-12-11: `BitVoxelList::collide_with_types(list)` (CUDA `collideWithTypes(list)`: both orders, near lists, an empty list, disjoint lists; 9 lines `listtypes` (one with meanings in the last bit word: a first mutant survived without it), `CudaParityListCollideWithTypes`, equal on both GPUs; with the map x map offset 16 mutants in `tools/mutation/specs/map_offset_list_types.json`, all killed).
- Counting-list variants of `collideWithBitcheck`, `HeightMapLoader`, `DepthCamera`, `KinectV2`, the octree: no CUDA comparison (no CUDA counterpart for the Kinect classes, the others not in this slice).
- The race of finding 2 may also differ on other GPUs.
- The `-maxrregcount=64` property was only needed and tested for sm_61.

## Recommendation / decision needed
- Keep `ops_cuda.txt` as the reference: re-record only together with a note here.
- Decide later (user) whether CUDA's non-deterministic dilation should be made deterministic (atomics) - Vulkan is the behaviour that was asked for, so no change was made.

## Promoted knowledge
[vulkan_clone_dilate_shift.md](../knowledge_base/architecture/vulkan_clone_dilate_shift.md) (status per function), [known_issues.md](../knowledge_base/known_issues.md) (K47), [build_system.md](../knowledge_base/architecture/build_system.md) (CUDA without admin rights).
