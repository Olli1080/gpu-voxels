# CUDA: `ProbVoxelMap` updates from many threads (K24 / K42), fixed in CUDA

- **Question:** The user asked "Ja, beheben" to my offer to fix K24 and K42 in CUDA (2026-12-18): non-atomic voxel updates, the sensor loop limit `i < voxelmap_size && i < num_points`.
- **Result:** Both are fixed in CUDA. The updates of `ProbabilisticVoxel` that several threads can reach are now atomic, so no update is lost and the results are the same in every run. Vulkan equals the fixed CUDA in all 6 new cases, in all three update modes, on the GTX 1060 and the Intel UHD 770. The CUDA dilation of the "blob" input, which was marked `UNSTABLE` in the golden file since 2026-12-09, is deterministic now and equal to Vulkan.

## The fix (CUDA)
- `ProbabilisticVoxel::atomicUpdateOccupancy` / `atomicInsert` (`ProbabilisticVoxel.h/.hpp`): a compare-and-swap loop on the aligned 32 bit word that holds the byte; the three neighbouring bytes are written back unchanged. The rule is the old one, moved into the pure function `updatedOccupancy(old, update)` (unknown takes the update, otherwise sum and clamp to -127 .. 127). On the host it is the plain update.
- `insertConcurrent` (`VoxelMapOperations.h`): the kernels that write points into a map (`kernelInsertGlobalPointCloud`, `kernelInsertCoordinateTuples`, the ray walk of the sensor insert, `kernelInsertDilatedCoordinateTuples`, `kernelInsertMetaPointCloud`) call it; for a `ProbabilisticVoxel` it is the atomic insert, for every other voxel type the old `insert` (they set bits or values, where concurrent writers store the same thing). The hit voxel of `kernelInsertSensorData` uses the atomic update too, and its loop runs to `num_points`.
- Not changed: `insert(eBVM_COLLISION)` adds +72 (as before); only the comments that said "sets MAX_PROBABILITY" were corrected. The collision marking in `kernelCollideVoxelMaps*` writes each voxel from one thread, so it needs no atomic.
- **Order:** an atomic update makes every update count, but with saturation the result still depends on the order of the updates of one voxel (clamp after every step). The cases below are chosen so that every order gives the same value. A call in which a voxel saturates between updates of different sign is a race in the order only, not a lost update.

## Method
`parity_concurrent_inputs.h` (6 cases on a fresh 16^3 map), CUDA program `cuda_concurrent_dump.cu`, golden `golden/concurrent_cuda.txt` (fixed CUDA; five runs identical) and `golden/concurrent_cuda_unfixed.txt` (before the fix, one run; two runs of an earlier version of the cases already differed in line 3), Vulkan test `test_cuda_parity_concurrent.cpp`.

| Case | before (CUDA) | after (CUDA) = Vulkan |
|---|---|---|
| 1000 free updates of one voxel | -10 (-20 in another run) | -127 |
| 5 occupied updates of one voxel | 72 | 127 |
| 30 updates of +1 in each of 100 voxels | 2 or 3 per voxel (52 / 48 voxels in the golden run) | 30 |
| 5000 sensor points for a 4096 voxel map | 72 everywhere (the 904 doubly hit voxels got one update) | 72 (3192 voxels), 127 (904) |
| eight rays in one call | -10 on 66 voxels, -20 on 3, hits 62 (the sensor voxel -20 instead of -80) | sensor voxel -80, -20 on 2 voxels, -10 on 66, hits 62 |
| two rays with the same hit voxel | -10 on 4 voxels, hit voxel 62 | -20 on 4 voxels, hit voxel 124 |

Also: `CudaParityProbMapDuplicatePointsInOneCall` now compares with the fixed golden (127 and -40); the two old lines are kept in `golden/collisions_cuda_unfixed_lost_updates.txt` (72, -10).

## Regression check
Dumps rebuilt with the new headers and compared with their golden files: `collisions` (944 lines; only the two `prob dup` lines changed), `sensor` (89; the 7 `occ=UNSTABLE` octree lines aside, identical), `small`, `counting`, `height`, `robot`, `octree` and `ops` identical, apart from the two blob lines of `ops` (now stable, see above); `rebuild` (408 lines) identical, run in 24 parts as parallel processes (`tools/cuda_rebuild_dump_parallel.sh`, 4 min 55 s instead of over an hour: the dump is CPU bound on one core, the GPU was 5 to 10 % busy; the parts are independent because every call builds a fresh tree). Vulkan: `*CudaParity*:*ProbVoxel*:*ProbMap*` 89 tests pass. The CUDA unit tests of `build/cuda-rel` were **not** run.

## Not covered / limits
- A voxel that saturates inside one call has an order-dependent value in CUDA (see "Order"); Vulkan has the three modes for that, `Sequential` equals a single threaded run.
- **Speed, measured afterwards (2026-12-18, GTX 1060, `ProbVoxelMap::insertPointCloud` of 8 M points, 256^3 map, median of 7 calls, includes the upload of the points):** scattered over the whole map 51.5 ms with the CAS loop against 44.4 ms with the plain update (the old code path, taken back temporarily): +7 ms, about +16 %. Piled on 10^3 voxels (heavy contention) 34.9 ms against 35.1 ms: no difference (the points are the bottleneck, not the voxel). Not measured: other GPUs, the sensor kernel with its ray walk (it uses the same CAS), and a map larger than 256^3. The benchmark program was scratch and is not in the repository.
- Mutation testing of the CUDA change was not run (a CUDA rebuild per mutant); the "before" golden file shows that the new test fails on the old code.
