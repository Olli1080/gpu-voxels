# Vulkan: clone, dilated / closed insertion, erosion, list equality and matching, bit shift and windowed type collision (2026-12-09)

Functions of the CUDA suite that the Vulkan classes lacked and that the old Boost tests (`packages/gpu_voxels/gpu_voxels/test/testing_*.cu`) exercise. Added on request ("Erst implementieren", then the tests with the old expectation values). Status: **Compiles + Runs + Tested** (GTX 1060, Debug, validation layer on, zero validation errors); **not Parity**: none of it was compared against a CUDA run (no CUDA on this machine, see AGENTS.md point 5).

## What exists now
| Vulkan | CUDA counterpart | Notes / deviations |
|---|---|---|
| `BitVoxelMap::clone`, `ProbVoxelMap::clone`, `DistanceVoxelMap::clone` | `TemplateVoxelMap::clone` | CUDA returns without effect and logs an error if dimensions or side length differ: same here, returns `false` (CUDA: `void`). Another context throws. |
| `VoxelListBase::clone` (bit and counting lists) | `TemplateVoxelList::clone` | same rule; device copies of ids, coordinates and payload; lists of another kind throw |
| `BitVoxelMap::insert_dilated_coordinate_list`, `ProbVoxelMap::insert_dilated_coordinate_list` | `insertDilatedCoordinateList` | 3x3x3 neighbourhood (`SE_SIZE` 1), **one insert per centre and neighbour** (a voxel covered by k centres gets k updates). The expansion is done **on the host** (`CoordinateDilation.h`, chunks of 2^17 centres) and fed to the existing insert kernels, no new shader. Returns the number of centres outside the map (CUDA: nothing; its kernel skips them silently) |
| `ProbVoxelMap::erode_into`, `erode_lonely_into` | `erodeInto`, `erodeLonelyInto` (`kernelErode`) | shader `prob_erode.comp`; 26 neighbours inside the map, voxel cleared (unknown) if `float(occupied) / total < erode_threshold`; the comparison is done through a host table `kmin[total]` so it is exactly the float division of CUDA (a voxel without neighbours: 0 / 0 = NaN is never smaller, the voxel stays). `isOccupied(float)` becomes `occupancy >= ceil(occupied_threshold)` for the integers -128 .. 127. `dest` must be another map of equal dimensions (CUDA: `assert` only) |
| `ProbVoxelMap::insert_closed_coordinate_list` | `insertClosedCoordinateList` | dilation into a fresh buffer map, erosion INTO THIS MAP: **all old voxels of this map are replaced** (as in CUDA) |
| `VoxelListBase::equals` | `TemplateVoxelList::equals` | kind, dimensions, side length, size, then host compare of ids, payload and coordinates |
| `BitVoxelList::find_matching_voxels` (bit x bit, bit x counting) | `findMatchingVoxels` | membership + scan + compact on the GPU (`list_membership.comp`); **no** `margin` / `offset` / `omit_coords` parameters (margin is ignored and a non-zero offset is an error in CUDA, the Vulkan entries always carry coordinates); both result lists are in id order, so entry i of one equals entry i of the other |
| `BitVoxelList::collide_counting_per_meaning` (bit list, counting list) | `collideCountingPerMeaning` | matching entries of this list, then per meaning the number of entries carrying it (host count, like CUDA); returns a fresh struct `{total, per_meaning[256]}` instead of adding to a vector; no `offset`; other map types are not accepted (CUDA: error, `SIZE_MAX`) |
| `BitVoxelMap::shift_left_sweptvolume_ids`, `BitVoxelList::shift_left_sweptvolume_ids` | `shiftLeftSweptVolumeIDs` (`performLeftShift`) | shader `bit_voxel_shift.comp`: bit g becomes bit g + shift (0 beyond 255), bits 0..3 cleared; shift > 56 logs an error, changes nothing, returns `false` (CUDA: `void`) |
| `BitVoxelMap::collide_with_types(other, window)` | `collisionCheckBitvector` with `SVCollider(threshold, window)` | window 0 is the old overload; window > 32 throws (undefined in CUDA: negative shift) |
| `BitVoxelList::collide_with_bitcheck(other, margin)` | `collideWithBitcheck` | no `offset` parameter; margin 0 = any common bit of all 256 bits (`BitvectorCollision`), margin > 0 = windowed check; marks nothing; one shader (`list_bitcheck.comp`) with a binary search per entry instead of the intermediate matching lists of CUDA |

## The windowed collision (shaders/bit_margin.glsl)
CUDA `bitMarginCollisionCheck` ANDs v1 bytes with a 64-bit sliding window of v2 (4 bytes before, 4 bytes from the current byte on) in 2 * margin + 1 shifts. Written per bit this is, for every bit p of v1 (`sv_offset` is 0 in every caller):
`collided(p) = v1[p] && any v2'[q] with p - margin <= q <= p + min(margin, 31 - (p % 8))`, v2' = v2 without bits 0..3.
The upper bound is the end of the 64-bit buffer and only matters for margins above 24. Two quirks of CUDA are **kept on purpose** and pinned by a test:
- The bits 0..3 of **v1** are not masked: with a window they collide with the swept volume ids 4 .. 3 + margin of v2 (a voxel that already carries `eBVM_COLLISION` can therefore collide with an id near 4).
- `collideWithBitcheck` with margin 0 compares all 256 bits (FREE / OCCUPIED count), with margin > 0 the low four bits of the other list are ignored.
The shader is **not** a copy of the CUDA buffer arithmetic, so the tests hold a literal host port of `bitMarginCollisionCheck` and `performLeftShift` (byte arrays, `uint64_t` buffer) as the reference.

## Tests (new files `tests/vulkan/test_clone_dilate_match.cpp`, `test_bit_shift_window.cpp`)
Legacy scenarios with their expectation values: `voxelmap_cloning`, `voxellist_cloning`, `voxellist_equals_function`, `bitvoxellist_findMatching_omit` (500 x 500 x 200, side 0.01, 90 matches), `voxelmap_closing` (dilated box 8..12, closed box 9..11, lonely erosion removes everything), `bitvector_bitshift` (shifts 3 and 13), `collision_bitshift` (window 20, ids 15 .. 73), `bitvoxelmap_bitshift`, `bitvoxellist_bitshift_collision`. On top of that brute-force references written independently of the code (dilation cover counts, erosion for 10 erode thresholds x 7 occupied thresholds on a 7 x 5 x 9 map, shifts 0 .. 56, windows 0 .. 32, margins 0 .. 32 on lists).
The `offset` test of `testing_voxelmap.cu` (it only checks the helper `getVoxelIndexSigned`, a signed *linear* index) was ported afterwards as `voxel_index_signed(dimensions, offset)` in `VoxelIndex.h` (64 bit instead of CUDA's `int32_t`; the Vulkan collisions shift per axis and do not use it, because the sum wraps at the map border, K40): `tests/vulkan/test_voxel_index.cpp` has the five legacy values (-30, 256, -749, -267, 689), the property for every voxel and offset of a small map, the border wrap and values beyond 32 bit. (4 mutants of `voxel_index_signed`: z offset without dim_y, y offset with dim_z, x taken unsigned, 32 bit arithmetic: all killed, `specs/voxel_index_height_map.json`; full `ctest` after this port and the height map: 454 cases listed, 447 run, all pass.) `collideCountingPerMeaning` was added afterwards too, with the legacy swept volume string `(14|1) (15|8) ... (22|1)` and 108 collisions.

## Mutation testing
Runner `tools/mutation/mutate_spec.py` (JSON specs in `tools/mutation/specs/`, logs in `tools/mutation/logs/`; usage in [tools/README.md](../../../tools/README.md)). 27 mutations, **all killed**:
| Spec | Mutations (all killed) |
|---|---|
| `clone_dilate_match.json` (7) | dilation offsets only upwards, bit map clone copies half, matching scans the wrong flags, `equals` ignores the payload, list clone copies one payload word per entry, prob. dilated insert forgets the outside count, `matching_other` taken from this list |
| `erode_closing.json` (6) | `<=` instead of `<` in the keep table, `floor` instead of `ceil` for the occupied threshold, centre counted as its own neighbour, closed insert without erosion, y index uses `dim_x`, kept voxels not written to `dest` |
| `counting_per_meaning.json` (4) | meanings folded at 128, total not counted, entries of the other list taken, last meaning (255) not counted (the first run left this one alive, the test was extended) |
| `bit_shift_window.json` (10) | upper window bound ignores the buffer end, v2 low bits not masked, window one too narrow, shift keeps the low four bits, shift carries 31 instead of 32 bits, list margin 0 takes the window path, plain path for window 1, shift limit 57, window not passed to the shader, list shift skips the last entry |
The first run of `clone_dilate_match.json` aborted because one anchor no longer matched (a runner bug, fixed: a missing anchor is now reported and the mutant skipped); it was repeated in full.

## Verification of the whole suite (2026-12-09, GTX 1060, Debug, validation layer on)
38 new test cases (`test_clone_dilate_match` 27, `test_bit_shift_window` 11), all pass. Full `ctest` in `build/vulkan`: 432 cases, 422 run, 418 pass. The 4 failures (octree load balancer) already failed before these changes; they were fixed afterwards (K46: missing `coherent` on the balancer stack buffer, see [known_issues.md](../known_issues.md)); the full run after the fix: 443 cases, 436 run, all pass.

## CUDA parity (2026-12-09, GTX 1060, CUDA 12.8, Release sm_61)
Measured with the method of [Analysis/2026-11-03_cuda_parity.md](../../Analysis/2026-11-03_cuda_parity.md): `tests/cuda_parity/cuda_ops_dump.cu` runs the CUDA library, `golden/ops_cuda.txt` holds its output, the tests `VulkanTest.CudaParity*` in `tests/vulkan/test_cuda_parity_ops.cpp` compare line by line. Details, inputs and the evidence: [Analysis/2026-12-09_cuda_parity_ops.md](../../Analysis/2026-12-09_cuda_parity_ops.md).

| Function | Parity | Test |
|---|---|---|
| `BitVoxelMap::shift_left_sweptvolume_ids` | **Parity** (shifts 0 .. 56, and 57 / 64: both refuse and change nothing) | `CudaParityBitShift` |
| `BitVoxelMap::collide_with_types` with window | **Parity** (windows 0 - 5, 8, 20, 31, 32; two data sets, one with bit distances 0, 1, 2, 32) | `CudaParityWindowedTypeCollision` |
| `ProbVoxelMap::erode_into`, `erode_lonely_into` | **Parity with the fixed CUDA** (K47: the unmodified CUDA swapped the thresholds; reproduced by Vulkan with crossed thresholds) | `CudaParityProbMapErosion`, `...ErosionUnfixedCuda` |
| `ProbVoxelMap::insert_closed_coordinate_list` | **Parity with the fixed CUDA** (K47, same) | `CudaParityProbMapClosing`, `...ClosingUnfixedCuda` |
| `ProbVoxelMap::insert_dilated_coordinate_list` | **Parity**, except two inputs with heavily overlapping neighbourhoods: CUDA is non-deterministic there (plain read-modify-write, no atomics), Vulkan is deterministic; those two lines are `UNSTABLE` in the golden file | `CudaParityProbMapDilation` |
| `BitVoxelList::equals`, `clone` | **Parity** | `CudaParityListEquals` |
| `find_matching_voxels`, `collide_counting_per_meaning`, `collide_with_bitcheck` (bit x bit lists) | **Parity** (bitcheck with margins 0, 1, 2, 5, 8 on two lists whose meanings are 0 .. 9 bits apart) | `CudaParityListMatchingCountingBitcheck` |
| `BitVoxelList::shift_left_sweptvolume_ids` | **Parity** | `CudaParityListShift` |
| `voxel_index_signed` | **Parity** (78 offsets) | `CudaParityVoxelIndexSigned` |

Not compared with CUDA (still "Tested, not Parity"): bit map `clone` and `ProbVoxelMap::clone`, `DistanceVoxelMap::clone`, the counting-list variants of matching / bitcheck. (`HeightMapLoader` was compared on 2026-12-10, [analysis](../../Analysis/2026-12-10_cuda_parity_octree_height.md).)

## Known limits
- The dilation expands on the host: the cost grows with 27 x the number of centres (chunked, so memory stays bounded).
- `equals` downloads both lists.
- Bit shift and windowed collision were checked on the GTX 1060 only (the Intel UHD machine was not used for this slice); CUDA parity: see above (one CUDA GPU, GTX 1060).
