# CUDA parity of counting lists, map clones, coarse octree collisions and rebuild

- **Date:** 2026-12-10
- **Question:** Do the parts that were still "Tested, not Parity" behave like CUDA: `CountingVoxelList`, `clone` of the voxel maps, octree collisions above the voxel level and `rebuild`? (user: "Weiter")
- **Scope / non-goals:** see "What was NOT verified".
- **Status:** final

## Method
As in the pages before: shared plain C++ inputs, a CUDA program that prints one line per call, a golden file, a Vulkan test that compares line by line.

| Scenario | Inputs | CUDA program | Golden | Vulkan test |
|---|---|---|---|---|
| 13 counting list, map clones | [parity_counting_inputs.h](../../tests/cuda_parity/parity_counting_inputs.h) | [cuda_counting_dump.cu](../../tests/cuda_parity/cuda_counting_dump.cu) | [counting_cuda.txt](../../tests/cuda_parity/golden/counting_cuda.txt) | [test_cuda_parity_counting.cpp](../../tests/vulkan/test_cuda_parity_counting.cpp) |
| 14 coarse collisions, rebuild | [parity_rebuild_inputs.h](../../tests/cuda_parity/parity_rebuild_inputs.h) | [cuda_rebuild_dump.cu](../../tests/cuda_parity/cuda_rebuild_dump.cu) | [rebuild_cuda.txt](../../tests/cuda_parity/golden/rebuild_cuda.txt) | [test_cuda_parity_rebuild.cpp](../../tests/vulkan/test_cuda_parity_rebuild.cpp) |

CUDA build: user-directory toolkit, sm_61, Release ([build_system.md](../knowledge_base/architecture/build_system.md)); GTX 1060. The program of scenario 14 took between 7 and 45 minutes there (cause not investigated); `rebuild()` prints the device memory, so only the lines starting with `oct` are kept.

Scenario 14 calls `intersect_sparse` / `intersect_morton` with the level directly and, in separate lines, the public `collideWithResolution`; tree against tree uses the public call.

## Evidence (all **measured**)
1. Scenario 13: 52 lines, identical in 3 runs. Counting list (40 lines): inserts of points and coordinates (voxels hit 1 to 300 times, so the int8 count wraps), `remove_underpopulated` and `collideWith(bit list)` at 8 thresholds, `merge` with a counting and a bit list at 4 offsets, the subtractions (also with an offset, of an empty list and of an equal list), `clone` (also refused for other dimensions) and `equals` (also for lists that differ in one count only): ids, coordinates, counts and answers equal. Clones of the bit, probabilistic and distance map (12 lines): raw voxels equal, a map of other dimensions is refused by both.
2. Coarse collisions: both tree kinds, levels 0, 1, 2, 3, 5, 9, 13, against bit map (also with types), probabilistic map, bit list (also with types), Morton list and a second tree, maps and lists at the offsets (0,0,0) and (2,-1,3): counts, type bits and the **marked nodes** (extracted down to the level, because marks sit on inner nodes) equal.
3. Scenario 14: 434 lines, identical in 2 runs. Rebuild: both tree kinds; lookups of 48^3 voxels and the extractions (all, occupied, marked) before and after `rebuild`, and after a further insert; trees with marks of level 0 and level 3; trees with free space from the sensor insert (deterministic: `few_rays`, `cloud`, `fine_then_coarse`; probabilistic: `one_ray`): equal except finding 5 and the two status bits of finding 6.
4. The four tests pass on the GTX 1060 and on the Intel UHD 770.

## Findings
1. **No error found in Vulkan** in these inputs (confidence high for them; one CUDA GPU).
2. **K51 (CUDA, fixed):** `collideWithResolution` with a bit map, probabilistic map, bit list or Morton list ignored `resolution_level`: 19 collisions at every level, while the same query with the level passed on gives for the bit map 26 (level 1), 94 (2), 407 (3), 463 (5 and above). The level is passed on now; the public call equals the direct one and Vulkan on all seven levels.
3. **K52 (CUDA, fixed):** `subtract` of one counting list from another logged "colliding any VoxelList with a CountingVoxelList is no supported" and removed nothing (576 of 670 voxels remain now, as in Vulkan); `equals` did not compile for counting lists (`CountingVoxel` had no `operator==`). An offset is still rejected with an error, as for bit lists.
4. **Extraction and marks (deliberate difference, not written down before):** CUDA `extractCubes` removes the COLLISION bit of every node it visits, so a second extraction shows no marks. Vulkan `extract()` leaves the tree unchanged; `clear_collision_flags()` removes the marks. The test calls it after each extraction. A viewer on the Vulkan side therefore shows marks until somebody clears them.
5. **Rebuild and marks:** CUDA builds the subdivided nodes anew from the cubes below them, so marks of such nodes (a collision at level 3: 56 nodes) are gone after `rebuild`. Vulkan copies the nodes and keeps them. Marks of leaves and uniform nodes survive on both sides.
6. Already known: the lookups of sensor trees differ in `STATIC_MAP` / `DYNAMIC_MAP` only (CUDA's new tree carries them, Vulkan's does not).

## Mutation check
`tools/mutation/specs/counting_rebuild_parity.json`, run against the four tests of this page alone: 13 mutants (counting list, clone, coarse lookup, marks, rebuild copy), **13 killed**.

## What was NOT verified
- Counting list: `getCenterOfMass`, disk files, `extractCubes`, `insertMetaPointCloud`, offsets of `collideWith` (CUDA rejects them).
- Octree: the levels 4, 6 - 8, 10 - 12; counting of probes in unknown space (the CUDA API never asks for it); offsets that move probes across the 2^14 border (documented difference); `needsRebuild` and memory use (different node layouts).
- Only one CUDA GPU (sm_61).

## Recommendation / decision needed
None. K51 and K52 were fixed the same day on the user's request ("Beheben").

## Promoted knowledge
[known_issues.md](../knowledge_base/known_issues.md) (K51, K52), [vulkan_octree_collision.md](../knowledge_base/architecture/vulkan_octree_collision.md) (parity, deviations), [vulkan_voxel_lists.md](../knowledge_base/architecture/vulkan_voxel_lists.md) (parity), [current_state.md](../project_state/current_state.md).
