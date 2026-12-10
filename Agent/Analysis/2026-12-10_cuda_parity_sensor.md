# CUDA parity of the probabilistic octree and of the sensor insert with free space

- **Date:** 2026-12-10
- **Question:** Does the Vulkan probabilistic octree give the same nodes, values and collision counts as `GvlNTreeProb`, and does `insert_point_cloud_with_free_space` give the same tree as `insertPointCloudWithFreespaceCalculation` (both tree kinds)? Follow-up of [2026-12-10_cuda_parity_octree_height.md](2026-12-10_cuda_parity_octree_height.md) (user: "ja, probabilistischen Octree mit Sensor-Insert vergleichen").
- **Scope / non-goals:** point cloud paths only. Not covered: Kinect depth images, `rebuild`, `resolution_level` > 0, extraction with `min_level` > 0 for these scenarios, distance maps.
- **Status:** final

## Method
As in the pages before: shared plain C++ inputs, a CUDA program that prints one line per call, golden files, a Vulkan test that compares line by line. New: `find` of all voxels of a 48^3 box after every step (stop level, status byte, occupancy), so the node contents are compared and not only the extracted cubes.

| File | What |
|---|---|
| [parity_sensor_inputs.h](../../tests/cuda_parity/parity_sensor_inputs.h) | 8 sensor cases (1 ray, 5 rays, repeated points, 200 rays, free-space grid 4x, both grids 2x, two poses into one tree, 6 coarse rays (4x) over a fine tree) with 10 steps, and the line format |
| [cuda_sensor_dump.cu](../../tests/cuda_parity/cuda_sensor_dump.cu) | the CUDA program, 89 lines |
| [golden/sensor_cuda.txt](../../tests/cuda_parity/golden/sensor_cuda.txt) | the CUDA library with the K48 fix |
| [golden/sensor_cuda_serial.txt](../../tests/cuda_parity/golden/sensor_cuda_serial.txt) | the same with [serial_ray_cast.patch](../../tests/cuda_parity/serial_ray_cast.patch) (one ray at a time, 2000 per launch to stay below the Windows watchdog; reference only) |
| [golden/sensor_large_cuda.txt](../../tests/cuda_parity/golden/sensor_large_cuda.txt) | `cuda_sensor_dump large`: 357914 rays in one insert, both tree kinds, K48 and K49 fixed (findings 7, 8) |
| [golden/sensor_large_cuda_serial.txt](../../tests/cuda_parity/golden/sensor_large_cuda_serial.txt) | the same with the serial patch |
| [golden/sensor_cuda_unfixed_copy.txt](../../tests/cuda_parity/golden/sensor_cuda_unfixed_copy.txt) | the CUDA library before the K48 fix (evidence; recorded before the last case was added, 77 lines) |
| [test_cuda_parity_sensor.cpp](../../tests/vulkan/test_cuda_parity_sensor.cpp) | 5 Vulkan tests |

CUDA build: user-directory toolkit, sm_61, Release ([build_system.md](../knowledge_base/architecture/build_system.md)); GTX 1060. World points are voxel centres, rotations are quarter turns, so rounding plays no role. The Vulkan sensor model is `{0, 100}` (CUDA `INITIAL_OCCUPIED_PROBABILITY`, `OCCUPIED_UPDATE_PROBABILITY`).

## Evidence (all **measured**)
1. **Probabilistic tree, plain inserts and lookups** (4 stages, both kinds): equal, including all status bytes and occupancy values.
2. **Probabilistic tree collisions** (13 lines: bit map, probabilistic map, bit list at 4 offsets, tree x tree): equal counts.
3. **Unmodified CUDA sensor insert:** no object voxel in any of the 8 sensor steps recorded (0 occupied cubes, both kinds). With a debug print: host `update = 100`, in the kernel `update = 0`, every object voxel gets occupancy 0.
4. **With the K48 fix**, 8 runs: all extracted cubes and all stop levels and status bytes (without STATIC / DYNAMIC) equal Vulkan for both kinds. In the probabilistic tree 7 lookup lines have occupancy values that differ between CUDA runs, and 2 more (5 rays, 2 rays) are stable but hold fewer free hits than Vulkan.
5. **With the serial ray cast patch** all 89 lines equal Vulkan, every occupancy value included, and no line varies between 8 runs. The patched and the unpatched build differ in those 9 lines and only in occupancy values.

## Findings
1. **K48 (CUDA bug, fixed):** `NTree::Sensor`'s copy constructor copied `pose`, `data_width`, `data_height` only. The sensor model was lost on the way to the device, so `insertPointCloudWithFreespaceCalculation` inserted free space but **no obstacle**. In the code since the first upstream release (2014). Fixed in `Sensor.h` (all members are copied).
2. **No difference in the geometry** (which voxels become free or occupied, how free space is packed into cubes, the order free space before objects, the object occupancy rule). This confirms the reading of the sources behind S6f.
3. **Free values:** CUDA adds them without atomics on purpose (comment at `handleRayHit`), so hits are lost where rays cross, mostly at the sensor voxel (5 rays: CUDA -20, Vulkan -50). Vulkan counts exactly; that is the documented deliberate difference, and the serial run shows it is the only one in the values.
4. **STATIC / DYNAMIC bits (difference, not changed):** CUDA gives the root of a new or cleared tree both bits (`NTree.hpp`), Vulkan's empty tree has neither. Nodes that never received another value differ in exactly these two bits. They do not affect occupancy, collisions or the extraction by "occupied"; a status selection in `extract` that tests them would see the difference.
5. **First insert:** CUDA fills an empty `GvlNTree` with `build` (STATIC), Vulkan always inserts (DYNAMIC), as documented in [vulkan_octree_facade.md](../knowledge_base/architecture/vulkan_octree_facade.md). The test of scenario 11a builds the first set to compare the status bytes.
6. With many coarse rays (150 at 4x into a filled tree) even the cube structure of CUDA's tree varied between runs: lost hits change which 8 cells are equal and therefore what is packed. The recorded case uses 6 rays.
7. **K49 (CUDA bug, reproduced and fixed 2026-12-10):** `kernel_rayInsert` kept `from` across the grid-stride loop, so a thread's second ray ended at its first voxel instead of at the sensor. Reached with more **rays** (distinct measured voxels at the free-space grid) in one insert than threads, 2688 x 128 = 344064; one Kinect frame (at most 307200 points) stays below.
   - Reproduction (**measured**): a solid 71^3 block plus three far points whose way to the sensor no other ray crosses, deterministic tree. Before the fix all 9 probed voxels on those ways are UNKNOWN (3 runs, identical) and Vulkan has them FREE; the occupied cubes were equal.
   - After the fix: probes and all extracted cubes of the deterministic tree equal Vulkan (8 runs); the 89 lines of the small cases are unchanged (one run, unstable occupancy values left out).
   - `serial_ray_cast.patch` lost its kernel hunk (the fix replaces it) and casts in portions now. Rebuilt: it reproduces the 89 lines of `sensor_cuda_serial.txt` exactly.
8. **Large cloud, probabilistic tree (measured):**
   - Serial CUDA (8 runs, identical) equals Vulkan in every line: probes, all 173818 cubes, and a lattice of every third voxel with all values.
   - CUDA as shipped (8 runs): which voxels are known is stable and equal. Values and cubes differ in every run (274765 cubes in one run). Of 13824 lattice voxels of the block, Vulkan has 13273 occupied, CUDA about 11700.
   - Why fewer, not more: an object voxel inside a packed free cube gets a new leaf with 100, on an existing free leaf 100 is **added** to the free value. Lost hits leave neighbours unequal, so CUDA packs less and more obstacles keep their free history (the rule shows in the small cases too: all 200 obstacles are 100 with a 4x free grid, 70 .. 90 with a 1x grid). Both libraries have this rule; as shipped, CUDA's result for such a voxel depends on the thread timing.

## Mutation check
`tools/mutation/specs/sensor_parity.json` (16 mutants of the Vulkan sensor pipeline) against the sensor parity tests of this page **alone**.
- First run 13 killed. S10 (free space inserted hard) and S11 (objects inserted soft) were an input gap: soft and hard differ only when a coarse cube meets finer structure. Closed with the case `fine_then_coarse`; the three survivors were rerun: **S10 and S11 killed, 15 of 16**.
- Alive: S9 (no packing). No difference visible in extraction or lookups (**inferred**: propagation merges 8 equal children anyway). S8 (packing without the equality check) is killed.

## What was NOT verified
- Kinect depth image input, `rebuild`, collisions below the full resolution, sensor origins at the border of the grid, negative coordinates (CUDA casts them without a check, Vulkan drops them).
- The occupancy values against CUDA **as shipped** differ by design (finding 3); equality of the values is shown against the patched, serial CUDA build.
- The large cloud is compared by probes, cubes and a lattice of every third voxel per axis, not voxel by voxel; it was not part of the mutation check.
- One CUDA GPU (sm_61).

## Recommendation / decision needed
None needed for the comparison. Open choice: whether Vulkan's empty tree should carry the STATIC / DYNAMIC bits like CUDA's.

## Promoted knowledge
[known_issues.md](../knowledge_base/known_issues.md) (K48, K49), [vulkan_octree_sensor.md](../knowledge_base/architecture/vulkan_octree_sensor.md), [current_state.md](../project_state/current_state.md).
