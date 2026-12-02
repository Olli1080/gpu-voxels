# Back on the Intel UHD: test run of the finished version, and the unstable ray cast test (K45)

- **Date:** 2026-11-06 / 2026-11-07
- **Question:** does the finished version (built and tested on the RTX 4090 machine) build and pass on the Intel UHD again, and why does `VulkanTest.OctreeRayCastMatchesWalk` fail now and then there?
- **Scope / non-goals:** Vulkan backend only, Debug, validation layer on (unless stated). No CUDA, no timings of the older checkpoint tables (not repeated). No change to library code or tests: every experiment below was reverted.
- **Status:** the cause of the flake is **not found** (see K45 in [known_issues.md](../knowledge_base/known_issues.md)); follow-up 2026-12-02: driver 2145 still fails, reproduced without our code (`tests/vulkan/k45_repro`), grows with the buffer size, L3 write-back of Gen9 suspected (not proven)

## Method
Machine: Intel Core i5-10210U, Intel UHD Graphics (integrated), driver 31.0.101.2141 (the newest for 6th-10th gen, April 6 2026), Vulkan device API 1.3, Windows 11 Home 10.0.26200, Vulkan SDK 1.4.363.0. Branch `vulkan-migration`, head `e8077dc`.
```
cmake -S . -B build/verify-vk -DGVL_BACKEND_CUDA=OFF -DGVL_BACKEND_VULKAN=ON -DBUILD_TESTS=ON     (reconfigure of the existing tree)
cmake --build build/verify-vk --config Debug --parallel
ctest --test-dir build/verify-vk -C Debug --timeout 900
```
Logs (git-ignored): `build/verify-vk-build.log`, `build/verify-vk-ctest.log`.

## Evidence
1. **measured** Reconfigure 4250 s (vcpkg rebuilt PCL and its dependencies because `vcpkg.json` changed since the last configure here). Build: no errors.
2. **measured** ctest: 456 tests listed, 449 run, 7 disabled (4 device-address fault experiments, `PrintDeviceAddressFormat`, `LongRayAgainstTheWatchdog`, `OctreeDynamicTimings`), **448 passed, 1 failed**, 2130 s. The older numbers in [machine_change_14900k.md](../project_state/machine_change_14900k.md) (218 listed) are from before the later slices.
3. **measured** The one failure, `VulkanTest.OctreeRayCastMatchesWalk` (`tests/vulkan/test_octree_sensor.cpp`): one cell of the ray count map has one ray too few, e.g. `cell 77189 has 5 rays, the reference 6`. Alone it passed, repeated it failed 2 of 5; with the validation layer switched off it failed 3 of 8.
4. **measured** The test has a fixed seed (21): the inputs are identical in every run, the GPU result varies.

Measurements on the flake (temporary test code, 3000 one-ray dispatches per call, long rays, wrong calls per number of calls):

| Setup | Wrong calls |
|---|---|
| 3000 submissions, fence wait after each (the test with chunk size 0) | 3-8 of 100 (varies with machine load) |
| same, command pool / descriptor set created once | 3 of 100 |
| 3000 submissions back to back, one wait at the end | 3 of 100 |
| same, full `AllCommands` memory barrier at the start and the end of every command buffer | 9 of 200 |
| all 3000 dispatches in ONE command buffer (with and without a barrier between them) | 0 of 200 |
| short rays onto few hot cache lines (map 0.5 MB or less), 1 ray per submission | 0 of 150 calls (125 000 submissions) |
| the real test, validation layer off | 3 of 8 runs |

Shape of a deviation: 2-34 cells per call, +1 and -1 mixed, almost all in one 64-byte line (7 of 8 cells in one line in the example that was printed); never a whole lost or duplicated ray, and the extra counts lie on no single ray's walk.

## Findings
1. Not the shader or `atomicAdd` (one lane is active per dispatch; 3000 dispatches in one submission never failed). **High.**
2. Not object churn, not the host wait, not a missing barrier, not the validation layer. **High** (the barrier test needed 200 calls: with a rate of 3-5 % the first test of 40 calls could not decide).
3. It needs many submissions together with long, scattered atomic traffic on a multi-MB buffer. The only explanation left is a cache write-back problem at the submission boundary of this GPU / driver. **Low** (not proven).
4. The default path (one submission per ray cast) was never seen failing. **Medium** (a few hundred calls).
5. Web search (Intel community, Mesa anv, Intel download pages): no report of this behaviour; the release notes of 31.0.101.2141 have no fixed / known issues section; 6th-10th gen is legacy (critical / security fixes only). A newer driver is not to be expected.

## What was NOT verified
Another GPU or driver (the comparison with the RTX 4090 is not wanted for now), the sync validation layer (blind on this driver, K20), shader parameters from a buffer instead of push constants, a plain `+=` instead of `atomicAdd` (planned, dropped because the rate needs very many calls), whether other kernels with many submissions show the same effect.

## Recommendation / decision needed
Keep the number of submissions low (the default does); read a failure of this one test as K45, not as a regression of the ray cast. The tests with chunk sizes 0 and 1000 stay as they are because they are what exposes the effect. No open question for the user.

## Promoted knowledge
[known_issues.md](../knowledge_base/known_issues.md) K45.

## Follow-up 2026-12-02: newer driver 31.0.101.2145
The user installed driver **31.0.101.2145** (driver date 2026-09-02, the installed one was 2141). Question: does the flake still occur?
- **Setup:** the build tree and the `vcpkg` submodule were not present on this checkout, so: `git submodule update --init vcpkg` (pointer unchanged, `d4c0a46cb8`), bootstrap, then `cmake -S . -B build/verify-vk -G "Visual Studio 18 2026" -A x64 -DCMAKE_TOOLCHAIN_FILE=.../vcpkg/scripts/buildsystems/vcpkg.cmake -DGVL_BACKEND_CUDA=OFF -DGVL_BACKEND_VULKAN=ON -DBUILD_TESTS=ON -DGVL_WITH_PCL=OFF -DGVL_VULKAN_VIEWER=OFF`. PCL and the GLFW viewer were left out on purpose: the first configure with PCL spent over an hour in vcpkg (Boost chain) and neither is used by the ray cast; the configure without them took 85 s. The PCL tests skip themselves; the ray cast code and shaders are unchanged.
- **Run:** `ctest --test-dir build/verify-vk -C Debug -R OctreeRayCastMatchesWalk --repeat until-fail:30 --timeout 900`, validation layer on, about 60 s per run.
- **measured** Runs 1-4 passed, **run 5 failed**: `random rays: cell 131255 has 9 rays, the reference 10` (`test_octree_sensor.cpp:358`), the same pattern (one ray too few in one cell) as under 2141. The loop stops at the first failure, so this is 1 failure in 5 runs; with so few runs it is not distinguishable from the earlier 2 of 5.
- **Result (1):** the newer driver does **not** fix K45. Finding 5 above stays (no fix to expect); the cause is still not found. Not repeated: the measurement table (it was taken under 2141).

## Follow-up 2026-12-02: root-cause search (driver 2145)
The user asked to look harder at our code and assumptions. Temporary diagnostics in `test_octree_sensor.cpp` (per-cell dump with 64-byte line and lane, comparison with the previous call's map, attribution of deviating cells to rays) and in `Octree.cpp` (experiments below). All reverted; saved as `build/k45-experiment-diagnostics.patch` (git-ignored). Same test command as above.
- **measured, corrects the 2026-11-07 shape:** deviations are not only +-1. Example failing call (chunk 0, n 3000, extent 60, 36013 submissions): 13 of 550800 cells differ, sum got 526053, ref 526032; two single cells -1 (`49 vs 50`, `38 vs 39`) and two whole lines of 8 cells too high (`3,2,3,4,3,3,4,1 vs 0,1,1,2,1,1,2,0`, then `2,4,2 vs 0,0,0`) in the same 4 KB page. The attribution found 75 rays touching deviating cells but none that explains the extra values. The wrong values equal nothing in the previous call's map.
- **measured, ruled out:** (a) a missing barrier between the last dispatch and the readback copy (a barrier added: still fails); (b) free and re-create of the counts buffer between calls (one grow-only counts buffer kept for the whole test: still fails); (c) the readback copy path: counts read twice by two independent copies, in a failing run (run 2 of 30) the two reads were identical, so the data are already wrong in the device buffer when read; (d) a partial or duplicated ray walk.
- **Conclusion:** within what was measured, nothing in our host code (buffer lifetime, barriers, readback, shader) explains it; the device memory itself holds wrong counts after many submissions with a large scattered atomic working set. This keeps the cache write-back / driver explanation but is still **not proven** (Low).
- **Aliasing check (measured):** no wrong line is a copy of another ref line. One failing call (300 rays, sum difference 0) showed one increment on the wrong cell: cell 110244 has 0 instead of 1, cell 413348 has 1 instead of 0, exactly 296 pages (1 212 416 bytes) apart at the same offset 2704 in the page. Only one such case was seen; most other failures change the sum.
- **Loop of the old test (measured):** 40 runs of `OctreeRayCastMatchesWalk`, 18 failed (45 %), under load from other GPU work; chunk 0 and chunk 1000 both fail. Of the failures, almost all have deviations larger than +-1, mostly with more counts than expected.

## Reproducer without gpu_voxels code (2026-12-02)
`tests/vulkan/k45_repro/k45_repro.cpp` + `k45_stress.comp`, target `k45_repro` (built with the tests, not a ctest case; the options are listed in the comment at the top of the source). Plain Vulkan, one invocation per dispatch walks a staircase ray (6-connected, wraps) through a grid and counts every cell; the CPU computes the same histogram. All numbers below: Intel UHD, driver 2145, Debug, 3000 rays per call, ray length 125-250, calls = repetitions.
| Setting | Wrong calls |
|---|---|
| fence wait after every dispatch, 128x128x35 (2.2 MB), GPU shared with another test | 10 of 300 |
| same, GPU idle (baseline) | 2 of 200 |
| `+=` instead of `atomicAdd` | 5 of 200 (run crossed a sleep, read with care) |
| all dispatches in one command buffer / with barriers between | 0 of 200 / 1 of 200 |
| fence + full barriers per command buffer | 1 of 200 |
| validation layer on | 2 of 200 |
| back to back submissions, one wait at the end (`batch`) | 8 of 200 |
Size sweep, `batch`: 0.31 MB 0/400, 0.55 MB 0/300 + 1/400, 0.69 MB 0/400, 0.85 MB 2/400, 1.1 MB 7/300, 2.2 MB 10/300 + 16/400, 4.4 MB 14/300, 8.8 MB 14/300. Memory type of the buffer (device local, host visible, host cached) makes no difference (16/400, 10/300, 6/300).
- **Reading:** the failure is not the atomic operation, not the synchronization between submissions, not the validation layer and not the memory type; it needs many submissions and grows with the size of the touched memory (graded, not a sharp edge). Counts of 0-16 failures per series are small: differences like 8 vs 10 mean nothing.

## What the vendor documents and sources say (read 2026-12-02)
- **Intel Gen9 whitepaper** (`The Compute Architecture of Intel Processor Graphics Gen9`, 5.5-5.7): atomics are fixed function logic in the slice working on "L3 cached global memory" (32 bit only); everything the data ports do goes through the L3 in 64-byte lines; L3 768 KB per slice (512 KB for application data); only memory typed "globally coherent" is coherent with the CPU. It says nothing about flushes at dispatch boundaries, about page tables or TLB, and lists no errata.
- **Linux kernel i915** (`drivers/gpu/drm/i915/gt/intel_workarounds.c`, kernel master of 2026-12-01; commit 5858668 of 2021-01-25): for every Gen9 (skl, bxt, kbl, glk, cfl) `GEN9_LNCF_NONIA_COHERENT_ATOMICS_ENABLE` (0xb008 bit 0), `GEN8_LQSQ_NONIA_COHERENT_ATOMICS_ENABLE` (0xb118 bit 22) and `EVICTION_PERF_FIX_ENABLE` are cleared, comment "Disable atomics in L3 to prevent unrecoverable hangs"; the same block has `WaContextSwitchWithConcurrentTLBInvalidate:skl,bxt,kbl,glk,cfl`. The commit text names GPU hangs, not wrong results.
- **Mesa anv** (`src/intel/vulkan`, commit 11bde404): a shader storage write in a barrier causes an HDC pipeline flush and an untyped data port cache flush (on Gen < 12 also a data cache flush); `end_command_buffer` adds the same flush at the end of every command buffer ("the kernel driver should insert flushes ... as well"); `ANV_DEVINFO_HAS_COHERENT_L3_CS` is false for everything before DG2.
- **Not available:** the Intel PRM (x.org / xorg.freedesktop.org) and Mesa gitlab pages refuse automated access (403 / bot wall); the Intel Gen9 API performance guide (TechPowerUp copy) too.
- **Meaning:** these facts fit an L3 write-back / eviction problem of Gen9 (the graded growth with buffer size above the 512 KB L3 data share fits too), but none of them is a statement about this wrong-count symptom; the Windows driver is closed. **Low** (not proven).

## What would fix it, if it is the L3 (not done)
Keep the default (one submission per ray cast; never seen failing). To make the multi-submission path safe on Gen9: split the counts map into slices of about 0.5 MB and count the rays per slice (cost: more passes), or count without atomics (each ray writes its visited cells, a second pass reduces). A different memory type does not help (measured). Not tried: queue priority (`VK_EXT_global_priority`), load from other processes on the GPU (does the rate rise with load? the loop under load failed 45 %, the idle baseline 1 %, but these are different tests), another GPU.
