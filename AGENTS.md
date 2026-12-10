# AGENTS.md — entry point for agents

**Project:** GPU-Voxels (fork by Oliver Zahn) — C++20 library for volumetric collision detection and
voxel maps on the GPU. Today it is **CUDA + Thrust**. The goal of this workspace is a migration to **Vulkan**.

**Read first:** [Agent/summary.md](Agent/summary.md) — index of everything agents need to know.

## Must-know
1. All agent knowledge lives in `Agent/`. Every folder there has a `summary.md` index; keep them current.
2. Rules you must follow: [Agent/agent_policies/summary.md](Agent/agent_policies/summary.md).
3. Two earlier Vulkan/SYCL migration attempts failed (`C:\Code\gpu-voxels`, `C:\Code\gpu-voxels__`).
   Read [Agent/knowledge_base/vulkan_migration/mistakes_to_avoid.md](Agent/knowledge_base/vulkan_migration/mistakes_to_avoid.md) **before** touching GPU code.
4. This workspace is `master` (CUDA, last upstream commit 2025-06-23). The two sibling folders are reference material only — do not build on their working trees.
5. **Which machine is this?** Check the GPU first (`Get-CimInstance Win32_VideoController`): the work moved to an i9-14900K / RTX 4090 machine on 2026-10-31 and **back to the i5-10210U / Intel UHD machine on 2026-11-06**, and on **2026-12-09 this checkout is on an i7-14700K with a GTX 1060 + Intel UHD 770, no nvcc** (K46 was found and fixed here; **CUDA 12.8 toolkit assembled without admin rights in `C:/Users/zahn/cuda-12.8.1`, builds and runs on the GTX 1060 (sm_61)**, [build route](Agent/knowledge_base/architecture/build_system.md); K47 found) (on the i5 machine: no NVIDIA GPU, no nvcc; results of that run: [Analysis/2026-11-07_uhd_return_ray_cast_flake.md](Agent/Analysis/2026-11-07_uhd_return_ray_cast_flake.md), unstable test K45). The 14900K machine (since 2026-10-31) has an **NVIDIA RTX 4090 and CUDA 12.8**, and the CUDA side builds and runs here ([build route](Agent/Analysis/2026-11-03_cuda_parity.md)); **never claim CUDA parity for anything that was not compared against a CUDA run**: compared so far: the five scenarios of that page (list x map collisions, list merges, map x map collisions, prob. map inserts, sensor data) **and, since 2026-12-09 on the GTX 1060, the functions of [Analysis/2026-12-09_cuda_parity_ops.md](Agent/Analysis/2026-12-09_cuda_parity_ops.md)** (bit map shift, windowed type collision, prob. map erosion / dilation / closing, list equals / clone / findMatching / countingPerMeaning / bitcheck / shift, `getVoxelIndexSigned`), **and since 2026-12-10 [the deterministic octree (extraction, collisions) and `HeightMapLoader`](Agent/Analysis/2026-12-10_cuda_parity_octree_height.md)**, **and [the probabilistic octree and the sensor insert with free space](Agent/Analysis/2026-12-10_cuda_parity_sensor.md)** (K48: CUDA inserted no obstacles, fixed; K49: free space missing above 344064 rays, fixed; free values only against a serial ray cast), **and [the distance map](Agent/Analysis/2026-12-10_cuda_parity_distance.md)** (equal after K50 was fixed in Vulkan and three errors of K26 in CUDA), **and [counting lists, map clones, coarse octree collisions and rebuild](Agent/Analysis/2026-12-10_cuda_parity_counting_rebuild.md)** (no Vulkan error; K51 / K52 fixed in CUDA); everything else is "Tested, not Parity". Vulkan SDK 1.4.363.0 (validation layer, glslang, dxc, slang) is installed. CUDA is to stay buildable for comparison; `C:\Code\REACH` is the reference for CMake/package conventions.
6. A checkbox in a plan is not evidence. "Done" means built + tested + no stubs; see [definition_of_done.md](Agent/agent_policies/definition_of_done.md).
7. Never delete or stub out functionality to make a build pass.
8. Branch `vulkan-migration` and local commits are allowed (user decision Q11, 2026-10-29); never push, open PRs or touch the `vcpkg` submodule pointer unless the user asks.
9. Keep documents ≤ 400 lines; split by aspect, update the indexes.
10. Open decisions for the user: [Agent/project_state/open_questions.md](Agent/project_state/open_questions.md).
11. Verification tooling (mutation runners, doc checker `python tools/check_docs.py`): [tools/README.md](tools/README.md), method in [Agent/knowledge_base/mutation_testing.md](Agent/knowledge_base/mutation_testing.md).
12. The move to the i9-14900K machine is done (2026-10-31): [Agent/project_state/machine_change_14900k.md](Agent/project_state/machine_change_14900k.md) (setup, what only exists on one machine) and [Agent/Analysis/2026-10-31_machine_baseline.md](Agent/Analysis/2026-10-31_machine_baseline.md) (baseline). Q5 (CUDA parity) was released by the user on 2026-11-03 ("ja und dann cuda").

## Current state
See [Agent/project_state/summary.md](Agent/project_state/summary.md).
