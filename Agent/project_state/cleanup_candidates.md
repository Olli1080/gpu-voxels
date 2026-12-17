# Cleanup Candidates (first round done 2026-11-05)

Noticed on 2026-10-22 in `C:\Code\2026-10-22_gpu-voxels`. Approve via [open_questions.md](open_questions.md) Q12 before acting; deletions go through git so they are recoverable.

| Path | Observation | Suggested action |
|---|---|---|
| ~~`packages/examples/RobotVsEnvironment - Kopie.cpp`~~ | **Done 2026-11-05:** not a duplicate (full diff read): an older variant with the Hollie arm from `.xyz` point clouds, three translation joints and the old `DHParameters` API; renamed to `RobotVsEnvironmentHollie.cpp`, still not built | kept |
| ~~`packages/gpu_voxels/CMakeLists_old.txt`~~ | **Done 2026-11-05:** deleted (no reference in any CMake or source) | deleted |
| ~~`overlay-ports/` (eigen3, cudnn), `vcpkg-configuration.json`~~ | **Done 2026-11-05:** deleted, see K6 and [build_system.md](../knowledge_base/architecture/build_system.md) | deleted |
| ~~`packages/icl_core/icl_core/tests` (`ts_icl_core`)~~ | **Done 2026-11-05:** deleted, no test case in it (K18) | deleted |
| ~~`Dependencies.conf` (x2), `packages/icl_core/package.xml`, `pom.xml`, `icl_core_config.pch`, `icl_core_logging.pch`~~ | **Done 2026-11-05:** deleted (remnants of ICMAKER / ROS / Maven; the `.pch` files were tracked although `.gitignore` ignores `*.pch`; nothing referenced any of them) | deleted |
| ICMAKER relics in module `CMakeLists.txt` (commented blocks, `if(OFF)` sections, `#ICMAKER_*`) | **Partly done 2026-12-17:** the 63 lines in the modules that the build includes were removed (`core`, `logging`, `voxelmap`, `voxellist`, `robot`, `primitive_array`, `icl_core`, `icl_core_logging`; Vulkan and CUDA build as before). **Kept on purpose:** the `if(OFF)` block in `helpers/CMakeLists.txt` (the only recipe for building `tfHelper` with ROS) and the CMake files of the directories that no `add_subdirectory` includes (`examples`, `octree/test`, `voxelmap/tests`, `gpu_visualization`, `gpu_voxels/test`, `swept_fitter`, ...): they are the template for examples that are not ported yet | remove a file together with the port of what it builds |
| `packages/gpu_voxels/gpu_voxels/helpers/include/gpu_voxels/helpers/tfHelper.h` (`Kinect.*` deleted 2026-11-05) | ROS-dependent helper, conditionally built | Decide with scope question Q6 |
| ~~Mojibake in `README.md`~~ | **Checked 2026-12-17:** gone (the README was rewritten for both backends; valid UTF-8, no damaged characters) | nothing to do |
| `.gitignore` (≈ 7 KB Visual Studio template) | **Done 2026-12-17:** the entry `packages/gpu_voxels/models/franka model/**` was removed (it matched nothing: the folder is `franka` and tracked); the rest of the template stays | rest left, low value |

Not in this repo but related: the leftovers in the archives (`test_octree_build_out_v*.txt`, `fix_leaks.py`, `.old` headers) — see [mistakes_to_avoid.md](../knowledge_base/vulkan_migration/mistakes_to_avoid.md) D2/D3. Do not copy them over.
