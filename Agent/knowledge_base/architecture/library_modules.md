# Library Modules (master @ dd47249)

Root `CMakeLists.txt` (project `GPU_VOXEL_TL`, languages `CXX CUDA`) → `packages/CMakeLists.txt` → `gpu_voxels` (the vendored `icl_core` was removed on 2026-12-17).
Library code is under `packages/gpu_voxels/gpu_voxels/<module>/{include/gpu_voxels/<module>,src}`.

## Built on master (inferred from `add_subdirectory` in `packages/gpu_voxels/CMakeLists.txt`)
| Target | Lang | Role | Links (PUBLIC) |
|---|---|---|---|
| `gpu_voxels_logging` | CXX | stream logging macros per module on spdlog (`logging.h`, `perf_mon.h`; CUDA modules only; built with `GVL_BACKEND_CUDA`; the Vulkan backend logs with `GVL_LOG_*` from `vulkan/Log.h`) | — |
| `gpu_voxels_helpers` | CXX CUDA | Math/vector types (Eigen-based), `BitVector`, `PointCloud`, `MetaPointCloud`, file readers (binvox/xyz/pcd), Kinect (OpenNI2), geometry generation, CUDA error handling | icl_core*, logging |
| `gpu_voxels_primitive_array` | CXX CUDA | `PrimitiveArray` (spheres/cubes for visualization) | logging, helpers |
| `gpu_voxels_core` | CXX | `GpuVoxelsMap` abstract base, `ManagedMap`, constants | helpers, primitive_array, logging |
| `gpu_voxels_voxel` | CXX CUDA | Voxel types + colliders: `BitVoxel`, `ProbabilisticVoxel`, `DistanceVoxel`, `CountingVoxel`, `DefaultCollider`, `SVCollider` | helpers, core |
| `gpu_voxels_voxelmap` | CXX CUDA | Dense 3D maps: `BitVoxelMap`, `ProbVoxelMap`, `DistanceVoxelMap` (PBA), `TemplateVoxelMap`, kernels; **since 2026-12-18 also the sources and headers of the voxel lists** (one library, K5) | helpers, core, voxel |
| `gpu_voxels_voxellist` | INTERFACE | Sparse lists: `BitVoxelList`, `CountingVoxelList`, `TemplateVoxelList` - the sources live in `gpu_voxels_voxelmap`; this target only links it, so existing `target_link_libraries` lines keep working | voxelmap |
| `gpu_voxels_octree` | CXX CUDA | `NTree`/`GvlNTree` octree, sensor model, load balancer | voxel, dh_robot, core, **voxelmap, voxellist** (one way: maps and lists do not need the octree) |
| `gpu_voxels_dh_robot` | CXX CUDA | `KinematicChain/Link` (DH-parameter robots) + `robot_interface.h` | helpers |
| `gpu_voxels_distance_map_converter` | CXX CUDA | `DistanceMapConverter` (helpers_highlevel) | voxelmap, voxellist, voxel, core, helpers |
| `gpu_voxels` | CXX | `GpuVoxels` façade (`GpuVoxels.cu`) | all of the above |

**Circular link dependency (K5), resolved 2026-12-18:** voxelmap and voxellist need each other's code (maps merge and collide with lists, lists collide with maps), so they are one library now, `gpu_voxels_voxellist` is an alias target. The list code needed `octree/Morton.h` for `OctreeVoxelID` and `morton_code60`: `Morton.h`, `DataTypes.h` and `CommonValues.h` moved to `gpu_voxels/helpers/` (the old paths under `octree/` forward to them). The graph is acyclic: logging, helpers, core, voxel, voxelmap+voxellist, octree.

## Added 2026-10-22 (uncommitted)
`gpu_voxels_vulkan` (`gpu_voxels/vulkan`, CXX only, `GVL_BACKEND_VULKAN`): Vulkan compute runtime - see [vulkan_runtime.md](vulkan_runtime.md). Not linked by any CUDA module.

## NOT built on master
| Item | State | Evidence |
|---|---|---|
| `vis_interface` (`gpu_voxels_vis_interface`) | `add_subdirectory` commented out; commit `dedcdeb` removed link references. `GpuVoxels.cu` only includes the `Vis*` headers under `#ifdef GPUVOXEL_VISUALIZE`, which master never defines ⇒ visualization is compiled out | `packages/gpu_voxels/CMakeLists.txt`, `GpuVoxels.cu:28` |
| `gpu_visualization` (OpenGL viewer) | Not in `packages/CMakeLists.txt`; its CMake uses `ICMAKER_*` macros that no longer exist | `packages/gpu_visualization/CMakeLists.txt` |
| `packages/examples/*` (≈25 programs incl. `RobotVsEnvironmentHollie.cpp`, the older Hollie variant of `RobotVsEnvironment`, plus `swept_fitter`) | Same ICMAKER problem; not wired in | `packages/examples/CMakeLists.txt` |
| URDF robot (`gpu_voxels_urdf_robot`) | wrapped in `if(OFF)` | `robot/CMakeLists.txt` |
| Unit tests (`gpu_voxels/test`, `voxelmap/tests`, `octree/test`) | Present (`*.cu` + fixtures) but use ICMAKER; `add_subdirectory(tests)` commented out. Root sets `BUILD_TESTS ON` but nothing consumes it | CMake files |
| `doc/` (Doxygen), `gvl_ompl_planning/`, `example_how_to_link/` | Standalone; `doc/CMakeLists.txt` uses ICMAKER | — |

Consequence: **master compiles only the library**; the viewer, examples and tests are not buildable without porting their CMake. Whether `master` builds at all could not be verified here (no CUDA).

## `icl_core` (removed 2026-12-17)
The vendored FZI libraries (`icl_core`, `icl_core_config`, `icl_core_logging`, `icl_core_performance_monitor`, `icl_core_testsuite`, ~12 k lines) were replaced: logging by `gpu_voxels/logging/logging.h` on spdlog, the performance monitor by empty macros, config / test suites by nothing (the library never used them). Why and how: [Analysis/2026-12-17_icl_core_replacement.md](../../Analysis/2026-12-17_icl_core_replacement.md). Git history keeps the old folder.

## Other top-level items
`changelog.txt` (history 2014 →), `gvl_ompl_planning/` (OMPL planner example), `example_how_to_link/` (CMake consumer demo).
