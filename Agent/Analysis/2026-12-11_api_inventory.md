# Inventory: public CUDA functions without a Vulkan counterpart (2026-12-11)

**Question:** which public functions of the CUDA library have no counterpart in `gpu_voxels_vulkan`? (The gap "link clouds cannot change their size or be added" was found by accident on 2026-12-10; this page looks for such gaps on purpose.)

**Method:** the public declarations of the CUDA headers (`voxelmap`, `voxellist`, `octree`, `helpers`, `helpers_highlevel`, `robot`, `core`) were read next to the Vulkan headers (`packages/gpu_voxels/gpu_voxels/vulkan/include`); names that looked missing were searched for in the Vulkan headers by `grep`. **This is a reading of declarations, not a test**: a function may exist under another name, and "missing" says nothing about whether the function is correct in CUDA. The façade (`GpuVoxels` members) was checked line by line earlier: [2026-11-02_s7_facade_checklist.md](2026-11-02_s7_facade_checklist.md); this page goes down to the classes. The list of not translated examples is taken from [vulkan_gpu_voxels_examples.md](../knowledge_base/architecture/vulkan_gpu_voxels_examples.md), not re-checked.

**Answer in one sentence:** the classes of the core (maps, lists, octree, kinematic chain, meta clouds, façade) are covered; what was missing were the **offset form of map x map collisions** and `collideWithTypes(list)` (both added on 2026-12-11, see rows 1 to 3), the **helpers** (sphere / cylinder generation, centre of mass, `DistanceMapConverter`) and **bit map erosion** (rows 4 to 8, all added on 2026-12-11), and everything of **URDF / ROS** (decision Q6: later).

## 1. Missing, and a candidate for work
Ordered by how likely a user of the library meets it. "Used by" = a CUDA example calls it.

| # | CUDA | Vulkan today | Used by | Size |
|---|---|---|---|---|
| 1 | **Voxel map x voxel map collisions with an offset**: `collideWith(map, threshold, offset)` for bit x bit, bit x prob, prob x bit, prob x prob | **done 2026-12-11**, equal to CUDA in all 150 lines of scenario 3 | `VoxelMapSandbox` (not translated) | done |
| 2 | ~~List x list with an offset~~ **not a gap (corrected 2026-12-11):** in CUDA `collideWith(list, .., offset)`, `collideWithBitcheck`, `collideCountingPerMeaning`, `findMatchingVoxels`, `subtract` and `subtractFromCountingVoxelList` log "Offset ... not supported" and return 0 / do nothing for an offset other than zero ([vulkan_voxel_lists.md](../knowledge_base/architecture/vulkan_voxel_lists.md) said so since S4; this page missed it). Vulkan has none of the offset parameters, which matches | | | none |
| 3 | **`BitVoxelList::collideWithTypes(list)`** (list x list, types in collision) | **done 2026-12-11** (`collide_with_types(list)`), equal to CUDA in 9 lines | | done |
| 4 | **`getCenterOfMass()`** (+ bounding box form) of bit / prob maps and lists | **done 2026-12-11** (`center_of_mass`, `std::optional`), equal to CUDA bit for bit | | done |
| 5 | **`BitVoxelMap::clearBit(index)`, `clearBits(BitVector)`** | **done 2026-12-11** (`clear_bit`, `clear_bits`), equal to CUDA | | done |
| 6 | **Erosion / closing of a bit map**: `erodeInto`, `erodeLonelyInto`, `insertClosedCoordinateList` | **done 2026-12-11** (`erode_into`, `erode_lonely_into`, `insert_closed_coordinate_list`; no `occupied_threshold`: `BitVoxel::isOccupied` ignores it), equal to CUDA | | done |
| 7 | **`GeometryGeneration`**: sphere, cylinder, boxes, oriented box, equidistant points, checkerboard | **done 2026-12-11** ([page](../knowledge_base/architecture/vulkan_geometry_generation.md)), equal to CUDA after K57 (the CUDA cylinder was a sphere) was fixed | `GeometryGeneration`, `RaycastingSensorExample` | done |
| 8 | **`DistanceMapConverter::extract_given_distances`** | **done 2026-12-11** (`distance_map_converter::extract_given_distances`), equal to CUDA | | done |
| 9 | **Distance map**: `jumpFlood3D`, `differences3D`, `init_floodfill`, `fill_pba_uninit`, `getDistances` with device indices, `collideWithTypes` | **`jumpFlood3D` and `differences3D` done 2026-12-17** (`jump_flood`, `differences`; equal to CUDA, [page](2026-12-17_cuda_parity_jump_flood.md)); `init_floodfill` is an orphan (no caller) and was not ported, `fill_pba_uninit` is `clear_map`; `getDistances` exists as `distances(indices)`; `collideWithTypes` of the distance map is not offered (`isOccupied` is always true in CUDA) | `DistanceVoxelTest` (the calls are commented out) | done (rest: nothing to port) |
| 10 | **`PointCloud` host operations**: `scale`, `scaleSelf`, `transform` of a plain cloud | **done 2026-12-17** (`transform_points`, `scale_points`, also in place; [page](2026-12-17_cuda_parity_cloud.md)), equal to CUDA bit for bit | | done |
| 11 | **`MetaPointCloud` copy, names, `addClouds`, constructor from files** | **done 2026-12-17** (`clone`, `equals`, `cloud_name`, `cloud_number`, `has_cloud`, `update_cloud(name, ..)`, `add_cloud(.., name)`, `add_clouds`, `from_files`; equal to CUDA, K58 fixed there; unknown names throw, `equals` also compares the sub cloud sizes) | | done |
| 12 | **Octree**: `collideWithBitcheck(other, margin, offset)`; `merge`; `insertVoxelData(device voxels)`; Morton voxel lists | **read 2026-12-17: nothing to port.** In CUDA `GvlNTree::collideWithBitcheck` and both `merge` forms only log "operation not yet supported" and return `SIZE_MAX` / `false` (`GvlNTree.hpp` 350 - 435); `insertVoxelData` is the internal path of `insertPointCloud` / `insertCoordinateList` / `insertMetaPointCloud`, which Vulkan has (`Octree::insert_*`); the Morton list is covered by `collide_with_ids` and the octree collisions | | none (stubs in CUDA) |
| 13 | **Counting list x map**, probabilistic list: not in CUDA either (legacy throws) | n/a | | none |
| 14 | **`voxelmap::extract_visual_voxels`** (the shell of a bit map: occupied voxels without six occupied face neighbours). **Missing from this page until 2026-12-18** (the user asked about "the part that extracts only the visible hull"); only the bit map instantiation works in CUDA | **done 2026-12-18** (`BitVoxelMap::extract_visual_voxels`), equal to CUDA in 25 cases on two GPUs after K60 was fixed in CUDA, [page](2026-12-18_cuda_parity_visible_voxels.md) | `RobotVsEnvironment` | done |

## 2. Missing, out of scope until the user asks (Q6)
| CUDA | Note |
|---|---|
| URDF robot: `Robot`, `RobotLink`, `RobotJoint`, `robot_to_gpu`, KDL pose / scale; `RobotInterface` (abstract base: the Vulkan chain is a concrete class, an interface is needed when the URDF robot arrives) | needs urdfdom and orocos-kdl via vcpkg; examples `URDF_Loader*`, `RobotVsEnvironment*` |
| ROS: `tfHelper` (`publish`, `lookup`), ROS listener examples, `DistanceROSDemo` | |
| Joint limits `getLowerJointLimits` / `getUpperJointLimits` | stubs in CUDA |
| `swept_fitter`, `tfInterface` | separate programs of `packages/examples` |

## 3. Different on purpose (no work)
- Everything with `thrust::device_vector` / `device_ptr` in a signature (`insertPointCloud(device_vector)`, `insertCoordinateList(device_vector)`, `gatherVoxelsByIndex`, `getDeviceData`): decision Q7; the Vulkan classes offer `voxel_buffer()` / `DeviceBuffer` and `std::span`.
- Custom collider functors (`collisionCheck(other, collider)`, `collisionCheckWithCollider`): C++ device functors cannot be ported; the fixed colliders of the examples exist (default, types, type mask, bit margin / window).
- Debug and viewer paths: `printVoxelMapData`, `screendump`, `print`, `extractCubes` for the CUDA visualiser (the in-process viewer replaces it), CUDA IPC handles, `m_mutex`.
- Octree internals: load balancer kernels, `intersect_*`, `propagate_bottom_up`, `serialize` (covered by `OctreeStorage`, `collide_with*`, `propagate`).
- Behaviour fixes recorded elsewhere: size mismatches throw instead of logging; `getConfiguration` etc. see [known_issues.md](../knowledge_base/known_issues.md).

## 4. Covered (no gap found)
`BitVoxelMap` / `ProbVoxelMap` / `DistanceVoxelMap`: insert (points, coordinates, meta clouds with one meaning or one per cloud), dilation, clone, clear, clear meaning, sensor data, self collision, windowed type collision, shift of swept volume ids, merge of lists, merge of occupied voxels, distances (exact, parallel banding), disk format. Bit and counting lists: insert, subtract, merge, extraction, collisions with maps (offset, thresholds, masks), bit check, counting per meaning, find matching, shift, remove underpopulated, equals, clone, disk format. Octree (both kinds): build, find, extract, collisions (maps, lists, ids, trees, levels, unknown cells, flags), dynamic insert / propagate / rebuild, sensor insert with free space, storage. `MetaPointCloud`, `KinematicChain` (both conventions), the façade (37 members, [checklist](2026-11-02_s7_facade_checklist.md)), file readers, height map, depth image, primitive arrays, viewer.

## 5. Recommendation
Rows 1, 3 to 11 and 14 are done (2026-12-11, 2026-12-17 and 2026-12-18; the parity page of rows 4 to 8: [2026-12-11_cuda_parity_small.md](2026-12-11_cuda_parity_small.md)). Row 2 was a mistake of the first version of this page and is struck through. Nothing is left in this list: row 9 is done (2026-12-17), row 12 is not a gap (stubs in CUDA), row 14 was added after the user pointed at the missing function (the first version of this page overlooked `extract_visual_voxels`; the reading of declarations can miss functions that exist only in the fork's own code). URDF (section 2) is the largest missing feature but needs the user's go-ahead and two new dependencies. Nothing was changed for this page.
