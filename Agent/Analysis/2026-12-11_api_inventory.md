# Inventory: public CUDA functions without a Vulkan counterpart (2026-12-11)

**Question:** which public functions of the CUDA library have no counterpart in `gpu_voxels_vulkan`? (The gap "link clouds cannot change their size or be added" was found by accident on 2026-12-10; this page looks for such gaps on purpose.)

**Method:** the public declarations of the CUDA headers (`voxelmap`, `voxellist`, `octree`, `helpers`, `helpers_highlevel`, `robot`, `core`) were read next to the Vulkan headers (`packages/gpu_voxels/gpu_voxels/vulkan/include`); names that looked missing were searched for in the Vulkan headers by `grep`. **This is a reading of declarations, not a test**: a function may exist under another name, and "missing" says nothing about whether the function is correct in CUDA. The façade (`GpuVoxels` members) was checked line by line earlier: [2026-11-02_s7_facade_checklist.md](2026-11-02_s7_facade_checklist.md); this page goes down to the classes. The list of not translated examples is taken from [vulkan_gpu_voxels_examples.md](../knowledge_base/architecture/vulkan_gpu_voxels_examples.md), not re-checked.

**Answer in one sentence:** the classes of the core (maps, lists, octree, kinematic chain, meta clouds, façade) are covered; what is missing are mostly the **offset forms of collisions and list operations**, a few **helpers** (sphere / cylinder generation, centre of mass, `DistanceMapConverter`), **bit map erosion**, and everything of **URDF / ROS** (decision Q6: later).

## 1. Missing, and a candidate for work
Ordered by how likely a user of the library meets it. "Used by" = a CUDA example calls it.

| # | CUDA | Vulkan today | Used by | Size |
|---|---|---|---|---|
| 1 | **Voxel map x voxel map collisions with an offset**: `collideWith(map, threshold, offset)` for bit x bit, bit x prob, prob x bit, prob x prob; `collisionCheckWithCounterRelativeTransform` | `BitVoxelMap::collide_with(other)`, `collide_with(prob, threshold)`, `ProbVoxelMap::collide_with(...)`: no offset parameter (CUDA offset itself was fixed in the three list kernels and the map x map kernel, K41) | `VoxelMapSandbox` (not translated) | medium: one shader parameter and the bounds rule of the list kernels |
| 2 | **List x list with an offset**: `collideWith(list, threshold, offset)`, `collideWithBitcheck(.., margin, offset)`, `collideCountingPerMeaning(.., offset)`, `subtract(other, offset)`, `subtractFromCountingVoxelList(other, offset)` (voxel and metric offsets) | all of them exist **without** offset | `CountingVoxelList`, `VoxelListSandbox` (offset zero there) | medium |
| 3 | **`BitVoxelList::collideWithTypes(list)`** (list x list, types in collision) | not offered (`collide_with_types` exists for maps only) | | small |
| 4 | **`getCenterOfMass()`** (+ bounding box form) of bit / prob maps and lists | none | | small (reduction) |
| 5 | **`BitVoxelMap::clearBit(index)`, `clearBits(BitVector)`** | `clear_bit_voxel_meaning(meaning)` only | | small |
| 6 | **Erosion / closing of a bit map**: `erodeInto`, `erodeLonelyInto`, `insertClosedCoordinateList` are template members; `BitVoxel::isOccupied(float)` exists, so CUDA compiles them for bit maps | prob. map only (`erode_into`, `erode_lonely_into`, `insert_closed_coordinate_list`) | | small to medium; first read what CUDA returns for bit voxels |
| 7 | **`GeometryGeneration`**: `createSphereOfPoints`, `createCylinderOfPoints` (both with and without voxel side length), `createOrientedBox`, `createOrientedBoxEdges`, `createEquidistantPointsInBox`, `createNonOverlapping3dCheckerboard`; the box exists only inside `GpuVoxels::insert_box_into_map` | tests re-implement sphere and box | `GeometryGeneration`, `RaycastingSensorExample` (test re-implements the sphere) | small, host code |
| 8 | **`DistanceMapConverter::extract_given_distances`** (voxels with a distance in a range) | `extract_distances(robot_radius)` is another function | | small |
| 9 | **Distance map**: `jumpFlood3D`, `differences3D`, `init_floodfill`, `fill_pba_uninit`, `getDistances` with device indices, `collideWithTypes` | deferred by decision Q18; the distance map takes `eBVM_OCCUPIED` only as a meaning (CUDA also: other meanings reset the voxel) | `DistanceVoxelTest` (not looked at) | medium; `jumpFlood3D` / `differences3D` are the larger ones |
| 10 | **`PointCloud` host operations**: `scale`, `scaleSelf`, `transform` of a plain cloud (the class itself is a thrust wrapper, Q7) | none; the file loaders have `offset` / `scaling` arguments | | small |
| 11 | **`MetaPointCloud` copy** (`MetaPointCloud(const&)`, `operator=`, `operator==`), **cloud names** (`getCloudName`, `getCloudNumber`, `hasCloud`, `updatePointCloud(name, ...)`), `addClouds(files)`, constructor from files | copy deleted (`make_like` makes an empty one of the same layout), no names (the chain and the façade map links to clouds), files via `GpuVoxels::add_robot` | | small |
| 12 | **Octree**: `collideWithBitcheck(other, margin, offset)`; `merge`; `insertVoxelData(device voxels)`; Morton voxel lists (`BitVectorMortonVoxelList`, only raw ids via `collide_with_ids`) | not offered (the legacy `merge` and the Morton lists are stubs or "not implemented" in the façade as well) | | unclear; read first |
| 13 | **Counting list x map**, probabilistic list: not in CUDA either (legacy throws) | n/a | | none |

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
Items 1 to 3 together (offsets and the list x list type collision) are the largest real gap for code ported from CUDA and have a known model: the list x map kernels already follow the CUDA rule per axis and are compared with CUDA ([parity page](2026-11-03_cuda_parity.md)). Items 4, 5, 7, 8 are small and independent. URDF (section 2) is the largest missing feature but needs the user's go-ahead and two new dependencies. Nothing was changed for this page.
