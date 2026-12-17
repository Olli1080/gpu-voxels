# CUDA parity of PointCloud operations and MetaPointCloud names

- **Date:** 2026-12-17
- **Question:** Inventory rows 10 and 11 ([API inventory](2026-12-11_api_inventory.md)): can Vulkan do what CUDA's `PointCloud::transform / scale` and the names, copy and `addClouds` of `MetaPointCloud` do, with the same results? (user: "weiter" to "die kleinen Punkte (PointCloud-Operationen und die Namen fuer MetaPointCloud) nachruesten?")
- **Scope / non-goals:** `PointCloud::transform`, `transformSelf`, `scale`, `scaleSelf` (host functions in Vulkan, no `PointCloud` class: decision Q7); `MetaPointCloud` names (`addCloud(.., name)`, `getCloudName`, `getCloudNumber`, `hasCloud`, `updatePointCloud(name, ..)`, the constructor from files with names), `addClouds`, copy, `operator==`. Not covered: the other `PointCloud` members (`add`, `update`, `operator==`: plain `std::vector` operations in Vulkan), names of robot links in the façade, `MetaPointCloud::operator=` (same as the copy constructor).
- **Status:** final. GTX 1060 (sm_61), CUDA 12.8; Vulkan on the GTX 1060 and the Intel UHD 770.

## Method
As in the pages before ([method](2026-11-03_cuda_parity.md)): inputs [parity_cloud_inputs.h](../../tests/cuda_parity/parity_cloud_inputs.h), CUDA program [cuda_cloud_dump.cu](../../tests/cuda_parity/cuda_cloud_dump.cu) (3 runs, identical), golden [cloud_cuda.txt](../../tests/cuda_parity/golden/cloud_cuda.txt) (120 lines), Vulkan test [test_cuda_parity_cloud.cpp](../../tests/vulkan/test_cuda_parity_cloud.cpp). A line holds the FNV hash of the float bits of all points, so the comparison is **bit for bit**. The `.xyz` files of the file constructor are written by both programs from the same function (values on a 1/64 grid, exactly representable).

## Results
| Function | Lines | Result |
|---|---|---|
| `PointCloud::transform` / `transformSelf`: 7 matrices (identity, translation, rotation, a general and a skewed one, one with a set last row, zero) x 5 clouds (61 random points, 29 wide ones, empty, one point, special values: -0, 1e-30, 3e38) | 70 | **Equal to CUDA, bit for bit**, on both GPUs |
| `PointCloud::scale` / `scaleSelf`: 5 scalings (1, mixed signs, 0, odd, huge) x 5 clouds | 50 | **Equal** |
| `MetaPointCloud` names: `addCloud` with and without a name (also empty and a repeated name), lookups, `getCloudName` by index (also beyond the end), `updatePointCloud(name)` that grows a cloud, by index, copy | 30 | **Equal** (one known difference at an unknown name, below) |
| constructor from files, with names, with an empty name, `addClouds` to an empty and to a filled cloud | 20 | **Equal** after K58 was fixed in CUDA (below) |

## Findings
- **`transform` is a fused multiply-add chain on the device.** `KernelTransform` reads `result = t; result += R * p;`; nvcc compiles it to `t + fma(a, x, fma(b, y, c * z))` per row. Found by trying twelve orders of the additions in float32 (with and without fma) against the 183 raw values of each matrix: only this one matches for all of them. The host function in Vulkan does the same with `std::fma`, so it is equal bit for bit. The GPU shader of `MetaPointCloud::transform` (`m0 * x + m1 * y + m2 * z + m3`) is **not** the same order, and was never claimed to be bit for bit (the robot parity page compares the links with a tolerance); the host functions are a different code path.
- **K58 (CUDA, fixed): `addClouds(files, model_path)` replaced all clouds instead of adding to them.** It called `init()` with the sizes of the new clouds. On a cloud with a sub cloud "keep" it ended with the sizes of the files only and the name "keep" attached to the first new cloud (`mpc add_clouds_to_existing sizes=[4,5] names={0:keep}`, kept in [cloud_cuda_unfixed_addclouds.txt](../../tests/cuda_parity/golden/cloud_cuda_unfixed_addclouds.txt)). **Fix:** the clouds are appended with `addCloud`; the two constructors from files call `init({})` first (before, a file that could not be read left an uninitialised object). Now `sizes=[2,4,5] names={0:keep}`. The robot parity dump was re-run after the fix and is unchanged (all 388 lines equal to `robot_cuda.txt`).
- **Differences that stay (on purpose):**
  - `updatePointCloud("unknown", ..)` logs an error and does nothing in CUDA; Vulkan `update_cloud(name, ..)` throws `VulkanError`.
  - A file constructor with a wrong number of names logs an error and gives no names in CUDA; Vulkan `from_files` throws.
  - `operator==` of CUDA compares the number of sub clouds, the accumulated size and the points: **a cloud split {2, 3} equals the same points split {3, 2}** (golden line `mpc equal split_other 1`). Vulkan `equals()` compares the sizes of every sub cloud as well and says no. The test checks that deviation explicitly.
  - `getCloudName` of an index without a name logs an error and returns "" in CUDA; Vulkan `cloud_name` returns "" silently.
  - Names are not compared by `==` in either; a duplicate name is allowed in both and the first (lowest index) wins; an entry with an empty name from the file constructor is stored and found in both (`has_cloud("")` is then true).
  - The copy constructor and `operator=` are deleted in Vulkan (decision S2); `clone()` is the deep copy and `make_like()` also copies the names now.

## Verification
- **Mutation check:** 18 mutants of the host functions and the name code ([cloud_names.json](../../tools/mutation/specs/cloud_names.json)): **18 mutants, 18 killed** (fma order, no fma, wrong column, last matrix row used, scale factors, names: `make_like`, lowest / highest index, empty names, `names constructor`, missing name, `add_clouds` index, update by name, name index, `clone`, `equals`, `has_cloud`). First run: 17 of 18; N11 (`equals` ignores z) survived because no test changed only z; the model test `MetaPointCloudEqualsComparesEveryCoordinate` (every axis of every point, sizes, -0 / NaN, names) killed it on the second run. Model tests without CUDA: [test_meta_cloud_names.cpp](../../tests/vulkan/test_meta_cloud_names.cpp).
- Full ctest: 518 of 518 passed (3 skipped as before: `ExampleTest.Collisions`, `ExampleTest.CountingVoxelList`, `PointCloudFiles.PcdModelFiles`), 785 s.
- `python tools/check_docs.py`: 85 files, 0 problems.

## Open
- The names of the links of a robot in the façade (`GpuVoxels::add_robot`) were not looked at again.
- The GPU `MetaPointCloud::transform` shader differs from CUDA in the last bit (not new; see the robot parity page).
