# Depth images (Kinect v2 style camera) as point clouds (2026-12-09)

Status: **Tested** (13 + 1 cases, 29 of 30 mutations killed, the 30th is equivalent on x86). **Not tested: any real device** (no Kinect on this machine, the libfreenect2 layer below is not built). **No CUDA parity** (the CUDA class this replaces is gone).

## What and why
The old CUDA tree had `helpers/Kinect.{h,cpp}`: a PCL `OpenNI2Grabber` (Kinect v1) whose cloud callback copied 640 x 480 points to `getDataPtr()`; `DistanceKinectDemo` moved them with a fixed transform into a distance map. The class was removed on 2026-11-05 ([build_system.md](build_system.md)). The user's hint for its successor (2026-12-09): the fork https://github.com/Olli1080/libfreenect2 (Kinect v2, 512 x 424, depth in millimetres).

`gpu_voxels::vulkan::DepthCamera` (`include/gpu_voxels/vulkan/DepthImage.h`, `src/DepthImage.cpp`) is the part of libfreenect2's `Registration` that matters for the maps, as plain host code: it needs neither the device nor the library, so frames from a device, a recording or a simulation work the same.

| API | libfreenect2 | Meaning |
|---|---|---|
| `DepthCameraParams` | `Freenect2Device::IrCameraParams` | fx, fy, cx, cy, k1, k2, k3, p1, p2 (a device reports its factory values) |
| `DepthCamera(params, width = 512, height = 424)` | `Registration` constructor (the `distort_map` part) | table: for every undistorted pixel the raw pixel it reads, -1 if `distort(x, y)` lies outside |
| `undistort(raw_mm)` | `undistortDepth` | `out[i] = raw[map[i]]`, 0 without source, values (0, NaN, negative) copied unchanged |
| `to_points(undistorted_mm, drop_invalid)` | `getPointXYZ` for all pixels | z = mm / 1000, x = (c + 0.5 - cx) / fx * z, y = (r + 0.5 - cy) / fy * z; z <= 0.001 or not finite gives NaN (or is left out) |
| `point_cloud(raw_mm, drop_invalid)` | both | the two steps in a row |

Frame: x right, y down, z forward, metres. The NaN points of invalid pixels are what the maps already count as "outside" (`insert_point_cloud` returns their number), so the cloud can be inserted as it is.

## Where the formulas come from (read, not run)
Read from the fork's `src/registration.cpp`, `frame_listener.hpp`, `libfreenect2.hpp` (HEAD, 2026-12-09, by a web-fetch subagent; the code is Apache-2.0 / GPL-2.0, only formulas were re-implemented, nothing copied). **Inferred:** the distortion polynomial and the x/y crossing of the tangential terms are as the agent reported them (`mx = fx*(dx*kr + p2*(r2 + 2dx^2) + p1*2dxdy) + cx`, `my = fy*(dy*kr + p1*(r2 + 2dy^2) + p2*2dxdy) + cy`, `kr = 1 + ((k3 r2 + k2) r2 + k1) r2`); `round_position` is `(int)(p + 0.5f)`, -1 outside (-1e6, 1e6), i.e. truncation toward zero, so everything in (-1.5, -0.5] still maps to pixel 0 before the range check. **Not taken over:** `depth_to_color` (the colour registration: no colour camera here), the colour polynomial, the 1.0 / 0.01 constants `depth_q` / `color_q`. The default intrinsics 365.456 / 254.878 / 205.395 are not in the fork's files read; the tests use typical values as inputs, not as claimed factory data.

## Differences to the library
- Table and points are computed in float like the library, but the library does the point formula in double (`c + 0.5` is a double); `to_points` does the same.
- Invalid arguments are errors (`VulkanError`): zero or more than 2^26 pixels, a non-finite parameter, a zero focal length, a wrong number of values (the library returns silently).
- The GPU does not take part: undistortion and the point formula are 217 088 pixels, the insert and the distance computation are what runs on the GPU.

## Verification
- `tests/vulkan/test_depth_image.cpp` (13 cases): identity table without distortion; table entries from an independent double precision Python script (10 pixels of typical Kinect v2 parameters, 7 of an anisotropic camera with tangential terms where fy = fx or uncrossed p1 / p2 give other indices); out-of-image sources (k1 = 1 corners; k1 = 0.02 at the left edge: `ix = -1`; overflowing k gives only the principal pixel); undistort reads the right pixel and copies NaN / negative values; back projection by hand (three pixels, also fx != fy); invalid values (NaN, +-inf, negative, 0.9 mm, 1 mm = valid, `drop_invalid`); a wall at 1500 mm (all valid points at z = 1.5 and the pinhole x, y, 53 sourceless pixels in the bottom row expected, >= 217 030 valid); refused inputs (every parameter NaN / inf, zero focal lengths, size mismatches); a 4 x 2 camera.
- `ExampleTest.DistanceKinectDemo` (in `test_gpu_voxels_examples.cpp`): the translation of `DistanceKinectDemo`: synthetic "person" frames (130 x 200 pixels, slanted wall at 1.5 m, moving by 40 pixels) through `DepthCamera`, `MetaPointCloud::transform_self` with the demo's transform (rotation about x by -3.14 / 2, translation (2, 0, 1)), `insert_meta_point_cloud` into a 256^3 map of 1 cm, parallel banding (1, 1, 4), clone for the visualisation, the two measurement points (40, 100, 50), (160, 100, 50). Expected: the cloud equals the host transform in double precision (1e-5), the map holds the voxels of the cloud (a point within 1e-4 voxels of a voxel border may fall on either side: the GPU division is not exact, the first run hit exactly such a point at y = 145.99999), sampled and measured squared distances equal a brute force, the clone equals the original, coordinate bounds calculated by hand, the NaN points are the number of outside points.
- Mutations (`tools/mutation/mutate_spec.py 'DepthCamera*:ExampleTest.DistanceKinectDemo' tools/mutation/specs/depth_image.json`): **30, 29 killed**; D2 (`round_position` without the finite check) survives because `(int)` of inf / NaN is INT_MIN on x86 and rejected anyway: equivalent there, undefined behaviour elsewhere, so the check stays. Three survivors of the first run were test gaps (fx == fy everywhere, p1 = p2 = 0 everywhere, no source left of the image) and led to three tests.

## Not done
- **The device layer** (a `Kinect2` class on `libfreenect2::Freenect2Device` that delivers frames to `DepthCamera`; CMake option `GVL_WITH_KINECT`, `find_package(freenect2)`, vcpkg overlay port of the fork with libusb, libjpeg-turbo, spdlog): needs the download of the fork and its dependencies and a Kinect v2 to try it; waiting for the user's go-ahead.
- The Vulkan viewer does not display the camera cloud (the demo's visualisation part).
