// DepthCamera: the depth part of libfreenect2's Registration (undistortDepth, getPointXYZ) for a Kinect v2 style camera. No device and no GPU needed.
// Expectations that do not come from the code under test: identity cases by hand (no lens distortion: the table is the identity, the points follow from the
// pinhole formula with numbers worked out below), and table entries of the distortion computed by an independent double precision Python script for typical
// Kinect v2 parameters (they are test inputs only, not claimed to be the factory values of any device). Pixels whose distorted position lies within 0.002 of a
// rounding boundary are not used: the library works in float, the script in double.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include <gpu_voxels/vulkan/DepthImage.h>

using namespace gpu_voxels::vulkan;

namespace
{
	constexpr uint32_t W = 512, H = 424;

	DepthCameraParams pinhole() { return { 400.0f, 400.0f, 256.0f, 212.0f, 0, 0, 0, 0, 0 }; }

	DepthCameraParams kinect_like() { return { 365.456f, 365.456f, 254.878f, 205.395f, 0.0905474f, -0.26819f, 0.0950862f, 0.0f, 0.0f }; }

	size_t at(uint32_t x, uint32_t y) { return size_t(y) * W + x; }

	bool is_nan(const Point3f& p) { return std::isnan(p.x) && std::isnan(p.y) && std::isnan(p.z); }
}

TEST(DepthCamera, WithoutDistortionTheTableIsTheIdentity)
{
	const DepthCamera camera(pinhole());
	ASSERT_EQ(camera.distortion_map().size(), size_t(W) * H);
	for (size_t i = 0; i < camera.distortion_map().size(); ++i)
		ASSERT_EQ(camera.distortion_map()[i], static_cast<int32_t>(i)) << "pixel " << i;
}

TEST(DepthCamera, DistortionTableOfTypicalKinectV2Parameters)
{
	// (x, y) -> index of the raw pixel, from the Python script: round(distort(x, y)) with x, y of the undistorted pixel.
	struct Sample { uint32_t x, y; int32_t index; };
	const Sample samples[] = {
		{ 0, 0, 5133 }, { 511, 423, 210416 }, { 256, 212, 108800 }, { 100, 50, 25700 }, { 400, 300, 154513 },
		{ 10, 400, 200724 }, { 500, 10, 9706 }, { 255, 205, 105215 }, { 1, 1, 5646 }, { 300, 100, 50988 },
	};
	const DepthCamera camera(kinect_like());
	for (const Sample& s : samples)
		EXPECT_EQ(camera.distortion_map()[at(s.x, s.y)], s.index) << "pixel " << s.x << "," << s.y;
}

TEST(DepthCamera, DifferentFocalLengthsAndTangentialDistortion)
{
	// fx = 380, fy = 350, c = (250, 200), k = (0.05, -0.02, 0.01), p1 = 0.004, p2 = -0.003 (the library crosses p1 and p2 between x and y). Indices from
	// the Python script (double precision); the script also shows that a camera with fy = fx, or with p1 and p2 not crossed, gives other indices at all of these.
	struct Sample { uint32_t x, y; int32_t index; };
	const Sample samples[] = { { 10, 20, 8195 }, { 500, 30, 14840 }, { 480, 410, 213990 }, { 100, 300, 154721 }, { 400, 100, 51601 }, { 300, 5, 2348 }, { 250, 200, 102650 } };
	const DepthCamera camera({ 380.0f, 350.0f, 250.0f, 200.0f, 0.05f, -0.02f, 0.01f, 0.004f, -0.003f });
	for (const Sample& s : samples)
		EXPECT_EQ(camera.distortion_map()[at(s.x, s.y)], s.index) << "pixel " << s.x << "," << s.y;
}

TEST(DepthCamera, ASourceLeftOfTheImageIsNoSource)
{
	// k1 = 0.02, fx = fy = 400, c = (256, 212): pixel (0, 212) reads x = 256 - 256 * (1 + 0.02 * 0.4096) = -2.097; rounding gives (int)(-1.597) = -1 (outside).
	DepthCameraParams params = pinhole();
	params.k1 = 0.02f;
	const DepthCamera camera(params);
	EXPECT_EQ(camera.distortion_map()[at(0, 212)], -1);
	EXPECT_EQ(camera.distortion_map()[at(256, 212)], static_cast<int32_t>(at(256, 212)));
}

TEST(DepthCamera, AbsurdDistortionGivesNoSources)
{
	// Overflowing polynomials (inf, NaN) must not index anything.
	DepthCameraParams params = pinhole();
	params.k1 = 3e38f;
	params.k2 = 3e38f;
	const DepthCamera camera(params);
	size_t with_source = 0;
	for (size_t i = 0; i < camera.distortion_map().size(); ++i)
		with_source += camera.distortion_map()[i] >= 0 ? 1 : 0;
	EXPECT_EQ(with_source, 1u) << "only the principal point (r2 = 0, factor 1) stays";
	EXPECT_EQ(camera.distortion_map()[at(256, 212)], static_cast<int32_t>(at(256, 212)));
}

TEST(DepthCamera, PixelsThatLeaveTheImageHaveNoSource)
{
	// k1 = 1 with the principal point in the middle: a corner pixel (dx = -0.64, dy = -0.53, r2 = 0.69) lands at 256 - 400 * 0.64 * 1.69 = -177 (outside),
	// the principal point itself stays where it is.
	DepthCameraParams params = pinhole();
	params.k1 = 1.0f;
	const DepthCamera camera(params);
	EXPECT_EQ(camera.distortion_map()[at(0, 0)], -1);
	EXPECT_EQ(camera.distortion_map()[at(511, 0)], -1);
	EXPECT_EQ(camera.distortion_map()[at(0, 423)], -1);
	EXPECT_EQ(camera.distortion_map()[at(511, 423)], -1);
	EXPECT_EQ(camera.distortion_map()[at(256, 212)], static_cast<int32_t>(at(256, 212)));

	std::vector<float> raw(size_t(W) * H, 700.0f);
	const std::vector<float> undistorted = camera.undistort(raw);
	EXPECT_EQ(undistorted[at(0, 0)], 0.0f) << "no source pixel: 0";
	EXPECT_EQ(undistorted[at(256, 212)], 700.0f);
}

TEST(DepthCamera, UndistortReadsTheSourcePixel)
{
	const DepthCamera camera(kinect_like());
	std::vector<float> raw(size_t(W) * H);
	for (size_t i = 0; i < raw.size(); ++i)
		raw[i] = static_cast<float>(i + 1); // every pixel has its own value
	const std::vector<float> undistorted = camera.undistort(raw);
	ASSERT_EQ(undistorted.size(), raw.size());
	EXPECT_EQ(undistorted[at(0, 0)], 5134.0f) << "reads raw pixel 5133";
	EXPECT_EQ(undistorted[at(100, 50)], 25701.0f) << "reads raw pixel 25700";
	EXPECT_EQ(undistorted[at(400, 300)], 154514.0f);
	EXPECT_EQ(undistorted[at(300, 100)], 50989.0f);
	// Values are copied as they are, also the invalid ones.
	std::vector<float> odd(size_t(W) * H, 5.0f);
	odd[25700] = std::numeric_limits<float>::quiet_NaN();
	odd[5133] = -3.0f;
	const std::vector<float> copied = camera.undistort(odd);
	EXPECT_TRUE(std::isnan(copied[at(100, 50)]));
	EXPECT_EQ(copied[at(0, 0)], -3.0f);
	EXPECT_EQ(copied[at(1, 1)], 5.0f);
}

TEST(DepthCamera, BackProjectionByHand)
{
	// fx = fy = 400, cx = 256, cy = 212. Pixel (256, 212) at 2000 mm: z = 2, x = (256.5 - 256) / 400 * 2 = 0.0025, y = (212.5 - 212) / 400 * 2 = 0.0025.
	// Pixel (0, 0) at 1000 mm: x = (0.5 - 256) / 400 = -0.63875, y = (0.5 - 212) / 400 = -0.52875, z = 1.
	// Pixel (511, 423) at 4000 mm: x = (511.5 - 256) / 400 * 4 = 2.555, y = (423.5 - 212) / 400 * 4 = 2.115, z = 4.
	const DepthCamera camera(pinhole());
	std::vector<float> depth(size_t(W) * H, 0.0f);
	depth[at(256, 212)] = 2000.0f;
	depth[at(0, 0)] = 1000.0f;
	depth[at(511, 423)] = 4000.0f;
	const std::vector<Point3f> points = camera.to_points(depth);
	ASSERT_EQ(points.size(), depth.size());
	EXPECT_NEAR(points[at(256, 212)].x, 0.0025f, 1e-6f);
	EXPECT_NEAR(points[at(256, 212)].y, 0.0025f, 1e-6f);
	EXPECT_FLOAT_EQ(points[at(256, 212)].z, 2.0f);
	EXPECT_NEAR(points[at(0, 0)].x, -0.63875f, 1e-6f);
	EXPECT_NEAR(points[at(0, 0)].y, -0.52875f, 1e-6f);
	EXPECT_FLOAT_EQ(points[at(0, 0)].z, 1.0f);
	EXPECT_NEAR(points[at(511, 423)].x, 2.555f, 1e-5f);
	EXPECT_NEAR(points[at(511, 423)].y, 2.115f, 1e-5f);
	EXPECT_FLOAT_EQ(points[at(511, 423)].z, 4.0f);
	EXPECT_TRUE(is_nan(points[at(5, 5)])) << "no depth: not a point";
}

TEST(DepthCamera, BackProjectionWithDifferentFocalLengths)
{
	// fx = 380, fy = 350, c = (250, 200): pixel (100, 300) at 2000 mm: x = (100.5 - 250) / 380 * 2 = -0.786842..., y = (300.5 - 200) / 350 * 2 = 0.574285...
	const DepthCamera camera({ 380.0f, 350.0f, 250.0f, 200.0f, 0, 0, 0, 0, 0 });
	std::vector<float> depth(size_t(W) * H, 0.0f);
	depth[at(100, 300)] = 2000.0f;
	const std::vector<Point3f> points = camera.to_points(depth);
	EXPECT_NEAR(points[at(100, 300)].x, -149.5 / 380.0 * 2.0, 1e-6);
	EXPECT_NEAR(points[at(100, 300)].y, 100.5 / 350.0 * 2.0, 1e-6);
	EXPECT_FLOAT_EQ(points[at(100, 300)].z, 2.0f);
}

TEST(DepthCamera, InvalidDepthValues)
{
	const DepthCamera camera(pinhole());
	const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
	std::vector<float> depth(size_t(W) * H, 0.0f);
	depth[at(10, 10)] = nan;
	depth[at(11, 10)] = inf;
	depth[at(12, 10)] = -inf;
	depth[at(13, 10)] = -500.0f;
	depth[at(14, 10)] = 0.9f;   // 0.0009 m <= 1 mm
	depth[at(15, 10)] = 1.0f;   // 1 mm: float 0.001f is above the double 0.001 the library compares with, so this one is a valid point
	depth[at(16, 10)] = 1500.0f;
	const std::vector<Point3f> all = camera.to_points(depth);
	for (uint32_t x = 10; x <= 14; ++x)
		EXPECT_TRUE(is_nan(all[at(x, 10)])) << "x " << x;
	EXPECT_FALSE(is_nan(all[at(15, 10)]));
	EXPECT_FLOAT_EQ(all[at(15, 10)].z, 0.001f);
	EXPECT_FLOAT_EQ(all[at(16, 10)].z, 1.5f);

	const std::vector<Point3f> valid = camera.to_points(depth, true);
	ASSERT_EQ(valid.size(), 2u) << "only the two valid pixels, in image order";
	EXPECT_FLOAT_EQ(valid[0].z, 0.001f);
	EXPECT_FLOAT_EQ(valid[1].z, 1.5f);
	EXPECT_NEAR(valid[1].x, (16.5 - 256.0) / 400.0 * 1.5, 1e-6);
	EXPECT_NEAR(valid[1].y, (10.5 - 212.0) / 400.0 * 1.5, 1e-6);
}

TEST(DepthCamera, WallInFrontOfTheCamera)
{
	// A fronto-parallel wall at 1500 mm: after the undistortion every point of the cloud lies at z = 1.5 and its x, y follow the pinhole formula with the
	// principal point of the camera; only the pixels with no source pixel (the Python script finds 53 in the bottom row, all within 0.03 of the rounding
	// boundary, so a few more or less in float) are not points.
	const DepthCameraParams params = kinect_like();
	const DepthCamera camera(params);
	const std::vector<float> raw(size_t(W) * H, 1500.0f);
	const std::vector<Point3f> points = camera.point_cloud(raw);
	ASSERT_EQ(points.size(), raw.size());
	size_t valid = 0;
	for (uint32_t r = 0; r < H; ++r)
		for (uint32_t c = 0; c < W; ++c)
		{
			const Point3f& p = points[at(c, r)];
			if (is_nan(p))
				continue;
			++valid;
			ASSERT_FLOAT_EQ(p.z, 1.5f);
			ASSERT_NEAR(p.x, (c + 0.5 - params.cx) / params.fx * 1.5, 1e-5) << c << "," << r;
			ASSERT_NEAR(p.y, (r + 0.5 - params.cy) / params.fy * 1.5, 1e-5) << c << "," << r;
		}
	EXPECT_GE(valid, 217030u);
	EXPECT_LE(valid, size_t(W) * H - 40);
	EXPECT_EQ(camera.point_cloud(raw, true).size(), valid);
}

TEST(DepthCamera, RefusesWhatCannotBeUsed)
{
	const DepthCamera camera(pinhole());
	EXPECT_THROW((void)camera.undistort(std::vector<float>(10, 1.0f)), VulkanError);
	EXPECT_THROW((void)camera.to_points(std::vector<float>(size_t(W) * H + 1, 1.0f)), VulkanError);
	EXPECT_THROW((void)camera.point_cloud({}), VulkanError);
	EXPECT_THROW(DepthCamera(pinhole(), 0, 424), VulkanError);
	EXPECT_THROW(DepthCamera(pinhole(), 512, 0), VulkanError);
	EXPECT_THROW(DepthCamera(pinhole(), 1u << 20, 1u << 20), VulkanError);
	const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
	for (int field = 0; field < 9; ++field)
		for (const float value : { nan, inf })
		{
			DepthCameraParams bad = pinhole();
			float* const fields[9] = { &bad.fx, &bad.fy, &bad.cx, &bad.cy, &bad.k1, &bad.k2, &bad.k3, &bad.p1, &bad.p2 };
			*fields[field] = value;
			EXPECT_THROW(DepthCamera{ bad }, VulkanError) << "field " << field;
		}
	DepthCameraParams no_focus = pinhole();
	no_focus.fx = 0.0f;
	EXPECT_THROW(DepthCamera{ no_focus }, VulkanError);
	no_focus = pinhole();
	no_focus.fy = 0.0f;
	EXPECT_THROW(DepthCamera{ no_focus }, VulkanError);
}

TEST(DepthCamera, SmallImagesAndOtherSizes)
{
	// 4 x 2 image, fx = fy = 2, cx = 2, cy = 1, no distortion: pixel (3, 1) at 2000 mm: x = (3.5 - 2) / 2 * 2 = 1.5, y = (1.5 - 1) / 2 * 2 = 0.5, z = 2.
	const DepthCamera camera({ 2.0f, 2.0f, 2.0f, 1.0f, 0, 0, 0, 0, 0 }, 4, 2);
	EXPECT_EQ(camera.width(), 4u);
	EXPECT_EQ(camera.height(), 2u);
	std::vector<float> depth(8, 0.0f);
	depth[1 * 4 + 3] = 2000.0f;
	const std::vector<Point3f> valid = camera.point_cloud(depth, true);
	ASSERT_EQ(valid.size(), 1u);
	EXPECT_FLOAT_EQ(valid[0].x, 1.5f);
	EXPECT_FLOAT_EQ(valid[0].y, 0.5f);
	EXPECT_FLOAT_EQ(valid[0].z, 2.0f);
}
