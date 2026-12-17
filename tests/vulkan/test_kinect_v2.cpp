// KinectV2 (libfreenect2 fork): what can be checked without a device, and a capture test that runs only when a Kinect v2 is connected (and skips otherwise).
// Only part of the build with GVL_WITH_KINECT.
#include <gtest/gtest.h>

#include <cmath>

#include <gpu_voxels/vulkan/KinectV2.h>

#ifdef GVL_WITH_KINECT

using namespace gpu_voxels::vulkan;

TEST(KinectV2, EnumerationAgreesWithItself)
{
	const int count = KinectV2::device_count();
	EXPECT_GE(count, 0);
	EXPECT_EQ(KinectV2::serial_numbers().size(), static_cast<size_t>(count));
}

// With a device and the UsbDk driver an enumeration right after another one used to find nothing (the device is off the bus for ~150 ms after it was closed).
TEST(KinectV2, EnumerationsRightAfterEachOtherAgree)
{
	const auto first = KinectV2::serial_numbers();
	for (int i = 0; i < 4; ++i)
		EXPECT_EQ(KinectV2::serial_numbers(), first) << "enumeration " << i;
	EXPECT_EQ(KinectV2::device_count(), static_cast<int>(first.size()));
}

TEST(KinectV2, UnknownSerialNumberIsRefused)
{
	KinectV2::Options options;
	options.serial_number = "no-such-kinect-0123456789";
	EXPECT_THROW(KinectV2 kinect(options), VulkanError);
}

TEST(KinectV2, NoDeviceIsRefusedWithAnError)
{
	if (KinectV2::device_count() > 0)
		GTEST_SKIP() << "a Kinect v2 is connected";
	EXPECT_THROW(KinectV2 kinect, VulkanError);
}

TEST(KinectV2, CapturesDepthFramesFromARealDevice)
{
	if (KinectV2::device_count() == 0)
		GTEST_SKIP() << "no Kinect v2 connected: not tested without the hardware";
	KinectV2 kinect;
	EXPECT_FALSE(kinect.serial_number().empty());
	const DepthCameraParams& intrinsics = kinect.camera().params();
	EXPECT_GT(intrinsics.fx, 300.0f) << "factory intrinsics of a Kinect v2 are around 365 pixels";
	EXPECT_LT(intrinsics.fx, 450.0f);
	EXPECT_GT(intrinsics.cx, 200.0f);
	EXPECT_LT(intrinsics.cx, 312.0f);

	std::vector<float> raw;
	ASSERT_TRUE(kinect.next_depth_frame(raw, 5000));
	EXPECT_EQ(raw.size(), size_t(kKinectV2DepthWidth) * kKinectV2DepthHeight);

	const auto cloud = kinect.next_point_cloud(5000, true);
	ASSERT_TRUE(cloud.has_value());
	EXPECT_GT(cloud->size(), 1000u) << "a scene in front of the camera: most pixels are valid";
	for (const auto& p : *cloud)
	{
		ASSERT_TRUE(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
		ASSERT_GT(p.z, 0.001f);
		ASSERT_LT(p.z, 20.0f) << "the sensor sees up to about 4.5 m, 20 m is a safe bound";
	}
}

#endif
