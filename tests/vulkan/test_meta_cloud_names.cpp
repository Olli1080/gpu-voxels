// MetaPointCloud: comparison, error cases of the name functions and of the file functions (the parity with CUDA is in test_cuda_parity_cloud.cpp).
#include "vulkan_fixture.h"

#include <cmath>
#include <cstring>
#include <optional>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan/PointCloudFile.h>
#include <gpu_voxels/vulkan/PointCloudOps.h>

#include "../cuda_parity/parity_cloud_inputs.h"

using namespace gpu_voxels::vulkan;
using gvl_test::VulkanTest;

namespace
{
	MetaPointCloud make(Context& ctx, const std::vector<std::vector<Point3f>>& clouds)
	{
		return MetaPointCloud(ctx, clouds);
	}
}

// equals() looks at every coordinate of every point, and at the size of every sub cloud
TEST_F(VulkanTest, MetaPointCloudEqualsComparesEveryCoordinate)
{
	const std::vector<std::vector<Point3f>> base{ { { 1, 2, 3 }, { 4, 5, 6 } }, { { 7, 8, 9 } } };
	const MetaPointCloud a = make(ctx(), base);
	EXPECT_TRUE(a.equals(a));
	EXPECT_TRUE(a.equals(make(ctx(), base)));
	for (int axis = 0; axis < 3; ++axis)
		for (std::size_t cloud = 0; cloud < base.size(); ++cloud)
			for (std::size_t point = 0; point < base[cloud].size(); ++point)
			{
				auto changed = base;
				float* v = &changed[cloud][point].x + axis;
				*v += 0.5f;
				EXPECT_FALSE(a.equals(make(ctx(), changed))) << "axis " << axis << " cloud " << cloud << " point " << point;
			}
	// other split of the same points, other number of sub clouds
	EXPECT_FALSE(a.equals(make(ctx(), { { { 1, 2, 3 } }, { { 4, 5, 6 }, { 7, 8, 9 } } })));
	EXPECT_FALSE(a.equals(make(ctx(), { { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } } })));
	// floats are compared with ==: -0 equals 0, NaN does not equal NaN (CUDA thrust::equal on Vector3f)
	EXPECT_TRUE(make(ctx(), { { { 0.0f, 0, 0 } } }).equals(make(ctx(), { { { -0.0f, 0, 0 } } })));
	const float nan = std::numeric_limits<float>::quiet_NaN();
	EXPECT_FALSE(make(ctx(), { { { nan, 0, 0 } } }).equals(make(ctx(), { { { nan, 0, 0 } } })));
	// names are not compared
	MetaPointCloud named = a.clone();
	named.add_cloud(std::vector<Point3f>{ { 1, 1, 1 } }, "x");
	MetaPointCloud other = a.clone();
	other.add_cloud(std::vector<Point3f>{ { 1, 1, 1 } }, "y");
	EXPECT_TRUE(named.equals(other));
}

TEST_F(VulkanTest, MetaPointCloudNameErrorsAndFiles)
{
	using gvl_parity::grid_points;
	const std::filesystem::path dir = std::filesystem::temp_directory_path() / "gvl_meta_names";
	std::filesystem::create_directories(dir);
	gvl_parity::write_xyz(dir / "one.xyz", grid_points(1, 3));

	MetaPointCloud m(ctx(), std::vector<uint32_t>{});
	m.add_cloud(std::vector<Point3f>{ { 1, 2, 3 } }, "keep");
	// a file that does not exist: nothing is added (all files are read first)
	const std::vector<std::string> bad{ "one.xyz", "missing.xyz" };
	EXPECT_THROW(m.add_clouds(bad, dir), PointCloudFileError);
	EXPECT_EQ(m.num_clouds(), 1u);
	EXPECT_THROW((void)MetaPointCloud::from_files(ctx(), bad, dir), PointCloudFileError);
	// wrong number of names
	const std::vector<std::vector<Point3f>> clouds{ { { 1, 1, 1 } }, { { 2, 2, 2 } } };
	const std::vector<std::string> one_name{ "a" };
	EXPECT_THROW((void)MetaPointCloud(ctx(), clouds, one_name), VulkanError);
	// the name of a cloud that does not exist, and cloud numbers
	EXPECT_EQ(m.cloud_name(0), "keep");
	EXPECT_EQ(m.cloud_name(7), "");
	EXPECT_EQ(m.cloud_number("keep"), std::optional<uint32_t>(0));
	EXPECT_FALSE(m.cloud_number("other").has_value());
	EXPECT_THROW(m.update_cloud(std::string("other"), std::vector<Point3f>{ { 0, 0, 0 } }), VulkanError);
	// make_like and clone keep the names, clone keeps the points, make_like zeroes them
	const MetaPointCloud like = m.make_like();
	EXPECT_EQ(like.cloud_name(0), "keep");
	ASSERT_EQ(like.download().size(), 1u);
	EXPECT_EQ(like.download()[0].x, 0.0f);
	EXPECT_EQ(like.download()[0].z, 0.0f);
	const MetaPointCloud copy = m.clone();
	EXPECT_EQ(copy.cloud_name(0), "keep");
	ASSERT_EQ(copy.download().size(), 1u);
	EXPECT_EQ(copy.download()[0].z, 3.0f);
	std::filesystem::remove_all(dir);
}

// The host functions: empty cloud, in place equals the copy, an input that is not changed
TEST_F(VulkanTest, PointCloudOpsEmptyAndInPlace)
{
	const std::vector<Point3f> input{ { 1, 2, 3 }, { -4, 5, 0.5f } };
	Matrix4f m;
	m(0, 0) = 2; m(1, 1) = -1; m(2, 2) = 0.5f; m(0, 3) = 1; m(1, 3) = 2; m(2, 3) = 3;
	EXPECT_TRUE(transform_points({}, m).empty());
	EXPECT_TRUE(scale_points({}, { 1, 2, 3 }).empty());
	const auto copy = transform_points(input, m);
	auto in_place = input;
	transform_points_in_place(in_place, m);
	ASSERT_EQ(copy.size(), 2u);
	EXPECT_EQ(copy[0].x, 3.0f);
	EXPECT_EQ(copy[0].y, 0.0f);
	EXPECT_EQ(copy[0].z, 4.5f);
	for (std::size_t i = 0; i < input.size(); ++i)
		EXPECT_EQ(std::memcmp(&copy[i], &in_place[i], sizeof(Point3f)), 0);
	EXPECT_EQ(input[0].x, 1.0f); // the input of the copying form is untouched
}
