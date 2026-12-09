// HeightMapLoader (packages/gpu_voxels/gpu_voxels/helpers/src/HeightMapLoader.cu) as load_height_map. The images are written by this file with its own tiny PNG
// encoder (stored deflate blocks, CRC-32, Adler-32), so the input does not depend on the decoder under test. Expectations: (1) a hand-calculated 2 x 2 map;
// (2) the literal triple loop of the CUDA helper (height, x, y over every pixel) on random images, for bottom only, ceiling only and both maps, with start /
// end heights below, inside and above the grey range; (3) numbers an independent Python decoder (PIL) computed for the model image of the example
// (count, sums, extremes, first and last point); (4) the error cases.
#include "vulkan_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/PointCloudFile.h>

using namespace gpu_voxels::vulkan;
namespace fs = std::filesystem;

namespace
{
	const fs::path kModels = GVL_TEST_MODEL_DIR;

	uint32_t crc32(const std::string& bytes)
	{
		uint32_t crc = 0xFFFFFFFFu;
		for (const unsigned char b : bytes)
		{
			crc ^= b;
			for (int k = 0; k < 8; ++k)
				crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
		}
		return ~crc;
	}

	void put32(std::string& s, uint32_t v)
	{
		for (int shift = 24; shift >= 0; shift -= 8)
			s.push_back(static_cast<char>((v >> shift) & 0xFF));
	}

	void put_chunk(std::string& out, const char* type, const std::string& data)
	{
		put32(out, static_cast<uint32_t>(data.size()));
		const std::string body = std::string(type, 4) + data;
		out += body;
		put32(out, crc32(body));
	}

	/// 8 bit PNG with `channels` samples per pixel (1 grey, 2 grey + alpha, 3 RGB); `samples` row major, rows top to bottom.
	std::string png_bytes(uint32_t width, uint32_t height, int channels, const std::vector<uint8_t>& samples)
	{
		const int color_type = channels == 1 ? 0 : channels == 2 ? 4 : 2;
		std::string raw;
		for (uint32_t y = 0; y < height; ++y)
		{
			raw.push_back(0); // filter: none
			for (size_t i = 0; i < size_t(width) * channels; ++i)
				raw.push_back(static_cast<char>(samples[size_t(y) * width * channels + i]));
		}
		std::string z = "\x78\x01"; // zlib header, no compression
		for (size_t pos = 0; pos < raw.size() || pos == 0;)
		{
			const size_t n = std::min<size_t>(65535, raw.size() - pos);
			const bool last = pos + n >= raw.size();
			z.push_back(last ? 1 : 0);
			z.push_back(static_cast<char>(n & 0xFF));
			z.push_back(static_cast<char>(n >> 8));
			z.push_back(static_cast<char>(~n & 0xFF));
			z.push_back(static_cast<char>((~n >> 8) & 0xFF));
			z.append(raw, pos, n);
			pos += n;
			if (last)
				break;
		}
		uint32_t a = 1, b = 0;
		for (const unsigned char c : raw)
		{
			a = (a + c) % 65521u;
			b = (b + a) % 65521u;
		}
		put32(z, (b << 16) | a);

		std::string png = "\x89PNG\r\n\x1a\n";
		std::string ihdr;
		put32(ihdr, width);
		put32(ihdr, height);
		ihdr.push_back(8);
		ihdr.push_back(static_cast<char>(color_type));
		ihdr.append(3, '\0');
		put_chunk(png, "IHDR", ihdr);
		put_chunk(png, "IDAT", z);
		put_chunk(png, "IEND", "");
		return png;
	}

	struct Image
	{
		uint32_t width, height;
		std::vector<uint8_t> grey; // row major, top row first
	};

	class HeightMapTest : public ::testing::Test
	{
	protected:
		void SetUp() override
		{
			dir_ = fs::temp_directory_path() / ("gvl_height_map_" + std::to_string(std::random_device{}()));
			fs::create_directories(dir_);
		}
		void TearDown() override { fs::remove_all(dir_); }

		void write(const std::string& name, const std::string& bytes) const { std::ofstream(dir_ / name, std::ios::binary) << bytes; }
		void write_grey(const std::string& name, const Image& image) const { write(name, png_bytes(image.width, image.height, 1, image.grey)); }

		fs::path dir_;
	};

	/// The loops of the CUDA helper, literally (height outermost, then x, then y), with its float / double mixture.
	std::vector<Point3f> cuda_loop(const Image* bottom, const Image* ceiling, uint64_t start, uint64_t end, float per_pixel, float per_grey, Point3f offset)
	{
		const Image& any = bottom ? *bottom : *ceiling;
		std::vector<Point3f> points;
		for (uint64_t h = start; h <= end; ++h)
			for (uint32_t x = 0; x < any.width; ++x)
				for (uint32_t y = 0; y < any.height; ++y)
				{
					const bool from_bottom = bottom && uint64_t(bottom->grey[size_t(y) * any.width + x]) >= h;
					const bool from_ceiling = ceiling && uint64_t(ceiling->grey[size_t(y) * any.width + x]) <= h;
					if (!from_bottom && !from_ceiling)
						continue;
					const float px = float(0.5 + x) * per_pixel, py = float(0.5 + any.height - y) * per_pixel, pz = float(0.5 + double(h)) * per_grey;
					points.push_back({ px + offset.x, py + offset.y, pz + offset.z });
				}
		return points;
	}

	Image random_image(std::mt19937& rng, uint32_t width, uint32_t height, uint32_t max_value)
	{
		Image image{ width, height, std::vector<uint8_t>(size_t(width) * height) };
		for (uint8_t& v : image.grey)
			v = static_cast<uint8_t>(rng() % (max_value + 1));
		return image;
	}

	void expect_same(const std::vector<Point3f>& got, const std::vector<Point3f>& want, const std::string& what)
	{
		ASSERT_EQ(got.size(), want.size()) << what;
		for (size_t i = 0; i < got.size(); ++i)
			if (got[i].x != want[i].x || got[i].y != want[i].y || got[i].z != want[i].z)
			{
				FAIL() << what << ": point " << i << " is " << got[i].x << "," << got[i].y << "," << got[i].z << ", expected " << want[i].x << "," << want[i].y << ","
					<< want[i].z;
			}
	}
}

// 2 x 2 bottom map, rows (top first): [3 0] / [1 2]; heights 1 .. 3, 0.5 m per pixel, 0.25 m per grey level, offset (10, 20, 30). Pixel (x, y) = (0, 0) has
// value 3 (heights 1, 2, 3), (1, 0) has 0 (none), (0, 1) has 1 (height 1), (1, 1) has 2 (heights 1, 2). The loops: h = 1: (0,0), (0,1), (1,1); h = 2: (0,0), (1,1); h = 3: (0,0).
// x = (0.5 + px) * 0.5 + 10; y = (0.5 + 2 - py) * 0.5 + 20 (row 0 is the top); z = (0.5 + h) * 0.25 + 30.
TEST_F(HeightMapTest, HandCalculatedBottomMap)
{
	write_grey("b.png", { 2, 2, { 3, 0, 1, 2 } });
	HeightMapOptions options;
	options.bottom_start_height = 1;
	options.ceiling_end_height = 3;
	options.meter_per_pixel = 0.5f;
	options.meter_per_greyshade = 0.25f;
	options.metric_offset = { 10.0f, 20.0f, 30.0f };
	const auto points = load_height_map("b.png", "", dir_, options);
	const std::vector<Point3f> want = {
		{ 10.25f, 21.25f, 30.375f }, { 10.25f, 20.75f, 30.375f }, { 10.75f, 20.75f, 30.375f }, // h = 1
		{ 10.25f, 21.25f, 30.625f }, { 10.75f, 20.75f, 30.625f },                              // h = 2
		{ 10.25f, 21.25f, 30.875f },                                                           // h = 3
	};
	expect_same(points, want, "2 x 2 map");
}

TEST_F(HeightMapTest, HandCalculatedCeilingMapAndBothMaps)
{
	// Ceiling map [2 0] / [3 3], heights 0 .. 3: a pixel gives points from its value up to the end height.
	write_grey("c.png", { 2, 2, { 2, 0, 3, 3 } });
	HeightMapOptions options;
	options.bottom_start_height = 0;
	options.ceiling_end_height = 3;
	options.meter_per_pixel = 1.0f;
	options.meter_per_greyshade = 1.0f;
	const auto ceiling_only = load_height_map("", "c.png", dir_, options);
	// pixels (x, y): (0,0) -> h 2, 3; (1,0) -> h 0 .. 3; (0,1) -> h 3; (1,1) -> h 3. Order: h, then x, then y.
	// h = 0: (1,0); h = 1: (1,0); h = 2: (0,0), (1,0); h = 3: (0,0), (0,1), (1,0), (1,1). With x = 0.5 + px, y = 2.5 - py, z = 0.5 + h.
	const std::vector<Point3f> want = {
		{ 1.5f, 2.5f, 0.5f }, { 1.5f, 2.5f, 1.5f }, { 0.5f, 2.5f, 2.5f }, { 1.5f, 2.5f, 2.5f },
		{ 0.5f, 2.5f, 3.5f }, { 0.5f, 1.5f, 3.5f }, { 1.5f, 2.5f, 3.5f }, { 1.5f, 1.5f, 3.5f },
	};
	expect_same(ceiling_only, want, "ceiling only");

	// Bottom map [1 3] / [0 3] with the same ceiling and heights 0 .. 3: pixel (0,0): bottom h 0..1, ceiling h 2..3 -> all four; (1,0): bottom 0..3,
	// ceiling 0..3 (the sets overlap, every height once); (0,1): bottom h 0 only (value 0 >= 0), ceiling h 3 -> two separate heights; (1,1): bottom 0..3 and ceiling 3.
	write_grey("b.png", { 2, 2, { 1, 3, 0, 3 } });
	const auto both = load_height_map("b.png", "c.png", dir_, options);
	EXPECT_EQ(both.size(), 4u + 4u + 2u + 4u);
	const Image bottom{ 2, 2, { 1, 3, 0, 3 } }, ceiling{ 2, 2, { 2, 0, 3, 3 } };
	expect_same(both, cuda_loop(&bottom, &ceiling, 0, 3, 1.0f, 1.0f, { 0, 0, 0 }), "both maps");
}

// One pixel with bottom value 1 and ceiling value 3, heights 0 .. 4: the bottom map gives 0, 1 and the ceiling map 3, 4; height 2 is in neither set (a gap of
// exactly one height between the two ranges must not be filled), and with the ceiling value 2 the ranges touch and give every height once.
TEST_F(HeightMapTest, TwoRangesWithAGapOfOneHeight)
{
	HeightMapOptions options;
	options.bottom_start_height = 0;
	options.ceiling_end_height = 4;
	write_grey("b.png", { 1, 1, { 1 } });
	write_grey("c.png", { 1, 1, { 3 } });
	const std::vector<Point3f> gap = { { 0.5f, 1.5f, 0.5f }, { 0.5f, 1.5f, 1.5f }, { 0.5f, 1.5f, 3.5f }, { 0.5f, 1.5f, 4.5f } };
	expect_same(load_height_map("b.png", "c.png", dir_, options), gap, "gap of one height");
	write_grey("c.png", { 1, 1, { 2 } });
	const std::vector<Point3f> touching = { { 0.5f, 1.5f, 0.5f }, { 0.5f, 1.5f, 1.5f }, { 0.5f, 1.5f, 2.5f }, { 0.5f, 1.5f, 3.5f }, { 0.5f, 1.5f, 4.5f } };
	expect_same(load_height_map("b.png", "c.png", dir_, options), touching, "touching ranges");
	write_grey("c.png", { 1, 1, { 4 } });
	const std::vector<Point3f> gap_of_two = { { 0.5f, 1.5f, 0.5f }, { 0.5f, 1.5f, 1.5f }, { 0.5f, 1.5f, 4.5f } };
	expect_same(load_height_map("b.png", "c.png", dir_, options), gap_of_two, "gap of two heights");
}

TEST_F(HeightMapTest, EqualsTheCudaLoopsOnRandomImages)
{
	std::mt19937 rng(7);
	const struct { uint64_t start, end; } ranges[] = { { 0, 255 }, { 1, 255 }, { 5, 40 }, { 100, 100 }, { 0, 0 }, { 50, 10 }, { 200, 300 }, { 256, 300 }, { 0, 400 } };
	for (const auto& range : ranges)
		for (const int mode : { 0, 1, 2 }) // bottom only, ceiling only, both
		{
			const uint32_t w = 3 + rng() % 9, h = 2 + rng() % 7;
			const Image bottom = random_image(rng, w, h, 255), ceiling = random_image(rng, w, h, 255);
			write_grey("b.png", bottom);
			write_grey("c.png", ceiling);
			HeightMapOptions options;
			options.bottom_start_height = range.start;
			options.ceiling_end_height = range.end;
			options.meter_per_pixel = 0.04f;
			options.meter_per_greyshade = 0.01f;
			options.metric_offset = { 0.5f, -0.25f, 1.0f };
			const Image* b = mode != 1 ? &bottom : nullptr;
			const Image* c = mode != 0 ? &ceiling : nullptr;
			const auto got = load_height_map(b ? "b.png" : "", c ? "c.png" : "", dir_, options);
			expect_same(got, cuda_loop(b, c, range.start, range.end, 0.04f, 0.01f, options.metric_offset),
				"mode " + std::to_string(mode) + ", heights " + std::to_string(range.start) + " .. " + std::to_string(range.end));
		}
}

TEST_F(HeightMapTest, ModelImageOfTheExample)
{
	// fzi_4cm_per_pixel.png: 1117 x 908, 8 bit grey. Heights 1 .. 255, 0.04 m per pixel, 0.01 m per grey level, like HeightmapLoader.cpp. Expected values from PIL:
	// every pixel with value v >= 1 gives v points (heights 1 .. v); the first point is pixel (2, 2) at height 1, the last the pixel (1113, 715) at height 255.
	HeightMapOptions options;
	options.bottom_start_height = 1;
	options.ceiling_end_height = 255;
	options.meter_per_pixel = 0.04f;
	options.meter_per_greyshade = 0.01f;
	const auto points = load_height_map("fzi_4cm_per_pixel.png", "", kModels, options);
	ASSERT_EQ(points.size(), 29637886u);
	double sum[3] = {};
	float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
	for (const Point3f& p : points)
	{
		const float c[3] = { p.x, p.y, p.z };
		for (int a = 0; a < 3; ++a)
		{
			sum[a] += c[a];
			lo[a] = std::min(lo[a], c[a]);
			hi[a] = std::max(hi[a], c[a]);
		}
	}
	EXPECT_NEAR(sum[0], 624580956.320019, 624580956.0 * 1e-5);
	EXPECT_NEAR(sum[1], 513757486.4799886, 513757486.0 * 1e-5);
	EXPECT_NEAR(sum[2], 35721870.16003522, 35721870.0 * 1e-5);
	EXPECT_NEAR(lo[0], 0.1f, 1e-5);
	EXPECT_NEAR(hi[0], 44.54f, 1e-4);
	EXPECT_NEAR(lo[1], 0.22f, 1e-5);
	EXPECT_NEAR(hi[1], 36.26f, 1e-4);
	EXPECT_NEAR(lo[2], 0.015f, 1e-6);
	EXPECT_NEAR(hi[2], 2.555f, 1e-5);
	EXPECT_NEAR(points.front().x, 0.1f, 1e-5);
	EXPECT_NEAR(points.front().y, 36.26f, 1e-4);
	EXPECT_NEAR(points.front().z, 0.015f, 1e-6);
	EXPECT_NEAR(points.back().x, 44.54f, 1e-4);
	EXPECT_NEAR(points.back().y, 7.74f, 1e-4);
	EXPECT_NEAR(points.back().z, 2.555f, 1e-5);
}

TEST_F(HeightMapTest, UnusableInputsAreErrors)
{
	write_grey("b.png", { 2, 2, { 1, 2, 3, 4 } });
	write_grey("wide.png", { 3, 2, { 1, 2, 3, 4, 5, 6 } });
	write_grey("tall.png", { 2, 3, { 1, 2, 3, 4, 5, 6 } });
	write("rgb.png", png_bytes(2, 2, 3, std::vector<uint8_t>(12, 9)));
	write("alpha.png", png_bytes(2, 2, 2, std::vector<uint8_t>(8, 9)));
	write("text.png", "this is not an image");
	EXPECT_THROW((void)load_height_map("missing.png", "", dir_), PointCloudFileError);
	EXPECT_THROW((void)load_height_map("rgb.png", "", dir_), PointCloudFileError) << "3 components";
	EXPECT_THROW((void)load_height_map("alpha.png", "", dir_), PointCloudFileError) << "grey with alpha: 2 components";
	EXPECT_THROW((void)load_height_map("text.png", "", dir_), PointCloudFileError);
	EXPECT_THROW((void)load_height_map("", "rgb.png", dir_), PointCloudFileError) << "the ceiling map is checked too";
	EXPECT_THROW((void)load_height_map("b.png", "wide.png", dir_), PointCloudFileError) << "widths differ";
	EXPECT_THROW((void)load_height_map("b.png", "tall.png", dir_), PointCloudFileError) << "heights differ";
	EXPECT_THROW((void)load_height_map("b.png", "missing.png", dir_), PointCloudFileError);
	EXPECT_NO_THROW((void)load_height_map("", "wide.png", dir_)) << "the ceiling map alone gives the size";

	const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
	for (const float value : { nan, inf, -inf })
		for (int field = 0; field < 5; ++field)
		{
			HeightMapOptions bad;
			float* const fields[5] = { &bad.meter_per_pixel, &bad.meter_per_greyshade, &bad.metric_offset.x, &bad.metric_offset.y, &bad.metric_offset.z };
			*fields[field] = value;
			EXPECT_THROW((void)load_height_map("b.png", "", dir_, bad), VulkanError) << "field " << field << ", value " << value;
		}
}

TEST_F(HeightMapTest, NoMapGivesNoPointsAndHugeHeightRangesAreRefused)
{
	write_grey("c.png", { 2, 2, { 0, 0, 0, 0 } });
	EXPECT_TRUE(load_height_map("", "", dir_).empty());
	HeightMapOptions options;
	options.bottom_start_height = 0;
	options.ceiling_end_height = std::numeric_limits<uint64_t>::max();
	EXPECT_THROW((void)load_height_map("", "c.png", dir_, options), VulkanError) << "every pixel would give 2^64 points (and the count wraps to 0)";
	options.ceiling_end_height = kMaxHeightMapPoints / 4 + 1; // 4 pixels, every height from 0: 4 * (2^24 + 2) points, more than the limit
	EXPECT_THROW((void)load_height_map("", "c.png", dir_, options), VulkanError) << "more than the limit";
	options.bottom_start_height = 10;
	options.ceiling_end_height = 9;
	EXPECT_TRUE(load_height_map("", "c.png", dir_, options).empty()) << "start above end";
}
