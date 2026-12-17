// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

/*!\file
 * \brief  gvl_kinect_demo: the live version of the old DistanceKinectDemo on the Vulkan backend: a Kinect v2 streams depth frames, every frame is moved
 *         into the world frame, inserted into a distance map (parallel banding) and into a bit map, and shown in the in-process viewer window.
 *
 * \code
 *   gvl_kinect_demo [--id <serial>] [--png <out.png> [--size WxH] [--warmup N]] [--frames N] [--no-vsync] [--validation]
 * \endcode
 * Like the old program: a map of 256^3 voxels of 1 cm, the transform "rotation about x by -90 degrees, translation (2, 0, 1)", two measurement points at the
 * voxels (40, 100, 50) and (160, 100, 50), parallel banding with m1 = 1, m2 = 1, m3 = 4. Differences: the viewer cannot draw a distance map, so the
 * obstacles are shown as the voxels of a bit map and the clearance of a measurement point as a sphere around it whose radius is the distance to the
 * nearest obstacle (a point inside an obstacle has a clearance of 0 and no sphere); the clearances are also printed once a second and put in the
 * window title. Keys 1 / 2 / 3 hide and show the layers (obstacles, measurement points, clearances), the other keys are those of gvl_viewer.
 * Needs the build option GVL_WITH_KINECT and the UsbDk driver (libfreenect2 selects the UsbDk backend of libusb on Windows).
 */

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gpu_voxels/vulkan/DistanceVoxelMap.h>
#include <gpu_voxels/vulkan/GpuVoxels.h>
#include <gpu_voxels/vulkan/KinectV2.h>
#include <gpu_voxels/vulkan/Log.h>
#include <gpu_voxels/vulkan/MetaPointCloud.h>
#include <gpu_voxels/vulkan_view/ImageFile.h>
#include <gpu_voxels/vulkan_view/Viewer.h>
#include <gpu_voxels/vulkan_view/ViewerScene.h>
#include <gpu_voxels/vulkan_viewer/ViewerWindow.h>

using namespace gpu_voxels::vulkan;

namespace
{
	struct Arguments
	{
		std::string serial;       ///< empty: the first device
		std::string png;          ///< a file: render one image offscreen (no window) after `warmup` frames and stop
		uint32_t width = 1280, height = 800;
		uint64_t frames = 0;      ///< 0 = until the window is closed
		uint32_t warmup = 30;     ///< --png: depth frames to skip first (the sensor needs a moment to settle)
		bool vsync = true;
		bool validation = false;
	};

	Arguments parse(int argc, char** argv)
	{
		Arguments a;
		for (int i = 1; i < argc; ++i)
		{
			const std::string arg = argv[i];
			const auto value = [&]() -> std::string
			{
				if (i + 1 >= argc)
					throw std::runtime_error("missing value for " + arg);
				return argv[++i];
			};
			if (arg == "--id") a.serial = value();
			else if (arg == "--png") a.png = value();
			else if (arg == "--size")
			{
				const std::string size = value();
				const auto x = size.find('x');
				if (x == std::string::npos)
					throw std::runtime_error("--size expects <W>x<H>");
				a.width = static_cast<uint32_t>(std::stoul(size.substr(0, x)));
				a.height = static_cast<uint32_t>(std::stoul(size.substr(x + 1)));
			}
			else if (arg == "--warmup") a.warmup = static_cast<uint32_t>(std::stoul(value()));
			else if (arg == "--frames") a.frames = std::stoull(value());
			else if (arg == "--no-vsync") a.vsync = false;
			else if (arg == "--validation") a.validation = true;
			else throw std::runtime_error("unknown argument " + arg);
		}
		return a;
	}

	constexpr uint32_t kDim = 256;
	constexpr float kSide = 0.01f;
	const Coord3ui kMeasurementPoints[2] = { { 40, 100, 50 }, { 160, 100, 50 } };

	/// The transform of the old demo: rotation about x by -pi / 2 (camera z = depth becomes world y, camera y = down becomes -z), then (2, 0, 1).
	Matrix4f kinect_to_world()
	{
		const double angle = -1.5707963267948966;
		Matrix4f tf = Matrix4f::identity();
		tf(1, 1) = static_cast<float>(std::cos(angle));
		tf(1, 2) = static_cast<float>(-std::sin(angle));
		tf(2, 1) = static_cast<float>(std::sin(angle));
		tf(2, 2) = static_cast<float>(std::cos(angle));
		tf(0, 3) = 2.0f;
		tf(1, 3) = 0.0f;
		tf(2, 3) = 1.0f;
		return tf;
	}

	struct Clearance
	{
		bool known = false;     ///< false: no obstacle in the map at all
		float metres = 0.0f;
	};

	int run(const Arguments& a)
	{
		const bool window_mode = a.png.empty();
		// A Kinect sees farther than the map (2.56 m): the warning "points outside the map" of every insert would come 30 times a second; the program
		// prints the number itself.
		set_log_level(LogLevel::Error);
		if (KinectV2::device_count() == 0)
		{
			std::cerr << "no Kinect v2 found (USB 3 port, UsbDk driver installed)\n";
			return 2;
		}
		KinectV2::Options kinect_options;
		kinect_options.serial_number = a.serial;
		KinectV2 kinect(kinect_options);
		std::cout << "Kinect v2 " << kinect.serial_number() << ", fx " << kinect.camera().params().fx << "\n";

		ContextCreateInfo base;
		base.enable_validation = a.validation;
		base.enable_graphics = true;
		Context context(window_mode ? ViewerWindow::context_requirements(base) : base);
		GpuVoxels gvl(context);
		gvl.initialize({ kDim, kDim, kDim }, kSide);
		const GpuVoxelsMapSharedPtr distance_map = gvl.add_map(MT_DISTANCE_VOXELMAP, "pbaDistanceVoxmap");
		gvl.add_map(MT_BITVECTOR_VOXELMAP, "obstacles");   // what the viewer can draw
		DistanceVoxelMap& pba = *distance_map->as<DistanceVoxelMap>();

		std::vector<Point3f> marker_centres;
		for (const Coord3ui& c : kMeasurementPoints)
			marker_centres.push_back({ (static_cast<float>(c.x) + 0.5f) * kSide, (static_cast<float>(c.y) + 0.5f) * kSide, (static_cast<float>(c.z) + 0.5f) * kSide });
		gvl.add_primitives(ePRIM_SPHERE, "measurementPoints");
		gvl.modify_primitives("measurementPoints", marker_centres, 0.05f);
		gvl.add_primitives(ePRIM_SPHERE, "clearanceA");
		gvl.add_primitives(ePRIM_SPHERE, "clearanceB");
		const char* const clearance_arrays[2] = { "clearanceA", "clearanceB" };

		ViewerScene scene(gvl, 1u << 22);
		MapStyle obstacle_style;
		obstacle_style.palette = BitPalette::defaults();
		scene.show_map("obstacles", obstacle_style);
		scene.show_primitives("measurementPoints", pack_colour(255, 255, 255));
		scene.show_primitives("clearanceA", pack_colour(60, 200, 90));
		scene.show_primitives("clearanceB", pack_colour(240, 150, 40));

		const Matrix4f tf = kinect_to_world();
		std::optional<MetaPointCloud> cloud;
		uint32_t frames_seen = 0, points_in_frame = 0, outside = 0;
		Clearance clearances[2];

		// One new depth frame -> maps, clearances, spheres. \return false on a timeout (nothing changed)
		const auto process_frame = [&](int timeout_ms) -> bool
		{
			const auto points = kinect.next_point_cloud(timeout_ms, true);
			if (!points)
				return false;
			++frames_seen;
			points_in_frame = static_cast<uint32_t>(points->size());
			if (points->empty())
				return true;
			if (!cloud)
			{
				const std::vector<std::vector<Point3f>> clouds{ *points };
				cloud.emplace(context, std::span<const std::vector<Point3f>>(clouds));
			}
			else
				cloud->update_cloud(0, *points);
			cloud->transform_self(tf);

			pba.clear_map();
			outside = pba.insert_meta_point_cloud(*cloud, eBVM_OCCUPIED);
			pba.compute_distances(DistanceAlgorithm::ParallelBanding, { 1, 1, 4 });
			gvl.clear_map("obstacles");
			gvl.insert_meta_point_cloud_into_map(*cloud, "obstacles", eBVM_OCCUPIED);

			for (int i = 0; i < 2; ++i)
			{
				const int32_t squared = pba.squared_obstacle_distance(kMeasurementPoints[i]);
				clearances[i].known = squared != DistanceVoxelMap::kMaxObstacleDistance;
				clearances[i].metres = clearances[i].known ? std::sqrt(static_cast<float>(squared)) * kSide : 0.0f;
				// the sphere of the clearance: diameter = twice the distance to the nearest obstacle (nothing to draw at 0 or without obstacles)
				const std::vector<Point3f> centre{ marker_centres[static_cast<size_t>(i)] };
				gvl.modify_primitives(clearance_arrays[i], centre, clearances[i].known && clearances[i].metres > 0.0f ? 2.0f * clearances[i].metres : 0.0f);
				gvl.visualize_primitives_array(clearance_arrays[i], true);
			}
			gvl.visualize_map("obstacles", true);
			return true;
		};

		const auto clearance_text = [&]
		{
			std::string text;
			for (int i = 0; i < 2; ++i)
			{
				text += (i ? "; point " : "point ") + std::to_string(i + 1) + ": ";
				text += clearances[i].known ? std::to_string(clearances[i].metres).substr(0, 5) + " m" : std::string("no obstacle");
			}
			return text;
		};

		OrbitCamera camera;
		camera.frame({ 0.0f, 0.0f, 0.0f }, scene.world_size());
		RenderOptions render_options;

		if (!window_mode)
		{
			// headless: wait for `warmup` frames (the first ones of a Kinect are poor), then one more, render it and stop
			for (uint32_t got = 0, tries = 0; got <= a.warmup; ++tries)
			{
				if (tries > a.warmup + 600)
				{
					std::cerr << "no depth frames from the Kinect\n";
					return 3;
				}
				if (process_frame(1000))
					++got;
			}
			std::cout << "points " << points_in_frame << " (outside the map: " << outside << "), " << clearance_text() << "\n";
			VoxelRenderer renderer(context, OffscreenTarget::kColourFormat);
			OffscreenTarget target(context, a.width, a.height);
			const auto buffers = scene.buffers();
			target.render(renderer, camera.camera(), buffers, render_options);
			write_png(a.png, a.width, a.height, target.read_rgba());
			std::cout << "wrote " << a.png << "\n";
			return 0;
		}

		ViewerWindowOptions options;
		options.width = a.width;
		options.height = a.height;
		options.vsync = a.vsync;
		ViewerWindow window(context, options);
		window.camera() = camera;
		window.set_home_camera();
		window.render_options() = render_options;
		window.set_key_handler([&](int key)
		{
			if (key >= '1' && key <= '3')
			{
				// the layers: 1 obstacles, 2 measurement points, 3 clearances (both spheres)
				if (key == '3')
				{
					scene.toggle_visible(2);
					scene.toggle_visible(3);
				}
				else
					scene.toggle_visible(static_cast<std::size_t>(key - '1'));
			}
		});

		auto last_report = std::chrono::steady_clock::now();
		uint32_t frames_at_report = 0;
		while (!window.should_close() && (a.frames == 0 || window.frames_presented() < a.frames))
		{
			window.poll_events();
			process_frame(15);   // a frame of the sensor if one is ready, otherwise draw the last result again
			const auto buffers = scene.buffers();
			window.draw(buffers);
			const auto now = std::chrono::steady_clock::now();
			if (now - last_report >= std::chrono::seconds(1))
			{
				const double seconds = std::chrono::duration<double>(now - last_report).count();
				const double fps = static_cast<double>(frames_seen - frames_at_report) / seconds;
				frames_at_report = frames_seen;
				last_report = now;
				std::cout << "depth frames " << std::lround(fps) << "/s, points " << points_in_frame << " (outside the map: " << outside << "), " << clearance_text() << std::endl;
				window.set_title("gvl_kinect_demo - " + std::to_string(std::lround(fps)) + " depth frames/s, " + clearance_text() + " (keys 1 obstacles, 2 points, 3 clearances)");
			}
		}
		std::cout << "frames: " << window.frames_presented() << ", depth frames: " << frames_seen << "\n";
		return 0;
	}
}

int main(int argc, char** argv)
{
	try
	{
		return run(parse(argc, argv));
	}
	catch (const std::exception& e)
	{
		std::cerr << "gvl_kinect_demo: " << e.what() << "\n";
		return 1;
	}
}
