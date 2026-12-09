// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
// Licensed under the CDDL (see LICENSE.txt in the top directory).
// -- END LICENSE BLOCK ------------------------------------------------

#include <gpu_voxels/vulkan/KinectV2.h>

#ifdef GVL_WITH_KINECT

#include <cstring>

#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/libfreenect2.hpp>

namespace gpu_voxels::vulkan
{
	struct KinectV2::Impl
	{
		libfreenect2::Freenect2 freenect2; // must outlive the device
		libfreenect2::Freenect2Device* device = nullptr;
		libfreenect2::SyncMultiFrameListener listener{ libfreenect2::Frame::Depth };
		std::string serial;
		std::unique_ptr<DepthCamera> camera;
		bool started = false;

		~Impl()
		{
			if (device != nullptr)
			{
				if (started)
					device->stop();
				device->close();
			}
			// libfreenect2 owns the device object and deletes it with `freenect2`.
		}
	};

	int KinectV2::device_count()
	{
		libfreenect2::Freenect2 freenect2;
		return freenect2.enumerateDevices();
	}

	std::vector<std::string> KinectV2::serial_numbers()
	{
		libfreenect2::Freenect2 freenect2;
		const int count = freenect2.enumerateDevices();
		std::vector<std::string> serials;
		for (int i = 0; i < count; ++i)
			serials.push_back(freenect2.getDeviceSerialNumber(i));
		return serials;
	}

	KinectV2::KinectV2(const Options& options) : impl_(std::make_unique<Impl>())
	{
		Impl& impl = *impl_;
		const int count = impl.freenect2.enumerateDevices();
		if (count <= 0)
			throw VulkanError("KinectV2: no Kinect v2 device found (USB 3 port, libusb driver such as WinUSB installed with Zadig on Windows)");
		impl.serial = options.serial_number.empty() ? impl.freenect2.getDefaultDeviceSerialNumber() : options.serial_number;
		impl.device = impl.freenect2.openDevice(impl.serial);
		if (impl.device == nullptr)
			throw VulkanError("KinectV2: the device " + impl.serial + " could not be opened");
		impl.device->setIrAndDepthFrameListener(&impl.listener);
		if (!impl.device->startStreams(false, true))
			throw VulkanError("KinectV2: the depth stream of " + impl.serial + " did not start");
		impl.started = true;
		const libfreenect2::Freenect2Device::IrCameraParams ir = impl.device->getIrCameraParams();
		impl.camera = std::make_unique<DepthCamera>(DepthCameraParams{ ir.fx, ir.fy, ir.cx, ir.cy, ir.k1, ir.k2, ir.k3, ir.p1, ir.p2 });
	}

	KinectV2::~KinectV2() = default;
	KinectV2::KinectV2(KinectV2&&) noexcept = default;
	KinectV2& KinectV2::operator=(KinectV2&&) noexcept = default;

	const std::string& KinectV2::serial_number() const { return impl_->serial; }
	const DepthCamera& KinectV2::camera() const { return *impl_->camera; }

	bool KinectV2::next_depth_frame(std::vector<float>& raw_depth_mm, int timeout_ms)
	{
		libfreenect2::FrameMap frames;
		if (!impl_->listener.waitForNewFrame(frames, timeout_ms))
			return false;
		libfreenect2::Frame* const depth = libfreenect2::getFrame(frames, libfreenect2::Frame::Depth);
		const bool usable = depth != nullptr && depth->width == kKinectV2DepthWidth && depth->height == kKinectV2DepthHeight && depth->bytes_per_pixel == sizeof(float);
		if (usable)
		{
			raw_depth_mm.resize(size_t(kKinectV2DepthWidth) * kKinectV2DepthHeight);
			std::memcpy(raw_depth_mm.data(), depth->data, raw_depth_mm.size() * sizeof(float));
		}
		impl_->listener.release(frames);
		if (!usable)
			throw VulkanError("KinectV2: the depth frame is not 512 x 424 floats");
		return true;
	}

	std::optional<std::vector<Point3f>> KinectV2::next_point_cloud(int timeout_ms, bool drop_invalid)
	{
		std::vector<float> raw;
		if (!next_depth_frame(raw, timeout_ms))
			return std::nullopt;
		return impl_->camera->point_cloud(raw, drop_invalid);
	}
}

#endif // GVL_WITH_KINECT
