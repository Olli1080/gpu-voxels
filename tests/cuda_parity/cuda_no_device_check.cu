// K11: GpuVoxels::getInstance() without a usable CUDA device. It used to end the process with exit(123); now it throws std::runtime_error and leaves the singleton
// unset, so a second call tries (and throws) again. Run it with CUDA_VISIBLE_DEVICES=-1 (no device: prints "exception" twice, exit code 0) and without (prints "created").
// Usage: cuda_no_device_check
#include <cstdio>
#include <stdexcept>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	for (int attempt = 0; attempt < 2; ++attempt)
	{
		try
		{
			gpu_voxels::GpuVoxelsSharedPtr gvl = gpu_voxels::GpuVoxels::getInstance();
			std::printf("attempt %d: created\n", attempt);
		}
		catch (const std::runtime_error& e)
		{
			std::printf("attempt %d: exception: %s\n", attempt, e.what());
		}
	}
	return 0;
}
