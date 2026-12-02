// K45 reproducer: plain Vulkan 1.1 (C API), no gpu_voxels code. Many tiny compute submissions count visited cells of
// staircase "rays" into one multi-MB storage buffer with atomicAdd; the host compares the result with a CPU histogram.
// On the Intel UHD (i5-10210U) the result is now and then wrong, see Agent/Analysis/2026-11-07_uhd_return_ray_cast_flake.md (K45).
//
// k45_repro [--calls N] [--submissions N] [--max-len N] [--grid X Y Z] [--mode fence|batch|single] [--barrier]
//           [--plain] [--validation] [--device I] [--seed S] [--chunk N] [--memory device|host] [--memory-type N]
//   mode fence  : one command buffer per submission, fence wait after each (the failing pattern of the octree test)
//   mode batch  : one command buffer per submission, all submitted back to back, one wait at the end
//   mode single : all dispatches in ONE command buffer (never failed in the octree experiments)
//   --barrier   : full memory barrier at the start and the end of every command buffer (single: between dispatches)
//   --plain     : counts[i] += 1 instead of atomicAdd (shows the same effect or not)
//   --chunk N   : dispatches per submission (default 1; the octree test used 1 and 1000)
//   --memory M  : memory type of the counts buffer: device = DEVICE_LOCAL without HOST_VISIBLE (default, like VMA AUTO_PREFER_DEVICE),
//                 host = HOST_VISIBLE | HOST_COHERENT, not DEVICE_LOCAL if the device offers such a type
// Exit code 0: every call matched, 1: at least one wrong call, 2: setup error.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef K45_SHADER_PATH
#define K45_SHADER_PATH "k45_stress.comp.spv"
#endif

namespace
{
	[[noreturn]] void fail(const char* what, VkResult r = VK_SUCCESS)
	{
		std::fprintf(stderr, "k45_repro: %s (VkResult %d)\n", what, int(r));
		std::exit(2);
	}
#define VK(call) do { const VkResult r_ = (call); if (r_ != VK_SUCCESS) fail(#call, r_); } while (0)

	struct Push
	{
		int32_t start[4];
		int32_t dir[4];
		int32_t size[4];
		uint32_t len[4];
	};

	struct Options
	{
		int calls = 30;
		int submissions = 3000;
		int max_len = 250;
		int grid[3] = { 128, 128, 35 };
		std::string mode = "fence";
		bool barrier = false;
		bool plain = false;
		bool validation = false;
		int device = -1;
		uint64_t seed = 21;
		int chunk = 1;
		std::string memory = "device";
		int memory_type = -1;
	};

	Options parse(int argc, char** argv)
	{
		Options o;
		for (int i = 1; i < argc; ++i)
		{
			const std::string a = argv[i];
			auto next = [&]() -> const char* { if (i + 1 >= argc) fail(("missing value for " + a).c_str()); return argv[++i]; };
			if (a == "--calls") o.calls = std::atoi(next());
			else if (a == "--submissions") o.submissions = std::atoi(next());
			else if (a == "--max-len") o.max_len = std::atoi(next());
			else if (a == "--grid") { o.grid[0] = std::atoi(next()); o.grid[1] = std::atoi(next()); o.grid[2] = std::atoi(next()); }
			else if (a == "--mode") o.mode = next();
			else if (a == "--barrier") o.barrier = true;
			else if (a == "--plain") o.plain = true;
			else if (a == "--validation") o.validation = true;
			else if (a == "--device") o.device = std::atoi(next());
			else if (a == "--seed") o.seed = std::strtoull(next(), nullptr, 10);
			else if (a == "--chunk") o.chunk = std::atoi(next());
			else if (a == "--memory") o.memory = next();
			else if (a == "--memory-type") o.memory_type = std::atoi(next());
			else fail(("unknown option " + a).c_str());
		}
		if (o.mode != "fence" && o.mode != "batch" && o.mode != "single")
			fail("mode must be fence, batch or single");
		if (o.memory != "device" && o.memory != "host")
			fail("memory must be device or host");
		if (o.calls < 1 || o.submissions < 1 || o.max_len < 3 || o.chunk < 1)
			fail("calls, submissions, chunk >= 1 and max-len >= 3 required");
		return o;
	}

	uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid)
	{
		for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
			if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want && !(props.memoryTypes[i].propertyFlags & avoid))
				return i;
		return UINT32_MAX;
	}

	struct Buffer
	{
		VkBuffer buffer = VK_NULL_HANDLE;
		VkDeviceMemory memory = VK_NULL_HANDLE;
		void* mapped = nullptr;
		VkMemoryPropertyFlags flags = 0;
	};

	Buffer make_buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties& mem, VkDeviceSize size, VkBufferUsageFlags usage, bool host, bool force_host_type = false, int forced_type = -1)
	{
		Buffer b;
		VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bi.size = size;
		bi.usage = usage;
		bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		VK(vkCreateBuffer(device, &bi, nullptr, &b.buffer));
		VkMemoryRequirements req;
		vkGetBufferMemoryRequirements(device, b.buffer, &req);
		uint32_t type = UINT32_MAX;
		if (forced_type >= 0)
		{
			if (uint32_t(forced_type) >= mem.memoryTypeCount || !(req.memoryTypeBits & (1u << forced_type))) fail("memory type not usable for the buffer");
			type = uint32_t(forced_type);
		}
		else if (force_host_type)
		{
			// host visible and coherent, preferably NOT device local
			const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
			type = find_memory_type(mem, req.memoryTypeBits, want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
			if (type == UINT32_MAX) type = find_memory_type(mem, req.memoryTypeBits, want, 0);
		}
		else if (host)
		{
			const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
			type = find_memory_type(mem, req.memoryTypeBits, vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
			if (type == UINT32_MAX) type = find_memory_type(mem, req.memoryTypeBits, vis, 0);
		}
		else
		{
			// like VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE: device local, preferably not host visible
			type = find_memory_type(mem, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
			if (type == UINT32_MAX) type = find_memory_type(mem, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
		}
		if (type == UINT32_MAX) fail("no suitable memory type");
		b.flags = mem.memoryTypes[type].propertyFlags;
		VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
		ai.allocationSize = req.size;
		ai.memoryTypeIndex = type;
		VK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
		VK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
		if (host) VK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
		return b;
	}

	std::vector<uint32_t> read_spirv(const std::string& path)
	{
		std::ifstream f(path, std::ios::binary | std::ios::ate);
		if (!f) fail(("cannot open shader " + path).c_str());
		const size_t bytes = size_t(f.tellg());
		std::vector<uint32_t> words(bytes / 4);
		f.seekg(0);
		f.read(reinterpret_cast<char*>(words.data()), std::streamsize(bytes));
		return words;
	}

	void memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags srcAccess, VkPipelineStageFlags dst, VkAccessFlags dstAccess)
	{
		VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
		mb.srcAccessMask = srcAccess;
		mb.dstAccessMask = dstAccess;
		vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
	}
}

int main(int argc, char** argv)
{
	const Options opt = parse(argc, argv);

	// instance
	std::vector<const char*> layers;
	if (opt.validation)
	{
		uint32_t n = 0;
		vkEnumerateInstanceLayerProperties(&n, nullptr);
		std::vector<VkLayerProperties> props(n);
		vkEnumerateInstanceLayerProperties(&n, props.data());
		for (const auto& p : props)
			if (std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation") == 0)
				layers.push_back("VK_LAYER_KHRONOS_validation");
		if (layers.empty()) fail("--validation: VK_LAYER_KHRONOS_validation not found");
	}
	VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.apiVersion = VK_API_VERSION_1_1;
	VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ici.pApplicationInfo = &app;
	ici.enabledLayerCount = uint32_t(layers.size());
	ici.ppEnabledLayerNames = layers.data();
	VkInstance instance;
	VK(vkCreateInstance(&ici, nullptr, &instance));

	// physical device: --device, else the first integrated / discrete GPU
	uint32_t ndev = 0;
	VK(vkEnumeratePhysicalDevices(instance, &ndev, nullptr));
	std::vector<VkPhysicalDevice> devs(ndev);
	VK(vkEnumeratePhysicalDevices(instance, &ndev, devs.data()));
	if (ndev == 0) fail("no Vulkan device");
	VkPhysicalDevice phys = VK_NULL_HANDLE;
	for (uint32_t i = 0; i < ndev; ++i)
	{
		VkPhysicalDeviceProperties p;
		vkGetPhysicalDeviceProperties(devs[i], &p);
		std::printf("device %u: %s (type %d, driver 0x%08x)\n", i, p.deviceName, int(p.deviceType), p.driverVersion);
		if (opt.device == int(i) || (opt.device < 0 && !phys && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU))
			phys = devs[i];
	}
	if (!phys) fail("device not found");
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(phys, &props);
	std::printf("using: %s, API %u.%u.%u, validation %s\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
		VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), opt.validation ? "on" : "off");
	VkPhysicalDeviceMemoryProperties mem;
	vkGetPhysicalDeviceMemoryProperties(phys, &mem);
	for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
		std::printf("memory type %u: flags 0x%x heap %u (%.0f MB)\n", i, mem.memoryTypes[i].propertyFlags, mem.memoryTypes[i].heapIndex,
			double(mem.memoryHeaps[mem.memoryTypes[i].heapIndex].size) / 1048576.0);

	uint32_t nq = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
	std::vector<VkQueueFamilyProperties> qprops(nq);
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qprops.data());
	uint32_t family = UINT32_MAX;
	for (uint32_t i = 0; i < nq; ++i)
		if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
	if (family == UINT32_MAX) fail("no compute queue");

	const float prio = 1.0f;
	VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qci.queueFamilyIndex = family;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	VkDevice device;
	VK(vkCreateDevice(phys, &dci, nullptr, &device));
	VkQueue queue;
	vkGetDeviceQueue(device, family, 0, &queue);

	// buffers
	const size_t cells = size_t(opt.grid[0]) * opt.grid[1] * opt.grid[2];
	const VkDeviceSize bytes = cells * 4;
	if (bytes > props.limits.maxStorageBufferRange) fail("grid exceeds maxStorageBufferRange");
	Buffer counts = make_buffer(device, mem, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, opt.memory == "host", opt.memory_type);
	Buffer staging = make_buffer(device, mem, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
	std::printf("counts buffer %.2f MB (%zu cells), memory type flags 0x%x\n", double(bytes) / 1048576.0, cells, counts.flags);

	// pipeline
	const std::vector<uint32_t> spv = read_spirv(K45_SHADER_PATH);
	VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smi.codeSize = spv.size() * 4;
	smi.pCode = spv.data();
	VkShaderModule module;
	VK(vkCreateShaderModule(device, &smi, nullptr, &module));
	VkDescriptorSetLayoutBinding binding{ 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
	VkDescriptorSetLayoutCreateInfo dsli{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dsli.bindingCount = 1;
	dsli.pBindings = &binding;
	VkDescriptorSetLayout dsl;
	VK(vkCreateDescriptorSetLayout(device, &dsli, nullptr, &dsl));
	VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push) };
	VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pli.setLayoutCount = 1;
	pli.pSetLayouts = &dsl;
	pli.pushConstantRangeCount = 1;
	pli.pPushConstantRanges = &pcr;
	VkPipelineLayout layout;
	VK(vkCreatePipelineLayout(device, &pli, nullptr, &layout));
	VkBool32 atomic_value = opt.plain ? VK_FALSE : VK_TRUE;
	VkSpecializationMapEntry entry{ 0, 0, sizeof(VkBool32) };
	VkSpecializationInfo spec{ 1, &entry, sizeof(VkBool32), &atomic_value };
	VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", &spec };
	cpi.layout = layout;
	VkPipeline pipeline;
	VK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline));

	VkDescriptorPoolSize psize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
	VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dpi.maxSets = 1;
	dpi.poolSizeCount = 1;
	dpi.pPoolSizes = &psize;
	VkDescriptorPool dpool;
	VK(vkCreateDescriptorPool(device, &dpi, nullptr, &dpool));
	VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dsai.descriptorPool = dpool;
	dsai.descriptorSetCount = 1;
	dsai.pSetLayouts = &dsl;
	VkDescriptorSet dset;
	VK(vkAllocateDescriptorSets(device, &dsai, &dset));
	VkDescriptorBufferInfo dbi{ counts.buffer, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet wds{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	wds.dstSet = dset;
	wds.descriptorCount = 1;
	wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	wds.pBufferInfo = &dbi;
	vkUpdateDescriptorSets(device, 1, &wds, 0, nullptr);

	// commands
	VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpci.queueFamilyIndex = family;
	VkCommandPool pool;
	VK(vkCreateCommandPool(device, &cpci, nullptr, &pool));
	const int submissions_per_call = (opt.submissions + opt.chunk - 1) / opt.chunk;
	const int ncb = opt.mode == "batch" ? submissions_per_call : 1;
	std::vector<VkCommandBuffer> cbs(size_t(ncb) + 1); // [0] utility, [1..] dispatch buffers
	VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	cbai.commandPool = pool;
	cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cbai.commandBufferCount = uint32_t(cbs.size());
	VK(vkAllocateCommandBuffers(device, &cbai, cbs.data()));
	VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence fence;
	VK(vkCreateFence(device, &fci, nullptr, &fence));

	auto submit_wait = [&](VkCommandBuffer cb) {
		VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		si.commandBufferCount = 1;
		si.pCommandBuffers = &cb;
		VK(vkQueueSubmit(queue, 1, &si, fence));
		VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
		VK(vkResetFences(device, 1, &fence));
	};
	auto begin = [&](VkCommandBuffer cb) {
		VK(vkResetCommandBuffer(cb, 0));
		VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		VK(vkBeginCommandBuffer(cb, &bi));
	};
	auto record_dispatches = [&](VkCommandBuffer cb, const std::vector<Push>& rays, size_t first, size_t count, bool barrier_between) {
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
		for (size_t k = 0; k < count; ++k)
		{
			if (barrier_between && k > 0)
				memory_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
			vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &rays[first + k]);
			vkCmdDispatch(cb, 1, 1, 1);
		}
	};

	std::printf("mode %s, %d submissions of %d dispatch(es) per call (%d rays), %d calls, max ray length %d, %s%s\n", opt.mode.c_str(),
		opt.mode == "single" ? 1 : submissions_per_call, opt.mode == "single" ? opt.submissions : opt.chunk, opt.submissions, opt.calls,
		opt.max_len, opt.plain ? "plain +=" : "atomicAdd", opt.barrier ? ", barriers" : "");

	int wrong_calls = 0;
	std::mt19937_64 rng(opt.seed);
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<uint32_t> expected(cells);
	for (int call = 0; call < opt.calls; ++call)
	{
		// rays and CPU histogram
		std::vector<Push> rays(size_t(opt.submissions));
		std::fill(expected.begin(), expected.end(), 0u);
		for (auto& r : rays)
		{
			for (int a = 0; a < 3; ++a)
			{
				r.start[a] = int32_t(rng() % uint64_t(opt.grid[a]));
				r.dir[a] = (rng() & 1) ? 1 : -1;
				r.size[a] = opt.grid[a];
			}
			r.start[3] = r.dir[3] = r.size[3] = 0;
			r.len[0] = uint32_t(opt.max_len / 2 + rng() % uint64_t(opt.max_len - opt.max_len / 2 + 1));
			r.len[1] = r.len[2] = r.len[3] = 0;
			int c[3] = { r.start[0], r.start[1], r.start[2] };
			for (uint32_t k = 0; k < r.len[0]; ++k)
			{
				++expected[size_t(c[0]) + size_t(opt.grid[0]) * (size_t(c[1]) + size_t(opt.grid[1]) * size_t(c[2]))];
				const int axis = int(k % 3);
				c[axis] = (c[axis] + r.dir[axis] + opt.grid[axis]) % opt.grid[axis];
			}
		}

		// clear
		VkCommandBuffer util = cbs[0];
		begin(util);
		vkCmdFillBuffer(util, counts.buffer, 0, VK_WHOLE_SIZE, 0);
		memory_barrier(util, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		VK(vkEndCommandBuffer(util));
		submit_wait(util);

		// rays
		const VkAccessFlags rw = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
		auto all_barrier = [&](VkCommandBuffer cb) {
			memory_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
				VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
		};
		(void)rw;
		if (opt.mode == "single")
		{
			VkCommandBuffer cb = cbs[1];
			begin(cb);
			if (opt.barrier) all_barrier(cb);
			record_dispatches(cb, rays, 0, rays.size(), opt.barrier);
			if (opt.barrier) all_barrier(cb);
			VK(vkEndCommandBuffer(cb));
			submit_wait(cb);
		}
		else if (opt.mode == "fence")
		{
			for (size_t first = 0; first < rays.size(); first += size_t(opt.chunk))
			{
				VkCommandBuffer cb = cbs[1];
				begin(cb);
				if (opt.barrier) all_barrier(cb);
				record_dispatches(cb, rays, first, std::min<size_t>(size_t(opt.chunk), rays.size() - first), false);
				if (opt.barrier) all_barrier(cb);
				VK(vkEndCommandBuffer(cb));
				submit_wait(cb);
			}
		}
		else // batch
		{
			size_t idx = 1;
			for (size_t first = 0; first < rays.size(); first += size_t(opt.chunk), ++idx)
			{
				VkCommandBuffer cb = cbs[idx];
				begin(cb);
				if (opt.barrier) all_barrier(cb);
				record_dispatches(cb, rays, first, std::min<size_t>(size_t(opt.chunk), rays.size() - first), false);
				if (opt.barrier) all_barrier(cb);
				VK(vkEndCommandBuffer(cb));
				VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
				si.commandBufferCount = 1;
				si.pCommandBuffers = &cb;
				VK(vkQueueSubmit(queue, 1, &si, idx == cbs.size() - 1 ? fence : VK_NULL_HANDLE));
			}
			VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
			VK(vkResetFences(device, 1, &fence));
		}

		// readback
		begin(util);
		memory_barrier(util, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		const VkBufferCopy region{ 0, 0, bytes };
		vkCmdCopyBuffer(util, counts.buffer, staging.buffer, 1, &region);
		VK(vkEndCommandBuffer(util));
		submit_wait(util);
		if (!(staging.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
		{
			VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, staging.memory, 0, VK_WHOLE_SIZE };
			VK(vkInvalidateMappedMemoryRanges(device, 1, &range));
		}

		// compare
		const auto* got = static_cast<const uint32_t*>(staging.mapped);
		size_t bad = 0;
		int64_t sum_diff = 0;
		std::string detail;
		for (size_t i = 0; i < cells; ++i)
		{
			sum_diff += int64_t(got[i]) - int64_t(expected[i]);
			if (got[i] != expected[i] && bad++ < 8)
				detail += " [cell " + std::to_string(i) + " byte " + std::to_string(i * 4) + " (page " + std::to_string(i * 4 / 4096) + "+" +
					std::to_string(i * 4 % 4096) + "): " + std::to_string(got[i]) + " vs " + std::to_string(expected[i]) + "]";
		}
		if (bad)
		{
			++wrong_calls;
			std::printf("call %d WRONG: %zu of %zu cells differ, sum difference %lld:%s\n", call, bad, cells, static_cast<long long>(sum_diff), detail.c_str());
		}
		else
			std::printf("call %d ok\n", call);
		std::fflush(stdout);
	}
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::printf("RESULT: %d of %d calls wrong (%d submissions per call, %.1f s)\n", wrong_calls, opt.calls, opt.submissions, seconds);

	vkDeviceWaitIdle(device);
	vkDestroyFence(device, fence, nullptr);
	vkDestroyCommandPool(device, pool, nullptr);
	vkDestroyDescriptorPool(device, dpool, nullptr);
	vkDestroyPipeline(device, pipeline, nullptr);
	vkDestroyPipelineLayout(device, layout, nullptr);
	vkDestroyDescriptorSetLayout(device, dsl, nullptr);
	vkDestroyShaderModule(device, module, nullptr);
	vkUnmapMemory(device, staging.memory);
	vkDestroyBuffer(device, staging.buffer, nullptr);
	vkFreeMemory(device, staging.memory, nullptr);
	vkDestroyBuffer(device, counts.buffer, nullptr);
	vkFreeMemory(device, counts.memory, nullptr);
	vkDestroyDevice(device, nullptr);
	vkDestroyInstance(instance, nullptr);
	return wrong_calls ? 1 : 0;
}
