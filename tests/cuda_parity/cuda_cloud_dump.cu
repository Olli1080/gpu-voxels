// CUDA parity, scenario 16: PointCloud::transform / scale and the names of a MetaPointCloud (inputs: parity_cloud_inputs.h).
// The output is stored in tests/cuda_parity/golden/cloud_cuda.txt and compared by tests/vulkan/test_cuda_parity_cloud.cpp.
// Usage: cuda_cloud_dump <scratch directory for the .xyz files> > cloud_cuda.txt     (an extra argument "raw" prints the points of every case on stderr)
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <gpu_voxels/GpuVoxels.h>
#include <gpu_voxels/helpers/MetaPointCloud.h>
#include <gpu_voxels/helpers/PointCloud.h>
#include <gpu_voxels/logging/logging_gpu_voxels.h>

#include "parity_cloud_inputs.h"

using namespace gpu_voxels;
using namespace gvl_parity;

namespace
{
	std::vector<Vector3f> to_eigen(const std::vector<Pt>& points)
	{
		std::vector<Vector3f> out;
		for (const Pt& p : points)
			out.emplace_back(p[0], p[1], p[2]);
		return out;
	}

	std::vector<Pt> from_host(const thrust::host_vector<Vector3f>& points)
	{
		std::vector<Pt> out;
		for (const Vector3f& p : points)
			out.push_back({ p.x(), p.y(), p.z() });
		return out;
	}

	Matrix4f to_matrix(const std::array<float, 16>& a)
	{
		Matrix4f m;
		for (int r = 0; r < 4; ++r)
			for (int c = 0; c < 4; ++c)
				m(r, c) = a[static_cast<std::size_t>(r) * 4 + c];
		return m;
	}

	bool g_raw = false;

	void raw(const std::string& label, const std::vector<Pt>& points)
	{
		if (!g_raw)
			return;
		for (std::size_t i = 0; i < points.size(); ++i)
			std::fprintf(stderr, "raw %s %zu %08x %08x %08x\n", label.c_str(), i, float_bits(points[i][0]), float_bits(points[i][1]), float_bits(points[i][2]));
	}

	void point_cloud_operations()
	{
		for (const CloudCase& c : cloud_ops_clouds())
		{
			for (const MatrixCase& m : cloud_ops_matrices())
			{
				const PointCloud cloud(to_eigen(c.points));
				PointCloud out(to_eigen(lcg_points(3u, 5, 1.0f))); // another size: the result is resized
				cloud.transform(to_matrix(m.m), out);
				const auto result = from_host(out.getPoints());
				const std::string label = "transform " + m.name + " " + c.name;
				std::puts(pcops_line(label, out.getPointCloudSize(), result).c_str());
				raw(label, result);
				PointCloud self(to_eigen(c.points));
				self.transformSelf(to_matrix(m.m));
				std::puts(pcops_line("transform_self " + m.name + " " + c.name, self.getPointCloudSize(), from_host(self.getPoints())).c_str());
			}
			for (const ScaleCase& s : cloud_ops_scalings())
			{
				const PointCloud cloud(to_eigen(c.points));
				PointCloud out;
				cloud.scale(Vector3f(s.s[0], s.s[1], s.s[2]), out);
				const auto result = from_host(out.getPoints());
				std::puts(pcops_line("scale " + s.name + " " + c.name, out.getPointCloudSize(), result).c_str());
				raw("scale " + s.name + " " + c.name, result);
				PointCloud self(to_eigen(c.points));
				self.scaleSelf(Vector3f(s.s[0], s.s[1], s.s[2]));
				std::puts(pcops_line("scale_self " + s.name + " " + c.name, self.getPointCloudSize(), from_host(self.getPoints())).c_str());
			}
		}
	}

	// ---- MetaPointCloud ----
	std::vector<Pt> all_points(MetaPointCloud& m)
	{
		m.syncToHost();
		std::vector<Pt> out;
		for (uint16_t k = 0; k < m.getNumberOfPointclouds(); ++k)
			for (const Vector3f& p : m.getPointCloud(k))
				out.push_back({ p.x(), p.y(), p.z() });
		return out;
	}

	void state(const std::string& label, MetaPointCloud& m)
	{
		std::vector<uint32_t> sizes;
		for (uint16_t k = 0; k < m.getNumberOfPointclouds(); ++k)
			sizes.push_back(m.getPointCloudSize(k));
		std::vector<std::pair<unsigned, std::string>> names;
		for (const auto& [i, n] : m.getCloudNames())
			names.emplace_back(i, n);
		std::puts(mpc_line(label, sizes, names, all_points(m)).c_str());
	}

	void lookups(const std::string& label, const MetaPointCloud& m, const std::vector<std::string>& names)
	{
		for (const std::string& n : names)
		{
			const auto number = m.getCloudNumber(n);
			std::printf("mpc %s lookup '%s' number=%s has=%d\n", label.c_str(), n.c_str(), number_text(number.has_value(), number.value_or(0)).c_str(), m.hasCloud(n) ? 1 : 0);
		}
	}

	void cloud_names_by_index(const std::string& label, const MetaPointCloud& m)
	{
		for (uint16_t k = 0; k < m.getNumberOfPointclouds() + 1u; ++k)
			std::printf("mpc %s name %u '%s'\n", label.c_str(), k, m.getCloudName(k).c_str());
	}

	void names_and_updates()
	{
		{
			MetaPointCloud m(std::vector<uint32_t>{ 3, 0, 5 });
			state("sizes_ctor", m);
			lookups("sizes_ctor", m, { "a", "" });
			cloud_names_by_index("sizes_ctor", m);
		}
		MetaPointCloud m;
		state("empty", m);
		m.addCloud(to_eigen(grid_points(0, 4)), true, "alpha");
		state("add_alpha", m);
		m.addCloud(to_eigen(grid_points(1, 3)), true, "beta");
		m.addCloud(to_eigen(grid_points(2, 0)), true, "");
		state("add_beta_unnamed_empty", m);
		m.addCloud(to_eigen(grid_points(3, 2)), true, "alpha");
		m.addCloud(2u);
		state("add_alpha_again_and_size", m);
		lookups("added", m, { "alpha", "beta", "gamma", "" });
		cloud_names_by_index("added", m);

		m.updatePointCloud("beta", to_eigen(grid_points(5, 6)), true);
		state("update_beta_grows", m);
		m.updatePointCloud("alpha", to_eigen(grid_points(6, 1)), true);
		state("update_alpha_first", m);
		m.updatePointCloud("nothing", to_eigen(grid_points(7, 3)), true); // CUDA logs an error and changes nothing
		state("update_unknown", m);
		m.updatePointCloud(static_cast<uint16_t>(2), to_eigen(grid_points(8, 5)), true);
		state("update_unnamed_by_index", m);

		// copy: names and points
		MetaPointCloud copy(m);
		state("copy", copy);
		std::printf("mpc equal copy %d\n", m == copy ? 1 : 0);
		copy.updatePointCloud(static_cast<uint16_t>(0), to_eigen(grid_points(9, 1)), true);
		std::printf("mpc equal after_change %d\n", m == copy ? 1 : 0);

		// equality ignores the names, and (CUDA) the split into sub clouds
		{
			MetaPointCloud a, b;
			a.addCloud(to_eigen(grid_points(1, 2)), true, "x");
			a.addCloud(to_eigen(grid_points(2, 3)), true, "y");
			b.addCloud(to_eigen(grid_points(1, 2)), true, "p");
			b.addCloud(to_eigen(grid_points(2, 3)), true, "q");
			std::printf("mpc equal other_names %d\n", a == b ? 1 : 0);
			std::vector<Pt> flat = grid_points(1, 2);
			const auto second = grid_points(2, 3);
			flat.insert(flat.end(), second.begin(), second.end());
			MetaPointCloud split(std::vector<uint32_t>{ 3, 2 });
			split.updatePointCloud(static_cast<uint16_t>(0), to_eigen(std::vector<Pt>(flat.begin(), flat.begin() + 3)), true);
			split.updatePointCloud(static_cast<uint16_t>(1), to_eigen(std::vector<Pt>(flat.begin() + 3, flat.end())), true);
			std::printf("mpc equal split_other %d\n", a == split ? 1 : 0);
		}
	}

	void from_files(const std::filesystem::path& dir)
	{
		std::filesystem::create_directories(dir);
		std::vector<std::string> files;
		for (int i = 0; i < 3; ++i)
		{
			files.push_back("cloud" + std::to_string(i) + ".xyz");
			write_xyz(dir / files.back(), grid_points(i + 10, 4 + i));
		}
		{
			MetaPointCloud m(files, dir);
			state("files_no_names", m);
			lookups("files_no_names", m, { "cloud0.xyz", "a" });
		}
		{
			MetaPointCloud m(files, std::vector<std::string>{ "a", "b", "c" }, dir);
			state("files_names", m);
			lookups("files_names", m, { "a", "b", "c", "d" });
			cloud_names_by_index("files_names", m);
		}
		{
			MetaPointCloud m(files, std::vector<std::string>{ "a", "", "c" }, dir); // an empty name is stored like any other
			state("files_names_with_empty", m);
			lookups("files_names_with_empty", m, { "a", "", "c" });
		}
		{
			MetaPointCloud m(files, std::vector<std::string>{ "a", "b" }, dir); // number of names differs: CUDA logs an error
			state("files_names_mismatch", m);
		}
		{
			// addClouds on a cloud that has clouds: the name says "add"
			MetaPointCloud m;
			m.addCloud(to_eigen(grid_points(0, 2)), true, "keep");
			m.addClouds(std::vector<std::string>{ files[0], files[1] }, dir);
			state("add_clouds_to_existing", m);
			lookups("add_clouds_to_existing", m, { "keep" });
		}
		{
			MetaPointCloud m;
			m.addClouds(files, dir);
			state("add_clouds_to_empty", m);
		}
	}
}

int main(int argc, char* argv[])
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	::gpu_voxels::logging::initialize(argc, argv);
	GpuVoxelsSharedPtr gvl = GpuVoxels::getInstance();
	gvl->initialize(32, 32, 32, 1.0f);
	for (int i = 2; i < argc; ++i)
		if (std::string(argv[i]) == "raw")
			g_raw = true;
	const std::filesystem::path dir = argc > 1 ? argv[1] : "cloud_files";

	point_cloud_operations();
	names_and_updates();
	from_files(dir);
	return 0;
}
