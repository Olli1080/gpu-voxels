# Replacing the vendored icl_core by vcpkg libraries (investigation)

- **Date:** 2026-12-17
- **Question (user):** "das Killen von icl_* untersuchen und ersetzen durch vcpkg libs?"
- **Scope / non-goals:** what of `packages/icl_core` the CUDA backend really uses, what could replace it. Nothing was changed. **Status:** investigation, decisions for the user at the end.

## What icl_core is and who uses it
`packages/icl_core` = 5 FZI libraries, 110 tracked files, about 12 000 lines: `icl_core` (715 lines), `icl_core_config` (5 842), `icl_core_logging` (4 259), `icl_core_performance_monitor` (1 054), `icl_core_testsuite` (268). **The Vulkan backend does not use any of it** (own `gpu_voxels/vulkan/Log.h`); icl_core is only configured and built with `GVL_BACKEND_CUDA`. Everything below is about the CUDA backend, which stays for the comparison runs.

| Part | Real use outside `packages/icl_core` | Replacement in vcpkg |
|---|---|---|
| **logging** | the `LOGGING_*` stream macros: 693 call sites (`LOGGING_INFO` 213, `_ERROR_C` 166, `_DEBUG` 117, `_INFO_C` 52, `_DEBUG_C` 38, `_ERROR` 32, `_WARNING_C` 26, `_WARNING` 21) in 34 library files, 12 examples, 10 viewer files; 23 `DECLARE_LOG_STREAM` / `REGISTER_LOG_STREAM` pairs; `icl_core::logging::endl` (27); `initialize()` 29 times (examples, octree tests; the library never calls it); `LoggingManager::shutdown` twice (viewer). Every public header includes it through `gpu_voxels/logging/logging_*.h` | **spdlog** (and `fmt`) behind a thin compatibility layer; the call sites are streams (`"text" << x << endl`), so a macro that collects an `ostringstream` and hands the line to a named spdlog logger keeps all 693 sites unchanged |
| **config** (getopt, XML, ini) | **not in the library at all**: only `examples/` (7 files, `getDefault` 32, `addParameter` 9, `GetoptParameter` 9) and the viewer (`XMLInterpreter`, `gpu_voxels_visualizer`), none of which is built today. The library targets still list `icl_core_config` as a link dependency but call nothing from it | **CLI11** (or `cxxopts`) for the command line, **tinyxml2** (already in `vcpkg.json`) for the XML; both only when the examples / viewer are ported |
| **performance monitor** | `PERF_MON_*`: 371 uses, **but the macros expand to nothing unless `IC_PERFORMANCE_MONITOR` is defined** and the library never defines it (only 3 examples and 2 octree test programs, none built). Linked by `octree` | no vcpkg equivalent for this API (`nanobench` is a benchmark tool, not a scoped timer registry). Either a small own header on `std::chrono` behind the same macros, or drop the macros when the examples are ported |
| **icl_core** (utils) | `EnumHelper` (`string2Enum`) only in `tests/smoke/test_icl_core_enum_helper.cpp`; `KeyValueDirectory`, `fs`, `Noncopyable` only inside icl_core | `magic_enum` (or `std`) if an enum parser is still wanted; the 5 smoke cases go with it |
| **tests** | Boost.Test / CppUnit suites `ts_icl_core_config` and others, the feature `cuda-tests` of `vcpkg.json` (`boost-test`, `cppunit`) | GoogleTest ports of what is worth keeping, or nothing |

Other places that name icl_core: `example_how_to_link/`, `gvl_ompl_planning/` (`find_package(icl_core)`), the installed `icl_core-config.cmake.in`, the link lists of 12 module `CMakeLists.txt`, `cmake/FindDependencies.cmake`.

## Findings
- **The expensive part (config, 5 842 lines) is not used by the library**, so it can go without a replacement; the same holds for `icl_core` utils and the test suites. Only logging (and, as no-op macros, the performance monitor) touch the code.
- **Logging output format** (`<timestamp> Stream(Level)::Function: text`, seen in every CUDA dump) is not compared by any test: the parity dumps keep only lines with their own prefixes. The format can change; a shim can keep it.
- **Verification is cheap and strong:** after the change the CUDA build must still produce the 21 golden files of `tests/cuda_parity/golden/` byte for byte (the dumps are rerun, not only compared) (the dumps print their own lines, the log only goes to the console), and the Vulkan side is untouched, so `quick_test.ps1` stays green.
- **Policy:** `agent_policies/repository_restrictions.md` allows changes in `packages/icl_core/**` only for a concrete build / port reason; removing the folder on the user's request is such a reason.

## Options
- **A (recommended): spdlog shim, drop the rest.** New header-only layer in `gpu_voxels/logging/` (`DECLARE_LOG_STREAM`, `REGISTER_LOG_STREAM`, `LOGGING_*` with stream syntax, `endl`, `initialize()` as a thin function) on spdlog; remove `icl_core_config`, `icl_core`, `icl_core_testsuite` and their tests; keep PERF_MON as a no-op header (`IC_PERFORMANCE_MONITOR` stays unsupported until someone needs it); delete `packages/icl_core` and the vcpkg feature `cuda-tests`. No call site changes (693 stay). Estimated 1 - 2 sessions: shim + 8 `logging_*.h` + 12 CMake link lists + tests of the shim (levels, stream names, line format, threads) + CUDA build + all dumps against the goldens.
- **B: rewrite the call sites to `spdlog` / `fmt` directly.** Cleaner end state, 693 mechanical edits in `.cu` files that cannot be compiled without the CUDA toolchain on every machine; more risk for the comparison runs, no gain for the Vulkan work.
- **C: reuse the Vulkan `Log.h` for the CUDA backend.** No new dependency, but ties the CUDA library to the Vulkan library (or needs the header moved into `helpers`); against "vcpkg libs".
- **D: keep icl_core as it is.** It works; cost: 12 k lines of vendored code, a Boost dependency for config, two test frameworks only for it.

## Decisions for the user
1. A, B, C or D? (my recommendation: A)
2. Performance monitor: no-op macros now (recommended), a small `std::chrono` replacement, or keep `icl_core_performance_monitor` only?
3. May `packages/icl_core` be deleted completely at the end (git keeps the history; the examples that use `icl_core::config` are not built and would need CLI11 when they are ported)?
