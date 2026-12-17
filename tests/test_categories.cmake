# Single registry of test categories (see cmake/Tests.cmake).
#
# PERFORMANCE: GoogleTest filter patterns ("Suite.Test", wildcards allowed) of benchmarks / long running
# tests. They are registered as CTest tests named "perf.<Suite>.<Test>" with label "performance" and are
# skipped by the default run (test presets exclude the label; plain ctest: use -LE performance).
# Add a pattern here instead of marking tests individually.
# 2026-12-17: the four cases below take 421 of the 784 s of a full run (measured on the GTX 1060 machine). tools/quick_test.ps1 reads this list.
set(GVL_TEST_PERFORMANCE_FILTERS
  "VulkanTest.CheckpointFrontierOfTreeCollision"
  "VulkanTest.CheckpointBytesPerVoxel"
  "VulkanTest.OctreePackFreeSpaceMatchesReference"
  "VulkanTest.OctreeSensorInsertMatchesReference"
)
