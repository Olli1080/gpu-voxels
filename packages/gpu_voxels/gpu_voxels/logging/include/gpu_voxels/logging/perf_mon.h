// This file is part of the GPU-Voxels Software Library.
//
// This program is free software licensed under the CC BY-NC-SA 4.0
// (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) license.
// You can find the full license text in the file LICENSE.txt in the root of this repository.
//
/*!
 * \file
 * \brief The PERF_MON_* macros as nothing (replaces icl_core_performance_monitor, 2026-12).
 *
 * In icl_core they expanded to nothing unless IC_PERFORMANCE_MONITOR was defined, and no build of this repository defined it.
 * The timers themselves were removed with icl_core; defining IC_PERFORMANCE_MONITOR is an error so that nobody expects
 * measurements that do not happen. (A replacement on std::chrono is easy to add when a measurement is needed.)
 */
//----------------------------------------------------------------------
#ifndef GPU_VOXELS_LOGGING_PERF_MON_H_INCLUDED
#define GPU_VOXELS_LOGGING_PERF_MON_H_INCLUDED

#ifdef IC_PERFORMANCE_MONITOR
# error "IC_PERFORMANCE_MONITOR is no longer supported: the performance monitor of icl_core was removed (see Agent/Analysis/2026-12-17_icl_core_replacement.md)."
#endif

#define PERF_MON_INITIALIZE(num_names, num_events) (void)0
#define PERF_MON_START(timer_name) (void)0
#define PERF_MON_ENABLE(prefix) (void)0
#define PERF_MON_DISABLE(prefix) (void)0
#define PERF_MON_ENABLE_ALL(enabled) (void)0
#define PERF_MON_SUMMARY(prefix, description) (void)0
#define PERF_MON_PRINT_INFO(timer_name, description) (void)0
#define PERF_MON_PRINT_INFO_P(timer_name, description, prefix) (void)0
#define PERF_MON_PRINT_DEBUG(timer_name, description) (void)0
#define PERF_MON_PRINT_DEBUG_P(timer_name, description, prefix) (void)0
#define PERF_MON_PRINT_TRACE(timer_name, description) (void)0
#define PERF_MON_PRINT_TRACE_P(timer_name, description, prefix) (void)0
#define PERF_MON_PRINT_AND_RESET_INFO(timer_name, description) (void)0
#define PERF_MON_PRINT_AND_RESET_INFO_P(timer_name, description, prefix) (void)0
#define PERF_MON_PRINT_AND_RESET_DEBUG(timer_name, description) (void)0
#define PERF_MON_PRINT_AND_RESET_DEBUG_P(timer_name, description, prefix) (void)0
#define PERF_MON_PRINT_AND_RESET_TRACE(timer_name, description) (void)0
#define PERF_MON_PRINT_AND_RESET_TRACE_P(timer_name, description, prefix) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_INFO(timer_name, description) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_DEBUG(timer_name, description) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_TRACE(timer_name, description) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_INFO_P(timer_name, description, prefix) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_DEBUG_P(timer_name, description, prefix) (void)0
#define PERF_MON_SILENT_MEASURE_AND_RESET_TRACE_P(timer_name, description, prefix) (void)0
#define PERF_MON_SUMMARY_INFO(prefix, description) (void)0
#define PERF_MON_SUMMARY_DEBUG(prefix, description) (void)0
#define PERF_MON_SUMMARY_TRACE(prefix, description) (void)0
#define PERF_MON_SUMMARY_PREFIX_INFO(prefix) (void)0
#define PERF_MON_SUMMARY_PREFIX_DEBUG(prefix) (void)0
#define PERF_MON_SUMMARY_PREFIX_TRACE(prefix) (void)0
#define PERF_MON_SUMMARY_ALL_INFO (void)0
#define PERF_MON_SUMMARY_ALL_DEBUG (void)0
#define PERF_MON_SUMMARY_ALL_TRACE (void)0
#define PERF_MON_ADD_STATIC_DATA(description, data) (void)0
#define PERF_MON_ADD_STATIC_DATA_P(description, data, prefix) (void)0
#define PERF_MON_ADD_DATA(description, data) (void)0
#define PERF_MON_ADD_DATA_P(description, data, prefix) (void)0
#define PERF_MON_ADD_DATA_NONTIME(description, data) (void)0
#define PERF_MON_ADD_DATA_NONTIME_P(description, data, prefix) (void)0

#endif
