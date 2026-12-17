// This file is part of the GPU-Voxels Software Library.
//
// This program is free software licensed under the CC BY-NC-SA 4.0
// (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) license.
// You can find the full license text in the file LICENSE.txt in the root of this repository.
//
/*!
 * \file
 * \brief Stream style logging macros of the CUDA backend (replaces the vendored icl_core_logging, 2026-12).
 *
 * The macros keep the syntax of icl_core_logging, so the call sites did not change:
 *
 *   DECLARE_LOG_STREAM(VoxelmapLog)                      in a header (in a namespace)
 *   REGISTER_LOG_STREAM(VoxelmapLog)                     in one .cpp of the same namespace
 *   LOGGING_ERROR_C(VoxelmapLog, MyClass, "text " << x << endl);
 *
 * LOGGING_{ERROR,WARNING,INFO}[_C|_CO] always log; LOGGING_{DEBUG,TRACE}[...] are compiled out unless GVL_LOGGING_DEBUG is
 * defined (icl_core: _IC_DEBUG_, which no build defined). The text goes to spdlog (stderr) as
 * `<date time.micros> Stream(Level)::[Class::]function: text`. This header does not include spdlog, so .cu files can use it.
 *
 * Levels: every stream has one (default Info). set_level(Level) changes all streams, set_level("Name", Level) one stream.
 * The environment variable GVL_LOGGING_LEVEL, e.g. `warning` or `info,VoxelmapLog=error,Gpu_voxels=mute`, is read when the first
 * stream is used (initialize() reads it again). Streams are static objects, messages from several threads are not mixed within a line.
 * set_log_handler() takes the lines over from spdlog (to a test or to the application's own logger).
 */
//----------------------------------------------------------------------
#ifndef GPU_VOXELS_LOGGING_LOGGING_H_INCLUDED
#define GPU_VOXELS_LOGGING_LOGGING_H_INCLUDED

// <cassert>, <chrono>, <iostream> and <memory> were included by icl_core_logging/Logging.h and the sources of the library rely on them
#include <atomic>
#include <cassert>
#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

namespace gpu_voxels
{
	namespace logging
	{
		enum LogLevel
		{
			eLL_TRACE = 0,
			eLL_DEBUG,
			eLL_INFO,
			eLL_WARNING,
			eLL_ERROR,
			eLL_MUTE ///< nothing is logged
		};

		const char* to_string(LogLevel level);

		/// Parses "trace" ... "mute" (case insensitive); false if the text is none of them.
		bool parse_level(std::string_view text, LogLevel& level);

		/// A named stream with its own level. Instances are created by DECLARE_LOG_STREAM / REGISTER_LOG_STREAM.
		class LogStream
		{
		public:
			const char* name() const { return name_; }
			LogLevel level() const { return static_cast<LogLevel>(level_.load(std::memory_order_relaxed)); }
			void set_level(LogLevel level) { level_.store(level, std::memory_order_relaxed); }
			bool is_active(LogLevel at) const { return level() <= at; }

		protected:
			explicit LogStream(const char* name);
			~LogStream() = default;

		private:
			LogStream(const LogStream&) = delete;
			LogStream& operator=(const LogStream&) = delete;
			const char* name_;
			std::atomic<int> level_;
		};

		/// Changes the level of every stream (and of streams that are created later).
		void set_level(LogLevel level);
		/// Changes the level of the stream with this name; false if there is none (yet).
		bool set_level(const std::string& stream_name, LogLevel level);

		/// Writes one line; trailing line ends of `text` are removed. Called by the macros after the level check.
		void write(const LogStream& stream, LogLevel level, const char* file, int line, const char* class_name, const char* object_name,
			const char* function, const std::string& text);

		/// Receives `Class::function: text` (without date and level) instead of spdlog when set; an empty function restores spdlog.
		using LogHandler = std::function<void(LogLevel level, std::string_view stream_name, std::string_view message)>;
		void set_log_handler(LogHandler handler);

		/// Compatible with icl_core::logging::initialize(): reads GVL_LOGGING_LEVEL again. The arguments are not touched. Always true.
		bool initialize();
		bool initialize(int& argc, char* argv[], bool remove_read_arguments = false);
		/// Flushes the output.
		void shutdown();

		/// "text" << x << endl: the end of a log line (the line end itself is written by the logger).
		inline std::ostream& endl(std::ostream& stream) { return stream; }
	}
}

#define DECLARE_LOG_STREAM(name)                                                   \
	class name final : public ::gpu_voxels::logging::LogStream                      \
	{                                                                               \
	public:                                                                         \
		static ::gpu_voxels::logging::LogStream& instance();                         \
	private:                                                                        \
		name() : LogStream(#name) {}                                                 \
	};

#define REGISTER_LOG_STREAM(name)                                                  \
	::gpu_voxels::logging::LogStream& name::instance()                              \
	{                                                                               \
		static name stream;                                                          \
		return stream;                                                               \
	}

#define LOGGING_LOG_FLCO(streamname, level, filename, line, classname, objectname, arg)                              \
	do {                                                                                                              \
		::gpu_voxels::logging::LogStream& gvl_log_stream_ = streamname::instance();                                    \
		if (gvl_log_stream_.is_active(level))                                                                        \
		{                                                                                                             \
			::std::ostringstream gvl_log_text_;                                                                       \
			gvl_log_text_ << arg;                                                                                     \
			::gpu_voxels::logging::write(gvl_log_stream_, level, filename, line, classname, objectname, __func__, gvl_log_text_.str()); \
		}                                                                                                             \
	} while (0)
#define LOGGING_LOG_CO(streamname, level, classname, objectname, arg) LOGGING_LOG_FLCO(streamname, level, __FILE__, __LINE__, #classname, objectname, arg)
#define LOGGING_LOG_C(streamname, level, classname, arg) LOGGING_LOG_FLCO(streamname, level, __FILE__, __LINE__, #classname, "", arg)
#define LOGGING_LOG(streamname, level, arg) LOGGING_LOG_FLCO(streamname, level, __FILE__, __LINE__, "", "", arg)

#define LOGGING_ERROR(streamname, arg) LOGGING_LOG(streamname, ::gpu_voxels::logging::eLL_ERROR, arg)
#define LOGGING_WARNING(streamname, arg) LOGGING_LOG(streamname, ::gpu_voxels::logging::eLL_WARNING, arg)
#define LOGGING_INFO(streamname, arg) LOGGING_LOG(streamname, ::gpu_voxels::logging::eLL_INFO, arg)
#define LOGGING_ERROR_C(streamname, classname, arg) LOGGING_LOG_C(streamname, ::gpu_voxels::logging::eLL_ERROR, classname, arg)
#define LOGGING_WARNING_C(streamname, classname, arg) LOGGING_LOG_C(streamname, ::gpu_voxels::logging::eLL_WARNING, classname, arg)
#define LOGGING_INFO_C(streamname, classname, arg) LOGGING_LOG_C(streamname, ::gpu_voxels::logging::eLL_INFO, classname, arg)
#define LOGGING_ERROR_CO(streamname, classname, objectname, arg) LOGGING_LOG_CO(streamname, ::gpu_voxels::logging::eLL_ERROR, classname, objectname, arg)
#define LOGGING_WARNING_CO(streamname, classname, objectname, arg) LOGGING_LOG_CO(streamname, ::gpu_voxels::logging::eLL_WARNING, classname, objectname, arg)
#define LOGGING_INFO_CO(streamname, classname, objectname, arg) LOGGING_LOG_CO(streamname, ::gpu_voxels::logging::eLL_INFO, classname, objectname, arg)

#ifdef GVL_LOGGING_DEBUG
# define LOGGING_DEBUG(streamname, arg) LOGGING_LOG(streamname, ::gpu_voxels::logging::eLL_DEBUG, arg)
# define LOGGING_TRACE(streamname, arg) LOGGING_LOG(streamname, ::gpu_voxels::logging::eLL_TRACE, arg)
# define LOGGING_DEBUG_C(streamname, classname, arg) LOGGING_LOG_C(streamname, ::gpu_voxels::logging::eLL_DEBUG, classname, arg)
# define LOGGING_TRACE_C(streamname, classname, arg) LOGGING_LOG_C(streamname, ::gpu_voxels::logging::eLL_TRACE, classname, arg)
# define LOGGING_DEBUG_CO(streamname, classname, objectname, arg) LOGGING_LOG_CO(streamname, ::gpu_voxels::logging::eLL_DEBUG, classname, objectname, arg)
# define LOGGING_TRACE_CO(streamname, classname, objectname, arg) LOGGING_LOG_CO(streamname, ::gpu_voxels::logging::eLL_TRACE, classname, objectname, arg)
#else
# define LOGGING_DEBUG(streamname, arg) (void)0
# define LOGGING_TRACE(streamname, arg) (void)0
# define LOGGING_DEBUG_C(streamname, classname, arg) (void)0
# define LOGGING_TRACE_C(streamname, classname, arg) (void)0
# define LOGGING_DEBUG_CO(streamname, classname, objectname, arg) (void)0
# define LOGGING_TRACE_CO(streamname, classname, objectname, arg) (void)0
#endif

#endif
