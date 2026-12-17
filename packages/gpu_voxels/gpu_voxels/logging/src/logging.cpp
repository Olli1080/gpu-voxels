// This file is part of the GPU-Voxels Software Library.
//
// This program is free software licensed under the CC BY-NC-SA 4.0
// (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) license.
// You can find the full license text in the file LICENSE.txt in the root of this repository.
//
// The runtime of the stream style logging (see gpu_voxels/logging/logging.h): stream registry, levels and the spdlog output.
//----------------------------------------------------------------------
#include <gpu_voxels/logging/logging.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

namespace gpu_voxels
{
	namespace logging
	{
		namespace
		{
			/// All streams and the levels asked for by name; one instance, created on first use and never destroyed (streams are static objects).
			struct Registry
			{
				std::mutex mutex;
				std::vector<LogStream*> streams;
				std::map<std::string, LogLevel> named_levels; ///< from GVL_LOGGING_LEVEL and set_level(name, level): also for streams not created yet
				LogLevel default_level = eLL_INFO;
				std::shared_ptr<spdlog::sinks::sink> sink;
				LogHandler handler;

				Registry()
				{
					sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
					read_environment();
				}

				void read_environment()
				{
					const char* text = std::getenv("GVL_LOGGING_LEVEL");
					if (text == nullptr)
						return;
					std::string all(text);
					for (std::size_t from = 0; from <= all.size();)
					{
						std::size_t to = all.find(',', from);
						if (to == std::string::npos)
							to = all.size();
						const std::string item = all.substr(from, to - from);
						from = to + 1;
						LogLevel level;
						const std::size_t equals = item.find('=');
						if (equals == std::string::npos)
						{
							if (parse_level(item, level))
								default_level = level;
						}
						else if (parse_level(std::string_view(item).substr(equals + 1), level))
							named_levels[item.substr(0, equals)] = level;
					}
				}
			};

			Registry& registry()
			{
				static Registry* instance = new Registry;
				return *instance;
			}

			spdlog::level::level_enum to_spdlog(LogLevel level)
			{
				switch (level)
				{
				case eLL_TRACE: return spdlog::level::trace;
				case eLL_DEBUG: return spdlog::level::debug;
				case eLL_INFO: return spdlog::level::info;
				case eLL_WARNING: return spdlog::level::warn;
				case eLL_ERROR: return spdlog::level::err;
				default: return spdlog::level::off;
				}
			}

			/// One spdlog logger per stream name, all on the same stderr sink.
			std::shared_ptr<spdlog::logger> logger_of(Registry& reg, const char* name)
			{
				auto logger = spdlog::get(name);
				if (!logger)
				{
					logger = std::make_shared<spdlog::logger>(name, reg.sink);
					logger->set_level(spdlog::level::trace); // the level check is done by the stream
					logger->set_pattern("<%Y-%m-%d %H:%M:%S.%f> %n(%l)::%v");
					spdlog::register_logger(logger);
				}
				return logger;
			}
		}

		const char* to_string(LogLevel level)
		{
			switch (level)
			{
			case eLL_TRACE: return "Trace";
			case eLL_DEBUG: return "Debug";
			case eLL_INFO: return "Info";
			case eLL_WARNING: return "Warning";
			case eLL_ERROR: return "Error";
			default: return "Mute";
			}
		}

		bool parse_level(std::string_view text, LogLevel& level)
		{
			std::string lower(text);
			std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			static const std::pair<const char*, LogLevel> names[] = { { "trace", eLL_TRACE }, { "debug", eLL_DEBUG }, { "info", eLL_INFO },
				{ "warning", eLL_WARNING }, { "error", eLL_ERROR }, { "mute", eLL_MUTE } };
			for (const auto& entry : names)
				if (lower == entry.first)
				{
					level = entry.second;
					return true;
				}
			return false;
		}

		LogStream::LogStream(const char* name) : name_(name), level_(eLL_INFO)
		{
			Registry& reg = registry();
			std::lock_guard<std::mutex> lock(reg.mutex);
			const auto named = reg.named_levels.find(name);
			level_ = named != reg.named_levels.end() ? named->second : reg.default_level;
			reg.streams.push_back(this);
		}

		void set_level(LogLevel level)
		{
			Registry& reg = registry();
			std::lock_guard<std::mutex> lock(reg.mutex);
			reg.default_level = level;
			reg.named_levels.clear();
			for (LogStream* stream : reg.streams)
				stream->set_level(level);
		}

		bool set_level(const std::string& stream_name, LogLevel level)
		{
			Registry& reg = registry();
			std::lock_guard<std::mutex> lock(reg.mutex);
			reg.named_levels[stream_name] = level;
			bool found = false;
			for (LogStream* stream : reg.streams)
				if (stream_name == stream->name())
				{
					stream->set_level(level);
					found = true;
				}
			return found;
		}

		void write(const LogStream& stream, LogLevel level, const char*, int, const char* class_name, const char*, const char* function,
			const std::string& text)
		{
			std::string_view body(text);
			while (!body.empty() && (body.back() == '\n' || body.back() == '\r'))
				body.remove_suffix(1);
			std::string line;
			line.reserve(body.size() + 48);
			if (class_name != nullptr && class_name[0] != '\0')
			{
				line += class_name;
				line += "::";
			}
			line += function;
			line += ": ";
			line += body;
			Registry& reg = registry();
			std::shared_ptr<spdlog::logger> logger;
			LogHandler handler;
			{
				std::lock_guard<std::mutex> lock(reg.mutex);
				handler = reg.handler;
				if (!handler)
					logger = logger_of(reg, stream.name());
			}
			if (handler)
				handler(level, stream.name(), line);
			else
				logger->log(to_spdlog(level), "{}", line);
		}

		void set_log_handler(LogHandler handler)
		{
			Registry& reg = registry();
			std::lock_guard<std::mutex> lock(reg.mutex);
			reg.handler = std::move(handler);
		}

		bool initialize()
		{
			Registry& reg = registry();
			std::lock_guard<std::mutex> lock(reg.mutex);
			reg.read_environment();
			for (LogStream* stream : reg.streams)
			{
				const auto named = reg.named_levels.find(stream->name());
				stream->set_level(named != reg.named_levels.end() ? named->second : reg.default_level);
			}
			return true;
		}

		bool initialize(int&, char*[], bool)
		{
			return initialize();
		}

		void shutdown()
		{
			spdlog::apply_all([](const std::shared_ptr<spdlog::logger>& logger) { logger->flush(); });
		}
	}
}
