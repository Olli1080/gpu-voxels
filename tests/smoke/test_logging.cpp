// The stream logging of the CUDA backend (gpu_voxels/logging/logging.h, replaced icl_core_logging in 2026-12): levels, stream names, line text, threads.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gpu_voxels/logging/logging.h>
#include <gpu_voxels/logging/perf_mon.h>

namespace gvl_test_logging
{
	DECLARE_LOG_STREAM(LogStreamA)
	DECLARE_LOG_STREAM(LogStreamB)
	DECLARE_LOG_STREAM(LogStreamC)
	DECLARE_LOG_STREAM(LogStreamD)
	REGISTER_LOG_STREAM(LogStreamA)
	REGISTER_LOG_STREAM(LogStreamB)
	REGISTER_LOG_STREAM(LogStreamC)
	REGISTER_LOG_STREAM(LogStreamD)
	using ::gpu_voxels::logging::endl;
}

using namespace gvl_test_logging;
namespace gl = gpu_voxels::logging;

// Defined first on purpose: no fixture has called set_level yet, so this is the level of a stream that nobody configured (gtest runs in definition order).
TEST(LoggingDefaults, AStreamNobodyConfiguredLogsFromInfoOn)
{
	EXPECT_EQ(LogStreamC::instance().level(), gl::eLL_INFO);
	EXPECT_TRUE(LogStreamC::instance().is_active(gl::eLL_INFO));
	EXPECT_FALSE(LogStreamC::instance().is_active(gl::eLL_DEBUG));
}

namespace
{
	struct Printed
	{
	};
	std::ostream& operator<<(std::ostream& out, const Printed&)
	{
		return out << "(x, y, z) = (1, 2, 3)" << std::endl;
	}

	struct Line
	{
		gl::LogLevel level;
		std::string stream;
		std::string text;
	};

	/// Collects what the logging writes; restores spdlog and the default levels at the end.
	class LoggingTest : public ::testing::Test
	{
	protected:
		void SetUp() override
		{
			gl::set_level(gl::eLL_INFO);
			gl::set_log_handler([this](gl::LogLevel level, std::string_view stream, std::string_view text) {
				std::lock_guard<std::mutex> lock(mutex_);
				lines_.push_back({ level, std::string(stream), std::string(text) });
			});
		}
		void TearDown() override
		{
			gl::set_log_handler({});
			gl::set_level(gl::eLL_INFO);
		}
		std::vector<Line> lines() const
		{
			std::lock_guard<std::mutex> lock(mutex_);
			return lines_;
		}
		mutable std::mutex mutex_;
		std::vector<Line> lines_;
	};
}

TEST_F(LoggingTest, EveryLevelIsDeliveredWithItsStreamNameAndText)
{
	LOGGING_ERROR(LogStreamA, "e " << 1 << endl);
	LOGGING_WARNING(LogStreamA, "w " << 2.5 << endl);
	LOGGING_INFO(LogStreamB, "i " << std::string("x") << endl);
	const auto got = lines();
	ASSERT_EQ(got.size(), 3u);
	EXPECT_EQ(got[0].level, gl::eLL_ERROR);
	EXPECT_EQ(got[0].stream, "LogStreamA");
	EXPECT_EQ(got[0].text.rfind("TestBody", 0), 0u); // the function name starts the text when there is no class
	EXPECT_NE(got[0].text.find(": e 1"), std::string::npos);
	EXPECT_EQ(got[1].level, gl::eLL_WARNING);
	EXPECT_NE(got[1].text.find(": w 2.5"), std::string::npos);
	EXPECT_EQ(got[2].level, gl::eLL_INFO);
	EXPECT_EQ(got[2].stream, "LogStreamB");
	EXPECT_NE(got[2].text.find(": i x"), std::string::npos);
}

TEST_F(LoggingTest, ClassAndObjectNamesAreAPrefixOfTheFunction)
{
	LOGGING_INFO(LogStreamA, "plain" << endl);
	LOGGING_INFO_C(LogStreamA, MyClass, "with class" << endl);
	LOGGING_ERROR_CO(LogStreamA, MyClass, "obj", "with object" << endl);
	const auto got = lines();
	ASSERT_EQ(got.size(), 3u);
	const std::string fn = "TestBody";
	EXPECT_EQ(got[0].text.rfind(fn, 0), 0u); // no class: starts with the function
	EXPECT_EQ(got[1].text.rfind("MyClass::" + fn, 0), 0u);
	EXPECT_NE(got[1].text.find(": with class"), std::string::npos);
	EXPECT_EQ(got[2].level, gl::eLL_ERROR);
	EXPECT_NE(got[2].text.find("with object"), std::string::npos);
}

TEST_F(LoggingTest, TheStreamLevelFiltersAndDebugIsCompiledOut)
{
	gl::set_level(gl::eLL_WARNING);
	LOGGING_INFO(LogStreamA, "hidden" << endl);
	LOGGING_WARNING(LogStreamA, "shown" << endl);
	EXPECT_EQ(lines().size(), 1u);
	gl::set_level(gl::eLL_MUTE);
	LOGGING_ERROR(LogStreamA, "muted" << endl);
	EXPECT_EQ(lines().size(), 1u);
	gl::set_level(gl::eLL_TRACE);
	LOGGING_DEBUG(LogStreamA, "debug" << endl);   // GVL_LOGGING_DEBUG is not defined: nothing
	LOGGING_TRACE_C(LogStreamA, X, "trace" << endl);
	EXPECT_EQ(lines().size(), 1u);
	LOGGING_INFO(LogStreamA, "now" << endl);
	EXPECT_EQ(lines().size(), 2u);
}

TEST_F(LoggingTest, TheArgumentOfAnInactiveMessageIsNotEvaluated)
{
	int evaluated = 0;
	const auto touch = [&] { return ++evaluated; };
	gl::set_level(gl::eLL_ERROR);
	LOGGING_INFO(LogStreamA, "n " << touch() << endl);
	EXPECT_EQ(evaluated, 0);
	LOGGING_ERROR(LogStreamA, "n " << touch() << endl);
	EXPECT_EQ(evaluated, 1);
}

// Only this test touches LogStreamD: a level asked for by name before the stream exists is remembered for it.
TEST_F(LoggingTest, ALevelSetBeforeTheStreamExistsIsUsedWhenItIsCreated)
{
	gl::set_level("LogStreamD", gl::eLL_ERROR); // false when the stream does not exist yet (not asserted: with --gtest_repeat it does)
	EXPECT_EQ(LogStreamD::instance().level(), gl::eLL_ERROR);
	EXPECT_EQ(LogStreamB::instance().level(), gl::eLL_INFO);
}

TEST_F(LoggingTest, ALevelCanBeSetForOneStream)
{
	LogStreamA::instance(); // the stream has to exist (when this test runs alone)
	LogStreamB::instance();
	EXPECT_TRUE(gl::set_level("LogStreamA", gl::eLL_ERROR));
	EXPECT_FALSE(gl::set_level("NoSuchStream", gl::eLL_ERROR));
	LOGGING_WARNING(LogStreamA, "a" << endl);
	LOGGING_WARNING(LogStreamB, "b" << endl);
	const auto got = lines();
	ASSERT_EQ(got.size(), 1u);
	EXPECT_EQ(got[0].stream, "LogStreamB");
	EXPECT_EQ(LogStreamA::instance().level(), gl::eLL_ERROR);
	EXPECT_EQ(LogStreamB::instance().level(), gl::eLL_INFO);
	EXPECT_STREQ(LogStreamA::instance().name(), "LogStreamA");
}

TEST_F(LoggingTest, LineEndsAtTheEndOfTheTextAreRemoved)
{
	LOGGING_INFO(LogStreamA, "first" << std::endl << std::endl);
	const Printed p; // like the Eigen vectors of the library: its operator<< ends with std::endl
	LOGGING_INFO(LogStreamA, "v " << p << endl);
	const auto got = lines();
	ASSERT_EQ(got.size(), 2u);
	EXPECT_NE(got[0].text.find(": first"), std::string::npos);
	EXPECT_TRUE(got[0].text.back() == 't');
	EXPECT_NE(got[1].text.back(), '\n');
}

TEST_F(LoggingTest, MessagesOfSeveralThreadsAreNotLost)
{
	std::vector<std::thread> threads;
	for (int t = 0; t < 4; ++t)
		threads.emplace_back([t] {
			for (int i = 0; i < 100; ++i)
				LOGGING_INFO(LogStreamA, "t" << t << " i" << i << endl);
		});
	for (auto& t : threads)
		t.join();
	EXPECT_EQ(lines().size(), 400u);
}

TEST(LogLevelText, NamesAndParsing)
{
	gl::LogLevel level = gl::eLL_INFO;
	for (const char* name : { "trace", "DEBUG", "Info", "warning", "ERROR", "mute" })
		EXPECT_TRUE(gl::parse_level(name, level)) << name;
	EXPECT_EQ(level, gl::eLL_MUTE);
	EXPECT_TRUE(gl::parse_level("Warning", level));
	EXPECT_EQ(level, gl::eLL_WARNING);
	level = gl::eLL_ERROR;
	EXPECT_FALSE(gl::parse_level("loud", level));
	EXPECT_FALSE(gl::parse_level("", level));
	EXPECT_EQ(level, gl::eLL_ERROR);
	EXPECT_STREQ(gl::to_string(gl::eLL_TRACE), "Trace");
	EXPECT_STREQ(gl::to_string(gl::eLL_DEBUG), "Debug");
	EXPECT_STREQ(gl::to_string(gl::eLL_INFO), "Info");
	EXPECT_STREQ(gl::to_string(gl::eLL_WARNING), "Warning");
	EXPECT_STREQ(gl::to_string(gl::eLL_ERROR), "Error");
	EXPECT_STREQ(gl::to_string(gl::eLL_MUTE), "Mute");
	// every name parses to its own level
	const std::pair<const char*, gl::LogLevel> all[] = { { "trace", gl::eLL_TRACE }, { "debug", gl::eLL_DEBUG }, { "info", gl::eLL_INFO },
		{ "warning", gl::eLL_WARNING }, { "error", gl::eLL_ERROR }, { "mute", gl::eLL_MUTE } };
	for (const auto& entry : all)
	{
		gl::LogLevel parsed = gl::eLL_MUTE;
		gl::LogLevel other = entry.second == gl::eLL_TRACE ? gl::eLL_DEBUG : gl::eLL_TRACE;
		parsed = other;
		ASSERT_TRUE(gl::parse_level(entry.first, parsed));
		EXPECT_EQ(parsed, entry.second) << entry.first;
	}
}

TEST_F(LoggingTest, TheEnvironmentVariableSetsDefaultAndNamedLevels)
{
#ifdef _WIN32
	_putenv_s("GVL_LOGGING_LEVEL", "warning,LogStreamB=mute");
#else
	setenv("GVL_LOGGING_LEVEL", "warning,LogStreamB=mute", 1);
#endif
	EXPECT_TRUE(gl::initialize());
	EXPECT_EQ(LogStreamA::instance().level(), gl::eLL_WARNING);
	EXPECT_EQ(LogStreamB::instance().level(), gl::eLL_MUTE);
#ifdef _WIN32
	_putenv_s("GVL_LOGGING_LEVEL", "");
#else
	unsetenv("GVL_LOGGING_LEVEL");
#endif
	gl::set_level(gl::eLL_INFO); // forgets the named levels
	EXPECT_EQ(LogStreamB::instance().level(), gl::eLL_INFO);
}

TEST(LoggingOutput, WithoutAHandlerTheLinesGoToSpdlogAndNothingBreaks)
{
	gl::set_log_handler({});
	gl::set_level(gl::eLL_INFO);
	LOGGING_INFO_C(LogStreamA, LoggingOutput, "a line for stderr" << endl);
	gl::shutdown();
	SUCCEED();
}

TEST(PerfMonMacros, ExpandToNothing)
{
	PERF_MON_START("timer");
	PERF_MON_PRINT_INFO("timer", "description");
	PERF_MON_SUMMARY_ALL_INFO;
	SUCCEED();
}
