// Minimal shared log sink used by Solo host and station logging.
#pragma once

#include <functional>
#include <string>

#include "arq/frames.hpp"

namespace solo::arq {

struct LogSink {
    std::function<bool(const char* logger, int level)> enabled;
    std::function<void(const char* logger, int level, const std::string& msg)> write;
};

void set_log_sink(LogSink sink);
bool log_enabled(const char* logger, int level);
void log_write(const char* logger, int level, const std::string& msg);
std::string format(const char* fmt, ...);

}  // namespace solo::arq
