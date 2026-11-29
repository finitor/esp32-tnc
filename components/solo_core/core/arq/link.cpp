#include "arq/link.hpp"

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

namespace solo::arq {

namespace {
std::mutex g_log_mu;
LogSink g_log_sink;
}  // namespace

void set_log_sink(LogSink sink) {
    std::lock_guard lock(g_log_mu);
    g_log_sink = std::move(sink);
}

bool log_enabled(const char* logger, int level) {
    std::lock_guard lock(g_log_mu);
    return g_log_sink.enabled && g_log_sink.enabled(logger, level);
}

void log_write(const char* logger, int level, const std::string& msg) {
    LogSink sink;
    {
        std::lock_guard lock(g_log_mu);
        sink = g_log_sink;
    }
    if (sink.write && (!sink.enabled || sink.enabled(logger, level))) {
        sink.write(logger, level, msg);
    }
}

std::string format(const char* fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (n <= 0) {
        va_end(ap2);
        return {};
    }
    std::vector<char> buf(static_cast<std::size_t>(n) + 1);
    std::vsnprintf(buf.data(), buf.size(), fmt, ap2);
    va_end(ap2);
    return std::string(buf.data(), static_cast<std::size_t>(n));
}

}  // namespace solo::arq
