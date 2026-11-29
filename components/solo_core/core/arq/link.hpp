// Minimal shared log sink used by Solo host and station logging.
#pragma once

#include <string>

#include "arq/frames.hpp"

namespace solo::arq {

void log_write(const char* logger, int level, const std::string& msg);

}  // namespace solo::arq
