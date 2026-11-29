// Minimal shared byte buffer aliases used by Solo engine, host, and station layers.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace solo::arq {

using Bytes = std::vector<std::uint8_t>;
using ByteView = std::span<const std::uint8_t>;

}  // namespace solo::arq
