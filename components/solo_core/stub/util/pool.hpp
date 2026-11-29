// Single-threaded stand-in for native/core/util/pool.hpp on the ESP32-S3 bench (polar.cpp's only use).
#pragma once
#include <cstddef>
#include <functional>
namespace solo::pool {
inline void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) {
    for (std::size_t i = 0; i < n; ++i) fn(i);
}
}  // namespace solo::pool
