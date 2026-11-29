// Fast float math for the ports (ESP32-S3 study, not product code). The S3's libm expf costs about 244 cycles and its
// double log about 2,000 (double is emulated); these are within a few ULP, enough wherever the result only feeds a
// comparison or a soft value (2026-11-28).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace sff::fm {

// exp(x) for x <= 0 (clamped at -87): a range reduction by ln 2 and a degree-6 polynomial; as scfdef.cpp's exp_nonpos.
inline float exp_nonpos(float x) {
    constexpr float LOG2E = 1.442695041f, LN2_HI = 0.693145752f, LN2_LO = 1.42860677e-6f, SHIFT = 12582912.0f;
    x = std::max(x, -87.0f);
    const float m = x * LOG2E + SHIFT;
    const float kf = m - SHIFT;
    const float r = (x - kf * LN2_HI) - kf * LN2_LO;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 + r * (1.0f / 720))))));
    const std::int32_t k = static_cast<std::int32_t>(kf);
    return std::bit_cast<float>(static_cast<std::uint32_t>(127 + k) << 23) * p;
}

}  // namespace sff::fm
