// data2g/connect.py: Compact 12-byte idle-only CONNECT PHY (c8r50 primary + c16r25 fallback).
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace solo::connect {

inline constexpr int PAYLOAD_BYTES = 12;
inline constexpr int CTL_K = 120;
inline constexpr int N_SYNC = 32;

struct ReceiveResult {
    std::string grid;
    std::array<std::uint8_t, PAYLOAD_BYTES> payload{};
    std::int64_t start = 0;
    double cfo = 0.0;
    double sync_score = 0.0;
    double snr_est = 0.0;
    double spread_est = 0.0;
};

}  // namespace solo::connect
