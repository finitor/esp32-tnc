// data2g/connect.py: Compact 12-byte idle-only CONNECT PHY (c8r50 primary + c16r25 fallback).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace solo::cpm {
class CoarseTrack;
}  // namespace solo::cpm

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

double burst_seconds(std::string_view grid_name = "c8r50");

std::vector<double> modulate_raw(
    std::span<const std::uint8_t> payload,
    std::string_view grid_name = "c8r50",
    int cap = 2);

std::vector<double> modulate(
    std::span<const std::uint8_t> payload,
    std::string_view grid_name = "c8r50",
    int cap = 2);

std::optional<ReceiveResult> receive(
    std::span<const double> y,
    std::string_view grid_name = "c8r50",
    std::span<const double> cfo_grid_hz = {});

// Streaming CONNECT receiver backed by a pre-fed cpm::CoarseTrack.
// Searches candidate burst starts in absolute stream range [lo_abs, hi_abs), where `x` holds
// stream samples starting at `x0`. Returns `start` relative to `x` (matching receive()).
std::optional<ReceiveResult> receive_tracked(
    std::span<const double> x,
    std::int64_t x0,
    std::int64_t lo_abs,
    std::int64_t hi_abs,
    std::string_view grid_name,
    const cpm::CoarseTrack& track,
    std::span<const double> cfo_grid_hz = {});

}  // namespace solo::connect
