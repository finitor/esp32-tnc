// Structured 12-bit Tier-1 short-reply PHY (TX encoder and result types; float32 RX is in proto/tier1f).
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <string_view>
#include <utility>

namespace solo::tier1 {

inline constexpr std::string_view GRID_NAME = "c16r25";
inline constexpr int L = 64;
inline constexpr int N_WORDS = 4096;
inline constexpr std::array<int, 6> STEP_LENS = {11, 11, 11, 11, 10, 10};
inline constexpr std::array<int, 7> STEP_OFFS = {0, 11, 22, 33, 44, 54, 64};
inline constexpr std::array<double, 3> CFOS = {-1.0 / 16.0, 0.0, 1.0 / 16.0};

inline constexpr double THRESH_1E4 = 20.81;
inline constexpr double THRESH_1E6 = 27.66;

struct ReceiveResult {
    int msg = -1;
    double score = 0.0;
    std::int64_t start = 0;
    double cfo = 0.0;
};

struct MultiKeyResult {
    std::size_t key_index = 0;
    ReceiveResult rx;
};

class TailBitingTrellis12 {
public:
    explicit TailBitingTrellis12(std::uint32_t key);

    std::uint32_t key() const { return key_; }
    std::array<int, L> encode_tones(int msg) const;

private:
    std::uint32_t key_;
    std::array<std::uint8_t, 64 * L> branches_{};
    std::array<int, 6> step_flat_offs_{};
};

double burst_seconds();

// Per-session cache of TailBitingTrellis12 TX tables.
class Cache {
public:
    const TailBitingTrellis12& trellis(std::uint32_t key);
    void clear_bins();
    void clear_all();

private:
    std::deque<std::pair<std::uint32_t, TailBitingTrellis12>> trellises_;
};

}  // namespace solo::tier1
