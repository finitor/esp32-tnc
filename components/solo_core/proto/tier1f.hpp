// Float32 prototype of tier1::receive_multi_key for embedded targets (ESP32-S3 study, not product code).
// Self-contained (no Solo headers), so the same file builds on the Mac and under ESP-IDF.
//
// Same search as native/core/tier1 (coarse 4 timing phases x 1 CFO, gate, fine +-2 symbols x 4 phases x 3 CFOs,
// same thresholds, same tone LLR and tail-biting trellis), with three changes:
//   1. float32 throughout;
//   2. tone bins from 80-sample (T/4) sub-block correlations shared by all 4 timing phases, in place of one
//      mixed 320-point FFT per row per phase. Exact in arithmetic: c16r25's tones are 25 Hz apart, so a
//      sub-block shift of T/4 rotates bin k by (-i)^k;
//   3. float32 input (int16 would do as well).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace t1f {

struct GridC16 {   // c16r25, filled from cpm::grid("c16r25") on the Mac (see mac/bench_tier1.cpp)
    double f0;     // lowest tone, Hz
    double rate;   // symbols/s (25)
    double fs;     // 8000
    double llr_eps;
    double floor_sigmas;
};
inline constexpr int T = 320, M = 16, SB = 80, L = 64;

struct Result {
    std::size_t key_index = 0;
    int msg = -1;
    double score = 0;
    std::int64_t start = 0;
    double cfo = 0;
};

std::optional<Result> receive_multi_key(const GridC16& g, std::span<const float> x, std::int64_t lo, std::int64_t hi,
                                        double cfo, std::span<const std::uint32_t> keys,
                                        std::optional<double> threshold);

inline constexpr double THRESH_1E6 = 27.66;

// receive_multi_key paced: step() runs up to `units` units of the search (a sub-block pass for one CFO, or one
// timing phase's rows and LLRs, or one key's Viterbi on them), with the same
// stream x (it may move between calls: a growing buffer). The result is receive_multi_key's.
class Scan {
public:
    Scan(const GridC16& g, std::int64_t lo, std::int64_t hi, double cfo, std::span<const std::uint32_t> keys,
         std::optional<double> threshold);
    ~Scan();
    Scan(Scan&&) noexcept;
    Scan& operator=(Scan&&) noexcept;
    bool step(std::span<const float> x, int units);  // true once done
    bool done() const;
    std::optional<Result> result() const;  // once done

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stage timers, summed over calls, in the clock's ticks (set now_ticks before use).
struct Prof {
    std::uint64_t subblock = 0, rows = 0, llr = 0, viterbi = 0;
};
extern Prof prof;
extern std::uint64_t (*now_ticks)();

}  // namespace t1f
