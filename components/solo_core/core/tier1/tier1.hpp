// data2g/tier1.py: Structured 12-bit Tier-1 short-reply PHY (TailBitingTrellis12 on c16r25).
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "util/mat.hpp"

namespace solo::tier1 {

inline constexpr std::string_view GRID_NAME = "c16r25";
inline constexpr int L = 64;
inline constexpr int N_WORDS = 4096;
inline constexpr std::array<int, 6> STEP_LENS = {11, 11, 11, 11, 10, 10};
inline constexpr std::array<int, 7> STEP_OFFS = {0, 11, 22, 33, 44, 54, 64};
inline constexpr std::array<double, 3> CFOS = {-1.0 / 16.0, 0.0, 1.0 / 16.0};

// Calibrated over 1,200 real-audio +-0.6 s noise slots (435,600 hypotheses)
inline constexpr double THRESH_1E4 = 20.81;
inline constexpr double THRESH_1E6 = 27.66;

struct DecodeResult {
    double score = 0.0;
    int msg = -1;
    int pos_idx = 0;
};

struct ReceiveResult {
    int msg = -1;
    double score = 0.0;
    std::int64_t start = 0;
    double cfo = 0.0;
};

class TailBitingTrellis12 {
public:
    explicit TailBitingTrellis12(std::uint32_t key);

    std::uint32_t key() const { return key_; }
    std::array<int, L> encode_tones(int msg) const;

    // Exact ML over all 4,096 tail-biting codewords across `n_pos` symbol starts.
    // T_llr has shape (>= n_pos + L - 1, 16).
    double max_score_only(const Mat<double>& T_llr, int n_pos) const;
    DecodeResult decode_matrix(const Mat<double>& T_llr, int n_pos) const;

private:
    std::uint32_t key_;
    // Flat storage: step t has 64 branches x STEP_LENS[t] tones in 0..15.
    std::array<std::uint8_t, 64 * L> branches_{};
    std::array<int, 6> step_flat_offs_{};
    std::array<std::array<std::uint8_t, 4>, 16> in_prev_{};
    std::array<std::array<std::uint8_t, 4>, 16> in_br_{};
};

double burst_seconds();
std::vector<double> modulate(int msg, std::uint32_t key, int cap = 2);
std::optional<ReceiveResult> receive(
    std::span<const double> x,
    std::int64_t lo,
    std::int64_t hi,
    double cfo,
    std::uint32_t key,
    std::optional<double> threshold = THRESH_1E6);

struct MultiKeyResult {
    std::size_t key_index = 0;
    ReceiveResult rx;
};

// Per-session cache of TailBitingTrellis12 tables and incremental c16r25 coarse-stage energies.
// Call clear_bins() whenever the RX buffer is cleared (e.g. after TX), and clear_all() on new session.
class Cache {
public:
    const TailBitingTrellis12& trellis(std::uint32_t key);
    void clear_bins();
    void clear_all();

    // Returns `n_rows` x 16 energy matrix for c16r25 starting at `x_origin + start_rel` at `cfo`,
    // reusing already-computed complete symbol rows from previous overlapping hops.
    Mat<double> energies(std::span<const double> x, std::int64_t x_origin,
                         std::int64_t start_rel, int n_rows, double cfo);

private:
    std::deque<std::pair<std::uint32_t, TailBitingTrellis12>> trellises_;
    double cfo_hz_ = 0.0;
    bool cfo_valid_ = false;
    int align_mod_ = -1;
    std::array<std::int64_t, 4> start_abs_{};
    std::array<std::vector<double>, 4> e_flat_{};
};

// Shared-FFT search across multiple candidate keys (e.g. DISC epochs 1..4) in a single pass.
std::optional<MultiKeyResult> receive_multi_key(
    std::span<const double> x,
    std::int64_t lo,
    std::int64_t hi,
    double cfo,
    std::span<const std::uint32_t> keys,
    std::optional<double> threshold = THRESH_1E6,
    Cache* cache = nullptr,
    std::int64_t x_origin = 0);

}  // namespace solo::tier1
