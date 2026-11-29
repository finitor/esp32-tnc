// SC-FDE band/spec metadata, result types, and LLR re-decoding (float32 detector/TX live in proto/scfdef and proto/txgen).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace solo::scfde {

inline constexpr double FC = 1500.0;
inline constexpr int N_PRE_POS = 10;
inline constexpr int N_PRE_NEG = 2;
inline constexpr int MAX_CW = 8;
inline constexpr double CFAR_THRESH = 60.0;
inline constexpr double CLIP_MEDIAN_MULT = 4.5;
inline constexpr double FIRST_ARRIVAL_MS = 8.0;
inline constexpr double FIRST_ARRIVAL_AMP_RATIO = 0.35;

struct Band {
    std::string_view name;
    double rate;
    int n_uw;
    int n_blk;
    int blks_per_cw;
    int hdr_blks;
    std::pair<double, double> bandpass;
    std::string_view legacy_band;
    int rrc_half_syms = 4;
    double rrc_alpha = 0.25;

    int sps() const { return static_cast<int>(8000.0 / rate + 0.5); }
    int n_tot() const { return n_blk + n_uw; }
    int n_frame() const { return n_blk + 2 * n_uw; }
    int lag_samples() const { return n_uw * sps(); }
    int pre_samples() const { return (N_PRE_POS + N_PRE_NEG) * lag_samples(); }
    int hdr_syms_total() const { return 2 * hdr_blks * n_blk; }
};

struct Spec {
    std::string_view name;
    std::string_view band;
    int index;
    std::string_view submode_name;
    double headroom_db;
};

struct Trigger {
    std::string band;
    std::int64_t start = 0;
    std::int64_t peak_start = 0;
    double cfo = 0.0;
    double z_sq = 0.0;
};

struct ReceiveResult {
    std::string band;
    const Spec* spec = nullptr;
    int n_cw = 0;
    double cfo = 0.0;
    std::int64_t start = 0;
    double z_sq = 0.0;
    double header_score = 0.0;
    double header_margin = 0.0;
    double header_corr = 0.0;
    double mer_db = 0.0;
    double fade_db = 0.0;
    std::vector<std::vector<std::uint8_t>> payloads;
    std::vector<bool> crc_ok;
    std::vector<int> slips;
    std::vector<std::vector<float>> cw_llrs;
};

const Band* band(std::string_view name);
const Spec* spec(std::string_view name);
const Spec* spec_by_index(std::string_view band_name, int index);
int payload_bytes(const Spec& s);
double burst_seconds(const Spec& s, int n_cw = 1);

struct PacedDecode {
    Trigger trigger;
    std::uint32_t crc_mask = 0;
    ReceiveResult res;
    int next_cw = 0;
    double cfo = 0.0;
    std::vector<double> block_mus;
    std::int64_t ptr_ref = 0;
    std::int64_t ptr_next_nom = 0;
    bool done = false;
};

// Re-decode already-demapped CW LLRs under a different CRC mask without re-equalizing.
ReceiveResult redecode_llrs(const ReceiveResult& src, std::uint32_t crc_mask);

}  // namespace solo::scfde
