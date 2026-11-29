// data2g/scfde.py: Parameterized Single-Carrier Frequency-Domain Equalization (SC-FDE) PHY.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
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

std::vector<double> modulate_raw(
    const Spec& s,
    const std::vector<std::vector<std::uint8_t>>& payloads,
    std::uint32_t crc_mask = 0);

std::vector<double> condition(const Spec& s, std::span<const double> x);

std::vector<double> modulate(
    const Spec& s,
    const std::vector<std::vector<std::uint8_t>>& payloads,
    std::uint32_t crc_mask = 0);

std::vector<Trigger> detect_triggers(
    std::span<const double> y,
    std::string_view band_name = "sc2000",
    std::span<const double> cfo_bins = {},
    double cfar_thresh = CFAR_THRESH);

ReceiveResult receive(
    std::span<const double> y,
    const Trigger& trigger,
    const Spec* known_spec = nullptr,
    int known_n_cw = 0,
    std::uint32_t crc_mask = 0);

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

// Stateful per-block (10 ms) SC-FDE detector and zero-copy demodulator sized for Pi 3B+ L2 cache.
// Eliminates repeated sliding-window FFTs and reuses the already-filtered baseband ring on trigger.
class StreamDetector {
public:
    StreamDetector(std::string_view band_name, double cfo_hz, double cfar_thresh = CFAR_THRESH);
    ~StreamDetector();
    StreamDetector(StreamDetector&&) noexcept;
    StreamDetector& operator=(StreamDetector&&) noexcept;

    void reset(double cfo_hz);
    std::int64_t mf_samples() const;

    // Feed 8 kHz audio (e.g. 80-sample 10 ms blocks); returns newly confirmed triggers with
    // `start` / `peak_start` in absolute sample coordinates since reset().
    std::vector<Trigger> feed(std::span<const double> rx_8k);

    // Zero-copy demodulation using the internal unclipped z_mf ring.
    // If a multi-CW burst has not finished arriving yet, sets `out.spec` and `out.n_cw`
    // and leaves `out.crc_ok` with false for missing CWs so caller can retry once
    // `mf_samples() >= burst_end_sample(trigger, out.n_cw)`.
    ReceiveResult receive(const Trigger& trigger, std::uint32_t crc_mask = 0, int max_cw = MAX_CW) const;

    // Incremental (1 CW per call) demodulation directly from the internal z_mf ring.
    // start_decode() equalizes/demaps/decodes the header + CW 0; step_decode() decodes 1 CW
    // whenever enough samples have arrived (returns true if 1 CW was decoded, false if waiting).
    PacedDecode start_decode(const Trigger& trigger, std::uint32_t crc_mask = 0) const;
    bool step_decode(PacedDecode& job) const;

    std::int64_t burst_end_sample(const Trigger& trigger, int n_cw) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace solo::scfde
