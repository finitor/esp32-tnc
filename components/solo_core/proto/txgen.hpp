// Streaming float32 TX for embedded targets (ESP32-S3 study, not product code): the engine's transmissions built a
// chunk at a time instead of whole (native builds a whole burst in one call: 2.7 s on the S3 for one sc500 codeword,
// and out of memory for four). Transcribed from native/core/cpm/cpm.cpp (tones, modulate's symbol layout),
// native/core/connect/connect.cpp (modulate_raw) and native/core/scfde/scfde.cpp (modulate_raw) at b1a25ab.
//
// Sources give the raw (unconditioned) transmission in order; TxStream cuts it into the engine's conditioning
// chunks (4000 samples, 512 of overlap each side) and conditions each with proto/txcond.
//   CpmTonesSource: cpm::tones (the glide's smoothed tone index, the phase accumulated, the ramps), the phase in
//     double wrapped to a cycle, cos in float; for CPM data (modulate's layout), CONNECT and tier-1 replies.
//   ScfdeSource: scfde::modulate_raw's symbols, then each output sample's RRC sum over the symbols it reaches (about
//     2 rrc_half / sps + 1 of them) and the 1500 Hz up-mix, in place of an FFT convolution over the whole burst.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "codes/codes.hpp"
#include "cpm/cpm.hpp"
#include <complex>
#include "scfde/scfde.hpp"

namespace sff {

class TxSource {
public:
    virtual ~TxSource() = default;
    virtual std::size_t size() const = 0;
    // Samples [i0, i0 + n): i0 never more than history() behind the furthest sample given so far.
    virtual void fill(std::size_t i0, std::size_t n, float* out) = 0;
    static constexpr std::size_t history() { return 2048; }
};

class CpmTonesSource : public TxSource {
public:
    CpmTonesSource(const solo::cpm::Grid& g, std::vector<int> sym, double glide);
    std::size_t size() const override { return sym_.size() * static_cast<std::size_t>(g_.T); }
    void fill(std::size_t i0, std::size_t n, float* out) override;

private:
    float sample_at(std::int64_t i);  // the next sample, in order
    const solo::cpm::Grid& g_;
    std::vector<int> sym_;
    int ng_ = 0, n_ramp_ = 0;
    std::vector<double> w_pref_;
    double acc_ = 0.0;  // the phase accumulator (Hz-samples), wrapped to [0, FS)
    std::int64_t next_ = 0;
    std::vector<float> ring_;  // the last history() samples given, by index mod its size
};

class ScfdeSource : public TxSource {
public:
    ScfdeSource(const solo::scfde::Spec& s, const std::vector<std::vector<std::uint8_t>>& payloads, std::uint32_t crc_mask);
    std::size_t size() const override { return n_out_; }
    void fill(std::size_t i0, std::size_t n, float* out) override;

private:
    int sps_ = 0, half_ = 0;
    std::vector<std::complex<float>> syms_;
    std::vector<float> h_;
    std::size_t n_out_ = 0;
    float up_r_[16] = {}, up_i_[16] = {};
};

// The CPM transmissions' symbol sequences, as the engine builds them.
std::vector<int> cpm_data_symbols(const solo::cpm::Spec& s, const std::vector<std::vector<std::uint8_t>>& coded, bool dup);
std::vector<int> connect_symbols(std::span<const std::uint8_t> payload12, const solo::cpm::Grid& g);
// The CONNECT code spec of grid g (connect.cpp's connect_spec; static, one per grid).
const solo::codes::Spec& connect_code_spec(const solo::cpm::Grid& g);

// The engine's streaming conditioning over a source: chunk() conditions the next 4000 samples (txcond, with 512 of
// overlap each side) and returns the kept ones; done() once the source is all given.
class TxStream {
public:
    enum class Kind { scfde, cpm };
    TxStream(std::unique_ptr<TxSource> src, Kind kind, const solo::scfde::Spec* sc, const solo::cpm::Grid* g, int cap);
    std::vector<float> chunk();
    bool done() const { return pos_ >= src_->size(); }
    std::size_t size() const { return src_->size(); }

private:
    std::unique_ptr<TxSource> src_;
    Kind kind_;
    const solo::scfde::Spec* sc_;
    const solo::cpm::Grid* g_;
    int cap_;
    std::size_t pos_ = 0;
};

}  // namespace sff
