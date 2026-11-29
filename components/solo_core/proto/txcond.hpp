// Float32 port of Solo's TX conditioning for embedded targets (ESP32-S3 study, not product code):
// waveform::tx_condition as scfde::condition and cpm::bandpass call it, on the engine's streaming chunks
// (4000 samples with 512 of overlap each side, of which only the middle is kept).
//
// The same steps as native: for each overshoot factor k, clip the analytic signal's envelope at
// sqrt(2 P) 10^(headroom/20) (P the chunk's mean power) with scale^k, then the firwin(201) band-pass; then unit RMS.
// Different arithmetic (the port's rule: same strategy, not bit-exact):
//   1. float32, with power-of-two radix-2 FFTs;
//   2. each pass's band-pass and the next pass's Hilbert transform are one frequency-domain product (the
//      filter's response times the analytic weighting, precomputed per FFT size), so a pass is two FFTs where
//      native's is five, of awkward lengths (5024 = 2^5 x 157);
//   3. the Hilbert transform and the convolution are linear (zero-padded) where native's Hilbert transform is
//      circular over the chunk: they differ only near the chunk's ends, which the engine's 512-sample overlap
//      throws away (mac/bench_txcond measures the kept samples against native);
//   4. scale^1.5 as s sqrt(s), scale^2 as s s; the filter designed once per band.
#pragma once

#include <span>
#include <utility>
#include <vector>

#include "cpm/cpm.hpp"
#include "scfde/scfde.hpp"

namespace sff {

// The FFT size a chunk of n samples uses; tx_reserve allocates its work buffer and sine table now (internal RAM on the
// S3, 72 KB for the engine's 5,024-sample chunks), so a station can transmit after its receive side has fragmented
// internal RAM (s3/station, 2026-11-28).
std::size_t tx_fft_size(std::size_t n);
void tx_reserve(std::size_t n);

std::vector<float> tx_condition_f(std::span<const float> x, double clip_headroom_db, std::span<const double> overshoot,
                                  std::pair<double, double> bandpass);

// The peak of the last conditioned output's analytic envelope, on the output's (unit-RMS) scale: what native's
// normalize_tx finds with a double Hilbert transform (dsp::hilbert) to normalise a chunk to PEP 1.
float tx_last_peak();

// As scfde::condition and cpm::bandpass.
std::vector<float> scfde_condition_f(const solo::scfde::Spec& s, std::span<const float> x);
std::vector<float> cpm_bandpass_f(const solo::cpm::Grid& g, std::span<const float> x, int cap = 0);

}  // namespace sff
