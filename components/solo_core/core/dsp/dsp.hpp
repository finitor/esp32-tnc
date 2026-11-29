// FIR filter design and pairwise summation primitives used by TX conditioning.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace solo::dsp {

// Pairwise summation over a contiguous float64 array.
double pairwise_sum(std::span<const double> a);

// Hamming-windowed bandpass FIR filter (unit gain at passband centre). Frequencies in Hz.
std::vector<double> firwin_bandpass(int numtaps, double lo_hz, double hi_hz, double fs);

// Hamming-windowed lowpass FIR filter (unit gain at DC). Frequencies in Hz.
std::vector<double> firwin_lowpass(int numtaps, double cutoff_hz, double fs);

}  // namespace solo::dsp
