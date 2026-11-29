// Float32 TX conditioning; see txcond.hpp for what differs from waveform::tx_condition (native/core/waveform/dsp.cpp
// at b1a25ab).
#include "txcond.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstddef>
#include <map>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "config/config.hpp"
#include "dsp/dsp.hpp"
#include "ext_alloc.hpp"

namespace sff {

namespace {

using cf = std::complex<float>;
constexpr double PI = std::numbers::pi;
constexpr std::size_t MIN_FFT = 256;

// A quarter wave of sin(2 pi m / N), m = 0 .. N/4, for the largest N asked for (8 KB at N = 8192, internal RAM on the
// S3): every twiddle of every power of two n <= N comes from it. Full tables of twiddles and bit reversals took 48 KB
// of internal RAM the S3 station loop couldn't spare (lowest free 16 bytes), and a twiddle rotator in double cost 3x
// on the S3's emulated double (2026-11-28).
struct Quarter {
    std::size_t n = 0;
    int_vector<float> s;
};
Quarter& quarter(std::size_t n) {
    static Quarter q;
    if (q.n >= n) return q;
    q.n = n;
    q.s.assign(n / 4 + 1, 0.0f);
    q.s.shrink_to_fit();
    for (std::size_t m = 0; m <= n / 4; ++m) q.s[m] = static_cast<float>(std::sin(2.0 * PI * static_cast<double>(m) / static_cast<double>(n)));
    return q;
}

// In-place radix-2 FFT; the bit reversal by the usual reversed-increment walk. The inverse scales by 1/n.
void fft(cf* x, std::size_t n, bool forward) {
    const Quarter& Q = quarter(n);
    const std::size_t N = Q.n, N4 = N / 4;
    const float* sq = Q.s.data();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const std::size_t half = len / 2, step = N / len;  // twiddle k is exp(-+2 pi j (k step) / N)
        for (std::size_t s = 0; s < n; s += len)
            for (std::size_t k = 0; k < half; ++k) {
                const std::size_t m = k * step;  // < N / 2
                const float c = m <= N4 ? sq[N4 - m] : -sq[m - N4];
                const float si = m <= N4 ? sq[m] : sq[N / 2 - m];
                const cf w(c, forward ? -si : si);
                const cf a2 = x[s + k], b = x[s + k + half];
                const float br = b.real() * w.real() - b.imag() * w.imag();
                const float bi = b.real() * w.imag() + b.imag() * w.real();
                x[s + k] = cf(a2.real() + br, a2.imag() + bi);
                x[s + k + half] = cf(a2.real() - br, a2.imag() - bi);
            }
    }
    if (!forward) {
        const float inv = 1.0f / static_cast<float>(n);
        for (std::size_t i = 0; i < n; ++i) x[i] *= inv;
    }
}

float& last_peak() {
    static float p = 0.0f;
    return p;
}

int_vector<cf>& work_buffer() {
    static int_vector<cf> w;
    return w;
}

// The analytic weighting of an n-point spectrum, as scipy's hilbert: 1 at DC and Nyquist, 2 between, 0 above.
float analytic_weight(std::size_t k, std::size_t n) {
    if (k == 0 || k == n / 2) return 1.0f;
    return k < n / 2 ? 2.0f : 0.0f;
}

// The band-pass's response (taps centred at 0, convolve_same's alignment) times the analytic weighting. The centred
// taps are even, so the response is real: its float imaginary part (rounding only) is dropped.
// The last one only (a transmission uses one band and mostly one size), in PSRAM on the S3: read once a pass, in order.
struct Response {
    std::size_t n = 0;
    double lo = 0, hi = 0;
    ext_vector<float> gw;
};

const Response& response(std::size_t n, double lo, double hi) {
    static Response r;
    if (r.gw.empty() || r.n != n || r.lo != lo || r.hi != hi) {
        r.n = n, r.lo = lo, r.hi = hi;
        const auto taps = solo::dsp::firwin_bandpass(solo::config::TX_FILTER_TAPS, lo, hi, solo::config::FS);
        const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(taps.size() - 1) / 2;
        std::vector<cf> h(n, cf(0.0f, 0.0f));
        for (std::size_t t = 0; t < taps.size(); ++t) {
            const std::ptrdiff_t idx = (static_cast<std::ptrdiff_t>(t) - offset + static_cast<std::ptrdiff_t>(n)) %
                                       static_cast<std::ptrdiff_t>(n);
            h[static_cast<std::size_t>(idx)] = cf(static_cast<float>(taps[t]), 0.0f);
        }
        fft(h.data(), n, true);
        r.gw.assign(n, 0.0f);
        r.gw.shrink_to_fit();
        for (std::size_t k = 0; k < n; ++k) r.gw[k] = h[k].real() * analytic_weight(k, n);
    }
    return r;
}

}  // namespace

std::size_t tx_fft_size(std::size_t n) {
    std::size_t N = MIN_FFT;
    while (N < n + static_cast<std::size_t>(solo::config::TX_FILTER_TAPS) - 1) N <<= 1;
    return N;
}

void tx_reserve(std::size_t n) {
    const std::size_t N = tx_fft_size(n);
    (void)quarter(N);
    auto& zb = work_buffer();
    if (zb.size() < N) zb.assign(N, cf{}), zb.shrink_to_fit();
}

std::vector<float> tx_condition_f(std::span<const float> x, double clip_headroom_db, std::span<const double> overshoot,
                                  std::pair<double, double> bandpass) {
    const std::size_t n = x.size();
    std::vector<float> out(x.begin(), x.end());
    if (n == 0) return out;
    double ps = 0.0;  // the chunk's mean power: once per chunk, in double
    for (float v : x) ps += static_cast<double>(v) * v;
    const double power = ps / static_cast<double>(n);
    if (!(power > 0)) return out;
    const float thresh = static_cast<float>(std::sqrt(2 * power) * std::pow(10.0, clip_headroom_db / 20));
    const std::size_t N = tx_fft_size(n);
    const Response& R = response(N, bandpass.first, bandpass.second);

    // the work buffer, kept between chunks, in internal RAM (64 KB at N = 8192): one, at the largest size
    auto& zb = work_buffer();
    if (zb.size() < N) zb.assign(N, cf{}), zb.shrink_to_fit();
    std::fill(zb.begin(), zb.begin() + static_cast<std::ptrdiff_t>(N), cf(0.0f, 0.0f));
    cf* z = zb.data();
    for (std::size_t i = 0; i < n; ++i) z[i] = cf(x[i], 0.0f);
    fft(z, N, true);
    for (std::size_t k = 0; k < N; ++k) z[k] *= analytic_weight(k, N);
    fft(z, N, false);  // the analytic signal of x
    for (const double k : overshoot) {
        // clip the envelope over the chunk; outside it, zero (native's convolve_same keeps n samples)
        for (std::size_t i = 0; i < n; ++i) {
            const float a = std::abs(z[i]);
            float s = std::min(1.0f, thresh / std::max(a, 1e-12f));
            if (k == 2.0) s = s * s;
            else if (k == 1.5) s = s * std::sqrt(s);
            else if (k != 1.0) s = std::pow(s, static_cast<float>(k));
            z[i] = cf(z[i].real() * s, 0.0f);
        }
        std::fill(z + n, z + N, cf(0.0f, 0.0f));
        // band-pass, and the analytic signal of the result for the next pass: real part = the filtered chunk
        fft(z, N, true);
        for (std::size_t k2 = 0; k2 < N; ++k2) z[k2] *= R.gw[k2];
        fft(z, N, false);
    }
    double ms = 0.0;
    float pk2 = 0.0f;  // the analytic signal's peak envelope, squared (for PEP normalisation: tx_last_peak)
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = z[i].real();
        ms += static_cast<double>(out[i]) * out[i];
        pk2 = std::max(pk2, z[i].real() * z[i].real() + z[i].imag() * z[i].imag());
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ms / static_cast<double>(n)));
    for (float& v : out) v *= inv;
    last_peak() = std::sqrt(pk2) * inv;
    return out;
}

float tx_last_peak() { return last_peak(); }

std::vector<float> scfde_condition_f(const solo::scfde::Spec& s, std::span<const float> x) {
    const auto* b = solo::scfde::band(s.band);
    constexpr double ov[] = {1.0, 1.5, 2.0};  // as scfde::condition
    return tx_condition_f(x, s.headroom_db, ov, b->bandpass);
}

std::vector<float> cpm_bandpass_f(const solo::cpm::Grid& g, std::span<const float> x, int cap) {
    const auto& f = solo::cpm::tx_filter(g, cap);
    const auto ov = solo::cpm::overshoot(f);
    return tx_condition_f(x, g.clip_db, ov, {g.f0 - f.bp, g.f0 + (g.m - 1) * g.rate + f.bp});
}

}  // namespace sff
