#include "dsp/dsp.hpp"

#include <cmath>
#include <numbers>

namespace solo::dsp {
namespace {

constexpr double PI = std::numbers::pi;

void pairwise(const double* a, std::size_t n, int width, double* out) {
    if (n < 8) {
        for (int w = 0; w < width; ++w) out[w] = -0.0;
        for (std::size_t i = 0; i < n; i += static_cast<std::size_t>(width))
            for (int w = 0; w < width; ++w) out[w] += a[i + static_cast<std::size_t>(w)];
        return;
    }
    if (n <= 128) {
        double r[8];
        for (std::size_t j = 0; j < 8; ++j) r[j] = a[j];
        std::size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (std::size_t j = 0; j < 8; ++j) r[j] += a[i + j];
        out[0] = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i += static_cast<std::size_t>(width))
            for (int w = 0; w < width; ++w) out[w] += a[i + static_cast<std::size_t>(w)];
        return;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    double lo[2], hi[2];
    pairwise(a, n2, width, lo);
    pairwise(a + n2, n - n2, width, hi);
    for (int w = 0; w < width; ++w) out[w] = lo[w] + hi[w];
}

double sinc(double x) {
    const double y = PI * (x == 0.0 ? 1.0e-20 : x);
    return std::sin(y) / y;
}

std::vector<double> firwin_band(int numtaps, double left, double right, double scale_at) {
    const double alpha = 0.5 * (numtaps - 1);
    const double step = (PI - -PI) / static_cast<double>(numtaps - 1);
    std::vector<double> h(static_cast<std::size_t>(numtaps)), m(h.size());
    for (int i = 0; i < numtaps; ++i) {
        const auto u = static_cast<std::size_t>(i);
        m[u] = static_cast<double>(i) - alpha;
        const double fac = i == numtaps - 1 ? PI : static_cast<double>(i) * step + -PI;
        const double win = 0.54 + (1.0 - 0.54) * std::cos(fac);
        h[u] = (right * sinc(right * m[u]) - left * sinc(left * m[u])) * win;
    }
    std::vector<double> resp(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) resp[i] = h[i] * std::cos(PI * m[i] * scale_at);
    const double s = pairwise_sum(resp);
    for (double& v : h) v /= s;
    return h;
}

}  // namespace

double pairwise_sum(std::span<const double> a) {
    double s;
    pairwise(a.data(), a.size(), 1, &s);
    return 0.0 + s;
}

std::vector<double> firwin_bandpass(int numtaps, double lo_hz, double hi_hz, double fs) {
    const double nyq = 0.5 * fs, left = lo_hz / nyq, right = hi_hz / nyq;
    return firwin_band(numtaps, left, right, 0.5 * (left + right));
}

std::vector<double> firwin_lowpass(int numtaps, double cutoff_hz, double fs) {
    return firwin_band(numtaps, 0.0, cutoff_hz / (0.5 * fs), 0.0);
}

}  // namespace solo::dsp
