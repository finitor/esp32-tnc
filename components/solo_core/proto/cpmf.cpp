// Float32 CPM receive primitives; see cpmf.hpp. Transcribed from native/core/cpm/cpm.cpp (energies, bins) at b1a25ab.
#include "cpmf.hpp"

#include "fastmath.hpp"

#include <algorithm>
#include <memory>
#include <numeric>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "config/config.hpp"
#include "ext_alloc.hpp"

namespace sff {

namespace {

constexpr double PI = std::numbers::pi;
constexpr double FS = 8000.0;
// T = 5 x 2^a (c8r50, c16r25, ...) splits into 5 interleaved 2^a-point FFTs; T = 2^a (c32r62: T = 128) is one FFT
constexpr int RADIX5 = 5;

// The plan for one T: a 2^a-point radix-2 FFT, and the twiddles W_T^(j k) that combine the R interleaved
// sub-transforms into bins k < nb.
struct RowDft {
    int T = 0, L = 0, nb = 0;  // L: the FFT length, T / R
    int_vector<cf> tw;            // exp(-2 pi i k / L), k < L / 2
    int_vector<std::uint16_t> rev;
    int_vector<cf> comb;          // [k * R + j] = exp(-2 pi i j k / T)

    int R = 1;  // the radix: 5 or 1
    RowDft(int T_, int nb_) : T(T_), nb(nb_) {
        R = T % RADIX5 == 0 ? RADIX5 : 1;
        L = T / R;
        if ((L & (L - 1)) || nb > L) throw std::invalid_argument("RowDft: T must be 5 x 2^a or 2^a, nb <= its FFT length");
        tw.resize(static_cast<std::size_t>(L / 2));
        for (int k = 0; k < L / 2; ++k) {
            const double a = -2.0 * PI * k / L;
            tw[static_cast<std::size_t>(k)] = cf(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
        }
        rev.resize(static_cast<std::size_t>(L));
        int bits = 0;
        while ((1 << bits) < L) ++bits;
        for (int i = 0; i < L; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
            rev[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(r);
        }
        comb.resize(static_cast<std::size_t>(nb * R));
        for (int k = 0; k < nb; ++k)
            for (int j = 0; j < R; ++j) {
                const double a = -2.0 * PI * static_cast<double>(j * k) / T;
                comb[static_cast<std::size_t>(k * R + j)] = cf(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
            }
    }

    void fft(cf* x) const {
        for (int i = 0; i < L; ++i) {
            const int r = rev[static_cast<std::size_t>(i)];
            if (r > i) std::swap(x[i], x[r]);
        }
        for (int len = 2; len <= L; len <<= 1) {
            const int half = len / 2, step = L / len;
            for (int s = 0; s < L; s += len)
                for (int k = 0; k < half; ++k) {
                    const cf w = tw[static_cast<std::size_t>(k * step)];
                    const cf a = x[s + k], b = x[s + k + half];
                    const float br = b.real() * w.real() - b.imag() * w.imag();
                    const float bi = b.real() * w.imag() + b.imag() * w.real();
                    x[s + k] = cf(a.real() + br, a.imag() + bi);
                    x[s + k + half] = cf(a.real() - br, a.imag() - bi);
                }
        }
    }

    // z (T samples) -> its DFT's bins 0 .. nb - 1 (out); sub: R x L scratch
    void row(const cf* z, cf* out, cf* sub) const {
        for (int j = 0; j < R; ++j) {
            cf* y = sub + j * L;
            for (int i = 0; i < L; ++i) y[i] = z[R * i + j];
            fft(y);
        }
        for (int k = 0; k < nb; ++k) {
            cf acc(0.0f, 0.0f);
            const cf* c = &comb[static_cast<std::size_t>(k * R)];
            for (int j = 0; j < R; ++j) {
                const cf a = sub[j * L + k], w = c[j];
                acc += cf(a.real() * w.real() - a.imag() * w.imag(), a.real() * w.imag() + a.imag() * w.real());
            }
            out[k] = acc;
        }
    }
};

const RowDft& row_dft(int T, int nb) {
    static std::map<std::pair<int, int>, RowDft> cache;
    auto it = cache.find({T, nb});
    if (it == cache.end()) it = cache.emplace(std::make_pair(T, nb), RowDft(T, nb)).first;
    return it->second;
}

// The rows' bins 0 .. nb - 1 at f_base (the bin-0 frequency): native's mixing (by absolute sample) and row FFT.
// Rows reaching outside x read zeros there, as native's.
template <typename F>
void row_bins(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t start, int n_sym, double f_base,
              int nb, F&& emit) {
    const int T = g.T;
    const RowDft& D = row_dft(T, nb);
    const double w = (-2 * PI) * f_base / FS;
    const cf step(static_cast<float>(std::cos(w)), static_cast<float>(std::sin(w)));
    // the rotator at each row's first sample, kept in double from row to row (exact enough: one complex product a
    // row), so the float rotator inside a row only runs T steps
    const std::complex<double> row_step = std::polar(1.0, w * T);
    std::complex<double> row_rot = std::polar(1.0, std::remainder(w * static_cast<double>(start), 2 * PI));
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    static thread_local std::vector<cf> z, sub, out;
    z.assign(static_cast<std::size_t>(T), cf(0.0f, 0.0f));
    sub.resize(static_cast<std::size_t>(D.R * D.L));
    out.resize(static_cast<std::size_t>(nb));
    for (int r = 0; r < n_sym; ++r, row_rot *= row_step) {
        const std::int64_t s0 = start + static_cast<std::int64_t>(r) * T;
        if (s0 + T <= 0 || s0 >= len) {
            std::fill(out.begin(), out.end(), cf(0.0f, 0.0f));
            emit(r, out.data());
            continue;
        }
        cf rot(static_cast<float>(row_rot.real()), static_cast<float>(row_rot.imag()));
        for (int k = 0; k < T; ++k, rot *= step) {
            const std::int64_t t = s0 + k;
            z[static_cast<std::size_t>(k)] = (t < 0 || t >= len) ? cf(0.0f, 0.0f) : x[static_cast<std::size_t>(t)] * rot;
        }
        D.row(z.data(), out.data(), sub.data());
        emit(r, out.data());
    }
}

}  // namespace

Grid2<float> energies_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t start, int n_sym, double cfo,
                        int extra) {
    const int nb = g.m + 2 * extra;
    Grid2<float> E(static_cast<std::size_t>(n_sym), static_cast<std::size_t>(nb));
    row_bins(g, x, start, n_sym, g.f0 - extra * g.rate + cfo, nb, [&](int r, const cf* b) {
        for (int k = 0; k < nb; ++k) E[static_cast<std::size_t>(r)][k] = b[k].real() * b[k].real() + b[k].imag() * b[k].imag();
    });
    return E;
}

Grid2<cf> bins_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t start, int n_sym, double cfo) {
    Grid2<cf> Z(static_cast<std::size_t>(n_sym), static_cast<std::size_t>(g.m));
    row_bins(g, x, start, n_sym, g.f0 + cfo, g.m, [&](int r, const cf* b) {
        std::copy_n(b, g.m, Z[static_cast<std::size_t>(r)]);
    });
    return Z;
}

namespace {

// np.median of v (reordered), as cpm.cpp's np_median
double median_of(std::vector<double>& v) {
    const std::size_t n = v.size(), h = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
    if (n % 2) return v[h];
    const double hi = v[h], lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h));
    return (lo + hi) / 2;
}

// cpm.cpp's median_rest: the median over every row's energies but its largest
double median_rest(const Grid2<float>& E) {
    std::vector<double> v;
    v.reserve(E.rows * (E.cols - 1));
    std::vector<double> row(E.cols);
    for (std::size_t r = 0; r < E.rows; ++r) {
        for (std::size_t k = 0; k < E.cols; ++k) row[k] = E[r][k];
        std::sort(row.begin(), row.end());
        v.insert(v.end(), row.begin(), row.end() - 1);
    }
    return median_of(v);
}

double mean_row_max(const Grid2<float>& E, const std::vector<double>* scale = nullptr) {
    double acc = 0;
    for (std::size_t r = 0; r < E.rows; ++r) {
        double mx = 0;
        for (std::size_t k = 0; k < E.cols; ++k) mx = std::max(mx, static_cast<double>(E[r][k]) * (scale ? (*scale)[k] : 1.0));
        acc += mx;
    }
    return acc / static_cast<double>(E.rows);
}

// cpm.cpp's spill, on E scaled per column by `scale` (whitening) if given
double spill(const Grid2<float>& E, double n0, double es, const std::vector<double>* scale = nullptr) {
    double acc = 0;
    for (std::size_t r = 0; r < E.rows; ++r) {
        auto at = [&](std::size_t k) { return static_cast<double>(E[r][k]) * (scale ? (*scale)[k] : 1.0); };
        std::size_t a = 0;
        for (std::size_t k = 1; k < E.cols; ++k) if (at(k) > at(a)) a = k;  // np.argmax: the first
        acc += (a > 0 ? at(a - 1) : n0) + (a + 1 < E.cols ? at(a + 1) : n0) - 2 * n0;
    }
    return std::clamp(acc / static_cast<double>(E.rows) / 2 / es, 0.0, 1.0);
}

// cpm.cpp's tone_floors
std::vector<double> tone_floors(const Grid2<float>& E, double n0) {
    if (!E.rows) return {};
    std::vector<double> med(E.cols), col(E.rows);
    for (std::size_t k = 0; k < E.cols; ++k) {
        for (std::size_t r = 0; r < E.rows; ++r) col[r] = E[r][k];
        med[k] = median_of(col);
    }
    std::vector<double> sorted = med;
    const double ref = median_of(sorted);
    const double bar = ref * (1 + solo::cpm::FLOOR_SIGMAS * 1.44 / std::sqrt(static_cast<double>(E.rows)));
    std::vector<double> nb(E.cols, n0);
    bool any = false;
    for (std::size_t k = 0; k < E.cols; ++k)
        if (med[k] > bar) nb[k] = n0 * (med[k] / ref), any = true;
    return any ? nb : std::vector<double>{};
}

}  // namespace

double median_rest_f(const Grid2<float>& E) { return median_rest(E); }
std::vector<double> tone_floors_f(const Grid2<float>& E, double n0) { return tone_floors(E, n0); }

ToneGainF tone_gain_f(const Grid2<float>& E) {  // cpm.cpp's tone_gain
    const double mtop = mean_row_max(E);
    double n0 = median_rest(E) / std::numbers::ln2;
    n0 = std::max(n0, 1e-12 * mtop + 1e-300);
    ToneGainF out;
    const auto nb = tone_floors(E, n0);
    if (!nb.empty()) {
        std::vector<double> wscale(E.cols);
        for (std::size_t k = 0; k < E.cols; ++k) wscale[k] = n0 / nb[k];
        const double es = std::max(mean_row_max(E, &wscale) - n0, 1e-3 * n0);
        const double sp = spill(E, n0, es, &wscale) * es;
        out.gain.resize(E.cols);
        out.off.resize(E.cols);
        for (std::size_t k = 0; k < E.cols; ++k) {
            const double n = nb[k] + sp;
            out.gain[k] = static_cast<float>(es / (n + es) / n);
            out.off[k] = static_cast<float>(std::log1p(es / n));
        }
        return out;
    }
    const double es = std::max(mtop - n0, 1e-3 * n0);
    n0 += spill(E, n0, es) * es;
    out.scale = static_cast<float>(es / (n0 + es) / n0);
    return out;
}

constexpr int STRIDE_MAX_TONES = 16;  // RefineF strides stage 0 on grids of at most this many tones

// The refine's decimated baseband (Neon's Q1.1): the band mixed down once around tone floor(m / 2) at the lock's CFO,
// a Blackman windowed-sinc low-pass, every D-th sample kept. D divides T, T/16 and T/64, so every placement starts on
// the decimated grid; its rows are T' = T / D points, a tone k on bin k - floor(m / 2). A row's energies: the residual
// CFO removed (a table per CFO), a T'-point DFT (radix-2 when T' is a power of two, direct otherwise), scaled by D^2
// to the full-rate energies' size. The signal is built lazily, as rows need it.
struct RefineDecim {
    int D = 1, Tp = 0, H = 0, K = 0, m = 0, ci = 0;
    double fmix = 0, cfo0 = 0, cfrac = 0;
    std::int64_t y0 = 0;
    ext_vector<cf> y;
    std::vector<cf> hm;  // complex taps: h[l] e^{-i w (l - H)}, w the mix frequency
    bool pow2 = false;
    std::vector<cf> tw;   // pow2: e^{-2 pi i k / T'}, k < T'/2
    std::vector<int> rev;
    std::vector<cf> dft;  // direct: [k * T' + n] = e^{-2 pi i b_k n / T'}
    std::vector<std::pair<double, std::vector<cf>>> res;  // residual-CFO tables by CFO
    std::vector<cf> z;

    static int pick_d(const solo::cpm::Grid& g) {
        const int a = std::max(1, g.T / 16), b = std::max(1, g.T / 64);
        int d = std::gcd(std::gcd(g.T, a), b);
        // keep the band (tones, +-35 Hz reach, the DFT's main lobes) well inside the decimated Nyquist
        while (d > 1 && FS / d / 2.0 < (g.m / 2.0 + 2.0) * g.rate + 100.0) --d;
        while (d > 1 && (g.T % d || a % d || b % d)) --d;
        return d;
    }

    RefineDecim(const solo::cpm::Grid& g, std::int64_t s0, double cfo) : m(g.m), cfo0(cfo) {
        D = pick_d(g);
        Tp = g.T / D;
        K = g.m / 2;
        fmix = g.f0 + K * g.rate + cfo;
        H = D >= 5 ? 20 : 7;  // 41 or 15 taps: >55 dB down from the first alias of the band
        const int a = std::max(1, g.T / 16), b = std::max(1, g.T / 64);
        y0 = s0 - 2 * (a + b) - 4 * D;  // s0 - y0 a multiple of D: a, b are
        const double fc = FS / (2.0 * D);  // the decimated Nyquist
        // Output q stands for the time y0 + q D + (D - 1) / 2, so a row's T' outputs are centred where its T full-rate
        // samples are (a + (T - 1) / 2); centred at y0 + q D instead, the refine chose one decimated sample late.
        ci = (D - 1) / 2;
        cfrac = (D - 1) / 2.0 - ci;
        const int nt = 2 * H + 2;  // taps l = -H .. H + 1 around y0 + q D + ci, at tau = l - cfrac
        std::vector<double> h(static_cast<std::size_t>(nt));
        double sum = 0;
        for (int l = -H; l <= H + 1; ++l) {
            const double t = l - cfrac;
            const double sinc = std::abs(t) < 1e-12 ? 2 * fc / FS : std::sin(2 * PI * fc / FS * t) / (PI * t);
            const double u = t / (H + 1.5);  // the Blackman window over (-H - 1.5, H + 1.5)
            const double wn = std::abs(u) >= 1 ? 0.0 : 0.42 + 0.5 * std::cos(PI * u) + 0.08 * std::cos(2 * PI * u);
            h[static_cast<std::size_t>(l + H)] = sinc * wn, sum += sinc * wn;
        }
        const double w = 2 * PI * fmix / FS;
        hm.resize(h.size());
        for (int l = -H; l <= H + 1; ++l) {
            const double t = l - cfrac;
            hm[static_cast<std::size_t>(l + H)] =
                cf(static_cast<float>(h[static_cast<std::size_t>(l + H)] / sum * std::cos(-w * t)),
                   static_cast<float>(h[static_cast<std::size_t>(l + H)] / sum * std::sin(-w * t)));
        }
        pow2 = (Tp & (Tp - 1)) == 0;
        if (pow2) {
            tw.resize(static_cast<std::size_t>(Tp / 2));
            for (int k = 0; k < Tp / 2; ++k)
                tw[static_cast<std::size_t>(k)] = cf(static_cast<float>(std::cos(-2 * PI * k / Tp)), static_cast<float>(std::sin(-2 * PI * k / Tp)));
            int bits = 0;
            while ((1 << bits) < Tp) ++bits;
            rev.resize(static_cast<std::size_t>(Tp));
            for (int i = 0; i < Tp; ++i) {
                int r = 0;
                for (int bb = 0; bb < bits; ++bb) r |= ((i >> bb) & 1) << (bits - 1 - bb);
                rev[static_cast<std::size_t>(i)] = r;
            }
        } else {
            dft.resize(static_cast<std::size_t>(m * Tp));
            for (int k = 0; k < m; ++k)
                for (int n = 0; n < Tp; ++n) {
                    const double ang = -2 * PI * static_cast<double>((k - K) * n) / Tp;
                    dft[static_cast<std::size_t>(k * Tp + n)] = cf(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
                }
        }
        z.resize(static_cast<std::size_t>(Tp));
    }

    // y up to index `upto` (exclusive), from x (zero outside it)
    void ensure(std::span<const float> x, std::size_t upto) {
        if (y.size() >= upto) return;
        const std::size_t first = y.size();
        y.resize(upto);
        const std::int64_t len = static_cast<std::int64_t>(x.size());
        const double w = 2 * PI * fmix / FS;
        // the mix's phase at each output's centre: e^{-i w n}, a rotator seeded in double, renormalised
        const std::int64_t n0 = y0 + static_cast<std::int64_t>(first) * D;
        const double ph0 = std::remainder(-w * (static_cast<double>(n0 + ci) + cfrac), 2 * PI);
        cf rot(static_cast<float>(std::cos(ph0)), static_cast<float>(std::sin(ph0)));
        const cf step(static_cast<float>(std::cos(-w * D)), static_cast<float>(std::sin(-w * D)));
        for (std::size_t q = first; q < upto; ++q) {
            const std::int64_t nc = y0 + static_cast<std::int64_t>(q) * D + ci;
            float ar = 0, ai = 0;
            for (int l = -H; l <= H + 1; ++l) {
                const std::int64_t n = nc + l;
                if (n < 0 || n >= len) continue;
                const float v = x[static_cast<std::size_t>(n)];
                const cf& c = hm[static_cast<std::size_t>(l + H)];
                ar += v * c.real(), ai += v * c.imag();
            }
            y[q] = cf(ar, ai) * rot;
            rot *= step;
            if (((q - first) & 63) == 63) rot /= std::abs(rot);
        }
    }

    const std::vector<cf>& residual(double cfo) {
        for (const auto& [c, t] : res)
            if (c == cfo) return t;
        std::vector<cf> t(static_cast<std::size_t>(Tp));
        const double dw = -2 * PI * (cfo - cfo0) * D / FS;
        for (int n = 0; n < Tp; ++n) t[static_cast<std::size_t>(n)] = cf(static_cast<float>(std::cos(dw * n)), static_cast<float>(std::sin(dw * n)));
        res.emplace_back(cfo, std::move(t));
        return res.back().second;
    }

    Grid2<float> energies(std::span<const float> x, std::int64_t start, int rows, double cfo) {
        Grid2<float> E(static_cast<std::size_t>(rows), static_cast<std::size_t>(m));
        const std::int64_t p0 = (start - y0) / D;
        ensure(x, static_cast<std::size_t>(p0 + static_cast<std::int64_t>(rows) * Tp));
        const auto& rt = residual(cfo);
        const float scale = static_cast<float>(D) * static_cast<float>(D);
        for (int r = 0; r < rows; ++r) {
            const cf* yr = y.data() + p0 + static_cast<std::int64_t>(r) * Tp;
            float* e = E[static_cast<std::size_t>(r)];
            if (pow2) {
                for (int n = 0; n < Tp; ++n) z[static_cast<std::size_t>(rev[static_cast<std::size_t>(n)])] = yr[n] * rt[static_cast<std::size_t>(n)];
                for (int len = 2; len <= Tp; len <<= 1) {
                    const int half = len / 2, st = Tp / len;
                    for (int s0 = 0; s0 < Tp; s0 += len)
                        for (int k = 0; k < half; ++k) {
                            const cf wv = tw[static_cast<std::size_t>(k * st)];
                            const cf a = z[static_cast<std::size_t>(s0 + k)], b = z[static_cast<std::size_t>(s0 + k + half)] * wv;
                            z[static_cast<std::size_t>(s0 + k)] = a + b;
                            z[static_cast<std::size_t>(s0 + k + half)] = a - b;
                        }
                }
                for (int k = 0; k < m; ++k) e[k] = std::norm(z[static_cast<std::size_t>(((k - K) % Tp + Tp) % Tp)]) * scale;
            } else {
                for (int n = 0; n < Tp; ++n) z[static_cast<std::size_t>(n)] = yr[n] * rt[static_cast<std::size_t>(n)];
                for (int k = 0; k < m; ++k) {
                    const cf* d = dft.data() + static_cast<std::size_t>(k * Tp);
                    float ar = 0, ai = 0;
                    for (int n = 0; n < Tp; ++n) {
                        const cf zz = z[static_cast<std::size_t>(n)], dd = d[n];
                        ar += zz.real() * dd.real() - zz.imag() * dd.imag();
                        ai += zz.real() * dd.imag() + zz.imag() * dd.real();
                    }
                    e[k] = (ar * ar + ai * ai) * scale;
                }
            }
        }
        return E;
    }
};

Grid2<float> RefineF::rows_energies(std::span<const float> x, std::int64_t start, int rows, double cfo) {
    if (dec_) return dec_->energies(x, start, rows, cfo);
    return energies_f(g_, x, start, rows, cfo);
}

RefineF::RefineF(const solo::cpm::Grid& g, const solo::cpm::Spec& spec, int n_data, bool dup, std::int64_t s0,
                 double cfo)
    : g_(g), s0_(s0), bs_(s0), cfo0_(cfo), bc_(cfo) {
    namespace cpm = solo::cpm;
    const auto L = cpm::layout(g, cpm::stream_symbols(g, n_data, dup));
    const auto h = cpm::header_symbols(g, cpm::header_value(spec.index, n_data, dup));
    n_ = std::min(L.n, solo::tables::CPM.refine_symbols);
    known_.assign(static_cast<std::size_t>(n_), -1);
    for (std::size_t i = 0; i < L.sync_rows.size(); ++i)
        if (L.sync_rows[i] < n_) known_[static_cast<std::size_t>(L.sync_rows[i])] = L.sync_tones[i];
    for (const auto& rows : L.hdr_rows)
        for (std::size_t i = 0; i < rows.size(); ++i)
            if (rows[i] < n_) known_[static_cast<std::size_t>(rows[i])] = h[i];
    for (int r = 0; r < n_; ++r) {
        rows_all_.push_back(r);
        // stage 0's rows (Neon's Q1.4): every third, and every known sync and header row, across the whole span
        if (r % 3 == 0 || known_[static_cast<std::size_t>(r)] >= 0) rows_s0_.push_back(r);
    }
    const std::int64_t N = static_cast<std::int64_t>(n_) * g.T;
    need_ = s0 + N + 2 * std::max(1, g.T / 16) + 2 * std::max(1, g.T / 64) + 1;  // native Stream's refine_need_
    if (refine_decimate && RefineDecim::pick_d(g) > 1) {
        dec_ = std::make_shared<RefineDecim>(g, s0, cfo);
        need_ += dec_->H + 2 + dec_->Tp * dec_->D;  // the low-pass's half length, and a row of slack at the end
    }
}

void RefineF::begin_stage() {
    st_ = stage_ == 0 ? std::max(1, g_.T / 16) : std::max(1, g_.T / 64);
    sf_ = stage_ == 0 ? g_.rate / 16 : g_.rate / 64;
    s_ = bs_;
    f_ = bc_;
    rpos_ = 0;
    acc_ = 0;
    order_.clear();
    oi_ = 0;
    phase_ = 0;
    for (auto& r : ev_) std::fill(std::begin(r), std::end(r), false);
    if (refine_separable)
        for (int a = 0; a < 5; ++a) order_.push_back({a, 2});  // the timing line at the centre CFO
    else
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b) order_.push_back({a, b});  // native's full 5 x 5, row-major
}

bool RefineF::step(std::span<const float> x, int max_rows) {
    if (done_) return true;
    if (!have_tg_) {
        // the metric's weight at the lock's placement (refine's E0): tone_metric(E0).sum() / E0.sum() is the scale
        // where it is flat, so the scale itself. E0's rows a budget a step (all n_ at once made one long step: 164 ms
        // on the S3), then the gain in a step of its own.
        if (e0_rows_ < n_) {
            if (E0_.rows == 0) E0_ = Grid2<float>(static_cast<std::size_t>(n_), static_cast<std::size_t>(g_.m));
            const int r1 = std::min(n_, e0_rows_ + max_rows);
            const auto E = rows_energies(x, s0_ + static_cast<std::int64_t>(e0_rows_) * g_.T, r1 - e0_rows_, cfo0_);
            for (int r = e0_rows_; r < r1; ++r)
                std::copy_n(E[static_cast<std::size_t>(r - e0_rows_)], g_.m, E0_[static_cast<std::size_t>(r)]);
            e0_rows_ = r1;
            return false;
        }
        double tot = 0;
        for (float v : E0_.data) tot += v;
        if (tot > 0) tg_ = tone_gain_f(E0_);
        E0_ = Grid2<float>();
        have_tg_ = true;
        begin_stage();
        return false;  // that was this step's work
    }
    int budget = max_rows;
    // the stride only where it was checked (Neon's sweep: fsk16r25; bench_cpmf: fsk8r50, fsk16r25): on c32r62 (32 tones)
    // it lost every burst in bench_engine's sessions (2026-11-28)
    const bool stride = refine_stride && g_.m <= STRIDE_MAX_TONES;
    const std::vector<int>& R = stage_ == 0 && stride ? rows_s0_ : rows_all_;
    while (budget > 0) {
        if (oi_ == order_.size() && !extend_order()) {
            double top = -INFINITY;  // the first best, row-major, over the placements scored (as native's argmax)
            for (int a = 0; a < 5; ++a)
                for (int b = 0; b < 5; ++b)
                    if (ev_[a][b] && v_[a][b] > top) top = v_[a][b], bs_ = s_ + (a - 2) * st_, bc_ = f_ + (b - 2) * sf_;
            bv_ = top;
            centre_known_ = true;
            if (++stage_ == 2) {
                done_ = true;
                return true;
            }
            begin_stage();
            return false;
        }
        const auto [i, j] = order_[oi_];
        if (centre_known_ && i == 2 && j == 2) {  // the second stage's centre: the first stage's best, scored
            v_[2][2] = bv_, ev_[2][2] = true, ++oi_;
            continue;
        }
        // the next run of consecutive rows of this stage's row list, within the budget
        std::size_t k1 = rpos_ + 1;
        while (k1 < R.size() && static_cast<int>(k1 - rpos_) < budget && R[k1] == R[k1 - 1] + 1) ++k1;
        const int r0 = R[rpos_], nr = static_cast<int>(k1 - rpos_);
        const std::int64_t start = s_ + (i - 2) * st_ + static_cast<std::int64_t>(r0) * g_.T;
        const auto E = rows_energies(x, start, nr, f_ + (j - 2) * sf_);
        for (int q = 0; q < nr; ++q) {
            const int r = r0 + q;
            const float* e = E[static_cast<std::size_t>(q)];
            const int kn = known_[static_cast<std::size_t>(r)];
            if (kn >= 0) {
                acc_ += tg_.at(e[kn], kn);
                continue;
            }
            float mx = tg_.at(e[0], 0);
            for (int k = 1; k < g_.m; ++k) mx = std::max(mx, tg_.at(e[k], k));
            // log-sum-exp in float with the fast exp (libm expf and the emulated double log were most of a
            // refine row's cost on the S3 after its DFT; Neon, local-evidence/esp32-consult, Q1.2)
            float sm = 0.0f;
            for (int k = 0; k < g_.m; ++k) sm += fm::exp_nonpos(tg_.at(e[k], k) - mx);
            acc_ += static_cast<double>(mx + std::log(sm));
        }
        budget -= nr;
        rpos_ = k1;
        if (rpos_ < R.size()) return false;
        v_[i][j] = acc_, ev_[i][j] = true;
        acc_ = 0, rpos_ = 0, ++oi_;
    }
    return false;
}

// The next placements of a separable stage (Neon's Q1.3): after the timing line at the centre CFO, the CFO line at
// its best timing, then the four diagonal neighbours of the best so far; false when the stage has no more.
bool RefineF::extend_order() {
    if (!refine_separable || phase_ >= 2) return false;
    auto first_best = [&](auto&& cells) {
        double top = -INFINITY;
        std::pair<int, int> at{2, 2};
        for (auto [a, b] : cells)
            if (ev_[a][b] && v_[a][b] > top) top = v_[a][b], at = {a, b};
        return at;
    };
    if (phase_ == 0) {
        std::vector<std::pair<int, int>> col;
        for (int a = 0; a < 5; ++a) col.push_back({a, 2});
        best_i_ = first_best(col).first;
        for (int b = 0; b < 5; ++b)
            if (!ev_[best_i_][b]) order_.push_back({best_i_, b});
    } else {
        std::vector<std::pair<int, int>> row;
        for (int b = 0; b < 5; ++b) row.push_back({best_i_, b});
        const int bj = first_best(row).second;
        for (int da : {-1, 1})
            for (int db : {-1, 1}) {
                const int a = best_i_ + da, b = bj + db;
                if (a >= 0 && a < 5 && b >= 0 && b < 5 && !ev_[a][b]) order_.push_back({a, b});
            }
    }
    ++phase_;
    return oi_ < order_.size() || extend_order();
}

std::pair<std::int64_t, double> refine_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t s0, double cfo,
                                         const solo::cpm::Spec& spec, int n_data, bool dup) {
    RefineF r(g, spec, n_data, dup, s0, cfo);
    while (!r.step(x, 1 << 30)) {}
    return r.result();
}

namespace {

double logaddexp_d(double x, double y) {  // numpy's npy_logaddexp, as cpm.cpp's
    if (x == y) return x + std::numbers::ln2;
    const double d = x - y;
    if (d > 0) return x + std::log1p(std::exp(-d));
    if (d <= 0) return y + std::log1p(std::exp(d));
    return d;
}

std::vector<int> gray_of(int m) {
    std::vector<int> g(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) g[static_cast<std::size_t>(i)] = i ^ (i >> 1);
    return g;
}

// cpm.cpp's coh_metric (float): a channel estimate per row from its +-W neighbours' known or decided tones (P),
// after a timing ramp (delta, on a 401-point grid) and a phase step (nu) per row are taken out.
Grid2<float> coh_metric_f(const Grid2<cf>& Z0, const Grid2<float>& P, int W, double n0) {
    const std::size_t n = Z0.rows, m = Z0.cols;
    Grid2<float> out(n, m);
    if (!n) return out;
    std::vector<int> t(n);
    std::vector<float> c(n);
    std::vector<cf> a(n);
    for (std::size_t r = 0; r < n; ++r) {
        t[r] = static_cast<int>(std::max_element(P[r], P[r] + m) - P[r]);
        c[r] = P[r][t[r]];
        a[r] = Z0[r][t[r]];
    }
    std::vector<std::complex<double>> qd(2 * m - 1);
    std::vector<char> seen(2 * m - 1, 0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const std::size_t j = static_cast<std::size_t>(t[i + 1] - t[i] + static_cast<int>(m) - 1);
        qd[j] += std::complex<double>(a[i + 1] * std::conj(a[i]) * (c[i + 1] * c[i]));
        seen[j] = 1;
    }
    std::vector<int> dv;
    std::vector<std::complex<double>> q;
    for (std::size_t j = 0; j < qd.size(); ++j)
        if (seen[j]) dv.push_back(static_cast<int>(j) - static_cast<int>(m) + 1), q.push_back(qd[j]);
    double delta = 0.0, best = -1.0;
    const std::size_t nq = q.size();
    std::vector<cf> cur(nq), stp(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        const float sgn = (dv[i] & 1) ? -1.0f : 1.0f;
        cur[i] = cf(static_cast<float>(q[i].real()) * sgn, static_cast<float>(q[i].imag()) * sgn);
        const double dth = (2 * PI) * (static_cast<double>(dv[i]) / 400.0);
        stp[i] = cf(static_cast<float>(std::cos(dth)), static_cast<float>(std::sin(dth)));
    }
    for (int k = 0; k < 401; ++k) {
        cf s(0.0f, 0.0f);
        for (std::size_t i = 0; i < nq; ++i) {
            s += cur[i];
            cur[i] *= stp[i];
        }
        const double v = std::norm(std::complex<double>(s));
        if (v > best) best = v, delta = (k == 400) ? 0.5 : (k * (1.0 / 400) - 0.5);
    }
    std::complex<double> sum = 0.0;
    for (std::size_t i = 0; i < nq; ++i) sum += q[i] * std::polar(1.0, (2 * PI) * delta * static_cast<double>(dv[i]));
    const double nu = std::arg(sum);
    std::vector<cf> rot_k(m);
    for (std::size_t k = 0; k < m; ++k) {
        const double tk = (2 * PI) * delta * static_cast<double>(k);
        rot_k[k] = cf(static_cast<float>(std::cos(tk)), static_cast<float>(std::sin(tk)));
    }
    Grid2<cf> Z(n, m);
    for (std::size_t r = 0; r < n; ++r) {
        const double tr = std::remainder(-nu * static_cast<double>(r), 2 * PI);
        const cf rot(static_cast<float>(std::cos(tr)), static_cast<float>(std::sin(tr)));
        for (std::size_t k = 0; k < m; ++k) Z[r][k] = Z0[r][k] * (rot_k[k] * rot);
    }
    for (std::size_t r = 0; r < n; ++r) {
        cf v(0.0f, 0.0f);
        for (std::size_t k = 0; k < m; ++k) v += P[r][k] * Z[r][k];
        a[r] = v;
    }
    std::vector<cf> h(n);
    for (std::size_t i = 0; i < n; ++i) {
        cf v(0.0f, 0.0f);
        int cnt = 0;
        const std::size_t lo = i >= static_cast<std::size_t>(W) ? i - static_cast<std::size_t>(W) : 0, hi = std::min(n, i + static_cast<std::size_t>(W) + 1);
        for (std::size_t j = lo; j < hi; ++j)
            if (j != i) v += a[j], ++cnt;
        h[i] = v / static_cast<float>(std::max(cnt, 1));
    }
    Grid2<float> E(n, m);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t k = 0; k < m; ++k) E[r][k] = std::norm(Z[r][k]);
    const auto nb = tone_floors(E, n0);
    double res_sum = 0;
    if (!nb.empty()) {
        for (std::size_t r = 0; r < n; ++r) {
            double row = 0;
            for (std::size_t k = 0; k < m; ++k) row += P[r][k] * (std::norm(Z[r][k] - h[r]) - nb[k]);
            res_sum += row;
        }
        const double s2 = std::max(res_sum / static_cast<double>(n), n0 * 1e-3);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t k = 0; k < m; ++k)
                out[r][k] = static_cast<float>(E[r][k] / nb[k] - std::norm(Z[r][k] - h[r]) / (nb[k] + s2) - std::log1p(s2 / nb[k]));
        return out;
    }
    for (std::size_t r = 0; r < n; ++r) {
        double row = 0;
        for (std::size_t k = 0; k < m; ++k) row += P[r][k] * std::norm(Z[r][k] - h[r]);
        res_sum += row;
    }
    const double var = std::max(res_sum / static_cast<double>(n), n0 * (1 + 1e-3));
    const float inv_n0 = static_cast<float>(1.0 / n0), inv_var = static_cast<float>(1.0 / var);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t k = 0; k < m; ++k) out[r][k] = std::norm(Z[r][k]) * inv_n0 - std::norm(Z[r][k] - h[r]) * inv_var;
    return out;
}

// cpm.cpp's bit_llrs on a metric (scale 1), clamped as dd_soft's control slots
std::vector<float> ctl_bit_llrs(const solo::cpm::Grid& g, const Grid2<float>& M) {
    const auto gr = gray_of(g.m);
    std::vector<int> label(static_cast<std::size_t>(g.m));
    for (int i = 0; i < g.m; ++i) label[static_cast<std::size_t>(gr[static_cast<std::size_t>(i)])] = i;
    std::vector<float> out(M.rows * static_cast<std::size_t>(g.bits));
    for (std::size_t r = 0; r < M.rows; ++r)
        for (int b = 0; b < g.bits; ++b) {
            double l[2] = {-INFINITY, -INFINITY};
            bool any[2] = {false, false};
            for (int t = 0; t < g.m; ++t) {
                const int bit = (label[static_cast<std::size_t>(t)] >> (g.bits - 1 - b)) & 1;
                const double v = M[r][t];
                l[bit] = any[bit] ? logaddexp_d(l[bit], v) : v;
                any[bit] = true;
            }
            out[r * static_cast<std::size_t>(g.bits) + static_cast<std::size_t>(b)] = static_cast<float>(std::clamp(l[0] - l[1], -30.0, 30.0));
        }
    return out;
}

}  // namespace

ReceiveF::ReceiveF(const solo::cpm::Grid& g, const solo::cpm::Lock& lock)
    : g_(g), lock_(lock), refine_(g, *lock.spec, lock.n_data, lock.dup, lock.start, lock.cfo) {
    n_rows_ = solo::cpm::layout(g, solo::cpm::stream_symbols(g, lock.n_data, lock.dup)).n;
    E_ = Grid2<float>(static_cast<std::size_t>(n_rows_), static_cast<std::size_t>(g.m));
    Z_ = Grid2<cf>(static_cast<std::size_t>(n_rows_), static_cast<std::size_t>(g.m));
}

bool ReceiveF::step(std::span<const float> x, int max_rows) {
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    if (!refine_.done()) {
        if (len < refine_.need()) return false;
        if (!refine_.step(x, max_rows)) return false;
        at_ = refine_.result();
        return false;  // the refine's last rows were this call's work
    }
    // the rows whose samples are in (a row reaching past the burst's end reads what is there, as native at finish)
    int budget = max_rows;
    while (next_row_ < n_rows_ && budget > 0) {
        const std::int64_t row_end = at_.first + static_cast<std::int64_t>(next_row_ + 1) * g_.T;
        const std::int64_t avail = (len - at_.first) / g_.T;  // whole rows in x from the refined start
        if (row_end > len && len < lock_.end) break;  // wait for its samples (once the burst is in, take what there is)
        const int r1 = std::min({n_rows_, next_row_ + budget, std::max(next_row_ + 1, static_cast<int>(avail))});
        const std::int64_t s = at_.first + static_cast<std::int64_t>(next_row_) * g_.T;
        const auto Zr = bins_f(g_, x, s, r1 - next_row_, at_.second);
        for (int r = 0; r < r1 - next_row_; ++r)
            for (int k = 0; k < g_.m; ++k) {
                const cf z = Zr[static_cast<std::size_t>(r)][k];
                Z_[static_cast<std::size_t>(next_row_ + r)][k] = z;
                E_[static_cast<std::size_t>(next_row_ + r)][k] = z.real() * z.real() + z.imag() * z.imag();
            }
        budget -= r1 - next_row_;
        next_row_ = r1;
    }
    return next_row_ >= n_rows_ && len >= lock_.end;
}

ReceivedF ReceiveF::finish() const {
    ReceivedF r = finish_head();
    for (int k = 0; k < r.n_cw; ++k) finish_slot(r, k);
    return r;
}

ReceivedF ReceiveF::finish_head() const {
    namespace cpm = solo::cpm;
    const auto L = cpm::layout(g_, cpm::stream_symbols(g_, lock_.n_data, lock_.dup));
    ReceivedF r;
    r.spec = lock_.spec;
    r.dup = lock_.dup;
    r.n_ctl_slots = 1 + lock_.dup;
    r.n_cw = r.n_ctl_slots + lock_.n_data;
    r.cfo = lock_.cfo;
    r.start = lock_.start;
    r.refined_start = at_.first;
    r.refined_cfo = at_.second;
    r.E = Grid2<float>(L.data_rows.size(), static_cast<std::size_t>(g_.m));
    for (std::size_t i = 0; i < L.data_rows.size(); ++i)
        std::copy_n(E_[static_cast<std::size_t>(L.data_rows[i])], g_.m, r.E[i]);
    return r;
}

// Slot k's soft values, appended to r.soft (slots in order: r.soft.size() == k).
void ReceiveF::finish_slot(ReceivedF& r, int k) const {
    namespace cpm = solo::cpm;
    const auto L = cpm::layout(g_, cpm::stream_symbols(g_, lock_.n_data, lock_.dup));
    const auto gr = gray_of(g_.m);
    const auto rows = cpm::slot_rows(g_, lock_.n_data, lock_.dup);
    const auto h = cpm::header_symbols(g_, cpm::header_value(lock_.spec->index, lock_.n_data, lock_.dup));
    auto slot_len = [&](int kk) {
        return kk < r.n_ctl_slots ? static_cast<std::size_t>(cpm::ctl(g_).n_sym)
                                  : static_cast<std::size_t>(solo::tables::CPM.data_n / g_.bits);
    };
    std::size_t i = 0;
    for (int kk = 0; kk < k; ++kk) i += slot_len(kk);
    {
        const std::size_t n = slot_len(k);
        if (k >= r.n_ctl_slots) {  // soft's data slots: symbol_ll on the slot's own tone gain
            Grid2<float> part(n, static_cast<std::size_t>(g_.m));
            std::copy_n(r.E[i], n * static_cast<std::size_t>(g_.m), part.data.data());
            const auto tg = tone_gain_f(part);
            std::vector<float> v(n * static_cast<std::size_t>(g_.m));
            for (std::size_t rr = 0; rr < n; ++rr)
                for (int t = 0; t < g_.m; ++t) {
                    const int tone = gr[static_cast<std::size_t>(t)];
                    v[rr * static_cast<std::size_t>(g_.m) + static_cast<std::size_t>(t)] = tg.at(part[rr][tone], tone);
                }
            r.soft.push_back(std::move(v));
        } else {  // dd_metric (no posteriors) and dd_soft's control-slot bit LLRs
            const auto& sr = rows[static_cast<std::size_t>(k)];
            const int a = std::max(0, sr.front() - cpm::COH_W), b = std::min(L.n, sr.back() + 1 + cpm::COH_W);
            Grid2<cf> Z(static_cast<std::size_t>(b - a), static_cast<std::size_t>(g_.m));
            std::copy(Z_[static_cast<std::size_t>(a)], Z_[static_cast<std::size_t>(b - 1)] + g_.m, Z.data.begin());
            Grid2<float> Ew(Z.rows, Z.cols);
            for (std::size_t q = 0; q < Z.data.size(); ++q) Ew.data[q] = std::norm(Z.data[q]);
            const auto tg = tone_gain_f(Ew);
            Grid2<float> P(Ew.rows, Ew.cols);
            for (std::size_t q = 0; q < Ew.rows; ++q) {
                float mx = -INFINITY;
                for (int t = 0; t < g_.m; ++t) mx = std::max(mx, tg.at(Ew[q][t], t));
                double sum = 0;
                for (int t = 0; t < g_.m; ++t) sum += P[q][t] = std::exp(tg.at(Ew[q][t], t) - mx);
                for (int t = 0; t < g_.m; ++t) P[q][t] = static_cast<float>(P[q][t] / sum);
            }
            auto known = [&](int row, int tone) {
                if (row < a || row >= b) return;
                std::fill(P[static_cast<std::size_t>(row - a)], P[static_cast<std::size_t>(row - a)] + g_.m, 0.0f);
                P[static_cast<std::size_t>(row - a)][tone] = 1.0f;
            };
            for (std::size_t q = 0; q < L.sync_rows.size(); ++q) known(L.sync_rows[q], L.sync_tones[q]);
            for (const auto& hr : L.hdr_rows)
                for (std::size_t q = 0; q < hr.size(); ++q) known(hr[q], h[q]);
            const double n0 = std::max(median_rest(Ew) / std::numbers::ln2, 1e-30);  // noise_n0
            const auto M = coh_metric_f(Z, P, cpm::COH_W, n0);
            Grid2<float> Ms(sr.size(), static_cast<std::size_t>(g_.m));
            for (std::size_t q = 0; q < sr.size(); ++q) std::copy_n(M[static_cast<std::size_t>(sr[q] - a)], g_.m, Ms[q]);
            r.soft.push_back(ctl_bit_llrs(g_, Ms));
        }
    }
}

namespace {

// cpm.cpp's spread (cpm.spread): the Doppler spread from the winning tone's energy over the burst
double spread_f(const solo::cpm::Grid& g, const std::vector<double>& top, double n0, const std::vector<int>& tones) {
    constexpr int LAGS = 8;
    constexpr double NEAR_Z = 2.0, NEAR_S0 = 0.08, NEAR_S1 = 0.16;
    constexpr std::size_t MIN_SYMS = 16;
    constexpr double KEEP = 0.05, MAX_HZ = 12.0, UNMEASURED_HZ = 2.0, EXCESS_MIN = 0.2, SIG = 2.5, EXCESS_FIT = 0.05;
    const std::size_t n = top.size();
    if (n < MIN_SYMS) return UNMEASURED_HZ;
    double m0 = 0;
    for (double v : top) m0 += v;
    m0 /= static_cast<double>(n);
    std::vector<double> t(n), c(LAGS);
    for (std::size_t i = 0; i < n; ++i) t[i] = top[i] - m0;
    for (int k = 1; k <= LAGS; ++k) {
        double acc = 0;
        for (std::size_t i = 0; i + static_cast<std::size_t>(k) < n; ++i) acc += t[i + static_cast<std::size_t>(k)] * t[i];
        c[static_cast<std::size_t>(k - 1)] = acc / static_cast<double>(n - static_cast<std::size_t>(k));
    }
    double v = 0;
    for (double q : t) v += q * q;
    v /= static_cast<double>(n);
    const double s = std::max(m0 - n0, 1e-12);
    const double excess = (v - (2 * n0 * s + n0 * n0)) / (s * s);
    int m = 0;
    while (excess >= EXCESS_FIT && c[0] > SIG / std::sqrt(static_cast<double>(n)) * v && m < LAGS && c[static_cast<std::size_t>(m)] > KEEP * c[0]) ++m;
    if (m < 2) {
        if (excess < EXCESS_MIN) return 0.0;
        double num = 0.0;
        std::size_t pairs = 0;
        const auto lag0 = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(NEAR_S0 * g.rate - 1e-9)));
        const auto lag1 = static_cast<std::size_t>(std::floor(NEAR_S1 * g.rate + 1e-9));
        for (std::size_t lag = lag0; lag <= lag1 && lag < n; ++lag)
            for (std::size_t i = 0; i + lag < n; ++i)
                if (std::abs(tones[i + lag] - tones[i]) <= 1) num += t[i + lag] * t[i], ++pairs;
        const double np_ = static_cast<double>(pairs);
        return pairs > 0 && v > 0 && num / np_ / v * std::sqrt(np_) > NEAR_Z ? UNMEASURED_HZ : MAX_HZ;
    }
    std::vector<double> x(static_cast<std::size_t>(m)), y(static_cast<std::size_t>(m));
    double mx = 0, my = 0;
    for (int i = 0; i < m; ++i) {
        x[static_cast<std::size_t>(i)] = static_cast<double>((i + 1) * (i + 1));
        y[static_cast<std::size_t>(i)] = std::log(c[static_cast<std::size_t>(i)]);
        mx += x[static_cast<std::size_t>(i)], my += y[static_cast<std::size_t>(i)];
    }
    mx /= m, my /= m;
    double sxy = 0, sxx = 0;
    for (int i = 0; i < m; ++i) {
        sxy += (x[static_cast<std::size_t>(i)] - mx) * (y[static_cast<std::size_t>(i)] - my);
        sxx += (x[static_cast<std::size_t>(i)] - mx) * (x[static_cast<std::size_t>(i)] - mx);
    }
    const double b = -sxy / sxx;
    return std::min(std::sqrt(std::max(b, 0.0)) * g.rate / PI, MAX_HZ);
}

}  // namespace

MeasureF measure_f(const solo::cpm::Grid& g, const Grid2<float>& E, int n_sym) {
    std::vector<double> top(E.rows);
    for (std::size_t r = 0; r < E.rows; ++r) top[r] = *std::max_element(E[r], E[r] + E.cols);
    const double n0 = std::max(median_rest(E) / std::numbers::ln2, 1e-300);
    MeasureF out;
    out.snr.resize(top.size());
    double mtop = 0;
    for (std::size_t i = 0; i < top.size(); ++i) out.snr[i] = std::max(top[i] / n0 - 1, 1e-6), mtop += top[i];
    mtop /= static_cast<double>(std::max<std::size_t>(top.size(), 1));
    double es_n0 = std::max(mtop - n0, 1e-12) / n0;
    if (!tone_floors(E, n0).empty()) {  // a carrier: Es/N0 with every tone scaled to the quietest quarter's floor
        std::vector<double> med(E.cols), col(E.rows);
        for (std::size_t k = 0; k < E.cols; ++k) {
            for (std::size_t r = 0; r < E.rows; ++r) col[r] = E[r][k];
            med[k] = median_of(col);
        }
        std::vector<double> sorted = med;
        std::sort(sorted.begin(), sorted.end());
        const double pos = 0.25 * static_cast<double>(sorted.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(pos);
        const double q = lo + 1 < sorted.size() ? sorted[lo] + (pos - static_cast<double>(lo)) * (sorted[lo + 1] - sorted[lo]) : sorted[lo];
        std::vector<double> sc(E.cols);
        double msc = 0;
        for (std::size_t k = 0; k < E.cols; ++k) sc[k] = q / std::max(med[k], q), msc += sc[k];
        msc /= static_cast<double>(E.cols);
        Grid2<float> Ew(E.rows, E.cols);
        for (std::size_t r = 0; r < E.rows; ++r)
            for (std::size_t k = 0; k < E.cols; ++k) Ew[r][k] = static_cast<float>(E[r][k] * sc[k]);
        const double n0w = std::max(median_rest(Ew) / std::numbers::ln2, 1e-300);
        es_n0 = std::max((mean_row_max(Ew) - n0w) / msc, 1e-12) / n0w;
    }
    std::vector<int> tones(E.rows);
    for (std::size_t r = 0; r < E.rows; ++r) {
        std::size_t k = 0;
        for (std::size_t j = 1; j < E.cols; ++j)
            if (E[r][j] > E[r][k]) k = j;
        tones[r] = static_cast<int>(k);
    }
    out.spread_est = spread_f(g, top, n0, tones);
    out.snr_est = 10 * std::log10(es_n0 * g.rate / solo::config::SNR_REF_BW_HZ);
    out.frames = std::max(1.0, static_cast<double>(n_sym * g.T) / solo::config::FRAME_SAMPLES);
    return out;
}

}  // namespace sff
