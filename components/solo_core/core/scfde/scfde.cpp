// data2g/scfde.py: Parameterized Single-Carrier Frequency-Domain Equalization (SC-FDE) PHY.
#include "scfde/scfde.hpp"
#include "scfde/scfde_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "constellation/constellation.hpp"
#include "dsp/dsp.hpp"
#include "dsp/fft.hpp"
#include "util/mat.hpp"
#include "waveform/dsp.hpp"

namespace solo::scfde {

namespace {

using cd = std::complex<double>;
constexpr double PI = std::numbers::pi;
constexpr double FS = static_cast<double>(config::FS);

constexpr std::array<Band, 2> BAND_TABLE = {{
    {"sc2000", 1600.0, 16, 48, 20, 1, {500.0, 2500.0}, "w48", 4, 0.25},
    {"sc500",  400.0,   4, 12, 42, 2, {1200.0, 1800.0}, "n10", 4, 0.25},
}};

constexpr std::array<Spec, 12> SPEC_TABLE = {{
    {"sc2000-qpsk-r1/5",  "sc2000", 0, "w48-qpsk-r1/5",  1.0},
    {"sc2000-qpsk-r1/3",  "sc2000", 1, "w48-qpsk-r1/3",  1.0},
    {"sc2000-qpsk-r1/2",  "sc2000", 2, "w48-qpsk-r1/2",  1.0},
    {"sc2000-qpsk-r2/3",  "sc2000", 3, "w48-qpsk-r2/3",  1.0},
    {"sc2000-16qam-r1/2", "sc2000", 4, "w48-16qam-r1/2", 3.0},
    {"sc2000-16qam-r2/3", "sc2000", 5, "w48-16qam-r2/3", 3.5},
    {"sc2000-64l-r3/4",   "sc2000", 6, "w48-64l-r3/4",   5.5},
    {"sc500-qpsk-r1/5",   "sc500",  0, "n10-qpsk-r1/5",  1.0},
    {"sc500-qpsk-r1/3",   "sc500",  1, "n10-qpsk-r1/3",  1.0},
    {"sc500-qpsk-r1/2",   "sc500",  2, "n10-qpsk-r1/2",  1.0},
    {"sc500-qpsk-r3/4",   "sc500",  3, "n10-qpsk-r3/4",  1.0},
    {"sc500-16qam-r1/2",  "sc500",  4, "n10-16qam-r1/2", 3.0},
}};

void fft_1d(std::span<const cd> in, std::span<cd> out, bool forward) {
    dsp::fft_into(in.data(), out.data(), in.size(), forward);
}

struct BandTables {
    std::vector<cd> uw;
    std::vector<cd> uw_f;
    std::vector<double> h_rrc;
    std::vector<cd> uw_rev;
};

BandTables make_band_tables(const Band& b) {
    BandTables bt;
    bt.uw.resize(static_cast<std::size_t>(b.n_uw));
    for (int k = 0; k < b.n_uw; ++k) {
        const double ang = -PI * static_cast<double>(k * k) / static_cast<double>(b.n_uw);
        bt.uw[static_cast<std::size_t>(k)] = cd(std::cos(ang), std::sin(ang));
    }
    bt.uw_f.resize(static_cast<std::size_t>(b.n_uw));
    fft_1d(bt.uw, bt.uw_f, true);

    const int half = b.rrc_half_syms * b.sps();
    bt.h_rrc.resize(static_cast<std::size_t>(2 * half + 1));
    double sq = 0.0;
    for (int i = -half; i <= half; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(b.sps());
        const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(PI * t) / (PI * t));
        const double num = sinc * std::cos(PI * b.rrc_alpha * t);
        const double den = 1.0 - (2.0 * b.rrc_alpha * t) * (2.0 * b.rrc_alpha * t) + 1e-12;
        const double v = num / den;
        bt.h_rrc[static_cast<std::size_t>(i + half)] = v;
        sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq);
    for (double& v : bt.h_rrc) v *= inv;

    const int D = b.lag_samples();
    bt.uw_rev.assign(static_cast<std::size_t>(D), cd(0.0, 0.0));
    for (int k = 0; k < b.n_uw; ++k) {
        const int idx = k * b.sps();
        bt.uw_rev[static_cast<std::size_t>(D - 1 - idx)] = std::conj(bt.uw[static_cast<std::size_t>(k)]);
    }
    return bt;
}

const BandTables& band_tables(const Band& b) {
    static const BandTables T2000 = make_band_tables(BAND_TABLE[0]);
    static const BandTables T500 = make_band_tables(BAND_TABLE[1]);
    return (b.name == "sc2000") ? T2000 : T500;
}

// Complex signal convolved with real symmetric FIR `h` (mode="same").
std::vector<cd> convolve_same_complex_real(std::span<const cd> x, std::span<const double> h) {
    const std::size_t nx = x.size();
    const std::size_t nh = h.size();
    const std::size_t half = nh / 2;
    std::vector<cd> padded(nx + nh - 1, cd(0.0, 0.0));
    std::copy(x.begin(), x.end(), padded.begin() + static_cast<std::ptrdiff_t>(half));
    std::vector<cd> hc(nh);
    for (std::size_t i = 0; i < nh; ++i) hc[i] = cd(h[i], 0.0);
    return dsp::fftconvolve_valid(padded, hc);
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const std::size_t n = v.size();
    const std::size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if (n % 2 == 1) return v[mid];
    const double hi = v[mid];
    const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

std::vector<cd> baseband_mf(std::span<const double> y, const Band& b, bool clip_qrn) {
    const auto& bt = band_tables(b);
    const std::size_t n = y.size();
    std::vector<cd> z_rx(n);
    const double s2 = std::sqrt(2.0);
    // FC = 1500 Hz at FS = 8000 Hz has exact period 16 samples (-3*pi/8 rad/sample).
    std::array<cd, 16> down_lut{};
    for (std::size_t k = 0; k < 16; ++k) {
        const double ang = -2.0 * PI * FC * static_cast<double>(k) / FS;
        down_lut[k] = cd(std::cos(ang), std::sin(ang)) * s2;
    }
    for (std::size_t i = 0; i < n; ++i) {
        z_rx[i] = y[i] * down_lut[i & 15U];
    }
    auto z_mf = convolve_same_complex_real(z_rx, bt.h_rrc);
    if (clip_qrn && !z_mf.empty()) {
        std::vector<double> mag(z_mf.size());
        for (std::size_t i = 0; i < z_mf.size(); ++i) mag[i] = std::abs(z_mf[i]);
        const double lim = CLIP_MEDIAN_MULT * (median_vec(mag) + 1e-12);
        for (std::size_t i = 0; i < z_mf.size(); ++i) {
            if (mag[i] > lim) z_mf[i] *= (lim / mag[i]);
        }
    }
    return z_mf;
}

std::vector<std::pair<int, double>> pair_offsets(const Band& b, int n_blks) {
    const int step_d = b.n_frame() / b.n_uw;
    std::vector<std::pair<int, double>> out;
    out.reserve(static_cast<std::size_t>(N_PRE_POS + N_PRE_NEG + n_blks + 1));
    for (int k = 0; k < N_PRE_POS - 1; ++k) out.push_back({k, +1.0});
    out.push_back({N_PRE_POS - 1, -1.0});
    out.push_back({N_PRE_POS, +1.0});
    out.push_back({N_PRE_POS + 1, -1.0});
    for (int m = 0; m <= n_blks; ++m) out.push_back({N_PRE_POS + N_PRE_NEG + step_d * m, +1.0});
    return out;
}

struct EqOut {
    Mat<cd> x_hat;
    std::vector<double> mu;
    std::vector<double> var;
    double df_fine = 0.0;
};

EqOut equalize_blocks(std::vector<cd> rx_syms, const Band& b, int n_blks) {
    const auto& bt = band_tables(b);
    const int n_uw = b.n_uw;
    const int n_blk = b.n_blk;
    const int n_tot = b.n_tot();
    const int n_frame = b.n_frame();

    Mat<cd> H_u(static_cast<std::size_t>(n_blks + 1), static_cast<std::size_t>(n_uw));
    std::vector<cd> tmp_uw(static_cast<std::size_t>(n_uw));

    auto compute_Hu = [&](const std::vector<cd>& syms) {
        for (int i = 0; i <= n_blks; ++i) {
            const std::size_t off = static_cast<std::size_t>(i * n_frame + n_uw);
            fft_1d(std::span<const cd>(syms.data() + off, static_cast<std::size_t>(n_uw)), tmp_uw, true);
            for (int k = 0; k < n_uw; ++k) {
                H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
                    tmp_uw[static_cast<std::size_t>(k)] / bt.uw_f[static_cast<std::size_t>(k)];
            }
        }
    };

    compute_Hu(rx_syms);

    std::vector<double> p_bin(static_cast<std::size_t>(n_uw), 0.0);
    for (int i = 0; i <= n_blks; ++i) {
        for (int k = 0; k < n_uw; ++k) p_bin[static_cast<std::size_t>(k)] += std::norm(H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
    }
    for (double& v : p_bin) v /= static_cast<double>(n_blks + 1);

    std::vector<bool> hot_u(static_cast<std::size_t>(n_uw), false);
    if (n_uw >= 8) {
        const double med_p = median_vec(p_bin);
        bool all_hot = true;
        for (int k = 0; k < n_uw; ++k) {
            hot_u[static_cast<std::size_t>(k)] = p_bin[static_cast<std::size_t>(k)] > 6.0 * med_p;
            if (!hot_u[static_cast<std::size_t>(k)]) all_hot = false;
        }
        if (all_hot) std::fill(hot_u.begin(), hot_u.end(), false);
    }

    cd d_fine(0.0, 0.0);
    for (int i = 0; i < n_blks; ++i) {
        for (int k = 0; k < n_uw; ++k) {
            if (!hot_u[static_cast<std::size_t>(k)]) {
                d_fine += H_u[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(k)] *
                          std::conj(H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
            }
        }
    }
    const double df_fine = (std::abs(d_fine) > 0.0)
                               ? (std::arg(d_fine) / (2.0 * PI * (static_cast<double>(n_frame) / b.rate)))
                               : 0.0;

    const double w_fine = -2.0 * PI * df_fine / b.rate;
    const cd d_fine_rot(std::cos(w_fine), std::sin(w_fine));
    cd rot(1.0, 0.0);
    for (std::size_t i = 0; i < rx_syms.size(); ++i) {
        if ((i & 63U) == 0U) {
            const double ang = w_fine * static_cast<double>(i);
            rot = cd(std::cos(ang), std::sin(ang));
        }
        rx_syms[i] *= rot;
        rot *= d_fine_rot;
    }

    compute_Hu(rx_syms);
    for (int k = 0; k < n_uw; ++k) {
        if (hot_u[static_cast<std::size_t>(k)]) {
            const int km = (k + n_uw - 1) % n_uw;
            const int kp = (k + 1) % n_uw;
            for (int i = 0; i <= n_blks; ++i) {
                H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
                    0.5 * (H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(km)] +
                           H_u[static_cast<std::size_t>(i)][static_cast<std::size_t>(kp)]);
            }
        }
    }

    Mat<cd> h_t(static_cast<std::size_t>(n_blks + 1), static_cast<std::size_t>(n_uw));
    for (int i = 0; i <= n_blks; ++i) {
        fft_1d(H_u.row(static_cast<std::size_t>(i)), h_t.row(static_cast<std::size_t>(i)), false);
    }

    std::vector<double> dh_sum(static_cast<std::size_t>(n_blks), 0.0);
    for (int i = 0; i < n_blks; ++i) {
        double s = 0.0;
        for (int k = 0; k < n_uw; ++k) {
            s += std::norm(h_t[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(k)] -
                           h_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
        }
        dh_sum[static_cast<std::size_t>(i)] = s;
    }

    double n0_sym = 1e-4;
    if (n_uw >= 8) {
        std::vector<double> tap_pow(static_cast<std::size_t>(n_uw), 0.0);
        for (int i = 0; i <= n_blks; ++i) {
            for (int k = 0; k < n_uw; ++k) tap_pow[static_cast<std::size_t>(k)] += std::norm(h_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
        }
        for (double& v : tap_pow) v /= static_cast<double>(n_blks + 1);
        std::vector<int> ord(static_cast<std::size_t>(n_uw));
        for (int k = 0; k < n_uw; ++k) ord[static_cast<std::size_t>(k)] = k;
        std::sort(ord.begin(), ord.end(), [&](int a, int c) {
            return tap_pow[static_cast<std::size_t>(a)] < tap_pow[static_cast<std::size_t>(c)];
        });
        const double quiet_mean = (tap_pow[static_cast<std::size_t>(ord[0])] +
                                   tap_pow[static_cast<std::size_t>(ord[1])] +
                                   tap_pow[static_cast<std::size_t>(ord[2])]) / 3.0;
        n0_sym = std::max(quiet_mean * static_cast<double>(n_uw), 1e-4);
        std::vector<bool> keep(static_cast<std::size_t>(n_uw), false);
        for (int k = 0; k < n_uw; ++k) keep[static_cast<std::size_t>(k)] = tap_pow[static_cast<std::size_t>(k)] > 3.0 * quiet_mean;
        keep[static_cast<std::size_t>(ord[static_cast<std::size_t>(n_uw - 1)])] = true;
        keep[static_cast<std::size_t>(ord[static_cast<std::size_t>(n_uw - 2)])] = true;
        for (int i = 0; i <= n_blks; ++i) {
            for (int k = 0; k < n_uw; ++k) {
                if (!keep[static_cast<std::size_t>(k)]) h_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = cd(0.0, 0.0);
            }
        }
    } else {
        n0_sym = std::max(median_vec(dh_sum) * 0.5, 1e-3);
    }

    Mat<cd> Y_f(static_cast<std::size_t>(n_blks), static_cast<std::size_t>(n_tot));
    std::vector<double> pow_f(static_cast<std::size_t>(n_tot), 0.0);
    for (int i = 0; i < n_blks; ++i) {
        const std::size_t off = static_cast<std::size_t>(i * n_frame + 2 * n_uw);
        fft_1d(std::span<const cd>(rx_syms.data() + off, static_cast<std::size_t>(n_tot)),
               Y_f.row(static_cast<std::size_t>(i)), true);
        for (int k = 0; k < n_tot; ++k) pow_f[static_cast<std::size_t>(k)] += std::norm(Y_f[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
    }
    for (double& v : pow_f) v /= (static_cast<double>(n_blks) * static_cast<double>(n_tot));
    const double med_f = median_vec(pow_f);
    std::vector<double> n0_f(static_cast<std::size_t>(n_tot));
    for (int k = 0; k < n_tot; ++k) {
        n0_f[static_cast<std::size_t>(k)] = (pow_f[static_cast<std::size_t>(k)] > 6.0 * med_f) ? pow_f[static_cast<std::size_t>(k)] : n0_sym;
    }

    EqOut out;
    out.x_hat = Mat<cd>(static_cast<std::size_t>(n_blks), static_cast<std::size_t>(n_blk));
    out.mu.resize(static_cast<std::size_t>(n_blks));
    out.var.resize(static_cast<std::size_t>(n_blks));
    out.df_fine = df_fine;

    const int n_causal = std::min(12, n_uw);
    const int n_pre = n_uw - n_causal;
    std::vector<cd> h_fft(static_cast<std::size_t>(n_tot));
    std::vector<cd> H_f(static_cast<std::size_t>(n_tot));
    std::vector<cd> YW(static_cast<std::size_t>(n_tot));
    std::vector<cd> x_time(static_cast<std::size_t>(n_tot));

    for (int i = 0; i < n_blks; ++i) {
        std::fill(h_fft.begin(), h_fft.end(), cd(0.0, 0.0));
        for (int k = 0; k < n_causal; ++k) {
            h_fft[static_cast<std::size_t>(k)] =
                0.5 * (h_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] +
                       h_t[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(k)]);
        }
        for (int k = 0; k < n_pre; ++k) {
            h_fft[static_cast<std::size_t>(n_tot - n_pre + k)] =
                0.5 * (h_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(n_causal + k)] +
                       h_t[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(n_causal + k)]);
        }
        const double dh = dh_sum[static_cast<std::size_t>(i)] / 12.0;
        fft_1d(h_fft, H_f, true);
        double mu_acc = 0.0;
        for (int k = 0; k < n_tot; ++k) {
            const cd hf = H_f[static_cast<std::size_t>(k)];
            const cd W = std::conj(hf) / (std::norm(hf) + n0_f[static_cast<std::size_t>(k)] + dh + 1e-9);
            YW[static_cast<std::size_t>(k)] = Y_f[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] * W;
            mu_acc += (W * hf).real();
        }
        fft_1d(YW, x_time, false);
        for (int k = 0; k < n_blk; ++k) out.x_hat[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = x_time[static_cast<std::size_t>(k)];
        const double mu = std::clamp(mu_acc / static_cast<double>(n_tot), 1e-3, 0.998);
        out.mu[static_cast<std::size_t>(i)] = mu;
        out.var[static_cast<std::size_t>(i)] = std::max(mu * (1.0 - mu), 1e-3);
    }
    return out;
}

struct HeaderDec {
    const Spec* spec = nullptr;
    int n_cw = 1;
    double score = 0.0;
    double margin = 0.0;
    double corr = 0.0;
};

HeaderDec decode_header(const EqOut& eq, const Band& b) {
    const int h = b.hdr_blks;
    const int n_syms = b.hdr_syms_total();
    std::vector<double> llr;
    llr.reserve(static_cast<std::size_t>(n_syms));
    auto push_blk = [&](int blk) {
        const double scale = 2.0 * eq.mu[static_cast<std::size_t>(blk)] / std::max(eq.var[static_cast<std::size_t>(blk)], 1e-3);
        for (int k = 0; k < b.n_blk; ++k) {
            llr.push_back(eq.x_hat[static_cast<std::size_t>(blk)][static_cast<std::size_t>(k)].real() * scale);
        }
    };
    for (int i = 0; i < h; ++i) push_blk(i);
    for (int i = 0; i < h; ++i) push_blk(h + b.blks_per_cw + i);

    double llr_sq = 0.0;
    for (double v : llr) llr_sq += v * v;
    const double denom = std::sqrt(static_cast<double>(n_syms) * std::max(llr_sq, 1e-18));

    const bool is2000 = (b.name == "sc2000");
    const int n_w = is2000 ? tables::HDR_WORDS_SC2000 : tables::HDR_WORDS_SC500;
    const std::int8_t* cb = is2000 ? tables::HDR_CB_SC2000.data() : tables::HDR_CB_SC500.data();

    double best1 = -std::numeric_limits<double>::infinity();
    double best2 = -std::numeric_limits<double>::infinity();
    int best_i = 0;
    for (int w = 0; w < n_w; ++w) {
        double sc = 0.0;
        const std::int8_t* row = cb + static_cast<std::size_t>(w) * static_cast<std::size_t>(n_syms);
        for (int j = 0; j < n_syms; ++j) sc += static_cast<double>(row[j]) * llr[static_cast<std::size_t>(j)];
        if (sc > best1) {
            best2 = best1;
            best1 = sc;
            best_i = w;
        } else if (sc > best2) {
            best2 = sc;
        }
    }
    const auto meta = is2000 ? tables::HDR_META_SC2000[static_cast<std::size_t>(best_i)]
                             : tables::HDR_META_SC500[static_cast<std::size_t>(best_i)];
    return HeaderDec{spec_by_index(b.name, meta[0]), meta[1], best1, best1 - best2, best1 / denom};
}

int sub_per_cw(const Spec& s, const Band& b) {
    const auto* sub = config::submode(s.submode_name);
    const auto* cs = constellation::find(sub->constellation);
    const int n_cap = b.blks_per_cw * b.n_blk;
    const int n_syms_need = sub->coded_bits / cs->m;
    return std::max(1, n_cap / std::max(1, n_syms_need));
}

std::vector<float> demap_cw(const EqOut& eq, int blk_off, const Spec& s, const Band& b) {
    const auto* sub = config::submode(s.submode_name);
    const auto* cs = constellation::find(sub->constellation);
    const int m_bits = cs->m;
    const int n_syms = b.blks_per_cw * b.n_blk;
    const int total_bits = sub_per_cw(s, b) * sub->coded_bits;

    std::vector<cd> y(static_cast<std::size_t>(n_syms));
    std::vector<cd> h(static_cast<std::size_t>(n_syms));
    std::vector<double> var(static_cast<std::size_t>(n_syms));
    for (int r = 0; r < b.blks_per_cw; ++r) {
        const int blk = blk_off + r;
        for (int c = 0; c < b.n_blk; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r * b.n_blk + c);
            y[idx] = eq.x_hat[static_cast<std::size_t>(blk)][static_cast<std::size_t>(c)];
            h[idx] = cd(eq.mu[static_cast<std::size_t>(blk)], 0.0);
            var[idx] = eq.var[static_cast<std::size_t>(blk)];
        }
    }
    const auto llr_int = constellation::llr(y, h, var, *cs);
    // Reverse transpose: llr_int is shaped (n_blk, blks_per_cw, m_bits) in Python
    std::vector<float> llr_out(static_cast<std::size_t>(total_bits));
    int out_pos = 0;
    for (int r = 0; r < b.blks_per_cw && out_pos < total_bits; ++r) {
        for (int c = 0; c < b.n_blk && out_pos < total_bits; ++c) {
            const std::size_t src = static_cast<std::size_t>((c * b.blks_per_cw + r) * m_bits);
            for (int bit = 0; bit < m_bits && out_pos < total_bits; ++bit) {
                llr_out[static_cast<std::size_t>(out_pos++)] = static_cast<float>(llr_int[src + static_cast<std::size_t>(bit)]);
            }
        }
    }
    return llr_out;
}

int estimate_sample_slip(std::span<const cd> z_mf, const Band& b, std::int64_t ptr_ref, std::int64_t ptr_next,
                         double cfo, int max_slip = 4) {
    const auto& bt = band_tables(b);
    const int D = b.lag_samples();
    const int sps = b.sps();
    const int n_uw = b.n_uw;
    const int win = D + 2 * max_slip;
    if (ptr_ref - max_slip < 0 || ptr_next + 2 * D + max_slip > static_cast<std::int64_t>(z_mf.size())) return 0;

    auto corr_mag = [&](std::int64_t ptr) {
        const int len = win + D;
        std::vector<cd> seg(static_cast<std::size_t>(len));
        const double w = -2.0 * PI * cfo / FS;
        const cd d_rot(std::cos(w), std::sin(w));
        cd rot(1.0, 0.0);
        for (int i = 0; i < len; ++i) {
            const std::int64_t idx = ptr - max_slip + i;
            if ((i & 63) == 0) {
                const double ang = w * static_cast<double>(idx);
                rot = cd(std::cos(ang), std::sin(ang));
            }
            seg[static_cast<std::size_t>(i)] = z_mf[static_cast<std::size_t>(idx)] * rot;
            rot *= d_rot;
        }
        const int m = len - D + 1;
        std::vector<double> out(static_cast<std::size_t>(m), 0.0);
        for (int k = 0; k < m; ++k) {
            cd acc(0.0, 0.0);
            for (int j = 0; j < n_uw; ++j) {
                acc += seg[static_cast<std::size_t>(k + j * sps)] * std::conj(bt.uw[static_cast<std::size_t>(j)]);
            }
            out[static_cast<std::size_t>(k)] = std::abs(acc);
        }
        return out;
    };

    const auto mf_ref = corr_mag(ptr_ref);
    const auto mf_nxt = corr_mag(ptr_next);
    const int plen = 2 * max_slip + 1;
    std::vector<double> p_ref(static_cast<std::size_t>(plen));
    std::vector<double> p_nxt(static_cast<std::size_t>(plen));
    for (int i = 0; i < plen; ++i) {
        p_ref[static_cast<std::size_t>(i)] = mf_ref[static_cast<std::size_t>(i)] + mf_ref[static_cast<std::size_t>(D + i)];
        p_nxt[static_cast<std::size_t>(i)] = mf_nxt[static_cast<std::size_t>(i)] + mf_nxt[static_cast<std::size_t>(D + i)];
    }

    int best_lag = 0;
    double best_val = -1.0;
    for (int lag = -max_slip; lag <= max_slip; ++lag) {
        double v = 0.0;
        if (lag >= 0) {
            for (int i = 0; i < plen - lag; ++i) v += p_ref[static_cast<std::size_t>(i)] * p_nxt[static_cast<std::size_t>(i + lag)];
        } else {
            for (int i = 0; i < plen + lag; ++i) v += p_ref[static_cast<std::size_t>(i - lag)] * p_nxt[static_cast<std::size_t>(i)];
        }
        if (v > best_val) {
            best_val = v;
            best_lag = lag;
        }
    }
    return best_lag;
}

std::pair<double, double> summarize_mus(std::vector<double> mus) {
    if (mus.empty()) return {0.0, 0.0};
    double sum = 0.0;
    for (double m : mus) sum += m;
    const double mean_mu = std::clamp(sum / static_cast<double>(mus.size()), 1e-4, 0.999);
    const double mer_db = 10.0 * std::log10(mean_mu / (1.0 - mean_mu));
    const std::size_t q20_idx = mus.size() / 5U;
    std::nth_element(mus.begin(), mus.begin() + static_cast<std::ptrdiff_t>(q20_idx), mus.end());
    const double q20_mu = std::clamp(mus[q20_idx], 1e-4, 0.999);
    const double q20_db = 10.0 * std::log10(q20_mu / (1.0 - q20_mu));
    return {mer_db, std::max(0.0, mer_db - q20_db)};
}

}  // namespace

const Band* band(std::string_view name) {
    for (const auto& b : BAND_TABLE) if (b.name == name) return &b;
    return nullptr;
}

const Spec* spec(std::string_view name) {
    for (const auto& s : SPEC_TABLE) if (s.name == name) return &s;
    return nullptr;
}

const Spec* spec_by_index(std::string_view band_name, int index) {
    for (const auto& s : SPEC_TABLE) if (s.band == band_name && s.index == index) return &s;
    return nullptr;
}

int payload_bytes(const Spec& s) {
    const auto* b = band(s.band);
    const auto* sub = config::submode(s.submode_name);
    return sub_per_cw(s, *b) * codes::payload_bytes(*sub);
}

double burst_seconds(const Spec& s, int n_cw) {
    const auto* b = band(s.band);
    const int n_blks = n_cw * b->blks_per_cw + 2 * b->hdr_blks;
    const int n_syms = (N_PRE_POS + N_PRE_NEG) * b->n_uw + n_blks * b->n_frame() + 2 * b->n_uw;
    return static_cast<double>(n_syms) / b->rate;
}

std::vector<double> modulate_raw(
    const Spec& s,
    const std::vector<std::vector<std::uint8_t>>& payloads,
    std::uint32_t crc_mask) {
    const int n_cw = static_cast<int>(payloads.size());
    if (n_cw < 1 || n_cw > MAX_CW) throw std::invalid_argument("SC-FDE requires 1..8 codewords");

    const auto* b = band(s.band);
    const auto& bt = band_tables(*b);
    const auto* sub = config::submode(s.submode_name);
    const auto& cspec = codes::spec(*sub);
    const auto* cs = constellation::find(sub->constellation);
    const int m_bits = cs->m;
    const int n_cap = b->blks_per_cw * b->n_blk;
    const int n_sub = sub_per_cw(s, *b);
    const int sub_pb = codes::payload_bytes(*sub);

    // Encode each CW (packing n_sub LDPC sub-codewords when the submode fits multiple times in n_cap symbols)
    std::vector<std::vector<cd>> cw_syms(static_cast<std::size_t>(n_cw));
    for (int cw = 0; cw < n_cw; ++cw) {
        std::vector<std::uint8_t> bits_pad(static_cast<std::size_t>(n_cap * m_bits), 0);
        const auto& pl = payloads[static_cast<std::size_t>(cw)];
        std::size_t bit_off = 0;
        for (int si = 0; si < n_sub; ++si) {
            std::vector<std::uint8_t> sub_pl(static_cast<std::size_t>(sub_pb), 0);
            const std::size_t src_off = static_cast<std::size_t>(si * sub_pb);
            if (src_off < pl.size()) {
                const std::size_t copy_n = std::min(static_cast<std::size_t>(sub_pb), pl.size() - src_off);
                std::copy_n(pl.begin() + static_cast<std::ptrdiff_t>(src_off), copy_n, sub_pl.begin());
            }
            const auto coded = codes::encode(cspec, sub_pl, 0, crc_mask, cw * n_sub + si);
            for (std::size_t i = 0; i < coded.size() && bit_off < bits_pad.size(); ++i) {
                bits_pad[bit_off++] = coded[i];
            }
        }

        // Transpose (blks_per_cw, n_blk, m_bits) -> (n_blk, blks_per_cw, m_bits) then reshape to (blks_per_cw, n_blk, m_bits)
        std::vector<std::uint8_t> bits_int(static_cast<std::size_t>(n_cap * m_bits), 0);
        for (int i = 0; i < b->blks_per_cw; ++i) {
            for (int j = 0; j < b->n_blk; ++j) {
                const int flat_out = j * b->blks_per_cw + i;
                for (int bit = 0; bit < m_bits; ++bit) {
                    bits_int[static_cast<std::size_t>(flat_out * m_bits + bit)] =
                        bits_pad[static_cast<std::size_t>((i * b->n_blk + j) * m_bits + bit)];
                }
            }
        }
        cw_syms[static_cast<std::size_t>(cw)] = constellation::modulate(bits_int, *cs);
    }

    // Extract header symbols for (s.index, n_cw)
    const bool is2000 = (b->name == "sc2000");
    const int n_w = is2000 ? tables::HDR_WORDS_SC2000 : tables::HDR_WORDS_SC500;
    const int n_hs = b->hdr_syms_total();
    const std::int8_t* cb = is2000 ? tables::HDR_CB_SC2000.data() : tables::HDR_CB_SC500.data();
    int hdr_row = -1;
    for (int w = 0; w < n_w; ++w) {
        const auto meta = is2000 ? tables::HDR_META_SC2000[static_cast<std::size_t>(w)]
                                 : tables::HDR_META_SC500[static_cast<std::size_t>(w)];
        if (meta[0] == s.index && meta[1] == n_cw) {
            hdr_row = w;
            break;
        }
    }
    if (hdr_row < 0) throw std::runtime_error("SC-FDE header word missing");
    const std::int8_t* hseq = cb + static_cast<std::size_t>(hdr_row) * static_cast<std::size_t>(n_hs);
    const int half_h = b->hdr_blks * b->n_blk;

    // Assemble symbol stream: preamble + [HDR1, CW0, HDR2, CW1..] wrapped in [UW, UW, block] + [UW, UW]
    std::vector<cd> syms;
    const int n_blks_tot = n_cw * b->blks_per_cw + 2 * b->hdr_blks;
    syms.reserve(static_cast<std::size_t>((N_PRE_POS + N_PRE_NEG) * b->n_uw + n_blks_tot * b->n_frame() + 2 * b->n_uw));
    for (int i = 0; i < N_PRE_POS; ++i) syms.insert(syms.end(), bt.uw.begin(), bt.uw.end());
    for (int i = 0; i < N_PRE_NEG; ++i) for (cd u : bt.uw) syms.push_back(-u);

    auto append_block = [&](std::span<const cd> blk) {
        syms.insert(syms.end(), bt.uw.begin(), bt.uw.end());
        syms.insert(syms.end(), bt.uw.begin(), bt.uw.end());
        syms.insert(syms.end(), blk.begin(), blk.end());
    };

    std::vector<cd> hblk(static_cast<std::size_t>(b->n_blk));
    for (int hb = 0; hb < b->hdr_blks; ++hb) {
        for (int k = 0; k < b->n_blk; ++k) hblk[static_cast<std::size_t>(k)] = cd(static_cast<double>(hseq[hb * b->n_blk + k]), 0.0);
        append_block(hblk);
    }
    for (int r = 0; r < b->blks_per_cw; ++r) {
        append_block(std::span<const cd>(cw_syms[0].data() + static_cast<std::size_t>(r * b->n_blk), static_cast<std::size_t>(b->n_blk)));
    }
    for (int hb = 0; hb < b->hdr_blks; ++hb) {
        for (int k = 0; k < b->n_blk; ++k) hblk[static_cast<std::size_t>(k)] = cd(static_cast<double>(hseq[half_h + hb * b->n_blk + k]), 0.0);
        append_block(hblk);
    }
    for (int cw = 1; cw < n_cw; ++cw) {
        for (int r = 0; r < b->blks_per_cw; ++r) {
            append_block(std::span<const cd>(cw_syms[static_cast<std::size_t>(cw)].data() + static_cast<std::size_t>(r * b->n_blk), static_cast<std::size_t>(b->n_blk)));
        }
    }
    syms.insert(syms.end(), bt.uw.begin(), bt.uw.end());
    syms.insert(syms.end(), bt.uw.begin(), bt.uw.end());

    const int sps = b->sps();
    std::vector<cd> up(syms.size() * static_cast<std::size_t>(sps), cd(0.0, 0.0));
    for (std::size_t i = 0; i < syms.size(); ++i) up[i * static_cast<std::size_t>(sps)] = syms[i];
    const auto bb = convolve_same_complex_real(up, bt.h_rrc);

    std::vector<double> x0(bb.size());
    const double s2 = std::sqrt(2.0);
    // FC = 1500 Hz at FS = 8000 Hz has exact period 16 samples (3*pi/8 rad/sample).
    std::array<cd, 16> up_lut{};
    for (std::size_t k = 0; k < 16; ++k) {
        const double ang = 2.0 * PI * FC * static_cast<double>(k) / FS;
        up_lut[k] = cd(std::cos(ang), std::sin(ang)) * s2;
    }
    for (std::size_t i = 0; i < bb.size(); ++i) {
        x0[i] = (bb[i] * up_lut[i & 15U]).real();
    }
    return x0;
}

std::vector<double> condition(const Spec& s, std::span<const double> x) {
    const auto* b = band(s.band);
    constexpr std::array<double, 3> ov = {1.0, 1.5, 2.0};
    return waveform::tx_condition(x, s.headroom_db, ov, 0, std::numeric_limits<std::size_t>::max(), b->bandpass);
}

std::vector<double> modulate(
    const Spec& s,
    const std::vector<std::vector<std::uint8_t>>& payloads,
    std::uint32_t crc_mask) {
    return condition(s, modulate_raw(s, payloads, crc_mask));
}

std::vector<Trigger> detect_triggers(
    std::span<const double> y,
    std::string_view band_name,
    std::span<const double> cfo_bins,
    double cfar_thresh) {
    const auto* b = band(band_name);
    if (!b) return {};
    const auto& bt = band_tables(*b);
    const int D = b->lag_samples();
    const auto offsets = pair_offsets(*b, b->blks_per_cw + 2 * b->hdr_blks);
    const int span = (offsets.back().first + 1) * D;

    const auto z_mf = baseband_mf(y, *b, true);
    const int n_tot = static_cast<int>(z_mf.size());
    if (n_tot <= span + 2 * D) return {};

    constexpr std::array<double, 3> default_bins = {-25.0, 0.0, 25.0};
    if (cfo_bins.empty()) cfo_bins = default_bins;

    const int out_len = n_tot - span - D;
    std::vector<double> best_z_raw(static_cast<std::size_t>(out_len), 0.0);
    std::vector<double> best_z_sq(static_cast<std::size_t>(out_len), 0.0);
    std::vector<double> best_cfo(static_cast<std::size_t>(out_len), 0.0);

    const int win_len = static_cast<int>(0.5 * FS);
    const int half_win = win_len / 2;
    const int n_pre_pairs = N_PRE_POS + N_PRE_NEG;

    std::vector<cd> zb(static_cast<std::size_t>(n_tot));
    for (double f_bin : cfo_bins) {
        if (f_bin == 0.0) {
            zb = z_mf;
        } else {
            const double w = -2.0 * PI * f_bin / FS;
            for (int i = 0; i < n_tot; ++i) {
                const double ang = w * static_cast<double>(i);
                zb[static_cast<std::size_t>(i)] = z_mf[static_cast<std::size_t>(i)] * cd(std::cos(ang), std::sin(ang));
            }
        }
        const auto mf = dsp::fftconvolve_valid(zb, bt.uw_rev);
        const int n_pair = static_cast<int>(mf.size()) - D;
        if (n_pair <= span) continue;

        std::vector<cd> pair(static_cast<std::size_t>(n_pair));
        for (int i = 0; i < n_pair; ++i) pair[static_cast<std::size_t>(i)] = mf[static_cast<std::size_t>(i + D)] * std::conj(mf[static_cast<std::size_t>(i)]);

        std::vector<cd> cs(static_cast<std::size_t>(n_pair + 1), cd(0.0, 0.0));
        for (int i = 0; i < n_pair; ++i) cs[static_cast<std::size_t>(i + 1)] = cs[static_cast<std::size_t>(i)] + pair[static_cast<std::size_t>(i)];

        std::vector<cd> pair_hp(static_cast<std::size_t>(n_pair));
        std::vector<double> cs2(static_cast<std::size_t>(n_pair + 1), 0.0);
        for (int i = 0; i < n_pair; ++i) {
            const int lo = std::max(0, i - half_win);
            const int hi = std::min(n_pair, i + half_win);
            const cd hp = pair[static_cast<std::size_t>(i)] - (cs[static_cast<std::size_t>(hi)] - cs[static_cast<std::size_t>(lo)]) / static_cast<double>(hi - lo);
            pair_hp[static_cast<std::size_t>(i)] = hp;
            cs2[static_cast<std::size_t>(i + 1)] = cs2[static_cast<std::size_t>(i)] + std::norm(hp);
        }

        std::vector<double> local_var(static_cast<std::size_t>(n_pair));
        for (int i = 0; i < n_pair; ++i) {
            const int lo = std::max(0, i - half_win);
            const int hi = std::min(n_pair, i + half_win);
            local_var[static_cast<std::size_t>(i)] = (cs2[static_cast<std::size_t>(hi)] - cs2[static_cast<std::size_t>(lo)]) / static_cast<double>(hi - lo) + 1e-18;
        }

        const int n_valid = std::min(out_len, n_pair - span);
        if (n_valid <= 0) continue;

        const int off9 = (N_PRE_POS - 1) * D;
        const int off11 = (N_PRE_POS + 1) * D;
        for (int i = 0; i < n_valid; ++i) {
            cd m_pre(0.0, 0.0), m_body(0.0, 0.0);
            double var_pre = 0.0, var_body = 0.0;
            for (int p = 0; p < static_cast<int>(offsets.size()); ++p) {
                const std::size_t idx = static_cast<std::size_t>(offsets[static_cast<std::size_t>(p)].first * D + i);
                const double sgn = offsets[static_cast<std::size_t>(p)].second;
                if (p < n_pre_pairs) {
                    m_pre = (sgn > 0.0) ? (m_pre + pair_hp[idx]) : (m_pre - pair_hp[idx]);
                    var_pre += local_var[idx];
                } else {
                    m_body = (sgn > 0.0) ? (m_body + pair_hp[idx]) : (m_body - pair_hp[idx]);
                    var_body += local_var[idx];
                }
            }
            const cd m_flip = -(pair_hp[static_cast<std::size_t>(off9 + i)] + pair_hp[static_cast<std::size_t>(off11 + i)]);
            const double var_flip = local_var[static_cast<std::size_t>(off9 + i)] + local_var[static_cast<std::size_t>(off11 + i)];
            const cd metric = m_pre + m_body;
            const double z_raw = std::norm(metric) / (var_pre + var_body + 1e-18);
            const double u_flip = (m_flip * std::conj(m_body)).real() / (std::sqrt(var_flip + 1e-18) * (std::abs(m_body) + 1e-18));
            const double z_sq = (u_flip >= 2.0) ? z_raw : 0.0;
            const std::size_t ui = static_cast<std::size_t>(i);
            if (z_raw > best_z_raw[ui]) best_z_raw[ui] = z_raw;
            if (z_sq > best_z_sq[ui]) {
                best_z_sq[ui] = z_sq;
                best_cfo[ui] = f_bin + std::arg(metric) / (2.0 * PI * (static_cast<double>(D) / FS));
            }
        }
    }

    std::vector<int> above;
    for (int i = 0; i < out_len; ++i) {
        if (best_z_sq[static_cast<std::size_t>(i)] >= cfar_thresh) above.push_back(i);
    }
    if (above.empty()) return {};

    std::sort(above.begin(), above.end(), [&](int a, int c) {
        return best_z_sq[static_cast<std::size_t>(a)] > best_z_sq[static_cast<std::size_t>(c)];
    });

    const int refrac = static_cast<int>(0.8 * FS);
    const int lookback = static_cast<int>(std::llround(FIRST_ARRIVAL_MS * 1e-3 * FS));
    std::vector<bool> used(static_cast<std::size_t>(out_len), false);
    std::vector<Trigger> triggers;

    for (int idx_max : above) {
        if (used[static_cast<std::size_t>(idx_max)]) continue;
        const int lb = std::max(0, idx_max - lookback);
        const double thresh_early = (FIRST_ARRIVAL_AMP_RATIO * FIRST_ARRIVAL_AMP_RATIO) * best_z_raw[static_cast<std::size_t>(idx_max)];
        int idx_pick = idx_max;
        for (int j = lb + 1; j < idx_max; ++j) {
            const double v = best_z_raw[static_cast<std::size_t>(j)];
            if (v >= thresh_early && v >= best_z_raw[static_cast<std::size_t>(j - 1)] && v >= best_z_raw[static_cast<std::size_t>(j + 1)]) {
                idx_pick = j;
                break;
            }
        }
        triggers.push_back(Trigger{
            std::string(band_name),
            static_cast<std::int64_t>(idx_pick),
            static_cast<std::int64_t>(idx_max),
            best_cfo[static_cast<std::size_t>(idx_max)],
            best_z_sq[static_cast<std::size_t>(idx_max)],
        });
        const int u0 = std::max(0, idx_max - refrac);
        const int u1 = std::min(out_len, idx_max + refrac);
        for (int u = u0; u < u1; ++u) used[static_cast<std::size_t>(u)] = true;
    }

    std::sort(triggers.begin(), triggers.end(), [](const Trigger& a, const Trigger& c) { return a.start < c.start; });
    return triggers;
}

ReceiveResult receive(
    std::span<const double> y,
    const Trigger& trigger,
    const Spec* known_spec,
    int known_n_cw,
    std::uint32_t crc_mask) {
    const auto* b = band(trigger.band);
    ReceiveResult out;
    out.band = trigger.band;
    out.spec = known_spec;
    out.start = trigger.start;
    out.cfo = trigger.cfo;
    out.z_sq = trigger.z_sq;
    if (!b) return out;

    const auto z_mf = baseband_mf(y, *b, false);
    const std::int64_t ptr0 = trigger.start + b->pre_samples();
    double cfo = trigger.cfo;
    const int sps = b->sps();

    const int n_blks_0 = b->blks_per_cw + 2 * b->hdr_blks;
    const int seg0_syms = n_blks_0 * b->n_frame() + 2 * b->n_uw;
    if (ptr0 < 0 || ptr0 + static_cast<std::int64_t>(seg0_syms) * sps > static_cast<std::int64_t>(z_mf.size())) {
        return out;
    }

    auto extract_syms = [&](std::int64_t ptr, int n_syms, double f_hz) {
        std::vector<cd> syms(static_cast<std::size_t>(n_syms));
        const double w = -2.0 * PI * f_hz / FS;
        const double w_step = w * static_cast<double>(sps);
        const cd d_rot(std::cos(w_step), std::sin(w_step));
        cd rot(1.0, 0.0);
        for (int i = 0; i < n_syms; ++i) {
            const std::int64_t idx = ptr + static_cast<std::int64_t>(i) * sps;
            if ((i & 63) == 0) {
                const double ang = w * static_cast<double>(idx);
                rot = cd(std::cos(ang), std::sin(ang));
            }
            syms[static_cast<std::size_t>(i)] = z_mf[static_cast<std::size_t>(idx)] * rot;
            rot *= d_rot;
        }
        return syms;
    };

    const auto eq0 = equalize_blocks(extract_syms(ptr0, seg0_syms, cfo), *b, n_blks_0);
    cfo += eq0.df_fine;

    const auto hdr = decode_header(eq0, *b);
    out.cfo = cfo;
    out.header_score = hdr.score;
    out.header_margin = hdr.margin;
    out.header_corr = hdr.corr;
    const bool hdr_confident =
        (known_spec != nullptr) ||
        (hdr.score > 0.0 && hdr.corr >= 0.35 && (hdr.margin / hdr.score) >= 0.12);
    const Spec* sp = known_spec ? known_spec : hdr.spec;
    const int n_cw = (known_n_cw > 0) ? known_n_cw : hdr.n_cw;
    out.spec = sp;
    out.n_cw = n_cw;
    if (!sp) return out;

    const auto* sub = config::submode(sp->submode_name);
    const auto& cspec = codes::spec(*sub);

    const int n_sub = sub_per_cw(*sp, *b);
    auto decode_one = [&](const std::vector<float>& llr, int cw_idx) {
        struct Agg { bool ok = true; std::vector<std::uint8_t> data; } agg;
        for (int si = 0; si < n_sub; ++si) {
            const std::size_t off = static_cast<std::size_t>(si * sub->coded_bits);
            Mat<float> m(1, static_cast<std::size_t>(sub->coded_bits));
            std::copy_n(llr.begin() + static_cast<std::ptrdiff_t>(off), static_cast<std::size_t>(sub->coded_bits), m[0]);
            const std::array<std::uint32_t, 1> masks = {crc_mask};
            const std::array<int, 1> indices = {cw_idx * n_sub + si};
            const auto dec = codes::decode_many(cspec, m, masks, indices)[0];
            if (!dec.ok) agg.ok = false;
            agg.data.insert(agg.data.end(), dec.data.begin(), dec.data.end());
        }
        return agg;
    };

    std::vector<double> block_mus;
    block_mus.reserve(static_cast<std::size_t>(n_cw * b->blks_per_cw));
    for (int r = 0; r < b->blks_per_cw; ++r) {
        block_mus.push_back(eq0.mu[static_cast<std::size_t>(b->hdr_blks + r)]);
    }
    auto llr0 = demap_cw(eq0, b->hdr_blks, *sp, *b);
    const auto dec0 = decode_one(llr0, 0);
    if (!dec0.ok && !hdr_confident) {
        out.spec = nullptr;
        out.n_cw = 0;
        return out;
    }
    out.payloads.push_back(dec0.data);
    out.crc_ok.push_back(dec0.ok);
    out.slips.push_back(0);
    out.cw_llrs.push_back(std::move(llr0));

    if (n_cw > 1) {
        const int cw_syms = b->blks_per_cw * b->n_frame() + 2 * b->n_uw;
        const std::int64_t cw_stride = static_cast<std::int64_t>(b->blks_per_cw * b->n_frame()) * sps;
        const std::int64_t ptr_nom = ptr0 + static_cast<std::int64_t>(n_blks_0 * b->n_frame()) * sps;
        const int ds0 = estimate_sample_slip(z_mf, *b, ptr0, ptr_nom, cfo, 4);
        out.slips[0] = ds0;
        std::int64_t ptr = ptr_nom + ds0;

        for (int cw = 1; cw < n_cw; ++cw) {
            if (ptr < 0 || ptr + static_cast<std::int64_t>(cw_syms) * sps > static_cast<std::int64_t>(z_mf.size())) {
                out.payloads.emplace_back();
                out.crc_ok.push_back(false);
                out.slips.push_back(0);
                out.cw_llrs.emplace_back();
                continue;
            }
            const auto eq = equalize_blocks(extract_syms(ptr, cw_syms, cfo), *b, b->blks_per_cw);
            cfo += eq.df_fine;
            for (int r = 0; r < b->blks_per_cw; ++r) {
                block_mus.push_back(eq.mu[static_cast<std::size_t>(r)]);
            }
            auto llr = demap_cw(eq, 0, *sp, *b);
            const auto dec = decode_one(llr, cw);
            out.payloads.push_back(dec.data);
            out.crc_ok.push_back(dec.ok);
            out.cw_llrs.push_back(std::move(llr));
            if (cw + 1 < n_cw) {
                const std::int64_t next_nom = ptr + cw_stride;
                const int dsn = estimate_sample_slip(z_mf, *b, ptr, next_nom, cfo, 4);
                out.slips.push_back(dsn);
                ptr = next_nom + dsn;
            } else {
                out.slips.push_back(0);
            }
        }
        out.cfo = cfo;
    }
    if (!block_mus.empty()) {
        const auto [mer, fade] = summarize_mus(std::move(block_mus));
        out.mer_db = mer;
        out.fade_db = fade;
    }
    return out;
}

namespace {

using cf = std::complex<float>;

ReceiveResult receive_from_mf(
    const Band& b,
    std::span<const cd> z_mf,
    std::int64_t mf_origin,
    const Trigger& trigger,
    const Spec* known_spec,
    int known_n_cw,
    std::uint32_t crc_mask) {
    ReceiveResult out;
    out.band = trigger.band;
    out.spec = known_spec;
    out.start = trigger.start;
    out.cfo = trigger.cfo;
    out.z_sq = trigger.z_sq;

    const std::int64_t ptr0 = trigger.start + b.pre_samples() - mf_origin;
    double cfo = trigger.cfo;
    const int sps = b.sps();
    const int n_blks_0 = b.blks_per_cw + 2 * b.hdr_blks;
    const int seg0_syms = n_blks_0 * b.n_frame() + 2 * b.n_uw;
    if (ptr0 < 0 || ptr0 + static_cast<std::int64_t>(seg0_syms) * sps > static_cast<std::int64_t>(z_mf.size())) {
        return out;
    }

    auto extract_syms = [&](std::int64_t ptr, int n_syms, double f_hz) {
        std::vector<cd> syms(static_cast<std::size_t>(n_syms));
        const double w = -2.0 * PI * f_hz / FS;
        const double w_step = w * static_cast<double>(sps);
        const cd d_rot(std::cos(w_step), std::sin(w_step));
        cd rot(1.0, 0.0);
        for (int i = 0; i < n_syms; ++i) {
            const std::int64_t idx = ptr + static_cast<std::int64_t>(i) * sps;
            if ((i & 63) == 0) {
                const double ang = w * static_cast<double>(idx + mf_origin);
                rot = cd(std::cos(ang), std::sin(ang));
            }
            syms[static_cast<std::size_t>(i)] = z_mf[static_cast<std::size_t>(idx)] * rot;
            rot *= d_rot;
        }
        return syms;
    };

    const auto eq0 = equalize_blocks(extract_syms(ptr0, seg0_syms, cfo), b, n_blks_0);
    cfo += eq0.df_fine;

    const auto hdr = decode_header(eq0, b);
    out.cfo = cfo;
    out.header_score = hdr.score;
    out.header_margin = hdr.margin;
    out.header_corr = hdr.corr;
    const bool hdr_confident =
        (known_spec != nullptr) ||
        (hdr.score > 0.0 && hdr.corr >= 0.35 && (hdr.margin / hdr.score) >= 0.12);
    const Spec* sp = known_spec ? known_spec : hdr.spec;
    const int n_cw = (known_n_cw > 0) ? known_n_cw : hdr.n_cw;
    out.spec = sp;
    out.n_cw = n_cw;
    if (!sp) return out;

    const auto* sub = config::submode(sp->submode_name);
    const auto& cspec = codes::spec(*sub);

    const int n_sub = sub_per_cw(*sp, b);
    auto decode_one = [&](const std::vector<float>& llr, int cw_idx) {
        struct Agg { bool ok = true; std::vector<std::uint8_t> data; } agg;
        for (int si = 0; si < n_sub; ++si) {
            const std::size_t off = static_cast<std::size_t>(si * sub->coded_bits);
            Mat<float> m(1, static_cast<std::size_t>(sub->coded_bits));
            std::copy_n(llr.begin() + static_cast<std::ptrdiff_t>(off), static_cast<std::size_t>(sub->coded_bits), m[0]);
            const std::array<std::uint32_t, 1> masks = {crc_mask};
            const std::array<int, 1> indices = {cw_idx * n_sub + si};
            const auto dec = codes::decode_many(cspec, m, masks, indices)[0];
            if (!dec.ok) agg.ok = false;
            agg.data.insert(agg.data.end(), dec.data.begin(), dec.data.end());
        }
        return agg;
    };

    std::vector<double> block_mus;
    block_mus.reserve(static_cast<std::size_t>(n_cw * b.blks_per_cw));
    for (int r = 0; r < b.blks_per_cw; ++r) {
        block_mus.push_back(eq0.mu[static_cast<std::size_t>(b.hdr_blks + r)]);
    }
    auto llr0 = demap_cw(eq0, b.hdr_blks, *sp, b);
    const auto dec0 = decode_one(llr0, 0);
    if (!dec0.ok && !hdr_confident) {
        out.spec = nullptr;
        out.n_cw = 0;
        return out;
    }
    out.payloads.push_back(dec0.data);
    out.crc_ok.push_back(dec0.ok);
    out.slips.push_back(0);
    out.cw_llrs.push_back(std::move(llr0));

    if (n_cw > 1) {
        const int cw_syms = b.blks_per_cw * b.n_frame() + 2 * b.n_uw;
        const std::int64_t cw_stride = static_cast<std::int64_t>(b.blks_per_cw * b.n_frame()) * sps;
        const std::int64_t ptr_nom = ptr0 + static_cast<std::int64_t>(n_blks_0 * b.n_frame()) * sps;
        const int ds0 = estimate_sample_slip(z_mf, b, ptr0, ptr_nom, cfo, 4);
        out.slips[0] = ds0;
        std::int64_t ptr = ptr_nom + ds0;

        for (int cw = 1; cw < n_cw; ++cw) {
            if (ptr < 0 || ptr + static_cast<std::int64_t>(cw_syms) * sps > static_cast<std::int64_t>(z_mf.size())) {
                out.payloads.emplace_back();
                out.crc_ok.push_back(false);
                out.slips.push_back(0);
                out.cw_llrs.emplace_back();
                continue;
            }
            const auto eq = equalize_blocks(extract_syms(ptr, cw_syms, cfo), b, b.blks_per_cw);
            cfo += eq.df_fine;
            for (int r = 0; r < b.blks_per_cw; ++r) {
                block_mus.push_back(eq.mu[static_cast<std::size_t>(r)]);
            }
            auto llr = demap_cw(eq, 0, *sp, b);
            const auto dec = decode_one(llr, cw);
            out.payloads.push_back(dec.data);
            out.crc_ok.push_back(dec.ok);
            out.cw_llrs.push_back(std::move(llr));
            if (cw + 1 < n_cw) {
                const std::int64_t next_nom = ptr + cw_stride;
                const int dsn = estimate_sample_slip(z_mf, b, ptr, next_nom, cfo, 4);
                out.slips.push_back(dsn);
                ptr = next_nom + dsn;
            } else {
                out.slips.push_back(0);
            }
        }
        out.cfo = cfo;
    }
    if (!block_mus.empty()) {
        const auto [mer, fade] = summarize_mus(std::move(block_mus));
        out.mer_db = mer;
        out.fade_db = fade;
    }
    return out;
}

}  // namespace

struct StreamDetector::Impl {
    static constexpr std::size_t RX_RING = 512;
    static constexpr std::size_t RX_MASK = RX_RING - 1;
    static constexpr std::size_t SMALL_RING = 256;
    static constexpr std::size_t SMALL_MASK = SMALL_RING - 1;
    static constexpr int HP_WIN = 4000;
    static constexpr int HP_HALF = HP_WIN / 2;
    static constexpr std::size_t HP_RING = 4096;
    static constexpr std::size_t HP_MASK = HP_RING - 1;
    static constexpr std::size_t ZRAW_RING = 8192;  // covers hold + lookback (checked in the constructor)
    static constexpr std::size_t ZRAW_MASK = ZRAW_RING - 1;

    const Band* b = nullptr;
    const BandTables* bt = nullptr;
    double cfo_hz = 0.0;
    double cfar_thresh = CFAR_THRESH;
    int sps = 5;
    int D = 80;
    int rrc_half = 20;
    int uw_span = 75;
    int n_pre_pairs = N_PRE_POS + N_PRE_NEG;
    int span = 0;
    int off9 = 0;
    int off11 = 0;
    int refrac = 6400;
    int lookback = 64;
    int hold = 64;  // samples a candidate stays open for a stronger crossing before it is emitted

    std::array<float, 16> down_lut_r{};
    std::array<float, 16> down_lut_i{};
    std::vector<float> h_rrc_f;
    std::vector<float> uw_conj_r;
    std::vector<float> uw_conj_i;
    std::vector<std::pair<int, int>> offsets_d;  // (sample_offset, +1 or -1)

    std::size_t mf_ring_sz = 32768;
    std::size_t mf_ring_mask = 32767;
    std::size_t cfar_ring_sz = 16384;
    std::size_t cfar_ring_mask = 16383;

    // Streaming rings (split real/imag float arrays for contiguous SIMD access)
    std::array<float, RX_RING> z_rx_r{};
    std::array<float, RX_RING> z_rx_i{};
    std::vector<cf> z_mf_ring;
    std::array<float, SMALL_RING> zb_r_ring{};
    std::array<float, SMALL_RING> zb_i_ring{};
    std::array<float, SMALL_RING> mf_r_ring{};
    std::array<float, SMALL_RING> mf_i_ring{};
    std::array<cf, HP_RING> pair_ring{};
    std::array<float, HP_RING> norm2_ring{};
    std::vector<float> hp_r_ring;
    std::vector<float> hp_i_ring;
    std::vector<float> var_ring;
    std::array<float, ZRAW_RING> z_raw_ring{};

    // Running sums (double for drift-free accuracy)
    cd sum_pair{0.0, 0.0};
    double sum_norm2 = 0.0;
    std::array<float, 50> med_hist{};
    std::size_t med_count = 0;
    std::size_t med_pos = 0;
    float cur_med2 = 0.0f;

    // Sample counters
    std::int64_t n_in = 0;
    std::int64_t n_mf = 0;
    std::int64_t n_uw = 0;
    std::int64_t n_pair = 0;
    std::int64_t n_hp = 0;
    std::int64_t n_var = 0;

    // Causal peak picker state
    bool has_cand = false;
    std::int64_t cand_idx = 0;
    double cand_z_sq = 0.0;
    double cand_cfo = 0.0;
    std::int64_t refrac_until = 0;
    std::int64_t last_emit_idx = std::numeric_limits<std::int64_t>::min() / 2;  // peak of the last emitted trigger
    double last_emit_z_sq = 0.0;

    Impl(std::string_view band_name, double cfo, double thresh) : cfo_hz(cfo), cfar_thresh(thresh) {
        b = band(band_name);
        if (!b) throw std::invalid_argument("Unknown SC-FDE band");
        bt = &band_tables(*b);
        sps = b->sps();
        D = b->lag_samples();
        rrc_half = b->rrc_half_syms * sps;
        uw_span = (b->n_uw - 1) * sps;
        refrac = static_cast<int>(0.8 * FS);
        lookback = static_cast<int>(std::llround(FIRST_ARRIVAL_MS * 1e-3 * FS));
        // Hold each candidate open for a preamble's length, so the strongest point of a preamble wins as in
        // detect_triggers, not its first crossing (mpp+2 seed 125000: z^2 82 emitted 159 samples ahead of the
        // preamble's z^2 667 peak, which the refractory period then hid).
        hold = std::max(lookback, b->pre_samples());
        if (static_cast<std::size_t>(hold + lookback + 2) >= ZRAW_RING) throw std::logic_error("StreamDetector: ZRAW_RING too small for hold");

        const double s2 = std::sqrt(2.0);
        for (std::size_t k = 0; k < 16; ++k) {
            const double ang = -2.0 * PI * FC * static_cast<double>(k) / FS;
            down_lut_r[k] = static_cast<float>(std::cos(ang) * s2);
            down_lut_i[k] = static_cast<float>(std::sin(ang) * s2);
        }
        h_rrc_f.resize(bt->h_rrc.size());
        for (std::size_t i = 0; i < bt->h_rrc.size(); ++i) h_rrc_f[i] = static_cast<float>(bt->h_rrc[i]);

        uw_conj_r.resize(static_cast<std::size_t>(b->n_uw));
        uw_conj_i.resize(static_cast<std::size_t>(b->n_uw));
        for (int k = 0; k < b->n_uw; ++k) {
            const cd u = std::conj(bt->uw[static_cast<std::size_t>(k)]);
            uw_conj_r[static_cast<std::size_t>(k)] = static_cast<float>(u.real());
            uw_conj_i[static_cast<std::size_t>(k)] = static_cast<float>(u.imag());
        }

        const auto offs = pair_offsets(*b, b->blks_per_cw + 2 * b->hdr_blks);
        span = (offs.back().first + 1) * D;
        off9 = (N_PRE_POS - 1) * D;
        off11 = (N_PRE_POS + 1) * D;
        offsets_d.reserve(offs.size());
        for (const auto& [k, sgn] : offs) offsets_d.push_back({k * D, (sgn > 0.0) ? 1 : -1});

        const bool is2000 = (b->name == "sc2000");
        // Size z_mf_ring to hold a full MAX_CW=8 burst (8.24 s sc2000, 17.14 s sc500) plus margin without wrapping.
        mf_ring_sz = is2000 ? 131072 : 262144;
        mf_ring_mask = mf_ring_sz - 1;
        cfar_ring_sz = is2000 ? 16384 : 32768;
        cfar_ring_mask = cfar_ring_sz - 1;

        z_mf_ring.assign(mf_ring_sz, cf(0.0f, 0.0f));
        hp_r_ring.assign(cfar_ring_sz, 0.0f);
        hp_i_ring.assign(cfar_ring_sz, 0.0f);
        var_ring.assign(cfar_ring_sz, 1e-18f);
        reset(cfo);
    }

    void reset(double cfo) {
        cfo_hz = cfo;
        z_rx_r.fill(0.0f);
        z_rx_i.fill(0.0f);
        std::fill(z_mf_ring.begin(), z_mf_ring.end(), cf(0.0f, 0.0f));
        zb_r_ring.fill(0.0f);
        zb_i_ring.fill(0.0f);
        mf_r_ring.fill(0.0f);
        mf_i_ring.fill(0.0f);
        pair_ring.fill(cf(0.0f, 0.0f));
        norm2_ring.fill(0.0f);
        std::fill(hp_r_ring.begin(), hp_r_ring.end(), 0.0f);
        std::fill(hp_i_ring.begin(), hp_i_ring.end(), 0.0f);
        std::fill(var_ring.begin(), var_ring.end(), 1e-18f);
        z_raw_ring.fill(0.0f);
        sum_pair = cd(0.0, 0.0);
        sum_norm2 = 0.0;
        med_hist.fill(0.0f);
        med_count = 0;
        med_pos = 0;
        cur_med2 = 0.0f;
        n_in = n_mf = n_uw = n_pair = n_hp = n_var = 0;
        has_cand = false;
        cand_idx = 0;
        cand_z_sq = 0.0;
        cand_cfo = 0.0;
        refrac_until = 0;
        last_emit_idx = std::numeric_limits<std::int64_t>::min() / 2;
        last_emit_z_sq = 0.0;
    }

    float update_median_inplace(std::span<float> mag2s) {
        if (mag2s.empty()) return 0.0f;
        const std::size_t mid = mag2s.size() / 2;
        std::nth_element(mag2s.begin(), mag2s.begin() + static_cast<std::ptrdiff_t>(mid), mag2s.end());
        const float blk_med2 = mag2s[mid];
        med_hist[med_pos] = blk_med2;
        med_pos = (med_pos + 1) % med_hist.size();
        if (med_count < med_hist.size()) ++med_count;
        std::array<float, 50> htmp{};
        std::copy_n(med_hist.begin(), med_count, htmp.begin());
        const std::size_t hmid = med_count / 2;
        std::nth_element(htmp.begin(), htmp.begin() + static_cast<std::ptrdiff_t>(hmid), htmp.begin() + static_cast<std::ptrdiff_t>(med_count));
        cur_med2 = htmp[hmid];
        return blk_med2;
    }

    std::vector<Trigger> feed(std::span<const double> rx_8k) {
        std::vector<Trigger> out;
        if (rx_8k.empty()) return out;

        // Stage 1: Downconvert + symmetric time-domain RRC into z_mf_ring
        const std::int64_t mf_start = n_mf;
        std::array<float, 128> stack_mag2{};
        std::vector<float> heap_mag2;
        float* mag2_ptr = stack_mag2.data();
        if (rx_8k.size() > stack_mag2.size()) {
            heap_mag2.resize(rx_8k.size());
            mag2_ptr = heap_mag2.data();
        }
        std::size_t mag_cnt = 0;
        const float h_center = h_rrc_f[static_cast<std::size_t>(rrc_half)];
        const float* hrrc = h_rrc_f.data();
        const std::size_t rh = static_cast<std::size_t>(rrc_half);

        for (double s : rx_8k) {
            const std::int64_t t = n_in++;
            const std::size_t ti = static_cast<std::size_t>(t) & RX_MASK;
            const std::size_t li = static_cast<std::size_t>(t) & 15U;
            const float sf = static_cast<float>(s);
            z_rx_r[ti] = sf * down_lut_r[li];
            z_rx_i[ti] = sf * down_lut_i[li];
            if (t >= rrc_half) {
                const std::int64_t t_mf = t - rrc_half;
                const std::size_t im = static_cast<std::size_t>(t_mf) & RX_MASK;
                float ar = z_rx_r[im] * h_center;
                float ai = z_rx_i[im] * h_center;
                if (im >= rh && im + rh < RX_RING) {
                    for (int k = 1; k <= rrc_half; ++k) {
                        const float hk = hrrc[static_cast<std::size_t>(rrc_half - k)];
                        ar += (z_rx_r[im - static_cast<std::size_t>(k)] + z_rx_r[im + static_cast<std::size_t>(k)]) * hk;
                        ai += (z_rx_i[im - static_cast<std::size_t>(k)] + z_rx_i[im + static_cast<std::size_t>(k)]) * hk;
                    }
                } else {
                    for (int k = 1; k <= rrc_half; ++k) {
                        const std::size_t lo = static_cast<std::size_t>(t_mf - k) & RX_MASK;
                        const std::size_t hi = static_cast<std::size_t>(t_mf + k) & RX_MASK;
                        const float hk = hrrc[static_cast<std::size_t>(rrc_half - k)];
                        ar += (z_rx_r[lo] + z_rx_r[hi]) * hk;
                        ai += (z_rx_i[lo] + z_rx_i[hi]) * hk;
                    }
                }
                z_mf_ring[static_cast<std::size_t>(t_mf) & mf_ring_mask] = cf(ar, ai);
                mag2_ptr[mag_cnt++] = ar * ar + ai * ai;
                n_mf = t_mf + 1;
            }
        }
        const float blk_med2 = update_median_inplace(std::span<float>(mag2_ptr, mag_cnt));
        const float eff_med2 = std::max(cur_med2, 0.0625f * blk_med2);
        const float clip_lim2 = (eff_med2 > 1e-18f)
                                    ? (static_cast<float>(CLIP_MEDIAN_MULT * CLIP_MEDIAN_MULT) * eff_med2)
                                    : 1e30f;
        const float clip_lim = std::sqrt(clip_lim2);

        // Stage 2–5: QRN soft-clip -> CFO phasor -> sparse UW MF -> lag-D pair -> O(1) HP/var -> offset-major CFAR.
        // Process in sub-batches of at most 128 samples so Stage 5's stack accumulators stay in L1 and cfar_ring never wraps.
        const bool has_cfo = (cfo_hz != 0.0);
        const double w_cfo = -2.0 * PI * cfo_hz / FS;
        const double ang0 = has_cfo ? (w_cfo * static_cast<double>(mf_start)) : 0.0;
        cd rot = has_cfo ? cd(std::cos(ang0), std::sin(ang0)) : cd(1.0, 0.0);
        const cd d_rot = has_cfo ? cd(std::cos(w_cfo), std::sin(w_cfo)) : cd(1.0, 0.0);
        const int n_uw_taps = b->n_uw;
        const float* uwr = uw_conj_r.data();
        const float* uwi = uw_conj_i.data();
        const int n_offs = static_cast<int>(offsets_d.size());
        const auto* od = offsets_d.data();
        const float* hp_r_ptr = hp_r_ring.data();
        const float* hp_i_ptr = hp_i_ring.data();
        const float* vr_ptr = var_ring.data();

        constexpr std::int64_t SUB_BATCH = 128;
        std::array<float, SUB_BATCH> mr_buf{};
        std::array<float, SUB_BATCH> mi_buf{};
        std::array<float, SUB_BATCH> vt_buf{};

        for (std::int64_t batch_lo = mf_start; batch_lo < n_mf; batch_lo += SUB_BATCH) {
            const std::int64_t batch_hi = std::min(batch_lo + SUB_BATCH, n_mf);
            std::int64_t cfar_start = -1;
            std::int64_t cfar_end = -1;

            for (std::int64_t t_mf = batch_lo; t_mf < batch_hi; ++t_mf) {
                const cf z0 = z_mf_ring[static_cast<std::size_t>(t_mf) & mf_ring_mask];
                float zr = z0.real(), zi = z0.imag();
                const float mag2 = zr * zr + zi * zi;
                if (mag2 > clip_lim2) {
                    const float sc = clip_lim / std::sqrt(mag2);
                    zr *= sc;
                    zi *= sc;
                }
                const std::size_t zbi = static_cast<std::size_t>(t_mf) & SMALL_MASK;
                if (has_cfo) {
                    const float rr = static_cast<float>(rot.real()), ri_f = static_cast<float>(rot.imag());
                    zb_r_ring[zbi] = zr * rr - zi * ri_f;
                    zb_i_ring[zbi] = zr * ri_f + zi * rr;
                    const double nr = rot.real() * d_rot.real() - rot.imag() * d_rot.imag();
                    rot = cd(nr, rot.real() * d_rot.imag() + rot.imag() * d_rot.real());
                } else {
                    zb_r_ring[zbi] = zr;
                    zb_i_ring[zbi] = zi;
                }

                if (t_mf < uw_span) continue;
                const std::int64_t m = t_mf - uw_span;
                float ur = 0.0f, ui = 0.0f;
                for (int k = 0; k < n_uw_taps; ++k) {
                    const std::size_t zi_k = static_cast<std::size_t>(m + k * sps) & SMALL_MASK;
                    const float br = zb_r_ring[zi_k], bi = zb_i_ring[zi_k];
                    ur += br * uwr[k] - bi * uwi[k];
                    ui += br * uwi[k] + bi * uwr[k];
                }
                const std::size_t mfi = static_cast<std::size_t>(m) & SMALL_MASK;
                mf_r_ring[mfi] = ur;
                mf_i_ring[mfi] = ui;
                n_uw = m + 1;

                if (m < D) continue;
                const std::int64_t t_p = m - D;
                const std::size_t mpi = static_cast<std::size_t>(t_p) & SMALL_MASK;
                const float mpr = mf_r_ring[mpi], mpi_v = mf_i_ring[mpi];
                const cf pr(ur * mpr + ui * mpi_v, ui * mpr - ur * mpi_v);
                if (t_p >= HP_WIN) {
                    const cf old = pair_ring[static_cast<std::size_t>(t_p - HP_WIN) & HP_MASK];
                    sum_pair -= cd(old.real(), old.imag());
                }
                pair_ring[static_cast<std::size_t>(t_p) & HP_MASK] = pr;
                sum_pair += cd(pr.real(), pr.imag());
                n_pair = t_p + 1;

                if (t_p < HP_HALF) continue;
                const std::int64_t t_hp = t_p - HP_HALF;
                const float inv_p = 1.0f / static_cast<float>(std::min<std::int64_t>(t_p + 1, HP_WIN));
                const cf p_ctr = pair_ring[static_cast<std::size_t>(t_hp) & HP_MASK];
                const float hpr = p_ctr.real() - static_cast<float>(sum_pair.real()) * inv_p;
                const float hpi = p_ctr.imag() - static_cast<float>(sum_pair.imag()) * inv_p;
                const std::size_t hpi_idx = static_cast<std::size_t>(t_hp) & cfar_ring_mask;
                hp_r_ring[hpi_idx] = hpr;
                hp_i_ring[hpi_idx] = hpi;
                const float n2 = hpr * hpr + hpi * hpi;
                if (t_hp >= HP_WIN) {
                    sum_norm2 -= static_cast<double>(norm2_ring[static_cast<std::size_t>(t_hp - HP_WIN) & HP_MASK]);
                }
                norm2_ring[static_cast<std::size_t>(t_hp) & HP_MASK] = n2;
                sum_norm2 += static_cast<double>(n2);
                n_hp = t_hp + 1;

                if (t_hp < HP_HALF) continue;
                const std::int64_t t_v = t_hp - HP_HALF;
                const int cnt_v = static_cast<int>(std::min<std::int64_t>(t_hp + 1, HP_WIN));
                const float lv = static_cast<float>(std::max(sum_norm2 / cnt_v, 0.0) + 1e-18);
                var_ring[static_cast<std::size_t>(t_v) & cfar_ring_mask] = lv;
                n_var = t_v + 1;

                if (t_v < span) continue;
                const std::int64_t idx = t_v - span;
                if (cfar_start < 0) cfar_start = idx;
                cfar_end = idx + 1;
            }

            if (cfar_start < 0) continue;
            const std::size_t n_cfar = static_cast<std::size_t>(cfar_end - cfar_start);
            std::fill_n(mr_buf.data(), n_cfar, 0.0f);
            std::fill_n(mi_buf.data(), n_cfar, 0.0f);
            std::fill_n(vt_buf.data(), n_cfar, 0.0f);

            // Stage 5: Offset-major contiguous accumulation (unit-stride SIMD over n_cfar samples per offset)
            for (int p = 0; p < n_offs; ++p) {
                const std::size_t ri0 = static_cast<std::size_t>(cfar_start + od[p].first) & cfar_ring_mask;
                const std::size_t n1 = std::min(n_cfar, cfar_ring_sz - ri0);
                const std::size_t n2 = n_cfar - n1;
                const bool pos = (od[p].second > 0);
                float* mr = mr_buf.data();
                float* mi = mi_buf.data();
                float* vt = vt_buf.data();
                if (pos) {
                    const float* hr = hp_r_ptr + ri0;
                    const float* hi = hp_i_ptr + ri0;
                    const float* vr = vr_ptr + ri0;
                    for (std::size_t s = 0; s < n1; ++s) {
                        mr[s] += hr[s];
                        mi[s] += hi[s];
                        vt[s] += vr[s];
                    }
                    if (n2 > 0) {
                        for (std::size_t s = 0; s < n2; ++s) {
                            mr[n1 + s] += hp_r_ptr[s];
                            mi[n1 + s] += hp_i_ptr[s];
                            vt[n1 + s] += vr_ptr[s];
                        }
                    }
                } else {
                    const float* hr = hp_r_ptr + ri0;
                    const float* hi = hp_i_ptr + ri0;
                    const float* vr = vr_ptr + ri0;
                    for (std::size_t s = 0; s < n1; ++s) {
                        mr[s] -= hr[s];
                        mi[s] -= hi[s];
                        vt[s] += vr[s];
                    }
                    if (n2 > 0) {
                        for (std::size_t s = 0; s < n2; ++s) {
                            mr[n1 + s] -= hp_r_ptr[s];
                            mi[n1 + s] -= hp_i_ptr[s];
                            vt[n1 + s] += vr_ptr[s];
                        }
                    }
                }
            }

            for (std::size_t s = 0; s < n_cfar; ++s) {
                const std::int64_t idx = cfar_start + static_cast<std::int64_t>(s);
                const double mr_d = static_cast<double>(mr_buf[s]);
                const double mi_d = static_cast<double>(mi_buf[s]);
                const double z_raw = (mr_d * mr_d + mi_d * mi_d) / (static_cast<double>(vt_buf[s]) + 1e-18);
                z_raw_ring[static_cast<std::size_t>(idx) & ZRAW_MASK] = static_cast<float>(z_raw);
                double z_sq = 0.0;
                if (z_raw >= cfar_thresh) {
                    float br = 0.0f, bi = 0.0f;
                    for (int p = n_pre_pairs; p < n_offs; ++p) {
                        const std::size_t ri = static_cast<std::size_t>(idx + od[p].first) & cfar_ring_mask;
                        br += hp_r_ptr[ri];
                        bi += hp_i_ptr[ri];
                    }
                    const std::size_t r9 = static_cast<std::size_t>(idx + off9) & cfar_ring_mask;
                    const std::size_t r11 = static_cast<std::size_t>(idx + off11) & cfar_ring_mask;
                    const double mfr = -(static_cast<double>(hp_r_ptr[r9]) + static_cast<double>(hp_r_ptr[r11]));
                    const double mfi_v = -(static_cast<double>(hp_i_ptr[r9]) + static_cast<double>(hp_i_ptr[r11]));
                    const double var_flip = static_cast<double>(vr_ptr[r9]) + static_cast<double>(vr_ptr[r11]);
                    const cd mb(static_cast<double>(br), static_cast<double>(bi));
                    const cd mf_c(mfr, mfi_v);
                    const double u_flip = (mf_c * std::conj(mb)).real() / (std::sqrt(var_flip + 1e-18) * (std::abs(mb) + 1e-18));
                    if (u_flip >= 2.0) z_sq = z_raw;
                }

                // Within the refractory period after a trigger, a crossing beyond that trigger's preamble that is stronger
                // than it still opens a candidate: detect_triggers keeps the strongest peak within +-refrac, and a weak
                // early crossing (z^2 813, 0.4 s before a z^2 2157 data burst at awgn+0) must not hide the burst.
                const bool open = idx >= refrac_until || (idx > last_emit_idx + b->pre_samples() && z_sq > last_emit_z_sq);
                if (z_sq >= cfar_thresh && open) {
                    const cd metric(mr_d, mi_d);
                    const double cfo_est = cfo_hz + std::arg(metric) / (2.0 * PI * (static_cast<double>(D) / FS));
                    if (!has_cand || z_sq > cand_z_sq) {
                        has_cand = true;
                        cand_idx = idx;
                        cand_z_sq = z_sq;
                        cand_cfo = cfo_est;
                    }
                }
                if (has_cand && idx >= cand_idx + hold) {
                    const float thresh_early = static_cast<float>(FIRST_ARRIVAL_AMP_RATIO * FIRST_ARRIVAL_AMP_RATIO) *
                                               z_raw_ring[static_cast<std::size_t>(cand_idx) & ZRAW_MASK];
                    std::int64_t idx_pick = cand_idx;
                    for (std::int64_t j = cand_idx - lookback + 1; j < cand_idx; ++j) {
                        if (j <= 0) continue;
                        const float v = z_raw_ring[static_cast<std::size_t>(j) & ZRAW_MASK];
                        if (v >= thresh_early &&
                            v >= z_raw_ring[static_cast<std::size_t>(j - 1) & ZRAW_MASK] &&
                            v >= z_raw_ring[static_cast<std::size_t>(j + 1) & ZRAW_MASK]) {
                            idx_pick = j;
                            break;
                        }
                    }
                    out.push_back(Trigger{std::string(b->name), idx_pick, cand_idx, cand_cfo, cand_z_sq});
                    refrac_until = cand_idx + refrac;
                    last_emit_idx = cand_idx;
                    last_emit_z_sq = cand_z_sq;
                    has_cand = false;
                }
            }
        }

        // Periodic exact re-sum of running accumulators every 8192 samples to guarantee zero drift
        if (n_pair >= HP_WIN && (n_pair % 8192) < static_cast<std::int64_t>(rx_8k.size())) {
            cd sp(0.0, 0.0);
            for (int k = 0; k < HP_WIN; ++k) {
                const cf v = pair_ring[static_cast<std::size_t>(n_pair - 1 - k) & HP_MASK];
                sp += cd(v.real(), v.imag());
            }
            sum_pair = sp;
        }
        return out;
    }

    std::int64_t burst_end_sample(const Trigger& trigger, int n_cw) const {
        const int n_blks = n_cw * b->blks_per_cw + 2 * b->hdr_blks;
        const int total_syms = n_blks * b->n_frame() + 2 * b->n_uw;
        return trigger.start + b->pre_samples() + static_cast<std::int64_t>(total_syms) * sps + 16;
    }

    std::vector<cd> extract_syms_ring(std::int64_t ptr, int n_syms, double f_hz) const {
        std::vector<cd> syms(static_cast<std::size_t>(n_syms));
        const double w = -2.0 * PI * f_hz / FS;
        const double w_step = w * static_cast<double>(sps);
        const cd d_rot(std::cos(w_step), std::sin(w_step));
        cd rot(1.0, 0.0);
        for (int i = 0; i < n_syms; ++i) {
            const std::int64_t idx = ptr + static_cast<std::int64_t>(i) * sps;
            if ((i & 63) == 0) {
                const double ang = w * static_cast<double>(idx);
                rot = cd(std::cos(ang), std::sin(ang));
            }
            const cf v = z_mf_ring[static_cast<std::size_t>(idx) & mf_ring_mask];
            syms[static_cast<std::size_t>(i)] = cd(v.real(), v.imag()) * rot;
            rot *= d_rot;
        }
        return syms;
    }

    int estimate_sample_slip_ring(std::int64_t ptr_ref, std::int64_t ptr_next, double cfo, int max_slip = 4) const {
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        const int n_uw = b->n_uw;
        const int win = D + 2 * max_slip;
        if (ptr_ref - max_slip < earliest || ptr_next + 2 * D + max_slip > n_mf) return 0;

        auto corr_mag = [&](std::int64_t ptr) {
            const int len = win + D;
            std::vector<cd> seg(static_cast<std::size_t>(len));
            const double w = -2.0 * PI * cfo / FS;
            const cd d_rot(std::cos(w), std::sin(w));
            cd rot(1.0, 0.0);
            for (int i = 0; i < len; ++i) {
                const std::int64_t idx = ptr - max_slip + i;
                if ((i & 63) == 0) {
                    const double ang = w * static_cast<double>(idx);
                    rot = cd(std::cos(ang), std::sin(ang));
                }
                const cf v = z_mf_ring[static_cast<std::size_t>(idx) & mf_ring_mask];
                seg[static_cast<std::size_t>(i)] = cd(v.real(), v.imag()) * rot;
                rot *= d_rot;
            }
            const int m = len - D + 1;
            std::vector<double> out(static_cast<std::size_t>(m), 0.0);
            for (int k = 0; k < m; ++k) {
                cd acc(0.0, 0.0);
                for (int j = 0; j < n_uw; ++j) {
                    acc += seg[static_cast<std::size_t>(k + j * sps)] * std::conj(bt->uw[static_cast<std::size_t>(j)]);
                }
                out[static_cast<std::size_t>(k)] = std::abs(acc);
            }
            return out;
        };

        const auto mf_ref = corr_mag(ptr_ref);
        const auto mf_nxt = corr_mag(ptr_next);
        const int plen = 2 * max_slip + 1;
        std::vector<double> p_ref(static_cast<std::size_t>(plen));
        std::vector<double> p_nxt(static_cast<std::size_t>(plen));
        for (int i = 0; i < plen; ++i) {
            p_ref[static_cast<std::size_t>(i)] = mf_ref[static_cast<std::size_t>(i)] + mf_ref[static_cast<std::size_t>(D + i)];
            p_nxt[static_cast<std::size_t>(i)] = mf_nxt[static_cast<std::size_t>(i)] + mf_nxt[static_cast<std::size_t>(D + i)];
        }

        int best_lag = 0;
        double best_val = -1.0;
        for (int lag = -max_slip; lag <= max_slip; ++lag) {
            double v = 0.0;
            if (lag >= 0) {
                for (int i = 0; i < plen - lag; ++i) v += p_ref[static_cast<std::size_t>(i)] * p_nxt[static_cast<std::size_t>(i + lag)];
            } else {
                for (int i = 0; i < plen + lag; ++i) v += p_ref[static_cast<std::size_t>(i - lag)] * p_nxt[static_cast<std::size_t>(i)];
            }
            if (v > best_val) {
                best_val = v;
                best_lag = lag;
            }
        }
        return best_lag;
    }

    static std::pair<bool, std::vector<std::uint8_t>> decode_cw_llrs(
        const Spec& sp, const Band& bd, const std::vector<float>& llr, int cw_idx, std::uint32_t crc_mask) {
        const auto* sub = config::submode(sp.submode_name);
        const auto& cspec = codes::spec(*sub);
        const int n_sub = sub_per_cw(sp, bd);
        bool ok = true;
        std::vector<std::uint8_t> data;
        for (int si = 0; si < n_sub; ++si) {
            const std::size_t off = static_cast<std::size_t>(si * sub->coded_bits);
            if (off + static_cast<std::size_t>(sub->coded_bits) > llr.size()) {
                ok = false;
                break;
            }
            Mat<float> m(1, static_cast<std::size_t>(sub->coded_bits));
            std::copy_n(llr.begin() + static_cast<std::ptrdiff_t>(off), static_cast<std::size_t>(sub->coded_bits), m[0]);
            const std::array<std::uint32_t, 1> masks = {crc_mask};
            const std::array<int, 1> indices = {cw_idx * n_sub + si};
            const auto dec = codes::decode_many(cspec, m, masks, indices)[0];
            if (!dec.ok) ok = false;
            data.insert(data.end(), dec.data.begin(), dec.data.end());
        }
        return {ok, std::move(data)};
    }

    PacedDecode start_decode(const Trigger& trigger, std::uint32_t crc_mask) const {
        PacedDecode job;
        job.trigger = trigger;
        job.crc_mask = crc_mask;
        job.res.band = trigger.band;
        job.res.start = trigger.start;
        job.res.cfo = trigger.cfo;
        job.res.z_sq = trigger.z_sq;
        job.cfo = trigger.cfo;

        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        const std::int64_t ptr0 = trigger.start + b->pre_samples();
        const int n_blks_0 = b->blks_per_cw + 2 * b->hdr_blks;
        const int seg0_syms = n_blks_0 * b->n_frame() + 2 * b->n_uw;
        if (ptr0 < earliest || ptr0 + static_cast<std::int64_t>(seg0_syms) * sps > n_mf) {
            job.done = true;
            return job;
        }

        const auto eq0 = equalize_blocks(extract_syms_ring(ptr0, seg0_syms, job.cfo), *b, n_blks_0);
        job.cfo += eq0.df_fine;

        const auto hdr = decode_header(eq0, *b);
        job.res.cfo = job.cfo;
        job.res.header_score = hdr.score;
        job.res.header_margin = hdr.margin;
        job.res.header_corr = hdr.corr;
        const bool hdr_confident =
            (hdr.score > 0.0 && hdr.corr >= 0.35 && (hdr.margin / hdr.score) >= 0.12);
        const Spec* sp = hdr.spec;
        const int n_cw = hdr.n_cw;
        job.res.spec = sp;
        job.res.n_cw = n_cw;
        if (!sp) {
            job.done = true;
            return job;
        }

        job.block_mus.reserve(static_cast<std::size_t>(n_cw * b->blks_per_cw));
        for (int r = 0; r < b->blks_per_cw; ++r) {
            job.block_mus.push_back(eq0.mu[static_cast<std::size_t>(b->hdr_blks + r)]);
        }
        auto llr0 = demap_cw(eq0, b->hdr_blks, *sp, *b);
        auto [ok0, data0] = decode_cw_llrs(*sp, *b, llr0, 0, crc_mask);
        if (!ok0 && !hdr_confident) {
            job.res.spec = nullptr;
            job.res.n_cw = 0;
            job.done = true;
            return job;
        }
        job.res.payloads.push_back(std::move(data0));
        job.res.crc_ok.push_back(ok0);
        job.res.slips.push_back(0);
        job.res.cw_llrs.push_back(std::move(llr0));
        job.next_cw = 1;
        job.ptr_ref = ptr0;
        job.ptr_next_nom = ptr0 + static_cast<std::int64_t>(n_blks_0 * b->n_frame()) * sps;

        if (n_cw <= 1) {
            if (!job.block_mus.empty()) {
                const auto [mer, fade] = summarize_mus(job.block_mus);
                job.res.mer_db = mer;
                job.res.fade_db = fade;
            }
            job.done = true;
        }
        return job;
    }

    bool step_decode(PacedDecode& job) const {
        if (job.done || !job.res.spec || job.next_cw >= job.res.n_cw) {
            job.done = true;
            return false;
        }
        const int cw_syms = b->blks_per_cw * b->n_frame() + 2 * b->n_uw;
        const std::int64_t cw_stride = static_cast<std::int64_t>(b->blks_per_cw * b->n_frame()) * sps;
        const std::int64_t need = job.ptr_next_nom + static_cast<std::int64_t>(cw_syms) * sps + 16;
        if (n_mf < need) return false;

        const int cw = job.next_cw;
        const int ds = estimate_sample_slip_ring(job.ptr_ref, job.ptr_next_nom, job.cfo, 4);
        job.res.slips[static_cast<std::size_t>(cw - 1)] = ds;
        const std::int64_t ptr = job.ptr_next_nom + ds;
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));

        if (ptr < earliest || ptr + static_cast<std::int64_t>(cw_syms) * sps > n_mf) {
            job.res.payloads.emplace_back();
            job.res.crc_ok.push_back(false);
            job.res.slips.push_back(0);
            job.res.cw_llrs.emplace_back();
            job.ptr_next_nom = ptr + cw_stride;
        } else {
            const auto eq = equalize_blocks(extract_syms_ring(ptr, cw_syms, job.cfo), *b, b->blks_per_cw);
            job.cfo += eq.df_fine;
            for (int r = 0; r < b->blks_per_cw; ++r) {
                job.block_mus.push_back(eq.mu[static_cast<std::size_t>(r)]);
            }
            auto llr = demap_cw(eq, 0, *job.res.spec, *b);
            auto [ok, data] = decode_cw_llrs(*job.res.spec, *b, llr, cw, job.crc_mask);
            job.res.payloads.push_back(std::move(data));
            job.res.crc_ok.push_back(ok);
            job.res.slips.push_back(0);
            job.res.cw_llrs.push_back(std::move(llr));
            job.ptr_ref = ptr;
            job.ptr_next_nom = ptr + cw_stride;
        }

        ++job.next_cw;
        if (job.next_cw >= job.res.n_cw) {
            job.res.cfo = job.cfo;
            if (!job.block_mus.empty()) {
                const auto [mer, fade] = summarize_mus(job.block_mus);
                job.res.mer_db = mer;
                job.res.fade_db = fade;
            }
            job.done = true;
        }
        return true;
    }

    ReceiveResult receive(const Trigger& trigger, std::uint32_t crc_mask, int max_cw = MAX_CW) const {
        const int cw_lim = std::clamp(max_cw, 1, MAX_CW);
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        const std::int64_t lo = std::max(earliest, trigger.start - 16);
        const std::int64_t hi = std::min(n_mf, burst_end_sample(trigger, cw_lim) + 32);
        if (lo >= hi) return ReceiveResult{};
        const std::size_t len = static_cast<std::size_t>(hi - lo);
        std::vector<cd> z_mf_slice(len);
        for (std::size_t i = 0; i < len; ++i) {
            const cf v = z_mf_ring[static_cast<std::size_t>(lo + static_cast<std::int64_t>(i)) & mf_ring_mask];
            z_mf_slice[i] = cd(v.real(), v.imag());
        }
        return receive_from_mf(*b, z_mf_slice, lo, trigger, nullptr, 0, crc_mask);
    }
};

ReceiveResult redecode_llrs(const ReceiveResult& src, std::uint32_t crc_mask) {
    ReceiveResult out = src;
    out.payloads.clear();
    out.crc_ok.clear();
    if (!src.spec) return out;
    const auto* bd = band(src.spec->band);
    if (!bd) return out;
    const auto* sub = config::submode(src.spec->submode_name);
    const auto& cspec = codes::spec(*sub);
    const int n_sub = sub_per_cw(*src.spec, *bd);
    out.payloads.reserve(src.cw_llrs.size());
    out.crc_ok.reserve(src.cw_llrs.size());
    for (std::size_t cw = 0; cw < src.cw_llrs.size(); ++cw) {
        const auto& llr = src.cw_llrs[cw];
        if (llr.empty()) {
            out.payloads.emplace_back();
            out.crc_ok.push_back(false);
            continue;
        }
        bool ok = true;
        std::vector<std::uint8_t> data;
        for (int si = 0; si < n_sub; ++si) {
            const std::size_t off = static_cast<std::size_t>(si * sub->coded_bits);
            if (off + static_cast<std::size_t>(sub->coded_bits) > llr.size()) {
                ok = false;
                break;
            }
            Mat<float> m(1, static_cast<std::size_t>(sub->coded_bits));
            std::copy_n(llr.begin() + static_cast<std::ptrdiff_t>(off), static_cast<std::size_t>(sub->coded_bits), m[0]);
            const std::array<std::uint32_t, 1> masks = {crc_mask};
            const std::array<int, 1> indices = {static_cast<int>(cw) * n_sub + si};
            const auto dec = codes::decode_many(cspec, m, masks, indices)[0];
            if (!dec.ok) ok = false;
            data.insert(data.end(), dec.data.begin(), dec.data.end());
        }
        out.payloads.push_back(std::move(data));
        out.crc_ok.push_back(ok);
    }
    return out;
}

StreamDetector::StreamDetector(std::string_view band_name, double cfo_hz, double cfar_thresh)
    : impl_(std::make_unique<Impl>(band_name, cfo_hz, cfar_thresh)) {}

StreamDetector::~StreamDetector() = default;
StreamDetector::StreamDetector(StreamDetector&&) noexcept = default;
StreamDetector& StreamDetector::operator=(StreamDetector&&) noexcept = default;

void StreamDetector::reset(double cfo_hz) { impl_->reset(cfo_hz); }
std::int64_t StreamDetector::mf_samples() const { return impl_->n_mf; }
std::vector<Trigger> StreamDetector::feed(std::span<const double> rx_8k) { return impl_->feed(rx_8k); }
ReceiveResult StreamDetector::receive(const Trigger& trigger, std::uint32_t crc_mask, int max_cw) const { return impl_->receive(trigger, crc_mask, max_cw); }
PacedDecode StreamDetector::start_decode(const Trigger& trigger, std::uint32_t crc_mask) const { return impl_->start_decode(trigger, crc_mask); }
bool StreamDetector::step_decode(PacedDecode& job) const { return impl_->step_decode(job); }
std::int64_t StreamDetector::burst_end_sample(const Trigger& trigger, int n_cw) const { return impl_->burst_end_sample(trigger, n_cw); }

}  // namespace solo::scfde
