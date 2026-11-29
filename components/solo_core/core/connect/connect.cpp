// data2g/connect.py: Compact 12-byte idle-only CONNECT PHY (c8r50 primary + c16r25 fallback).
#include "connect/connect.hpp"
#include "connect/connect_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "codes/codes.hpp"
#include "cpm/cpm.hpp"

namespace solo::connect {

namespace {

constexpr double RAMP_S = 0.01;

const codes::Spec& connect_spec(std::string_view grid_name) {
    static const codes::Spec SPEC_C8R50 = {
        "connect-c8r50-12b", true, CTL_K, 240, 3, 24, PAYLOAD_BYTES,
        tables::PERM_C8R50, tables::INFO_POS_C8R50, nullptr,
    };
    static const codes::Spec SPEC_C16R25 = {
        "connect-c16r25-12b", true, CTL_K, 360, 4, 24, PAYLOAD_BYTES,
        tables::PERM_C16R25, tables::INFO_POS_C16R25, nullptr,
    };
    if (grid_name == "c8r50") return SPEC_C8R50;
    if (grid_name == "c16r25") return SPEC_C16R25;
    throw std::invalid_argument("Unsupported connect grid");
}

std::span<const int> sync_tones(std::string_view grid_name) {
    if (grid_name == "c8r50") return tables::SYNC_C8R50;
    if (grid_name == "c16r25") return tables::SYNC_C16R25;
    throw std::invalid_argument("Unsupported connect grid");
}

const cpm::Grid& grid_of(std::string_view grid_name) {
    const auto* g = cpm::grid(grid_name);
    if (!g) throw std::invalid_argument("Missing CPM grid");
    return *g;
}

std::optional<ReceiveResult> finish_receive(
    std::span<const double> y,
    std::string_view grid_name,
    const codes::Spec& spec,
    const cpm::Grid& g,
    std::span<const int> st,
    int n_data,
    std::int64_t best_pos,
    double best_cfo,
    double init_best_sc) {
    const double fine_step = g.rate / 16.0;
    double best_fine_sc = init_best_sc;
    double best_fine_cfo = best_cfo;
    for (double df : {-fine_step, 0.0, fine_step}) {
        const double f_try = best_cfo + df;
        const auto Z_s = cpm::bins(g, y, best_pos, N_SYNC, f_try);
        Mat<double> E_s(Z_s.rows, Z_s.cols);
        for (std::size_t r = 0; r < Z_s.rows; ++r) {
            for (std::size_t c = 0; c < Z_s.cols; ++c) {
                const auto z = Z_s[r][c];
                E_s[r][c] = z.real() * z.real() + z.imag() * z.imag();
            }
        }
        const auto T_s = cpm::tone_llr(g, E_s);
        double sc = 0.0;
        for (int j = 0; j < N_SYNC; ++j) {
            sc += T_s[static_cast<std::size_t>(j)][static_cast<std::size_t>(st[static_cast<std::size_t>(j)])];
        }
        if (sc > best_fine_sc) {
            best_fine_sc = sc;
            best_fine_cfo = f_try;
        }
    }

    const auto Z_d = cpm::bins(g, y, best_pos + static_cast<std::int64_t>(N_SYNC) * g.T, n_data, best_fine_cfo);
    Mat<double> E_d(Z_d.rows, Z_d.cols);
    for (std::size_t r = 0; r < Z_d.rows; ++r) {
        for (std::size_t c = 0; c < Z_d.cols; ++c) {
            const auto z = Z_d[r][c];
            E_d[r][c] = z.real() * z.real() + z.imag() * z.imag();
        }
    }
    const auto bit_llrs = cpm::llrs(g, E_d);
    Mat<float> soft_f(1, bit_llrs.size());
    for (std::size_t i = 0; i < bit_llrs.size(); ++i) {
        soft_f[0][i] = static_cast<float>(bit_llrs[i]);
    }
    const auto dec = codes::decode_many(spec, soft_f);
    if (dec.empty() || !dec[0].ok || static_cast<int>(dec[0].data.size()) != PAYLOAD_BYTES) {
        return std::nullopt;
    }

    const auto meas = cpm::measure(g, E_d, n_data);
    ReceiveResult out;
    out.grid = std::string(grid_name);
    for (int i = 0; i < PAYLOAD_BYTES; ++i) out.payload[static_cast<std::size_t>(i)] = dec[0].data[static_cast<std::size_t>(i)];
    out.start = best_pos;
    out.cfo = best_fine_cfo;
    out.sync_score = best_fine_sc;
    out.snr_est = meas.snr_est;
    out.spread_est = meas.spread_est;
    return out;
}

}  // namespace

double burst_seconds(std::string_view grid_name) {
    const auto& spec = connect_spec(grid_name);
    const auto& g = grid_of(grid_name);
    const int n_data = spec.coded_bits / g.bits;
    return static_cast<double>(N_SYNC + n_data) / g.rate + 2.0 * RAMP_S;
}

std::vector<double> modulate_raw(std::span<const std::uint8_t> payload, std::string_view grid_name, int cap) {
    if (static_cast<int>(payload.size()) != PAYLOAD_BYTES) {
        throw std::invalid_argument("Compact CONNECT payload must be 12 bytes");
    }
    const auto& spec = connect_spec(grid_name);
    const auto& g = grid_of(grid_name);
    const auto coded = codes::encode(spec, payload, 0, 0, 0);
    const auto data_tones = cpm::to_tones(g, coded);
    const auto st = sync_tones(grid_name);
    std::vector<int> seq;
    seq.reserve(st.size() + data_tones.size());
    seq.insert(seq.end(), st.begin(), st.end());
    seq.insert(seq.end(), data_tones.begin(), data_tones.end());
    return cpm::tones(g, seq, cpm::tx_filter(g, cap).glide);
}

std::vector<double> modulate(std::span<const std::uint8_t> payload, std::string_view grid_name, int cap) {
    const auto& g = grid_of(grid_name);
    return cpm::bandpass(g, modulate_raw(payload, grid_name, cap), cap);
}

std::optional<ReceiveResult> receive(
    std::span<const double> y,
    std::string_view grid_name,
    std::span<const double> cfo_grid_hz) {
    const auto& spec = connect_spec(grid_name);
    const auto& g = grid_of(grid_name);
    const auto st = sync_tones(grid_name);
    const int n_data = spec.coded_bits / g.bits;
    const int n_max = static_cast<int>(y.size()) / g.T - (N_SYNC + n_data);
    if (n_max <= 0) return std::nullopt;

    std::vector<double> default_cfo;
    if (cfo_grid_hz.empty()) {
        const double step = g.rate / 4.0;
        for (double f = -25.0; f <= 25.0 + 1e-6; f += step) default_cfo.push_back(f);
        cfo_grid_hz = default_cfo;
    }

    double best_sc = -std::numeric_limits<double>::infinity();
    std::int64_t best_pos = 0;
    double best_cfo = 0.0;
    const int p_step = g.T / 4;

    for (int p = 0; p < g.T; p += p_step) {
        for (double f_hz : cfo_grid_hz) {
            const auto Z = cpm::bins(g, y, p, n_max + N_SYNC, f_hz);
            Mat<double> E(Z.rows, Z.cols);
            for (std::size_t r = 0; r < Z.rows; ++r) {
                for (std::size_t c = 0; c < Z.cols; ++c) {
                    const auto z = Z[r][c];
                    E[r][c] = z.real() * z.real() + z.imag() * z.imag();
                }
            }
            const auto T_llr = cpm::tone_llr(g, E);
            for (int k = 0; k < n_max; ++k) {
                double sc = 0.0;
                for (int j = 0; j < N_SYNC; ++j) {
                    sc += T_llr[static_cast<std::size_t>(k + j)][static_cast<std::size_t>(st[static_cast<std::size_t>(j)])];
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    best_pos = static_cast<std::int64_t>(p) + static_cast<std::int64_t>(k) * g.T;
                    best_cfo = f_hz;
                }
            }
        }
    }

    return finish_receive(y, grid_name, spec, g, st, n_data, best_pos, best_cfo, best_sc);
}

std::optional<ReceiveResult> receive_tracked(
    std::span<const double> x,
    std::int64_t x0,
    std::int64_t lo_abs,
    std::int64_t hi_abs,
    std::string_view grid_name,
    const cpm::CoarseTrack& track,
    std::span<const double> cfo_grid_hz) {
    const auto& spec = connect_spec(grid_name);
    const auto& g = grid_of(grid_name);
    const auto st = sync_tones(grid_name);
    const int n_data = spec.coded_bits / g.bits;
    const std::int64_t T = g.T;
    const std::int64_t total_samps = static_cast<std::int64_t>(N_SYNC + n_data) * T;
    const std::int64_t x_end = x0 + static_cast<std::int64_t>(x.size());

    lo_abs = std::max(lo_abs, x0);
    hi_abs = std::min(hi_abs, x_end - total_samps + 1);
    if (hi_abs <= lo_abs) return std::nullopt;

    std::vector<double> default_cfo;
    if (cfo_grid_hz.empty()) {
        const double step = g.rate / 4.0;
        for (double f = -25.0; f <= 25.0 + 1e-6; f += step) default_cfo.push_back(f);
        cfo_grid_hz = default_cfo;
    }

    struct CfoCol {
        int col_base;
        double f_hz;
    };
    const int nb = g.m + 2 * track.extra;
    const double q_step = g.rate * 0.25;
    std::vector<CfoCol> cols;
    cols.reserve(cfo_grid_hz.size());
    for (double f_hz : cfo_grid_hz) {
        const std::int64_t fq = std::llround(f_hz / q_step);
        const int q = static_cast<int>(((fq % 4) + 4) % 4);
        const int dk = static_cast<int>((fq - q) / 4) + track.extra;
        if (dk < 0 || dk > 2 * track.extra) continue;
        const int base = q * nb + dk;
        const double f_grid = static_cast<double>(fq) * q_step;
        bool dup = false;
        for (const auto& c : cols) {
            if (c.col_base == base) { dup = true; break; }
        }
        if (!dup) cols.push_back({base, f_grid});
    }
    if (cols.empty()) return std::nullopt;

    const auto phases = track.rows(lo_abs, hi_abs + static_cast<std::int64_t>(N_SYNC) * T);
    double best_share = -1.0;
    std::int64_t best_pos_abs = 0;
    double best_cfo = 0.0;

    for (const auto& [off, E4] : phases) {
        const std::int64_t n = static_cast<std::int64_t>(E4.rows);
        if (n < N_SYNC) continue;
        const std::int64_t J = n - N_SYNC + 1;
        for (std::int64_t j = 0; j < J; ++j) {
            const std::int64_t s_abs = lo_abs + off + j * T;
            if (s_abs < lo_abs || s_abs >= hi_abs) continue;
            for (const auto& cc : cols) {
                double acc = 0.0;
                for (int r = 0; r < N_SYNC; ++r) {
                    acc += E4[static_cast<std::size_t>(j + r)][static_cast<std::size_t>(cc.col_base + st[static_cast<std::size_t>(r)])];
                }
                const double sc = acc / static_cast<double>(N_SYNC);
                if (sc > best_share) {
                    best_share = sc;
                    best_pos_abs = s_abs;
                    best_cfo = cc.f_hz;
                }
            }
        }
    }

    // Calibrated coarse sync-share pre-gate (Q10 / Q19): noise mean is 1/nb (std ~0.16/nb over 32 syms).
    // 1.65/nb for c16r25 (~4.1 sigma) preserves awgn-21 PEP-5 (~-16 dB RMS) floor acquisition while
    // skipping >98% of pure-noise hops so IDLE/LISTEN stays well below the 20% Pi 3B+ budget.
    const double pregate = (grid_name == "c16r25" ? 1.65 : 1.75) / static_cast<double>(nb);
    if (best_share < pregate) return std::nullopt;

    const std::int64_t best_pos_rel = best_pos_abs - x0;
    if (best_pos_rel < 0 || best_pos_rel + total_samps > static_cast<std::int64_t>(x.size())) {
        return std::nullopt;
    }
    return finish_receive(x, grid_name, spec, g, st, n_data, best_pos_rel, best_cfo, -std::numeric_limits<double>::infinity());
}

}  // namespace solo::connect
