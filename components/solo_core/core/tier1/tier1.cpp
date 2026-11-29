// data2g/tier1.py: Structured 12-bit Tier-1 short-reply PHY (TailBitingTrellis12 on c16r25).
#include "tier1/tier1.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "cpm/cpm.hpp"

namespace solo::tier1 {

namespace {

constexpr double RAMP_S = 0.01;  // cpm.RAMP_S

const cpm::Grid& grid() {
    const auto* g = cpm::grid(GRID_NAME);
    if (!g) throw std::runtime_error("c16r25 grid missing");
    return *g;
}

}  // namespace

TailBitingTrellis12::TailBitingTrellis12(std::uint32_t key) : key_(key) {
    // Portable SplitMix64 matching data2g/tier1.py _splitmix64_branches(key)
    std::uint64_t z = (std::uint64_t{0x7E11} << 32) | static_cast<std::uint64_t>(key);
    std::size_t idx = 0;
    for (int w = 0; w < (64 * L) / 16; ++w) {
        z += 0x9E3779B97F4A7C15ULL;
        std::uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        for (int s = 0; s < 16; ++s) {
            branches_[idx++] = static_cast<std::uint8_t>((x >> (4 * s)) & 0xFU);
        }
    }

    int off = 0;
    for (int t = 0; t < 6; ++t) {
        step_flat_offs_[static_cast<std::size_t>(t)] = off;
        off += 64 * STEP_LENS[static_cast<std::size_t>(t)];
    }

    std::array<int, 16> count{};
    for (int prev = 0; prev < 16; ++prev) {
        for (int dib = 0; dib < 4; ++dib) {
            const int br = prev * 4 + dib;
            const int ns = ((prev << 2) | dib) & 0xF;
            const int k = count[static_cast<std::size_t>(ns)]++;
            in_prev_[static_cast<std::size_t>(ns)][static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(prev);
            in_br_[static_cast<std::size_t>(ns)][static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(br);
        }
    }
}

std::array<int, L> TailBitingTrellis12::encode_tones(int msg) const {
    if (msg < 0 || msg >= N_WORDS) {
        throw std::invalid_argument("Tier-1 message out of range 0..4095");
    }
    std::array<int, 6> dibits{};
    for (int t = 0; t < 6; ++t) {
        dibits[static_cast<std::size_t>(t)] = (msg >> (10 - 2 * t)) & 3;
    }
    int s = (dibits[4] << 2) | dibits[5];
    std::array<int, L> out{};
    int pos = 0;
    for (int t = 0; t < 6; ++t) {
        const int sl = STEP_LENS[static_cast<std::size_t>(t)];
        const int br = s * 4 + dibits[static_cast<std::size_t>(t)];
        const int base = step_flat_offs_[static_cast<std::size_t>(t)] + br * sl;
        for (int k = 0; k < sl; ++k) {
            out[static_cast<std::size_t>(pos++)] = static_cast<int>(branches_[static_cast<std::size_t>(base + k)]);
        }
        s = ((s << 2) | dibits[static_cast<std::size_t>(t)]) & 0xF;
    }
    return out;
}

double TailBitingTrellis12::max_score_only(const Mat<double>& T_llr, int n_pos) const {
    return decode_matrix(T_llr, n_pos).score;
}

DecodeResult TailBitingTrellis12::decode_matrix(const Mat<double>& T_llr, int n_pos) const {
    if (n_pos <= 0) {
        return DecodeResult{-std::numeric_limits<double>::infinity(), -1, 0};
    }

    // Convert the active LLR window to contiguous float once (stays in L1 cache).
    const std::size_t n_rows = std::min<std::size_t>(T_llr.rows, static_cast<std::size_t>(n_pos + L));
    std::vector<float> llr_f(n_rows * 16U);
    for (std::size_t r = 0; r < n_rows; ++r) {
        const double* src = T_llr[r];
        float* dst = llr_f.data() + r * 16U;
        for (int c = 0; c < 16; ++c) dst[c] = static_cast<float>(src[c]);
    }

    auto compute_bm_f = [&](int t, int p, std::array<float, 64>& bm) {
        const int sl = STEP_LENS[static_cast<std::size_t>(t)];
        const int row0 = p + STEP_OFFS[static_cast<std::size_t>(t)];
        const int flat0 = step_flat_offs_[static_cast<std::size_t>(t)];
        for (int br = 0; br < 64; ++br) {
            const int base = flat0 + br * sl;
            float sum = 0.0f;
            for (int k = 0; k < sl; ++k) {
                const int tone = static_cast<int>(branches_[static_cast<std::size_t>(base + k)]);
                sum += llr_f[static_cast<std::size_t>(row0 + k) * 16U + static_cast<std::size_t>(tone)];
            }
            bm[static_cast<std::size_t>(br)] = sum;
        }
    };

    float best_score_f = -std::numeric_limits<float>::infinity();
    int best_p = 0;
    int best_s0 = 0;

    // Transposed float DP indexed as dp[state][s0]: the inner s0=0..15 loop is contiguous,
    // branchless, and auto-vectorizes to 4-wide NEON/SSE without traceback stores.
    alignas(16) float buf_a[16][16];
    alignas(16) float buf_b[16][16];
    std::array<float, 64> bm0{};
    std::array<float, 64> bm1{};
    std::array<float, 64> bm{};

    for (int p = 0; p < n_pos; ++p) {
        // Steps t=0 and t=1: for a 4-bit shift register (2-bit input), each (s0, s2) pair has a
        // unique 2-step path via s1 = ((s0 << 2) | (s2 >> 2)) & 0xF, requiring zero max ops.
        compute_bm_f(0, p, bm0);
        compute_bm_f(1, p, bm1);
        for (int s2 = 0; s2 < 16; ++s2) {
            const int dib0 = s2 >> 2;
            const int dib1 = s2 & 3;
            float* dst = buf_a[s2];
            for (int s0 = 0; s0 < 16; ++s0) {
                const int s1 = ((s0 << 2) | dib0) & 0xF;
                dst[s0] = bm0[static_cast<std::size_t>(s0 * 4 + dib0)] +
                          bm1[static_cast<std::size_t>(s1 * 4 + dib1)];
            }
        }

        float (*cur)[16] = buf_a;
        float (*nxt)[16] = buf_b;
        for (int t = 2; t <= 4; ++t) {
            compute_bm_f(t, p, bm);
            for (int ns = 0; ns < 16; ++ns) {
                const auto& ip = in_prev_[static_cast<std::size_t>(ns)];
                const auto& ib = in_br_[static_cast<std::size_t>(ns)];
                const float* p0 = cur[ip[0]];
                const float* p1 = cur[ip[1]];
                const float* p2 = cur[ip[2]];
                const float* p3 = cur[ip[3]];
                const float b0 = bm[ib[0]];
                const float b1 = bm[ib[1]];
                const float b2 = bm[ib[2]];
                const float b3 = bm[ib[3]];
                float* dst = nxt[ns];
                for (int s0 = 0; s0 < 16; ++s0) {
                    const float v0 = p0[s0] + b0;
                    const float v1 = p1[s0] + b1;
                    const float v2 = p2[s0] + b2;
                    const float v3 = p3[s0] + b3;
                    const float m01 = (v0 > v1) ? v0 : v1;
                    const float m23 = (v2 > v3) ? v2 : v3;
                    dst[s0] = (m01 > m23) ? m01 : m23;
                }
            }
            std::swap(cur, nxt);
        }

        // Step t=5: only tail-biting endings (ns == s0) are valid.
        compute_bm_f(5, p, bm);
        for (int s0 = 0; s0 < 16; ++s0) {
            const auto& ip = in_prev_[static_cast<std::size_t>(s0)];
            const auto& ib = in_br_[static_cast<std::size_t>(s0)];
            const float v0 = cur[ip[0]][s0] + bm[ib[0]];
            const float v1 = cur[ip[1]][s0] + bm[ib[1]];
            const float v2 = cur[ip[2]][s0] + bm[ib[2]];
            const float v3 = cur[ip[3]][s0] + bm[ib[3]];
            const float m01 = (v0 > v1) ? v0 : v1;
            const float m23 = (v2 > v3) ? v2 : v3;
            const float sc = (m01 > m23) ? m01 : m23;
            if (sc > best_score_f) {
                best_score_f = sc;
                best_p = p;
                best_s0 = s0;
            }
        }
    }

    // Reconstruct the exact double score and winning 12-bit message once for (best_p, best_s0).
    constexpr double NEG_INF = -1e9;
    std::array<double, 16> dp_d{};
    std::array<double, 16> nxt_d{};
    std::array<std::array<std::uint8_t, 16>, 6> tb_d{};
    std::array<double, 64> bm_d{};
    dp_d.fill(NEG_INF);
    dp_d[static_cast<std::size_t>(best_s0)] = 0.0;

    for (int t = 0; t < 6; ++t) {
        const int sl = STEP_LENS[static_cast<std::size_t>(t)];
        const int row0 = best_p + STEP_OFFS[static_cast<std::size_t>(t)];
        const int flat0 = step_flat_offs_[static_cast<std::size_t>(t)];
        for (int br = 0; br < 64; ++br) {
            const int base = flat0 + br * sl;
            double sum = 0.0;
            for (int k = 0; k < sl; ++k) {
                const int tone = static_cast<int>(branches_[static_cast<std::size_t>(base + k)]);
                sum += T_llr[static_cast<std::size_t>(row0 + k)][static_cast<std::size_t>(tone)];
            }
            bm_d[static_cast<std::size_t>(br)] = sum;
        }
        auto& tb_row = tb_d[static_cast<std::size_t>(t)];
        for (int ns = 0; ns < 16; ++ns) {
            const auto& ip = in_prev_[static_cast<std::size_t>(ns)];
            const auto& ib = in_br_[static_cast<std::size_t>(ns)];
            double bval = dp_d[ip[0]] + bm_d[ib[0]];
            std::uint8_t bi = 0;
            for (int k = 1; k < 4; ++k) {
                const double v = dp_d[ip[static_cast<std::size_t>(k)]] + bm_d[ib[static_cast<std::size_t>(k)]];
                if (v > bval) {
                    bval = v;
                    bi = static_cast<std::uint8_t>(k);
                }
            }
            nxt_d[static_cast<std::size_t>(ns)] = bval;
            tb_row[static_cast<std::size_t>(ns)] = bi;
        }
        dp_d = nxt_d;
    }

    const double best_score = dp_d[static_cast<std::size_t>(best_s0)];
    int s = best_s0;
    std::array<int, 6> dibits{};
    for (int t = 5; t >= 0; --t) {
        const std::uint8_t in_idx = tb_d[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)];
        const std::uint8_t br_idx = in_br_[static_cast<std::size_t>(s)][in_idx];
        dibits[static_cast<std::size_t>(t)] = static_cast<int>(br_idx & 3U);
        s = static_cast<int>(in_prev_[static_cast<std::size_t>(s)][in_idx]);
    }
    int msg = 0;
    for (int d : dibits) {
        msg = (msg << 2) | d;
    }
    return DecodeResult{best_score, msg, best_p};
}

double burst_seconds() {
    return static_cast<double>(L) / grid().rate + 2.0 * RAMP_S;
}

std::vector<double> modulate(int msg, std::uint32_t key, int cap) {
    const auto& g = grid();
    const TailBitingTrellis12 tb(key);
    const auto seq = tb.encode_tones(msg);
    const auto raw = cpm::tones(g, std::span<const int>(seq.data(), seq.size()), cpm::tx_filter(g, cap).glide);
    return cpm::bandpass(g, raw, cap);
}

std::optional<ReceiveResult> receive(
    std::span<const double> x,
    std::int64_t lo,
    std::int64_t hi,
    double cfo,
    std::uint32_t key,
    std::optional<double> threshold) {
    const std::array<std::uint32_t, 1> keys = {key};
    const auto mk = receive_multi_key(x, lo, hi, cfo, keys, threshold);
    if (!mk.has_value()) return std::nullopt;
    return mk->rx;
}

const TailBitingTrellis12& Cache::trellis(std::uint32_t key) {
    for (const auto& [k, tb] : trellises_) {
        if (k == key) return tb;
    }
    trellises_.emplace_back(key, TailBitingTrellis12(key));
    return trellises_.back().second;
}

void Cache::clear_bins() {
    cfo_valid_ = false;
    align_mod_ = -1;
    start_abs_.fill(0);
    for (auto& v : e_flat_) v.clear();
}

void Cache::clear_all() {
    clear_bins();
    trellises_.clear();
}

Mat<double> Cache::energies(std::span<const double> x, std::int64_t x_origin,
                            std::int64_t start_rel, int n_rows, double cfo) {
    const auto& g = grid();
    if (n_rows <= 0 || start_rel < 0) {
        return cpm::energies(g, x, start_rel, std::max(0, n_rows), cfo, 0);
    }
    const int Q = g.T / 4;
    const std::int64_t abs_s0 = x_origin + start_rel;
    const int mod_q = static_cast<int>(((abs_s0 % Q) + Q) % Q);
    const int ph = static_cast<int>((((abs_s0 - mod_q) / Q) % 4 + 4) % 4);
    if (!cfo_valid_ || cfo != cfo_hz_ || mod_q != align_mod_) {
        clear_bins();
        cfo_hz_ = cfo;
        cfo_valid_ = true;
        align_mod_ = mod_q;
    }

    const int n_full = static_cast<int>(std::clamp<std::int64_t>(
        (static_cast<std::int64_t>(x.size()) - start_rel) / g.T, 0, n_rows));
    auto& flat = e_flat_[static_cast<std::size_t>(ph)];
    std::size_t have = flat.size() / 16U;

    if (n_full > 0) {
        if (have == 0 || abs_s0 < start_abs_[static_cast<std::size_t>(ph)] ||
            abs_s0 > start_abs_[static_cast<std::size_t>(ph)] + static_cast<std::int64_t>(have) * g.T) {
            const Mat<double> E_full = cpm::energies(g, x, start_rel, n_full, cfo, 0);
            start_abs_[static_cast<std::size_t>(ph)] = abs_s0;
            flat = E_full.data;
        } else {
            if (abs_s0 > start_abs_[static_cast<std::size_t>(ph)]) {
                const std::size_t drop = static_cast<std::size_t>((abs_s0 - start_abs_[static_cast<std::size_t>(ph)]) / g.T);
                if (drop > 0) {
                    flat.erase(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(drop * 16U));
                    start_abs_[static_cast<std::size_t>(ph)] = abs_s0;
                    have -= drop;
                }
            }
            if (have < static_cast<std::size_t>(n_full)) {
                const int miss = n_full - static_cast<int>(have);
                const std::int64_t tail_rel = start_rel + static_cast<std::int64_t>(have) * g.T;
                const Mat<double> E_tail = cpm::energies(g, x, tail_rel, miss, cfo, 0);
                flat.insert(flat.end(), E_tail.data.begin(), E_tail.data.end());
            }
        }
    }

    Mat<double> out(static_cast<std::size_t>(n_rows), 16U);
    if (n_full > 0) {
        std::copy_n(flat.data(), static_cast<std::size_t>(n_full) * 16U, out.data.data());
    }
    if (n_rows > n_full) {
        const Mat<double> E_part = cpm::energies(
            g, x, start_rel + static_cast<std::int64_t>(n_full) * g.T, n_rows - n_full, cfo, 0);
        std::copy_n(E_part.data.data(), E_part.data.size(),
                    out.data.data() + static_cast<std::size_t>(n_full) * 16U);
    }
    return out;
}

std::optional<MultiKeyResult> receive_multi_key(
    std::span<const double> x,
    std::int64_t lo,
    std::int64_t hi,
    double cfo,
    std::span<const std::uint32_t> keys,
    std::optional<double> threshold,
    Cache* cache,
    std::int64_t x_origin) {
    if (keys.empty()) return std::nullopt;
    const auto& g = grid();
    std::vector<TailBitingTrellis12> owned_tbs;
    std::vector<const TailBitingTrellis12*> tb_ptrs;
    tb_ptrs.reserve(keys.size());
    if (cache) {
        for (std::uint32_t k : keys) tb_ptrs.push_back(&cache->trellis(k));
    } else {
        owned_tbs.reserve(keys.size());
        for (std::uint32_t k : keys) owned_tbs.emplace_back(k);
        for (const auto& tb : owned_tbs) tb_ptrs.push_back(&tb);
    }

    auto eval_grid = [&](std::int64_t w_lo, std::int64_t w_hi, int phase_step,
                         std::span<const double> cfo_offs, std::span<const std::size_t> key_idxs,
                         double& out_sc, std::size_t& out_ki, int& out_msg,
                         std::int64_t& out_start, double& out_cfo,
                         std::vector<double>* per_key_best, std::vector<std::int64_t>* per_key_start) {
        for (int p = 0; p < g.T; p += phase_step) {
            if (w_hi < w_lo + p) continue;
            const int np_p = static_cast<int>((w_hi - (w_lo + p)) / g.T) + 1;
            if (np_p <= 0) continue;
            for (double df : cfo_offs) {
                const double f_try = cfo + df * g.rate;
                const Mat<double> E = (cache && df == 0.0)
                    ? cache->energies(x, x_origin, w_lo + p, np_p + L, f_try)
                    : cpm::energies(g, x, w_lo + p, np_p + L, f_try, 0);
                const auto T_llr = cpm::tone_llr(g, E);
                for (std::size_t ki : key_idxs) {
                    const auto dec = tb_ptrs[ki]->decode_matrix(T_llr, np_p);
                    const std::int64_t st = w_lo + p + static_cast<std::int64_t>(dec.pos_idx) * g.T;
                    if (per_key_best && dec.score > (*per_key_best)[ki]) {
                        (*per_key_best)[ki] = dec.score;
                        (*per_key_start)[ki] = st;
                    }
                    if (dec.score > out_sc) {
                        out_sc = dec.score;
                        out_ki = ki;
                        out_msg = dec.msg;
                        out_start = st;
                        out_cfo = f_try;
                    }
                }
            }
        }
    };

    std::vector<std::size_t> all_keys(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) all_keys[i] = i;

    double best_sc = -std::numeric_limits<double>::infinity();
    std::size_t best_ki = 0;
    int best_msg = -1;
    std::int64_t best_start = lo;
    double best_cfo = cfo;

    if (threshold.has_value()) {
        // Stage 1 (coarse): 4 timing phases (0, T/4, T/2, 3T/4) x 1 CFO (0.0) = 4 grids instead of 12 (3x speedup).
        // Worst-case T/8 timing + 1/16 CFO loss is < 0.3 dB, so even near-threshold (-18 dB) hits stay well above
        // noise peaks and clear coarse_gate = min(22.0, *threshold - 5.0) for Stage 2 (+-2 sym, 3-CFO) refinement (Q25).
        const double coarse_gate = std::min(22.0, *threshold - 5.0);
        constexpr std::array<double, 1> coarse_cfos = {0.0};
        std::vector<double> key_best(keys.size(), -std::numeric_limits<double>::infinity());
        std::vector<std::int64_t> key_start(keys.size(), lo);
        eval_grid(lo, hi, g.T / 4, coarse_cfos, all_keys,
                  best_sc, best_ki, best_msg, best_start, best_cfo, &key_best, &key_start);

        if (best_sc < coarse_gate) {
            return std::nullopt;
        }

        // Stage 2 (fine): full 4 phases x 3 CFOs around each candidate key's coarse peak (+-2 symbols).
        for (std::size_t ki = 0; ki < keys.size(); ++ki) {
            if (key_best[ki] < coarse_gate) continue;
            const std::int64_t f_lo = std::max(lo, key_start[ki] - 2 * static_cast<std::int64_t>(g.T));
            const std::int64_t f_hi = std::min(hi, key_start[ki] + 2 * static_cast<std::int64_t>(g.T));
            const std::array<std::size_t, 1> one_key = {ki};
            eval_grid(f_lo, f_hi, g.T / 4, CFOS, one_key,
                      best_sc, best_ki, best_msg, best_start, best_cfo, nullptr, nullptr);
        }
        if (best_sc < *threshold) {
            return std::nullopt;
        }
        return MultiKeyResult{best_ki, ReceiveResult{best_msg, best_sc, best_start, best_cfo}};
    }

    eval_grid(lo, hi, g.T / 4, CFOS, all_keys,
              best_sc, best_ki, best_msg, best_start, best_cfo, nullptr, nullptr);
    return MultiKeyResult{best_ki, ReceiveResult{best_msg, best_sc, best_start, best_cfo}};
}

}  // namespace solo::tier1
