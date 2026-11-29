// Float32 idle CONNECT listener prototype; see connectf.hpp. Ports native/core/cpm (CoarseTrack, coarse_rows,
// shares, bins, tone_gain, tone_llr, llrs/bit_llrs) and native/core/connect (receive_tracked, finish_receive).
#include "connectf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace c1f {

Prof prof;
void* (*big_alloc)(std::size_t) = std::malloc;
void (*big_free)(void*) = std::free;
static std::uint64_t zero_ticks() { return 0; }
std::uint64_t (*now_ticks)() = zero_ticks;

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr int MAXM = 32;

// 16th roots of unity, e^{-2 pi i k / 16}
struct Roots {
    float re[16], im[16];
    Roots() {
        for (int k = 0; k < 16; ++k) re[k] = static_cast<float>(std::cos(-2 * PI * k / 16)), im[k] = static_cast<float>(std::sin(-2 * PI * k / 16));
    }
};
const Roots& roots() {
    static const Roots r;
    return r;
}

float median_inplace(float* v, std::size_t n) {
    const std::size_t h = n / 2;
    std::nth_element(v, v + h, v + n);
    if (n % 2) return v[h];
    const float hi = v[h], lo = *std::max_element(v, v + h);
    return (lo + hi) / 2;
}

float logaddexpf(float x, float y) {
    if (x == y) return x + 0.69314718f;
    const float d = x - y;
    return d > 0 ? x + std::log1p(std::exp(-d)) : y + std::log1p(std::exp(d));
}

// cpm.tone_gain on rows x m energies: metric(e, k) = e * gain[k] - off[k] (flat: off 0, gain = scale).
struct Gain {
    float gain[MAXM], off[MAXM];
};
Gain tone_gain(const GridP& g, const float* E, std::size_t rows, std::size_t m, std::vector<float>& scratch) {
    scratch.resize(std::max<std::size_t>(rows * m, 1));
    std::size_t nv = 0;
    float row[MAXM];
    float mtop = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(row, E + r * m, m * sizeof(float));
        std::sort(row, row + m);
        mtop += row[m - 1];
        std::memcpy(scratch.data() + nv, row, (m - 1) * sizeof(float));
        nv += m - 1;
    }
    mtop /= static_cast<float>(rows);
    float n0 = median_inplace(scratch.data(), nv) / 0.69314718f;
    n0 = std::max(n0, 1e-12f * mtop + 1e-30f);
    float med[MAXM];
    for (std::size_t k = 0; k < m; ++k) {
        for (std::size_t r = 0; r < rows; ++r) scratch[r] = E[r * m + k];
        med[k] = median_inplace(scratch.data(), rows);
    }
    float srt[MAXM];
    std::memcpy(srt, med, m * sizeof(float));
    const float ref = median_inplace(srt, m);
    const float bar = ref * (1 + static_cast<float>(g.floor_sigmas) * 1.44f / std::sqrt(static_cast<float>(rows)));
    float nb[MAXM];
    bool any = false;
    for (std::size_t k = 0; k < m; ++k) {
        nb[k] = n0;
        if (med[k] > bar) nb[k] = n0 * (med[k] / ref), any = true;
    }
    auto spill = [&](float w0, float es, const float* wk) {
        float acc = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            const float* e = E + r * m;
            std::size_t a = 0;
            float av = wk ? e[0] * wk[0] : e[0];
            for (std::size_t k = 1; k < m; ++k) {
                const float v = wk ? e[k] * wk[k] : e[k];
                if (v > av) av = v, a = k;
            }
            const float lft = a > 0 ? (wk ? e[a - 1] * wk[a - 1] : e[a - 1]) : w0;
            const float rgt = a + 1 < m ? (wk ? e[a + 1] * wk[a + 1] : e[a + 1]) : w0;
            acc += lft + rgt - 2 * w0;
        }
        return std::clamp(acc / static_cast<float>(rows) / 2 / es, 0.0f, 1.0f);
    };
    Gain out;
    if (any) {
        float wk[MAXM];
        for (std::size_t k = 0; k < m; ++k) wk[k] = n0 / nb[k];
        float mt = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            float mx = E[r * m] * wk[0];
            for (std::size_t k = 1; k < m; ++k) mx = std::max(mx, E[r * m + k] * wk[k]);
            mt += mx;
        }
        const float es = std::max(mt / static_cast<float>(rows) - n0, 1e-3f * n0);
        const float sp = spill(n0, es, wk) * es;
        for (std::size_t k = 0; k < m; ++k) {
            const float n = nb[k] + sp;
            out.gain[k] = es / (n + es) / n;
            out.off[k] = std::log1p(es / n);
        }
    } else {
        const float es = std::max(mtop - n0, 1e-3f * n0);
        const float n = n0 + spill(n0, es, nullptr) * es;
        for (std::size_t k = 0; k < m; ++k) out.gain[k] = es / (n + es) / n, out.off[k] = 0;
    }
    return out;
}

// cpm.tone_llr in place.
void tone_llr(const GridP& g, float* E, std::size_t rows, std::size_t m, std::vector<float>& scratch) {
    const Gain tg = tone_gain(g, E, rows, m, scratch);
    const float lm = std::log(static_cast<float>(m));
    const float keep = std::log1p(-static_cast<float>(g.llr_eps)), floor_ = std::log(static_cast<float>(g.llr_eps));
    for (std::size_t r = 0; r < rows; ++r) {
        float* e = E + r * m;
        float t[MAXM];
        for (std::size_t k = 0; k < m; ++k) t[k] = e[k] * tg.gain[k] - tg.off[k];
        float tot = t[0];
        for (std::size_t k = 1; k < m; ++k) tot = logaddexpf(tot, t[k]);
        for (std::size_t k = 0; k < m; ++k) e[k] = logaddexpf(keep + (t[k] - tot + lm), floor_);
    }
}

// cpm.llrs: rows x m energies -> rows * bits coded-bit LLRs, mapping order.
std::vector<float> bit_llrs(const GridP& g, const float* E, std::size_t rows, std::vector<float>& scratch) {
    const std::size_t m = static_cast<std::size_t>(g.m);
    const Gain tg = tone_gain(g, E, rows, m, scratch);
    int label[MAXM];
    for (int i = 0; i < g.m; ++i) label[i ^ (i >> 1)] = i;
    std::vector<float> out(rows * static_cast<std::size_t>(g.bits));
    for (std::size_t r = 0; r < rows; ++r)
        for (int b = 0; b < g.bits; ++b) {
            float l[2] = {0, 0};
            bool any[2] = {false, false};
            for (int t = 0; t < g.m; ++t) {
                const int bit = (label[t] >> (g.bits - 1 - b)) & 1;
                const float v = E[r * m + static_cast<std::size_t>(t)] * tg.gain[t] - tg.off[t];
                l[bit] = any[bit] ? logaddexpf(l[bit], v) : v;
                any[bit] = true;
            }
            out[r * static_cast<std::size_t>(g.bits) + static_cast<std::size_t>(b)] = l[0] - l[1];
        }
    return out;
}

// cpm.bins' energies: n_sym rows of T samples from x[start + r T] (zero outside x), mixed by f0 + cfo, bins 0..m-1.
// Energies only: |Z_k|^2 with Z_k = sum_n x[s0 + n] e^{-2 pi i f_k n / fs}, f_k = f0 + cfo + k R (real x, so the
// sign of the frequency doesn't matter). Goertzel per bin: one multiply and two adds a sample, no kernel table.
// Four bins at a time for independent recurrences (m is 8 or 16).
void bins_energy(const GridP& g, std::span<const float> x, std::int64_t start, int n_sym, double cfo, float* E) {
    const int T = g.T, m = g.m;
    static float buf[320];  // static: internal RAM on the S3; single-threaded prototype; T <= 320
    auto tk = now_ticks();
    float c[32];
    for (int k = 0; k < m; ++k) c[k] = static_cast<float>(2 * std::cos(2 * PI * (g.f0 + cfo + k * g.rate) / g.fs));
    prof.f_kernel += now_ticks() - tk;
    tk = now_ticks();
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    for (int r = 0; r < n_sym; ++r) {
        const std::int64_t s0 = start + static_cast<std::int64_t>(r) * T;
        for (int n = 0; n < T; ++n) {
            const std::int64_t s = s0 + n;
            buf[n] = (s >= 0 && s < len) ? x[static_cast<std::size_t>(s)] : 0.0f;
        }
        for (int k = 0; k < m; k += 4) {  // four bins at a time: 4 x 3 live values fit the FPU's 16 registers
            const float c0 = c[k], c1 = c[k + 1], c2 = c[k + 2], c3 = c[k + 3];
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;  // s[n-1]
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;  // s[n-2]
            for (int n = 0; n < T; ++n) {
                const float v = buf[n];
                float t;
                t = v + c0 * a0 - b0, b0 = a0, a0 = t;
                t = v + c1 * a1 - b1, b1 = a1, a1 = t;
                t = v + c2 * a2 - b2, b2 = a2, a2 = t;
                t = v + c3 * a3 - b3, b3 = a3, a3 = t;
            }
            float* e = E + static_cast<std::size_t>(r) * m + k;
            e[0] = a0 * a0 + b0 * b0 - c0 * a0 * b0;
            e[1] = a1 * a1 + b1 * b1 - c1 * a1 * b1;
            e[2] = a2 * a2 + b2 * b2 - c2 * a2 * b2;
            e[3] = a3 * a3 + b3 * b3 - c3 * a3 * b3;
        }
    }
    prof.f_corr += now_ticks() - tk;
}

}  // namespace

// ---------------------------------------------------------------- tracker
Tracker::Tracker(const GridP& g) : g_(g), nb_(g.m + 2 * g.extra), SB_(g.T / 4) {
    const int W = 4 * nb_;
    for (auto* v : {&gc_, &Ar_, &Ai_, &Br_, &Bi_}) v->resize(static_cast<std::size_t>(W));
    fidx_.resize(static_cast<std::size_t>(W));
    const int i0 = static_cast<int>(std::lround(g.f0 / g.rate)) - g.extra;
    for (int q = 0; q < 4; ++q)
        for (int b = 0; b < nb_; ++b) {
            const int col = q * nb_ + b, j = 4 * (i0 + b) + q;  // rfft bin of 4T points
            fidx_[static_cast<std::size_t>(col)] = j;
            const double w = 2 * PI * j / (4.0 * g.T);
            const auto c = static_cast<std::size_t>(col);
            gc_[c] = static_cast<float>(2 * std::cos(w));
            Ar_[c] = static_cast<float>(std::cos(w * (SB_ - 1))), Ai_[c] = static_cast<float>(-std::sin(w * (SB_ - 1)));
            Br_[c] = static_cast<float>(std::cos(w * SB_)), Bi_[c] = static_cast<float>(-std::sin(w * SB_));
        }
    part_.assign(static_cast<std::size_t>(4 * 2 * W), 0.0f);
    // rows a search can reach back: the whole burst (the search waits for it) plus margin for the scan's cadence:
    // 160 symbols (3.2 s on c8r50), for a session's CONNECT scan every 2 s (proto/station; was 64, for LISTEN's 250 ms)
    cap_ = static_cast<std::size_t>((N_SYNC + g.n_data) * 4 + 4 * 160);
    ring_ = static_cast<float*>(big_alloc(cap_ * static_cast<std::size_t>(W) * sizeof(float)));
    if (!ring_) throw std::bad_alloc();
}

Tracker::~Tracker() { big_free(ring_); }

void Tracker::reset() {
    std::fill(part_.begin(), part_.end(), 0.0f);
    next_sb_ = 0;
    warm_sb_ = 0;
    b0_ = 0;
    n_ = 0;
    overflow_ = 0;
    has_last = false;
    last = {};
}

void Tracker::feed(std::span<const float> x, std::int64_t x0) {
    const auto t0 = now_ticks();
    const int W = 4 * nb_;
    const std::int64_t end = x0 + static_cast<std::int64_t>(x.size());
    const Roots& R = roots();
    // A tracker made after the stream began (reset_cpm_tracks after each clear_rx) starts at the first whole
    // sub-block of x, not at sub-block 0: its rows from before x would be zeros, and making them all took 7.2 s in
    // one step on the S3 late in a session (2026-11-28, s3a_5_t1).
    if (next_sb_ * SB_ < x0) {
        next_sb_ = (x0 + SB_ - 1) / SB_;
        warm_sb_ = next_sb_;
        n_ = 0;
    }
    while ((next_sb_ + 1) * SB_ <= end) {
        const std::int64_t s0 = next_sb_ * SB_;
        float* P = part_.data() + static_cast<std::size_t>((next_sb_ & 3) * 2 * W);
        std::fill(P, P + 2 * W, 0.0f);
        if (s0 >= x0) {
            const float* xs = x.data() + (s0 - x0);
            // Goertzel, four bins at a time (4 x 3 live values fit the FPU's 16 registers)
            for (int col = 0; col < W; col += 4) {
                const float c0 = gc_[col], c1 = gc_[col + 1], c2 = gc_[col + 2], c3 = gc_[col + 3];
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                for (int n = 0; n < SB_; ++n) {
                    const float v = xs[n];
                    float t;
                    t = v + c0 * a0 - b0, b0 = a0, a0 = t;
                    t = v + c1 * a1 - b1, b1 = a1, a1 = t;
                    t = v + c2 * a2 - b2, b2 = a2, a2 = t;
                    t = v + c3 * a3 - b3, b3 = a3, a3 = t;
                }
                const float s1[4] = {a0, a1, a2, a3}, s2[4] = {b0, b1, b2, b3};
                for (int u = 0; u < 4; ++u) {
                    const int c = col + u;
                    const float rr = Ar_[c] * s1[u] - Br_[c] * s2[u], ii = Ai_[c] * s1[u] - Bi_[c] * s2[u];
                    const int ph = static_cast<int>((static_cast<std::int64_t>(fidx_[static_cast<std::size_t>(c)]) * next_sb_) & 15);
                    P[2 * c] = rr * R.re[ph] - ii * R.im[ph];
                    P[2 * c + 1] = rr * R.im[ph] + ii * R.re[ph];
                }
            }
        }
        if (next_sb_ >= warm_sb_ + 3) {  // the symbol starting at sub-block next_sb_ - 3 is whole
            const std::int64_t b = next_sb_ - 3;
            if (n_ == 0) b0_ = b;
            if (n_ == cap_) ++b0_, --n_, ++overflow_;  // oldest out (sized not to happen)
            float* row = ring_ + static_cast<std::size_t>(b % static_cast<std::int64_t>(cap_)) * static_cast<std::size_t>(W);
            const float* pp[4];
            for (int t = 0; t < 4; ++t) pp[t] = part_.data() + static_cast<std::size_t>(((b + t) & 3) * 2 * W);  // sub-blocks b .. b + 3, in order
            for (int q = 0; q < 4; ++q) {
                float tot = 0;
                for (int k = 0; k < nb_; ++k) {
                    const int c = q * nb_ + k;
                    float zr = 0, zi = 0;
                    for (int t = 0; t < 4; ++t) zr += pp[t][2 * c], zi += pp[t][2 * c + 1];
                    const float e = zr * zr + zi * zi;
                    row[c] = e;
                    tot += e;
                }
                tot += 1e-30f;
                for (int k = 0; k < nb_; ++k) row[q * nb_ + k] /= tot;
            }
            ++n_;
        }
        ++next_sb_;
    }
    prof.feed += now_ticks() - t0;
}

void Tracker::drop_before(std::int64_t s) {
    while (n_ > 0 && b0_ * SB_ < s) --n_, ++b0_;
}

const float* Tracker::row(std::int64_t b) const {
    if (b < b0_ || b >= b0_ + static_cast<std::int64_t>(n_)) return nullptr;
    return ring_ + static_cast<std::size_t>(b % static_cast<std::int64_t>(cap_)) * static_cast<std::size_t>(4 * nb_);
}

// ---------------------------------------------------------------- receive_tracked
ReceiveScan::ReceiveScan(const GridP& g, const Tracker& tr, std::span<const float> x, std::int64_t x0,
                         std::int64_t lo_abs, std::int64_t hi_abs)
    : g_(&g), tr_(&tr), x0_(x0) {
    auto t0 = now_ticks();
    const std::int64_t T = g.T, SB = T / 4;
    total_ = static_cast<std::int64_t>(N_SYNC + g.n_data) * T;
    const std::int64_t x_end = x0 + static_cast<std::int64_t>(x.size());
    lo_abs = std::max(lo_abs, x0);
    hi_abs = std::min(hi_abs, x_end - total_ + 1);
    if (hi_abs <= lo_abs) {
        prof.search += now_ticks() - t0;
        done_ = true;
        return;
    }
    const int nb = tr.nb();
    const double q_step = g.rate * 0.25, step = g.rate / 4.0;
    struct Col { int base; double f; };
    std::vector<Col> cols;
    for (double f = -25.0; f <= 25.0 + 1e-6; f += step) {
        const std::int64_t fq = std::llround(f / q_step);
        const int q = static_cast<int>(((fq % 4) + 4) % 4);
        const int dk = static_cast<int>((fq - q) / 4) + g.extra;
        if (dk < 0 || dk > 2 * g.extra) continue;
        const int base = q * nb + dk;
        bool dup = false;
        for (const auto& c : cols) dup = dup || c.base == base;
        if (!dup) cols.push_back({base, static_cast<double>(fq) * q_step});
    }
    double best = -1.0;
    std::int64_t best_s = 0;
    double best_f = 0;
    // phase-major, then time, then CFO, as the native loop (ties keep the first)
    const std::int64_t b_lo = (lo_abs + SB - 1) / SB;
    for (int ph = 0; ph < 4; ++ph) {
        std::int64_t b = b_lo + ((ph - b_lo) % 4 + 4) % 4;
        for (; b * SB < hi_abs; b += 4) {
            if (!tr.row(b) || !tr.row(b + 4 * (N_SYNC - 1))) continue;
            const float* rows[N_SYNC];
            for (int r = 0; r < N_SYNC; ++r) rows[r] = tr.row(b + 4 * r);
            for (const auto& c : cols) {
                float acc = 0;
                for (int r = 0; r < N_SYNC; ++r) acc += rows[r][c.base + g.sync[static_cast<std::size_t>(r)]];
                const double sc = acc / static_cast<float>(N_SYNC);
                if (sc > best) best = sc, best_s = b * SB, best_f = c.f;
            }
        }
    }
    out_.share = best, out_.start = best_s, out_.cfo = best_f;
    prof.search += now_ticks() - t0;
    done_ = true;
    if (best < g.pregate_num / nb) return;
    rel_ = best_s - x0;
    if (rel_ < 0 || rel_ + total_ > static_cast<std::int64_t>(x.size())) return;
    out_.pregate = true;
    if (tr.has_last && tr.last.start == best_s && tr.last.cfo == best_f) {
        // same start and CFO as the previous pass: finish_receive reads only the burst's own samples, so the
        // result is the same; the native engine recomputes it
        Detection d = tr.last;
        d.share = best, d.reused = true;
        out_ = d;
        return;
    }
    done_ = false;  // the fine stage: 3 CFO passes, then the data symbols, a step each
    best_cfo_ = best_f;
    E_.assign(static_cast<std::size_t>(std::max(N_SYNC, g.n_data) * g.m), 0.0f);
}

bool ReceiveScan::step(std::span<const float> x) {
    if (done_) return true;
    const auto& g = *g_;
    const auto t0 = now_ticks();
    // finish_receive: 3-CFO fine sync on tone LLRs, then the data symbols' bit LLRs
    if (pass_ < 3) {
        const double fs_ = g.rate / 16.0;
        const double df = pass_ == 0 ? -fs_ : pass_ == 1 ? 0.0 : fs_;
        const double f_try = out_.cfo + df;
        bins_energy(g, x, rel_, N_SYNC, f_try, E_.data());
        const auto tl = now_ticks();
        tone_llr(g, E_.data(), N_SYNC, static_cast<std::size_t>(g.m), scratch_);
        prof.f_llr += now_ticks() - tl;
        float sc = 0;
        for (int j = 0; j < N_SYNC; ++j) sc += E_[static_cast<std::size_t>(j * g.m + g.sync[static_cast<std::size_t>(j)])];
        if (sc > best_fine_) best_fine_ = sc, best_cfo_ = f_try;
        ++pass_;
    } else {
        bins_energy(g, x, rel_ + N_SYNC * g.T, g.n_data, best_cfo_, E_.data());
        const auto tb = now_ticks();
        out_.bit_llrs = bit_llrs(g, E_.data(), static_cast<std::size_t>(g.n_data), scratch_);
        prof.f_bits += now_ticks() - tb;
        out_.fine_score = best_fine_, out_.fine_cfo = best_cfo_;
        tr_->last = out_, tr_->has_last = true;
        done_ = true;
        E_ = {};
        scratch_ = {};
    }
    prof.fine += now_ticks() - t0;
    return done_;
}

Detection receive_tracked(const GridP& g, const Tracker& tr, std::span<const float> x, std::int64_t x0,
                          std::int64_t lo_abs, std::int64_t hi_abs) {
    ReceiveScan r(g, tr, x, x0, lo_abs, hi_abs);
    while (!r.step(x)) {}
    return r.result();
}

}  // namespace c1f
