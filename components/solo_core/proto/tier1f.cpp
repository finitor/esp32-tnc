// Float32 tier-1 search prototype; see tier1f.hpp. Ports native/core/tier1/tier1.cpp and the tone LLR of
// native/core/cpm/cpm.cpp (tone_llr, tone_gain, tone_floors, spill, median_rest) to float32.
#include "tier1f.hpp"

#include "ext_alloc.hpp"

#include <memory>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <vector>

namespace t1f {

Prof prof;
static std::uint64_t zero_ticks() { return 0; }
std::uint64_t (*now_ticks)() = zero_ticks;

namespace {

using cf = std::complex<float>;
constexpr std::array<int, 6> STEP_LENS = {11, 11, 11, 11, 10, 10};
constexpr std::array<int, 7> STEP_OFFS = {0, 11, 22, 33, 44, 54, 64};
constexpr std::array<double, 3> CFOS = {-1.0 / 16.0, 0.0, 1.0 / 16.0};
constexpr double PI = 3.14159265358979323846;

// ---------------------------------------------------------------- trellis (tier1.cpp, float)
struct Trellis {
    std::uint8_t branches[64 * L];
    int step_flat_offs[6];
    std::uint8_t in_prev[16][4], in_br[16][4];

    explicit Trellis(std::uint32_t key) {
        std::uint64_t z = (std::uint64_t{0x7E11} << 32) | key;
        std::size_t idx = 0;
        for (int w = 0; w < (64 * L) / 16; ++w) {
            z += 0x9E3779B97F4A7C15ULL;
            std::uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31);
            for (int s = 0; s < 16; ++s) branches[idx++] = static_cast<std::uint8_t>((x >> (4 * s)) & 0xFU);
        }
        int off = 0;
        for (int t = 0; t < 6; ++t) step_flat_offs[t] = off, off += 64 * STEP_LENS[t];
        int count[16] = {};
        for (int prev = 0; prev < 16; ++prev)
            for (int dib = 0; dib < 4; ++dib) {
                const int br = prev * 4 + dib, ns = ((prev << 2) | dib) & 0xF, k = count[ns]++;
                in_prev[ns][k] = static_cast<std::uint8_t>(prev);
                in_br[ns][k] = static_cast<std::uint8_t>(br);
            }
    }

    void bm_step(const float* llr, int t, int p, float* bm) const {
        const int sl = STEP_LENS[t], row0 = p + STEP_OFFS[t], flat0 = step_flat_offs[t];
        for (int br = 0; br < 64; ++br) {
            const std::uint8_t* b = branches + flat0 + br * sl;
            const float* r = llr + row0 * 16;
            float sum = 0.0f;
            for (int k = 0; k < sl; ++k) sum += r[k * 16 + b[k]];
            bm[br] = sum;
        }
    }

    // Exact ML over the 4,096 tail-biting words at each of n_pos starts; llr is (n_pos + L - 1) x 16.
    void decode(const float* llr, int n_pos, float& score, int& msg, int& pos) const {
        score = -std::numeric_limits<float>::infinity();
        msg = -1, pos = 0;
        int best_s0 = 0;
        alignas(16) float A[16][16], B[16][16];
        float bm0[64], bm1[64], bm[64];
        for (int p = 0; p < n_pos; ++p) {
            bm_step(llr, 0, p, bm0);
            bm_step(llr, 1, p, bm1);
            for (int s2 = 0; s2 < 16; ++s2) {
                const int d0 = s2 >> 2, d1 = s2 & 3;
                for (int s0 = 0; s0 < 16; ++s0) A[s2][s0] = bm0[s0 * 4 + d0] + bm1[(((s0 << 2) | d0) & 0xF) * 4 + d1];
            }
            float (*cur)[16] = A;
            float (*nxt)[16] = B;
            for (int t = 2; t <= 4; ++t) {
                bm_step(llr, t, p, bm);
                for (int ns = 0; ns < 16; ++ns) {
                    const float *p0 = cur[in_prev[ns][0]], *p1 = cur[in_prev[ns][1]], *p2 = cur[in_prev[ns][2]],
                                *p3 = cur[in_prev[ns][3]];
                    const float b0 = bm[in_br[ns][0]], b1 = bm[in_br[ns][1]], b2 = bm[in_br[ns][2]], b3 = bm[in_br[ns][3]];
                    float* d = nxt[ns];
                    for (int s0 = 0; s0 < 16; ++s0) {
                        const float v0 = p0[s0] + b0, v1 = p1[s0] + b1, v2 = p2[s0] + b2, v3 = p3[s0] + b3;
                        const float m01 = v0 > v1 ? v0 : v1, m23 = v2 > v3 ? v2 : v3;
                        d[s0] = m01 > m23 ? m01 : m23;
                    }
                }
                std::swap(cur, nxt);
            }
            bm_step(llr, 5, p, bm);
            for (int s0 = 0; s0 < 16; ++s0) {
                float sc = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < 4; ++k) sc = std::max(sc, cur[in_prev[s0][k]][s0] + bm[in_br[s0][k]]);
                if (sc > score) score = sc, pos = p, best_s0 = s0;
            }
        }
        if (n_pos <= 0) return;
        // Traceback at (pos, best_s0): one more pass over that start alone.
        float dp[16], nd[16];
        std::uint8_t tb[6][16];
        for (int s = 0; s < 16; ++s) dp[s] = -1e9f;
        dp[best_s0] = 0.0f;
        for (int t = 0; t < 6; ++t) {
            bm_step(llr, t, pos, bm);
            for (int ns = 0; ns < 16; ++ns) {
                float bv = dp[in_prev[ns][0]] + bm[in_br[ns][0]];
                std::uint8_t bi = 0;
                for (int k = 1; k < 4; ++k) {
                    const float v = dp[in_prev[ns][k]] + bm[in_br[ns][k]];
                    if (v > bv) bv = v, bi = static_cast<std::uint8_t>(k);
                }
                nd[ns] = bv, tb[t][ns] = bi;
            }
            std::memcpy(dp, nd, sizeof dp);
        }
        score = dp[best_s0];
        int s = best_s0, dib[6];
        for (int t = 5; t >= 0; --t) {
            const std::uint8_t ii = tb[t][s];
            dib[t] = in_br[s][ii] & 3;
            s = in_prev[s][ii];
        }
        msg = 0;
        for (int d : dib) msg = (msg << 2) | d;
    }
};

// ---------------------------------------------------------------- tone LLR (cpm.cpp, float)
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

// E: rows x 16 energies -> L: rows x 16 tone LLRs, in place. scratch: >= rows * 16 floats.
void tone_llr(const GridC16& g, float* E, std::size_t rows, float* scratch) {
    const std::size_t m = M;
    // median_rest: each row's 15 smallest, the median over all of them.
    std::size_t nv = 0;
    float row[M];
    float mtop = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(row, E + r * m, sizeof row);
        std::sort(row, row + m);
        mtop += row[m - 1];
        std::memcpy(scratch + nv, row, (m - 1) * sizeof(float));
        nv += m - 1;
    }
    mtop /= static_cast<float>(rows);
    float n0 = median_inplace(scratch, nv) / 0.69314718f;
    n0 = std::max(n0, 1e-12f * mtop + 1e-30f);
    // tone_floors
    float med[M];
    for (std::size_t k = 0; k < m; ++k) {
        for (std::size_t r = 0; r < rows; ++r) scratch[r] = E[r * m + k];
        med[k] = median_inplace(scratch, rows);
    }
    float srt[M];
    std::memcpy(srt, med, sizeof srt);
    const float ref = median_inplace(srt, m);
    const float bar = ref * (1 + static_cast<float>(g.floor_sigmas) * 1.44f / std::sqrt(static_cast<float>(rows)));
    float nb[M];
    bool any = false;
    for (std::size_t k = 0; k < m; ++k) {
        nb[k] = n0;
        if (med[k] > bar) nb[k] = n0 * (med[k] / ref), any = true;
    }
    auto spill = [&](float w0, float es, const float* wk) {  // wk: per-tone whitening (n0 / nb[k]) or null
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
    float gain[M], off[M];
    if (any) {
        float wk[M];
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
            gain[k] = es / (n + es) / n;
            off[k] = std::log1p(es / n);
        }
    } else {
        const float es = std::max(mtop - n0, 1e-3f * n0);
        const float n = n0 + spill(n0, es, nullptr) * es;
        for (std::size_t k = 0; k < m; ++k) gain[k] = es / (n + es) / n, off[k] = 0;
    }
    const float lm = std::log(static_cast<float>(m));
    const float keep = std::log1p(-static_cast<float>(g.llr_eps)), floor_ = std::log(static_cast<float>(g.llr_eps));
    for (std::size_t r = 0; r < rows; ++r) {
        float* e = E + r * m;
        float tg[M];
        for (std::size_t k = 0; k < m; ++k) tg[k] = e[k] * gain[k] - off[k];
        float tot = tg[0];
        for (std::size_t k = 1; k < m; ++k) tot = logaddexpf(tot, tg[k]);
        for (std::size_t k = 0; k < m; ++k) e[k] = logaddexpf(keep + (tg[k] - tot + lm), floor_);
    }
}

// ---------------------------------------------------------------- tone bins from T/4 sub-blocks
// Sub-block b covers samples [s_base + b*SB, +SB). P[b][k] = sum_n x[s] e^{i w s} e^{-2 pi i k n / T},
// w = -2 pi (f0 + cfo) / fs, s the absolute sample index. A row starting at sub-block b: Z_k = sum_j (-i)^{kj} P[b+j][k].
struct Bins {
    std::vector<cf> P;  // nsb x 16
    void compute(const GridC16& g, std::span<const float> x, std::int64_t s_base, int nsb, double f_mix) {
        P.assign(static_cast<std::size_t>(nsb) * M, cf{});
        const double w = (-2 * PI) * (g.f0 + f_mix) / g.fs;
        // kernel K[k][n] = e^{i w n} e^{-2 pi i k n / T} (float), rebuilt only when w changes (1,280 double cos/sin
        // pairs, about 24 ms on the S3: it was rebuilt every call)
        static sff::int_vector<cf> K;  // single-threaded prototype; internal RAM on the S3 (read every sub-block)
        static double K_w = 0.0;
        if (K.empty() || w != K_w) {
            K.resize(M * SB);
            for (int k = 0; k < M; ++k)
                for (int n = 0; n < SB; ++n) {
                    const double a = w * n - 2 * PI * k * n / T;
                    K[k * SB + n] = cf(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
                }
            K_w = w;
        }
        const std::int64_t len = static_cast<std::int64_t>(x.size());
        // block phase e^{i w s0}, advanced by e^{i w SB} per sub-block, renormalised
        const double a0 = std::fmod(w * static_cast<double>(s_base), 2 * PI);
        cf c(static_cast<float>(std::cos(a0)), static_cast<float>(std::sin(a0)));
        const cf step(static_cast<float>(std::cos(w * SB)), static_cast<float>(std::sin(w * SB)));
        float buf[SB];
        for (int b = 0; b < nsb; ++b) {
            const std::int64_t s0 = s_base + static_cast<std::int64_t>(b) * SB;
            for (int n = 0; n < SB; ++n) {
                const std::int64_t s = s0 + n;
                buf[n] = (s >= 0 && s < len) ? x[static_cast<std::size_t>(s)] : 0.0f;
            }
            cf* out = P.data() + static_cast<std::size_t>(b) * M;
            // Four bins per pass: eight independent accumulators hide the FPU latency. Each bin's own
            // summation order is unchanged, so results are bit-identical to one bin per pass.
            for (int k = 0; k < M; k += 4) {
                const float* k0 = reinterpret_cast<const float*>(K.data() + k * SB);
                const float* k1 = k0 + 2 * SB;
                const float* k2 = k1 + 2 * SB;
                const float* k3 = k2 + 2 * SB;
                float r0 = 0, i0 = 0, r1 = 0, i1 = 0, r2 = 0, i2 = 0, r3 = 0, i3 = 0;
                for (int n = 0; n < SB; ++n) {
                    const float xv = buf[n];
                    r0 += xv * k0[2 * n], i0 += xv * k0[2 * n + 1];
                    r1 += xv * k1[2 * n], i1 += xv * k1[2 * n + 1];
                    r2 += xv * k2[2 * n], i2 += xv * k2[2 * n + 1];
                    r3 += xv * k3[2 * n], i3 += xv * k3[2 * n + 1];
                }
                out[k] = c * cf(r0, i0);
                out[k + 1] = c * cf(r1, i1);
                out[k + 2] = c * cf(r2, i2);
                out[k + 3] = c * cf(r3, i3);
            }
            c *= step;
            if ((b & 15) == 15) c /= std::abs(c);
        }
    }
    // energies of row r of the grid starting at sub-block b0, rows spaced 4 sub-blocks
    void row_energy(int b, float* e) const {
        for (int k = 0; k < M; ++k) {
            const cf* p = P.data() + static_cast<std::size_t>(b) * M + k;
            cf z = p[0];
            // (-i)^{k j}: rotate by -90 degrees k*j times
            for (int j = 1; j < 4; ++j) {
                const cf v = p[static_cast<std::size_t>(j) * M];
                switch ((k * j) & 3) {
                    case 0: z += v; break;
                    case 1: z += cf(v.imag(), -v.real()); break;
                    case 2: z -= v; break;
                    default: z += cf(-v.imag(), v.real()); break;
                }
            }
            e[k] = z.real() * z.real() + z.imag() * z.imag();
        }
    }
};

}  // namespace

// The search as resumable units (one sub-block pass for a CFO, or one timing phase's rows, LLRs and every key's
// Viterbi), in exactly receive_multi_key's order: the coarse pass (1 CFO, all keys), the gate, then per key over the
// gate the fine pass (+-2 symbols, 3 CFOs), then the threshold.
struct Scan::Impl {
    struct Pass {
        std::int64_t w_lo, w_hi;
        std::vector<double> cfos;
        std::vector<std::size_t> kis;
        bool track;  // record each key's best (the coarse pass, for the gate)
    };
    GridC16 g;
    std::int64_t lo, hi;
    double cfo;
    std::optional<double> threshold;
    sff::int_vector<Trellis> tbs;
    Bins bins;
    std::vector<float> E, scratch;
    std::vector<Pass> passes;
    std::size_t pi = 0, ci = 0;
    int ph = -1;    // -1: this CFO's sub-block pass is next
    int kpos = -1;  // within a phase: -1, its rows and LLRs are next; else the next key's Viterbi
    bool coarse_done = false, done = false, ok = false;
    Result best;
    std::vector<double> kb;
    std::vector<std::int64_t> ks;

    void unit(std::span<const float> x) {
        const Pass& p = passes[pi];
        const double f_try = cfo + p.cfos[ci] * g.rate;
        if (p.w_hi < p.w_lo) {
            next_pass(x);
            return;
        }
        if (ph < 0) {
            const int np0 = static_cast<int>((p.w_hi - p.w_lo) / T) + 1;
            const int nsb = (np0 + L) * 4 + 3;
            const auto t0 = now_ticks();
            bins.compute(g, x, p.w_lo, nsb, f_try);
            prof.subblock += now_ticks() - t0;
            ph = 0;
            return;
        }
        if (p.w_hi >= p.w_lo + ph * SB) {
            const int np_p = static_cast<int>((p.w_hi - (p.w_lo + ph * SB)) / T) + 1;
            if (kpos < 0) {  // this phase's rows and tone LLRs: a unit of their own
                const std::size_t rows = static_cast<std::size_t>(np_p + L);
                auto t0 = now_ticks();
                E.resize(rows * M);
                scratch.resize(rows * M);
                for (std::size_t r = 0; r < rows; ++r) bins.row_energy(ph + static_cast<int>(r) * 4, E.data() + r * M);
                prof.rows += now_ticks() - t0;
                t0 = now_ticks();
                tone_llr(g, E.data(), rows, scratch.data());
                prof.llr += now_ticks() - t0;
                kpos = 0;
                return;
            }
            // then a key's Viterbi a unit (a whole phase made 51 ms units on the S3, 2026-11-28)
            if (static_cast<std::size_t>(kpos) < p.kis.size()) {
                const auto t0 = now_ticks();
                const std::size_t ki = p.kis[static_cast<std::size_t>(kpos)];
                float sc;
                int msg, pos;
                tbs[ki].decode(E.data(), np_p, sc, msg, pos);
                const std::int64_t st = p.w_lo + ph * SB + static_cast<std::int64_t>(pos) * T;
                if (p.track && sc > kb[ki]) kb[ki] = sc, ks[ki] = st;
                if (sc > best.score) best = Result{ki, msg, sc, st, f_try};
                prof.viterbi += now_ticks() - t0;
                if (static_cast<std::size_t>(++kpos) < p.kis.size()) return;
            }
            kpos = -1;
        }
        if (++ph < 4) return;
        ph = -1;
        if (++ci < p.cfos.size()) return;
        next_pass(x);
    }

    void next_pass(std::span<const float>) {
        ci = 0, ph = -1;
        if (++pi < passes.size()) return;
        if (threshold && !coarse_done) {  // the gate, then the fine passes
            coarse_done = true;
            const double gate = std::min(22.0, *threshold - 5.0);
            if (best.score < gate) {
                done = true;
                return;
            }
            for (std::size_t ki = 0; ki < tbs.size(); ++ki) {
                if (kb[ki] < gate) continue;
                const std::int64_t f_lo = std::max(lo, ks[ki] - 2 * T), f_hi = std::min(hi, ks[ki] + 2 * T);
                passes.push_back(Pass{f_lo, f_hi, std::vector<double>(CFOS.begin(), CFOS.end()), {ki}, false});
            }
            if (pi < passes.size()) return;
        }
        done = true;
        ok = !threshold || best.score >= *threshold;
    }
};

Scan::Scan(const GridC16& g, std::int64_t lo, std::int64_t hi, double cfo, std::span<const std::uint32_t> keys,
           std::optional<double> threshold)
    : impl_(std::make_unique<Impl>()) {
    auto& m = *impl_;
    m.g = g, m.lo = lo, m.hi = hi, m.cfo = cfo, m.threshold = threshold;
    m.best.score = -std::numeric_limits<double>::infinity();
    m.best.start = lo, m.best.cfo = cfo;
    if (keys.empty()) {
        m.done = true;
        return;
    }
    m.tbs.reserve(keys.size());
    for (auto k : keys) m.tbs.emplace_back(k);
    std::vector<std::size_t> all(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) all[i] = i;
    m.kb.assign(keys.size(), -std::numeric_limits<double>::infinity());
    m.ks.assign(keys.size(), lo);
    if (threshold) m.passes.push_back(Impl::Pass{lo, hi, {0.0}, all, true});
    else m.passes.push_back(Impl::Pass{lo, hi, std::vector<double>(CFOS.begin(), CFOS.end()), all, false});
}
Scan::~Scan() = default;
Scan::Scan(Scan&&) noexcept = default;
Scan& Scan::operator=(Scan&&) noexcept = default;

bool Scan::step(std::span<const float> x, int units) {
    for (int u = 0; u < units && !impl_->done; ++u) impl_->unit(x);
    return impl_->done;
}

bool Scan::done() const { return impl_->done; }

std::optional<Result> Scan::result() const {
    if (!impl_->done || !impl_->ok) return std::nullopt;
    return impl_->best;
}

std::optional<Result> receive_multi_key(const GridC16& g, std::span<const float> x, std::int64_t lo, std::int64_t hi,
                                        double cfo, std::span<const std::uint32_t> keys,
                                        std::optional<double> threshold) {
    if (keys.empty()) return std::nullopt;
    Scan s(g, lo, hi, cfo, keys, threshold);
    while (!s.step(x, 1 << 20)) {}
    return s.result();
}

}  // namespace t1f
