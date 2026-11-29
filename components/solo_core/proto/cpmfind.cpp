// The CPM data lock search in float32; see cpmfind.hpp. Transcribed from native/core/cpm/cpm.cpp (detect, find,
// late_lock, read_header, lock_header, coh_read_header, coh_run_llr_onehot, tone_llr, word_rows, make_lock) at b1a25ab.
#include "cpmfind.hpp"

#include "ext_alloc.hpp"

#include <algorithm>
#include <map>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "connect/connect_tables.hpp"

namespace sff {

namespace cpm = solo::cpm;
namespace tb = solo::tables;

namespace {

constexpr double PI = std::numbers::pi;
constexpr double REACH_HZ = 35.0;  // the engine's find reach

double logaddexp_d(double x, double y) {  // numpy's npy_logaddexp
    if (x == y) return x + std::numbers::ln2;
    const double d = x - y;
    if (d > 0) return x + std::log1p(std::exp(-d));
    if (d <= 0) return y + std::log1p(std::exp(d));
    return d;
}

std::int64_t floor_div(std::int64_t a, std::int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

// cpm.cpp's word_rows: per number of copies, each valid word's header rows, and the span they reach
struct WordRowsF {
    std::vector<std::vector<std::vector<int>>> rows;  // [copies - 1][word]
    std::vector<int> span;
};

const WordRowsF& word_rows_f(const cpm::Grid& g) {
    static std::vector<std::pair<std::string, WordRowsF>> cache;
    for (const auto& [name, w] : cache)
        if (name == g.name) return w;
    WordRowsF w{std::vector<std::vector<std::vector<int>>>(static_cast<std::size_t>(tb::CPM.hdr_copies)),
                std::vector<int>(static_cast<std::size_t>(tb::CPM.hdr_copies), 0)};
    for (const auto& s : tb::CPM_SPECS) {
        if (s.grid != g.name) continue;
        for (bool d : {false, true})
            for (int n = 0; n <= tb::CPM.max_data; ++n) {
                const auto L = cpm::layout(g, cpm::stream_symbols(g, n, d));
                std::vector<int> r;
                for (int c = 0; c < tb::CPM.hdr_copies; ++c) {
                    r.insert(r.end(), L.hdr_rows[static_cast<std::size_t>(c)].begin(), L.hdr_rows[static_cast<std::size_t>(c)].end());
                    w.span[static_cast<std::size_t>(c)] = std::max(w.span[static_cast<std::size_t>(c)], r.back() + 1);
                    w.rows[static_cast<std::size_t>(c)].push_back(r);
                }
            }
    }
    cache.emplace_back(std::string(g.name), std::move(w));
    return cache.back().second;
}

// cpm::tone_llr in float (its log-sums in double)
Grid2<float> tone_llr_f(const cpm::Grid& g, const Grid2<float>& E) {
    const ToneGainF tg = tone_gain_f(E);
    const double lm = std::log(static_cast<double>(g.m));
    const double keep = std::log1p(-tb::CPM.llr_eps), floor_ = std::log(tb::CPM.llr_eps);
    Grid2<float> L(E.rows, E.cols);
    for (std::size_t r = 0; r < E.rows; ++r) {
        double tot = tg.at(E[r][0], 0);
        for (std::size_t k = 1; k < E.cols; ++k) tot = logaddexp_d(tot, tg.at(E[r][k], static_cast<int>(k)));
        for (std::size_t k = 0; k < E.cols; ++k)
            L[r][k] = static_cast<float>(logaddexp_d(keep + (tg.at(E[r][k], static_cast<int>(k)) - tot + lm), floor_));
    }
    return L;
}

double front_llr(const cpm::Grid& g, const Grid2<float>& L) {
    double v = 0;
    for (std::size_t i = 0; i < g.preamble.size(); ++i) v += L[i][g.preamble[i]];
    return v;
}

double segments(const cpm::Grid& g, const Grid2<float>& L, const std::vector<int>& rows, std::span<const std::uint8_t> t) {
    double out = 0.0;
    for (std::size_t i = 0; i < rows.size(); i += static_cast<std::size_t>(g.hdr_len)) {
        double v = 0;
        for (int j = 0; j < g.hdr_len; ++j) v += L[static_cast<std::size_t>(rows[i + static_cast<std::size_t>(j)])][t[static_cast<std::size_t>(j)]];
        out += std::max(v, 0.0);
    }
    return out;
}

cpm::Lock make_lock(const cpm::Grid& g, std::int64_t s0, double cfo, double score, const cpm::Header& h, int copies) {
    const auto L = cpm::layout(g, cpm::stream_symbols(g, h.n_data, h.dup));
    cpm::Lock l{h.spec, h.n_data, h.dup, s0, cfo, score, h.score, h.score - h.runner_up,
                s0 + static_cast<std::int64_t>(L.n) * g.T,
                s0 + static_cast<std::int64_t>(L.hdr_rows[static_cast<std::size_t>(copies - 1)].back() + 1) * g.T};
    l.copies = copies;
    return l;
}

// cpm.cpp's coh_run_llr_onehot, in float: known tones t over consecutive rows (Z0, E0 their bins and powers), the
// coherent tone LLR of each row's known tone
std::vector<double> coh_run_llr_onehot_f(const cpm::Grid& g, const Grid2<cf>& Z0, const Grid2<float>& E0,
                                         const std::vector<double>& nb, std::span<const int> t, double n0) {
    const std::size_t n = Z0.rows, m = Z0.cols;
    std::vector<double> out(n, 0.0);
    if (!n) return out;
    std::array<cf, 64> a{}, a_rot{}, h{};
    std::array<std::complex<double>, 64> qd{};
    std::array<char, 64> seen{};
    for (std::size_t r = 0; r < n; ++r) a[r] = Z0[r][t[r]];
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const auto j = static_cast<std::size_t>(t[i + 1] - t[i] + static_cast<int>(m) - 1);
        qd[j] += std::complex<double>(a[i + 1] * std::conj(a[i]));
        seen[j] = 1;
    }
    std::array<int, 64> dv{};
    std::array<std::complex<double>, 64> q{};
    std::size_t nq = 0;
    for (std::size_t j = 0; j < 2 * m - 1; ++j)
        if (seen[j]) dv[nq] = static_cast<int>(j) - static_cast<int>(m) + 1, q[nq] = qd[j], ++nq;
    // the timing ramp's delta on the 401-point grid: a coarse pass every dstep, then the points around the best
    const int dstep = (m <= 16) ? 4 : 2;
    std::array<cf, 64> cur{}, stp{};
    for (std::size_t i = 0; i < nq; ++i) {
        const float sgn = (dv[i] & 1) ? -1.0f : 1.0f;
        cur[i] = cf(static_cast<float>(q[i].real()) * sgn, static_cast<float>(q[i].imag()) * sgn);
        const double dth = (2 * PI) * (static_cast<double>(dv[i] * dstep) / 400.0);
        stp[i] = cf(static_cast<float>(std::cos(dth)), static_cast<float>(std::sin(dth)));
    }
    double best = -1.0;
    int best_k = 0;
    for (int k = 0; k <= 400; k += dstep) {
        cf s(0.0f, 0.0f);
        for (std::size_t i = 0; i < nq; ++i) s += cur[i], cur[i] *= stp[i];
        const double v = std::norm(std::complex<double>(s));
        if (v > best) best = v, best_k = k;
    }
    const int k_lo = std::max(0, best_k - (dstep - 1)), k_hi = std::min(400, best_k + (dstep - 1));
    for (std::size_t i = 0; i < nq; ++i) {
        const double g0 = (k_lo == 400) ? 0.5 : (k_lo * (1.0 / 400) - 0.5);
        const auto v0 = q[i] * std::polar(1.0, (2 * PI) * g0 * static_cast<double>(dv[i]));
        cur[i] = cf(static_cast<float>(v0.real()), static_cast<float>(v0.imag()));
        const double dth = (2 * PI) * (static_cast<double>(dv[i]) / 400.0);
        stp[i] = cf(static_cast<float>(std::cos(dth)), static_cast<float>(std::sin(dth)));
    }
    best = -1.0;
    for (int k = k_lo; k <= k_hi; ++k) {
        cf s(0.0f, 0.0f);
        for (std::size_t i = 0; i < nq; ++i) s += cur[i], cur[i] *= stp[i];
        const double v = std::norm(std::complex<double>(s));
        if (v > best) best = v, best_k = k;
    }
    const double delta = (best_k == 400) ? 0.5 : (best_k * (1.0 / 400) - 0.5);
    std::complex<double> s = 0.0;
    for (std::size_t i = 0; i < nq; ++i) s += q[i] * std::polar(1.0, (2 * PI) * delta * static_cast<double>(dv[i]));
    const double nu = std::arg(s);
    std::array<cf, 32> rot_k{};
    for (std::size_t k = 0; k < m; ++k) {
        const double tk = (2 * PI) * delta * static_cast<double>(k);
        rot_k[k] = cf(static_cast<float>(std::cos(tk)), static_cast<float>(std::sin(tk)));
    }
    std::array<cf, 64> rot_r{};
    const cf dn(static_cast<float>(std::cos(-nu)), static_cast<float>(std::sin(-nu)));
    cf rr(1.0f, 0.0f);
    for (std::size_t r = 0; r < n; ++r) {
        rot_r[r] = rr;
        a_rot[r] = a[r] * (rot_k[static_cast<std::size_t>(t[r])] * rr);
        rr *= dn;
    }
    for (std::size_t i = 0; i < n; ++i) {
        cf v(0.0f, 0.0f);
        int cnt = 0;
        const std::size_t lo = i >= static_cast<std::size_t>(cpm::COH_HDR_W) ? i - cpm::COH_HDR_W : 0;
        const std::size_t hi = std::min(n, i + cpm::COH_HDR_W + 1);
        for (std::size_t j = lo; j < hi; ++j)
            if (j != i) v += a_rot[j], ++cnt;
        h[i] = v / static_cast<float>(std::max(cnt, 1));
    }
    const double lm = std::log(static_cast<double>(g.m));
    const double keep = std::log1p(-tb::CPM.llr_eps), floor_ = std::log(tb::CPM.llr_eps);
    std::array<float, 32> lrow{};
    auto finish_row = [&](std::size_t r) {
        float mx = -INFINITY;
        for (std::size_t k = 0; k < m; ++k) mx = std::max(mx, lrow[k]);
        float sum = 0.0f;
        for (std::size_t k = 0; k < m; ++k) {
            const float d = lrow[k] - mx;
            if (d > -36.0f) sum += std::exp(d);
        }
        const double tot = static_cast<double>(mx) + std::log(static_cast<double>(sum));
        out[r] = logaddexp_d(keep + (lrow[static_cast<std::size_t>(t[r])] - tot + lm), floor_);
    };
    if (!nb.empty()) {
        double res_sum = 0.0;
        for (std::size_t r = 0; r < n; ++r) res_sum += std::norm(a_rot[r] - h[r]) - nb[static_cast<std::size_t>(t[r])];
        const double s2 = std::max(res_sum / static_cast<double>(n), n0 * 1e-3);
        std::array<float, 32> inv_nb{}, inv_nbs{}, log_t{};
        for (std::size_t k = 0; k < m; ++k) {
            inv_nb[k] = static_cast<float>(1.0 / nb[k]);
            inv_nbs[k] = static_cast<float>(1.0 / (nb[k] + s2));
            log_t[k] = static_cast<float>(std::log1p(s2 / nb[k]));
        }
        for (std::size_t r = 0; r < n; ++r) {
            const cf hr = h[r] * std::conj(rot_r[r]);
            for (std::size_t k = 0; k < m; ++k) lrow[k] = E0[r][k] * inv_nb[k] - std::norm(Z0[r][k] * rot_k[k] - hr) * inv_nbs[k] - log_t[k];
            finish_row(r);
        }
    } else {
        double res_sum = 0.0;
        for (std::size_t r = 0; r < n; ++r) res_sum += std::norm(a_rot[r] - h[r]);
        const double var = std::max(res_sum / static_cast<double>(n), n0 * (1 + 1e-3));
        const float inv_n0 = static_cast<float>(1.0 / n0), inv_var = static_cast<float>(1.0 / var);
        for (std::size_t r = 0; r < n; ++r) {
            const cf hr = h[r] * std::conj(rot_r[r]);
            for (std::size_t k = 0; k < m; ++k) lrow[k] = E0[r][k] * inv_n0 - std::norm(Z0[r][k] * rot_k[k] - hr) * inv_var;
            finish_row(r);
        }
    }
    return out;
}

template <typename T>
Grid2<T> take(const Grid2<T>& M, const std::vector<int>& rows) {
    Grid2<T> out(rows.size(), M.cols);
    for (std::size_t i = 0; i < rows.size(); ++i) std::copy_n(M[static_cast<std::size_t>(rows[i])], M.cols, out[i]);
    return out;
}

// cpm.cpp's lock_header: FindF's read and coherent stages (below).

}  // namespace

c1f::GridP tracker_grid(const cpm::Grid& g) {
    const bool c8 = g.name == "c8r50";
    const int coded = c8 ? 240 : 360;  // the CONNECT codeword's (the tracker's ring is sized from it)
    namespace ct = solo::connect::tables;
    return {c8 ? "c8r50" : "c16r25", static_cast<int>(g.T), static_cast<int>(g.m), static_cast<int>(g.bits), g.rate, g.f0,
            static_cast<double>(solo::config::FS), tb::CPM.llr_eps, cpm::FLOOR_SIGMAS,
            c8 ? std::span<const int>(ct::SYNC_C8R50) : std::span<const int>(ct::SYNC_C16R25), coded / static_cast<int>(g.bits),
            static_cast<int>(std::ceil(REACH_HZ / g.rate)), c8 ? 1.75 : 1.65};
}

namespace {
}  // namespace
struct HeaderCand {
    const tb::CpmSpec* s;
    int n;
    bool d;
};
namespace {
// The header words a grid's reads score, in read_header's order: spec, then dup, then the data CW count.
const std::vector<HeaderCand>& header_cands(const cpm::Grid& g) {
    static std::map<const cpm::Grid*, std::vector<HeaderCand>> cache;
    auto it = cache.find(&g);
    if (it != cache.end()) return it->second;
    std::vector<HeaderCand> v;
    for (const auto& s : tb::CPM_SPECS) {
        if (s.grid != g.name) continue;
        for (bool d : {false, true})
            for (int n = 0; n <= tb::CPM.max_data; ++n) v.push_back({&s, n, d});
    }
    return cache.emplace(&g, std::move(v)).first->second;
}
}  // namespace

HeaderReadF::HeaderReadF(const cpm::Grid& g, std::int64_t s0, double cfo, int copies, bool coherent)
    : g_(&g), s0_(s0), cfo_(cfo), copies_(copies), coh_(coherent) {
    best_ = {nullptr, 0, false, -INFINITY, -INFINITY, 0.0};
    const auto& W = word_rows_f(g);
    span_ = W.span[static_cast<std::size_t>(copies - 1)];
    if (coh_) Z_ = Grid2<cf>(static_cast<std::size_t>(span_), static_cast<std::size_t>(g.m));
    else E_ = Grid2<float>(static_cast<std::size_t>(span_), static_cast<std::size_t>(g.m));
}

void HeaderReadF::score(double score, const HeaderCand& c, double front) {
    if (score >= best_.score) {
        best_.runner_up = best_.score;
        best_ = {c.s, c.n, c.d, score, best_.runner_up, front};
    } else if (score > best_.runner_up) {
        best_.runner_up = score;
    }
}

bool HeaderReadF::step(std::span<const float> x, int max_rows, int max_cands) {
    if (done_) return true;
    const auto& g = *g_;
    if (rows_ < span_) {  // the rows' energies (or bins), a budget a step
        const int r1 = std::min(span_, rows_ + max_rows);
        const std::int64_t s = s0_ + static_cast<std::int64_t>(rows_) * g.T;
        if (coh_) {
            const auto Z = bins_f(g, x, s, r1 - rows_, cfo_);
            for (int r = rows_; r < r1; ++r) std::copy_n(Z[static_cast<std::size_t>(r - rows_)], g.m, Z_[static_cast<std::size_t>(r)]);
        } else {
            const auto E = energies_f(g, x, s, r1 - rows_, cfo_);
            for (int r = rows_; r < r1; ++r) std::copy_n(E[static_cast<std::size_t>(r - rows_)], g.m, E_[static_cast<std::size_t>(r)]);
        }
        rows_ = r1;
        return false;
    }
    if (!prepared_) {  // the read's whole-header part, a step of its own
        prepared_ = true;
        if (coh_) {
            E_all_ = Grid2<float>(Z_.rows, Z_.cols);
            for (std::size_t i = 0; i < Z_.data.size(); ++i) E_all_.data[i] = std::norm(Z_.data[i]);
            n0_ = std::max(median_rest_f(E_all_) / std::numbers::ln2, 1e-30);
            const int F = static_cast<int>(g.preamble.size()), H = g.hdr_len, nbm = static_cast<int>(g.mid_block.size());
            ra_.assign(static_cast<std::size_t>(F + H), 0), ta_.assign(static_cast<std::size_t>(F + H), 0);
            for (int i = 0; i < F; ++i) ra_[static_cast<std::size_t>(i)] = i, ta_[static_cast<std::size_t>(i)] = g.preamble[static_cast<std::size_t>(i)];
            rb_.assign(static_cast<std::size_t>(nbm + H), 0), tbv_.assign(static_cast<std::size_t>(nbm + H), 0);
            for (int i = 0; i < nbm; ++i) tbv_[static_cast<std::size_t>(i)] = g.mid_block[static_cast<std::size_t>(i)];
        } else {
            L_ = tone_llr_f(g, E_);
            E_ = Grid2<float>();
            front_ = front_llr(g, L_);
            best_.front = front_;
        }
        return false;
    }
    const auto& cands = header_cands(g);
    const auto& rows = word_rows_f(g).rows[static_cast<std::size_t>(copies_ - 1)];
    const int F = static_cast<int>(g.preamble.size()), H = g.hdr_len, nbm = static_cast<int>(g.mid_block.size());
    for (int c = 0; c < max_cands && k_ < cands.size(); ++c, ++k_) {
        const auto& hc = cands[k_];
        const auto t = cpm::header_symbols(g, cpm::header_value(hc.s->index, hc.n, hc.d));
        const auto& r = rows[k_];
        if (!coh_) {
            score(std::max(front_, 0.0) + segments(g, L_, r, t), hc, front_);
            continue;
        }
        for (int i = 0; i < H; ++i) ra_[static_cast<std::size_t>(F + i)] = r[static_cast<std::size_t>(i)], ta_[static_cast<std::size_t>(F + i)] = t[static_cast<std::size_t>(i)];
        if (ra_ != cached_ra_) {
            cached_ra_ = ra_;
            Za_ = take(Z_, ra_);
            Ea_ = take(E_all_, ra_);
            nba_ = tone_floors_f(Ea_, n0_);
        }
        const auto la = coh_run_llr_onehot_f(g, Za_, Ea_, nba_, ta_, n0_);
        double fsum = 0, all = 0;
        for (int i = 0; i < F; ++i) fsum += la[static_cast<std::size_t>(i)];
        for (double v : la) all += v;
        front_ = std::max(front_, fsum);
        double sc = std::max(all, 0.0);
        if (copies_ > 1) {
            for (int i = 0; i < nbm; ++i) rb_[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(H)] - nbm + i;
            for (int i = 0; i < H; ++i) rb_[static_cast<std::size_t>(nbm + i)] = r[static_cast<std::size_t>(H + i)], tbv_[static_cast<std::size_t>(nbm + i)] = t[static_cast<std::size_t>(i)];
            if (rb_ != cached_rb_) {
                cached_rb_ = rb_;
                Zb_ = take(Z_, rb_);
                Eb_ = take(E_all_, rb_);
                nbb_ = tone_floors_f(Eb_, n0_);
            }
            double sb = 0;
            for (double v : coh_run_llr_onehot_f(g, Zb_, Eb_, nbb_, tbv_, n0_)) sb += v;
            sc += std::max(sb, 0.0);
        }
        score(sc, hc, 0.0);
    }
    if (k_ == cands.size()) {
        if (coh_) best_.front = front_;
        done_ = true;
    }
    return done_;
}

cpm::Header read_header_f(const cpm::Grid& g, std::span<const float> x, std::int64_t s0, double cfo, int copies) {
    HeaderReadF h(g, s0, cfo, copies, false);
    while (!h.step(x, 1 << 20, 1 << 20)) {}
    return h.result();
}

cpm::Header coh_read_header_f(const cpm::Grid& g, std::span<const float> x, std::int64_t s0, double cfo, int copies) {
    HeaderReadF h(g, s0, cfo, copies, true);
    while (!h.step(x, 1 << 20, 1 << 20)) {}
    return h.result();
}

namespace {
// The front sync of a burst's layout (cpm::layout of stream_symbols), per grid: built once, not every search call
// (it was most of a call's cost: the station loop searches every tick).
struct FrontSync {
    std::vector<int> rows, tones;
    std::int64_t span = 0;  // find_f's: (the last front sync row + 2) symbols, in samples
    bool consecutive = false;  // rows 0, 1, 2, ... (both grids): the fine stage takes them in one energies_f call
};
const FrontSync& front_sync(const cpm::Grid& g) {
    static std::map<const cpm::Grid*, FrontSync> cache;
    auto it = cache.find(&g);
    if (it != cache.end()) return it->second;
    const auto L = cpm::layout(g, cpm::stream_symbols(g, 0, false));
    FrontSync f;
    f.rows.assign(L.sync_rows.begin(), L.sync_rows.begin() + L.front);
    f.tones.assign(L.sync_tones.begin(), L.sync_tones.begin() + L.front);
    f.span = (L.sync_rows[static_cast<std::size_t>(L.front - 1)] + 2) * static_cast<std::int64_t>(g.T);
    f.consecutive = true;
    for (std::size_t i = 0; i < f.rows.size(); ++i) f.consecutive = f.consecutive && f.rows[i] == f.rows[0] + static_cast<int>(i);
    return cache.emplace(&g, std::move(f)).first->second;
}
}  // namespace

// The coarse detection's work for one timing phase ph (0..3) into acc; detect_coarse_pick then picks across them.
// Per timing phase, in blocks of positions, the run of symbols a block reaches is copied once from the tracker's ring
// (PSRAM on the S3, where reading it a column at a time over scattered rows ran about 700x the M1: s3/station,
// 2026-11-28) into a fixed internal buffer; then the sums of the original loop from the copy. Per (q, phase, dk) the
// first best in position order is kept across blocks, and the picks across dk, then (q, phase), run in the original
// order, so ties resolve the same. A phase a step keeps a long window's search out of one tick (99 ms on the S3).
void detect_coarse_phase(const cpm::Grid& g, const c1f::Tracker& tr, std::int64_t x0, std::int64_t a, std::int64_t b,
                         int ph, CoarseAcc& acc) {
    const auto& fs = front_sync(g);
    const std::vector<int>& rows = fs.rows;
    const std::vector<int>& tones = fs.tones;
    const std::size_t R = rows.size();
    const std::int64_t span = rows.back() + 1, T = g.T, SB = T / 4;
    const int extra = tr.nb() == g.m ? 0 : (tr.nb() - g.m) / 2;
    const int nb = g.m + 2 * extra, ndk = 2 * extra + 1;
    const std::int64_t A = x0 + a, B = x0 + b;  // absolute
    constexpr std::int64_t JB = 16;  // positions a block: the buffer is (JB + span - 1) rows, about 10 KB
    static sff::int_vector<float> run;  // single-threaded prototype
    static std::vector<char> held_sym;
    const int W = 4 * tr.nb();
    auto& res = acc.res;
    std::vector<double> dk_s(static_cast<std::size_t>(4 * ndk));
    std::vector<std::int64_t> dk_j(static_cast<std::size_t>(4 * ndk));
    {
        // this phase's rows: symbols starting at samples = ph T/4 (mod T), from the first at or after A, ending by B
        const std::int64_t first = A + ((ph * SB - A) % T + T) % T;
        const std::int64_t n = std::max<std::int64_t>(0, floor_div(B - first, T));
        if (n < span) return;
        const std::int64_t J = n - span + 1;
        std::fill(dk_s.begin(), dk_s.end(), -1.0);
        std::fill(dk_j.begin(), dk_j.end(), 0);
        for (std::int64_t j0 = 0; j0 < J; j0 += JB) {
            const std::int64_t j1 = std::min(J, j0 + JB);
            const std::size_t nsym = static_cast<std::size_t>(span + (j1 - j0) - 1);
            if (run.size() < nsym * static_cast<std::size_t>(W)) run.resize(nsym * static_cast<std::size_t>(W));
            held_sym.assign(nsym, 0);
            for (std::size_t u = 0; u < nsym; ++u) {
                const float* row = tr.row((first + (j0 + static_cast<std::int64_t>(u)) * T) / SB);
                if (!row) continue;
                held_sym[u] = 1;
                std::copy_n(row, W, run.data() + u * static_cast<std::size_t>(W));
            }
            for (int q = 0; q < 4; ++q) {
                const int q_off = q * nb;
                for (int dk = 0; dk < ndk; ++dk) {
                    const int col = q_off + dk;
                    double& bs = dk_s[static_cast<std::size_t>(q * ndk + dk)];
                    std::int64_t& bj = dk_j[static_cast<std::size_t>(q * ndk + dk)];
                    for (std::int64_t j = j0; j < j1; ++j) {
                        double acc = 0.0;
                        bool held = true;
                        for (std::size_t r = 0; r < R && held; ++r) {
                            const std::size_t u = static_cast<std::size_t>(rows[r] + (j - j0));
                            if (!held_sym[u]) held = false;
                            else acc += run[u * static_cast<std::size_t>(W) + static_cast<std::size_t>(col + tones[r])];
                        }
                        if (held && acc > bs) bs = acc, bj = j;
                    }
                }
            }
        }
        for (int q = 0; q < 4; ++q) {  // the original dk-major pick: the first best in (dk, j) order
            CoarseAcc::PhaseBest& pb = res[q][ph];
            pb.any = true, pb.first = first;
            for (int dk = 0; dk < ndk; ++dk) {
                const double bs = dk_s[static_cast<std::size_t>(q * ndk + dk)];
                if (bs > pb.s) pb.s = bs, pb.dk = dk, pb.j = dk_j[static_cast<std::size_t>(q * ndk + dk)];
            }
        }
    }
}

cpm::Detection detect_coarse_pick(const cpm::Grid& g, const c1f::Tracker& tr, std::int64_t x0, const CoarseAcc& acc) {
    const auto& fs = front_sync(g);
    const std::size_t R = fs.rows.size();
    const std::int64_t T = g.T;
    const int extra = tr.nb() == g.m ? 0 : (tr.nb() - g.m) / 2;
    const auto& res = acc.res;
    cpm::Detection best{-1.0, 0, 0.0};
    for (int q = 0; q < 4; ++q)
        for (int ph = 0; ph < 4; ++ph) {
            const CoarseAcc::PhaseBest& pb = res[q][ph];
            if (!pb.any) continue;
            if (pb.s / static_cast<double>(R) > best.score)
                best = {pb.s / static_cast<double>(R), pb.first + pb.j * T - x0, (pb.dk - extra) * g.rate + 0.25 * q * g.rate};
        }
    return best;
}

cpm::Detection detect_coarse_f(const cpm::Grid& g, const c1f::Tracker& tr, std::int64_t x0, std::int64_t a,
                               std::int64_t b) {
    CoarseAcc acc;
    for (int ph = 0; ph < 4; ++ph) detect_coarse_phase(g, tr, x0, a, b, ph, acc);
    return detect_coarse_pick(g, tr, x0, acc);
}

bool fine_needed(const cpm::Grid& g, const cpm::Detection& d, double floor,
                 std::optional<std::pair<std::int64_t, std::int64_t>> keep) {
    if (d.score < floor) return false;
    return !(keep && (d.start + g.T / 8 < keep->first || d.start + floor_div(-g.T, 8) >= keep->second));
}

// detect's fine stage: timing to T/32 over +-T/8, CFO to R/16 over +-R/8; a coarse 3 x 5 pass, then the 3 x 3
// around its best. Points in that order, each evaluated once.
FineF::FineF(const cpm::Grid& g, const cpm::Detection& coarse) : g_(&g), best_(coarse) {
    const std::int64_t T = g.T;
    const std::int64_t step = std::max<std::int64_t>(1, T / 32), lo = floor_div(-T, 8), hi = T / 8;
    for (std::int64_t dt = lo; dt < hi + 1; dt += step) dts_.push_back(dt);
    ndt_ = static_cast<int>(dts_.size());
    evaled_.assign(static_cast<std::size_t>(5 * ndt_), 0);
    best_di_ = ndt_ / 2;
    for (int qi : {0, 2, 4}) {
        for (int di = 0; di < ndt_; di += 2) queue_.push_back({qi, di});
        if (ndt_ > 0 && ((ndt_ - 1) & 1)) queue_.push_back({qi, ndt_ - 1});
    }
}

bool FineF::step(std::span<const float> x, int max_points) {
    const auto& g = *g_;
    const auto& fs = front_sync(g);
    const std::size_t R = fs.rows.size();
    const std::int64_t T = g.T;
    int n = 0;
    while (!done_) {
        if (next_ == queue_.size()) {
            if (second_) {
                done_ = true;
                best_.start = s_best_, best_.cfo = c_best_;
                break;
            }
            second_ = true;  // the 3 x 3 around the coarse pass's best
            const int cq = best_qi_, cd = best_di_;
            for (int qi = std::max(0, cq - 1); qi <= std::min(4, cq + 1); ++qi)
                for (int di = std::max(0, cd - 1); di <= std::min(ndt_ - 1, cd + 1); ++di) queue_.push_back({qi, di});
            continue;
        }
        const auto [qi, di] = queue_[next_];
        const std::size_t idx = static_cast<std::size_t>(qi * ndt_ + di);
        if (evaled_[idx]) {
            ++next_;
            continue;
        }
        if (n == max_points) break;
        ++next_, ++n;
        evaled_[idx] = 1;
        const std::int64_t s = best_.start + dts_[static_cast<std::size_t>(di)];
        const double c = best_.cfo + (0.0625 * (qi - 2)) * g.rate;
        double on = 0, all = 0;
        if (fs.consecutive) {  // one call for every row (native computes each row alone; the same values but the
                               // last bits: the row rotator carries in double from row to row)
            const auto E = energies_f(g, x, s + fs.rows[0] * T, static_cast<int>(R), c);
            for (std::size_t r = 0; r < R; ++r)
                for (int k = 0; k < g.m; ++k) {
                    all += E[r][k];
                    if (k == fs.tones[r]) on += E[r][k];
                }
        } else {
            for (std::size_t r = 0; r < R; ++r) {
                const auto E = energies_f(g, x, s + fs.rows[r] * T, 1, c);
                for (int k = 0; k < g.m; ++k) {
                    all += E[0][k];
                    if (k == fs.tones[r]) on += E[0][k];
                }
            }
        }
        const double v = on / all;
        if (first_pt_ || v > top_ || (v == top_ && (s > s_best_ || (s == s_best_ && c > c_best_))))
            top_ = v, s_best_ = s, c_best_ = c, best_qi_ = qi, best_di_ = di, first_pt_ = false;
    }
    return done_;
}

cpm::Detection detect_fine_f(const cpm::Grid& g, std::span<const float> x, cpm::Detection best) {
    FineF f(g, best);
    while (!f.step(x, 1 << 20)) {}
    return f.result();
}

cpm::Detection detect_f(const cpm::Grid& g, const c1f::Tracker& tr, std::span<const float> x, std::int64_t x0,
                        std::int64_t a, std::int64_t b, double floor,
                        std::optional<std::pair<std::int64_t, std::int64_t>> keep) {
    const auto best = detect_coarse_f(g, tr, x0, a, b);
    return fine_needed(g, best, floor, keep) ? detect_fine_f(g, x, best) : best;
}

FindF::FindF(const cpm::Grid& g, const c1f::Tracker& tr, std::int64_t x0, std::int64_t lo, std::int64_t hi, bool wait)
    : g_(&g), tr_(&tr), x0_(x0), lo_(lo), hi_(hi), wait_(wait) {}

FindF::FindF(const cpm::Grid& g, const cpm::Lock& cand) : g_(&g), stage_(Stage::read), copies_(tb::CPM.hdr_copies), cand_(cand) {}

void FindF::fail_read(std::int64_t len) {
    if (copies_ != 1 || h_.front < g_->wait_llr) {
        done_ = true;
        return;
    }
    cand_ = cpm::Lock{};
    cand_.wait = true;
    cand_.start = d_.start;
    cand_.cfo = d_.cfo;
    cand_.score = d_.score;
    cand_.header_end = cand_.end = d_.start + cpm::hdr_span(*g_, 2);
    if (cand_.header_end <= len) {  // both copies are in: the late lock, at once
        copies_ = tb::CPM.hdr_copies;
        stage_ = Stage::read;
        return;
    }
    if (wait_) out_ = cand_;
    done_ = true;
}

void FindF::check_detection(std::int64_t len) {  // find's checks on the detection
    if (!(lo_ <= d_.start && d_.start < hi_) || d_.score < g_->sync_threshold || d_.start + cpm::hdr_span(*g_, 1) > len ||
        d_.start < 0)
        done_ = true;
    else
        stage_ = Stage::read;
}

void FindF::locked(const cpm::Header& h) {
    out_ = copies_ == 1 ? make_lock(*g_, d_.start, d_.cfo, d_.score, h, 1)
                        : make_lock(*g_, cand_.start, cand_.cfo, cand_.score, h, tb::CPM.hdr_copies);
    done_ = true;
}

bool FindF::step(std::span<const float> x) {
    if (done_) return true;
    const auto& g = *g_;
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    const bool one = copies_ == 1;
    const std::int64_t s0 = one ? d_.start : cand_.start;
    const double cfo = one ? d_.cfo : cand_.cfo;
    switch (stage_) {
        case Stage::detect: {
            const double floor = g.sync_threshold;
            const std::int64_t T = g.T, span = front_sync(g).span;
            if (coarse_ph_ == 0) {  // the window, fixed at the first phase
                ca_ = std::min(len, std::max<std::int64_t>(0, lo_ - T));
                cb_ = std::max(ca_, std::min(len, hi_ + span + T));
                coarse_ = CoarseAcc{};
            }
            detect_coarse_phase(g, *tr_, x0_, ca_, cb_, coarse_ph_++, coarse_);
            if (coarse_ph_ < 4) break;
            d_ = detect_coarse_pick(g, *tr_, x0_, coarse_);
            if (fine_needed(g, d_, floor, std::pair{lo_, hi_})) {
                stage_ = Stage::fine;
                break;
            }
            check_detection(len);
            break;
        }
        case Stage::fine: {
            if (!fine_) fine_.emplace(g, d_);
            if (!fine_->step(x, fine_points_)) break;
            d_ = fine_->result();
            fine_.reset();
            check_detection(len);
            break;
        }
        case Stage::read: {  // lock_header's incoherent read
            if (!read_) read_.emplace(g, s0, cfo, copies_, false);
            if (!read_->step(x, read_rows_, read_cands_)) break;
            h_ = read_->result();
            read_.reset();
            if (h_.score >= (one ? g.lock_llr1 : g.lock_llr2) &&
                h_.score - h_.runner_up >= (one ? tb::CPM.hdr_margin1 : tb::CPM.hdr_margin2))
                locked(h_);
            else if (const auto gates = cpm::coh_lock(g); gates && h_.score >= cpm::COH_PREGATE[one ? 0 : 1])
                stage_ = Stage::coherent;
            else
                fail_read(len);
            break;
        }
        case Stage::coherent: {  // and its coherent one
            if (!read_) read_.emplace(g, s0, cfo, copies_, true);
            if (!read_->step(x, read_rows_, read_cands_)) break;
            const auto c = read_->result();
            read_.reset();
            const auto gates = cpm::coh_lock(g);
            if (c.score >= (*gates)[one ? 0 : 1] && c.score - c.runner_up >= (*gates)[one ? 2 : 3]) locked(c);
            else fail_read(len);
            break;
        }
    }
    return done_;
}

std::optional<cpm::Lock> late_lock_f(const cpm::Grid& g, std::span<const float> x, const cpm::Lock& cand) {
    FindF f(g, cand);
    while (!f.step(x)) {}
    return f.result();
}

std::optional<cpm::Lock> find_f(const cpm::Grid& g, const c1f::Tracker& tr, std::span<const float> x, std::int64_t x0,
                                std::int64_t lo, std::int64_t hi, bool wait) {
    FindF f(g, tr, x0, lo, hi, wait);
    while (!f.step(x)) {}
    return f.result();
}

}  // namespace sff
