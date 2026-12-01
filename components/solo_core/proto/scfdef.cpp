// Float32 port of scfde::StreamDetector (feed, start_decode, step_decode); see scfdef.hpp for what differs.
// The decode is paced finer than native: LDPC layers per call (ldpcf), not a codeword.
// Transcribed from native/core/scfde/scfde.cpp at b1a25ab; the stage comments name the native function each part
// follows.
#include "scfdef.hpp"
#include "offload.hpp"

#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "constellation/constellation.hpp"
#include "scfde/scfde_tables.hpp"
#include "util/mat.hpp"

namespace sff {

namespace sc = solo::scfde;
using solo::Mat;
using cf = std::complex<float>;
using cd = std::complex<double>;

namespace {

std::uint64_t zero_ticks() { return 0; }

constexpr double PI = std::numbers::pi;
constexpr double FS = 8000.0;
// A rotator is reseeded from an exact angle after this many steps (float error after 64 steps is ~1e-5 rad).
constexpr int ROT_RESEED = 64;
// The CFAR body sum is recomputed exactly every RESUM-th time a cadence phase is updated (study choice: float
// drift after 8 add/subtract pairs is far below the sums' noise; the exact sums cost 23-47 reads, 1/8 of the time).
constexpr std::int64_t RESUM = 8;
constexpr std::size_t BODY_MAX = 512;  // longest cadence period (5 * D = 400 for both bands)

// exp(j * w * idx), with the angle reduced in double first so a large idx keeps its precision.
cf phasor(double w, std::int64_t idx) {
    const double a = std::remainder(w * static_cast<double>(idx), 2.0 * PI);
    return {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
}

// exp(x) for x <= 0, in float: 2^k p(r), |r| <= ln2 / 2, p a degree-6 Taylor polynomial (relative error about
// 1.2e-7, a couple of ULP, against expf's half ULP); x below -87 gives 2^-126 times p, not 0. On the S3 expf is
// about 244 cycles; this is a few dozen. Used for the soft bits only, where LLRs go to a decoder that clamps them at
// 16 (CH_CLAMP).
float exp_nonpos(float x) {
    constexpr float LOG2E = 1.442695041f, LN2_HI = 0.693145752f, LN2_LO = 1.42860677e-6f, SHIFT = 12582912.0f;
    x = std::max(x, -87.0f);
    const float m = x * LOG2E + SHIFT;
    const float kf = m - SHIFT;
    const float r = (x - kf * LN2_HI) - kf * LN2_LO;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 + r * (1.0f / 720))))));
    const std::int32_t k = static_cast<std::int32_t>(kf);
    return std::bit_cast<float>(static_cast<std::uint32_t>(127 + k) << 23) * p;
}

// In-place radix-2 complex FFT, float; forward unscaled, inverse scaled by 1/n (as the native fft_1d).
struct Fft {
    int n = 0;
    std::vector<cf> tw;  // exp(-2 pi j k / n), k < n/2
    std::vector<int> rev;

    explicit Fft(int size) : n(size) {
        if (n < 2 || (n & (n - 1)) != 0) throw std::invalid_argument("Fft: size must be a power of two");
        tw.resize(static_cast<std::size_t>(n / 2));
        for (int k = 0; k < n / 2; ++k) {
            const double a = -2.0 * PI * k / n;
            tw[static_cast<std::size_t>(k)] = cf(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
        }
        rev.resize(static_cast<std::size_t>(n));
        int bits = 0;
        while ((1 << bits) < n) ++bits;
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
            rev[static_cast<std::size_t>(i)] = r;
        }
    }

    void run(cf* x, bool forward) const {
        for (int i = 0; i < n; ++i) {
            const int r = rev[static_cast<std::size_t>(i)];
            if (r > i) std::swap(x[i], x[r]);
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len / 2, step = n / len;
            for (int s = 0; s < n; s += len) {
                for (int k = 0; k < half; ++k) {
                    cf w = tw[static_cast<std::size_t>(k * step)];
                    if (!forward) w = std::conj(w);
                    const cf a = x[s + k];
                    const cf b = x[s + k + half];
                    const float br = b.real() * w.real() - b.imag() * w.imag();
                    const float bi = b.real() * w.imag() + b.imag() * w.real();
                    x[s + k] = cf(a.real() + br, a.imag() + bi);
                    x[s + k + half] = cf(a.real() - br, a.imag() - bi);
                }
            }
        }
        if (!forward) {
            const float inv = 1.0f / static_cast<float>(n);
            for (int i = 0; i < n; ++i) x[i] *= inv;
        }
    }
};

float median_f(std::vector<float> v) {  // as the native median_vec
    if (v.empty()) return 0.0f;
    const std::size_t n = v.size(), mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if (n % 2 == 1) return v[mid];
    const float hi = v[mid];
    const float lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5f * (lo + hi);
}

int sub_per_cw(const sc::Spec& s, const sc::Band& b) {  // as the native sub_per_cw
    const auto* sub = solo::config::submode(s.submode_name);
    const auto* cs = solo::constellation::find(sub->constellation);
    const int n_cap = b.blks_per_cw * b.n_blk;
    const int n_syms_need = sub->coded_bits / cs->m;
    return std::max(1, n_cap / std::max(1, n_syms_need));
}

struct EqF {
    std::vector<cf> x_hat;  // (n_blks, n_blk), row-major
    std::vector<float> mu, var;
    double df_fine = 0.0;
};

struct HeaderF {
    const sc::Spec* spec = nullptr;
    int n_cw = 1;
    float score = 0, margin = 0, corr = 0;
};

}  // namespace

Prof prof;
std::uint64_t (*now_ticks)() = zero_ticks;

struct StreamDetectorF::Impl {
    // Internal RAM on the S3, explicitly: the detector's rings (about 95 KB) are read every sample, and with
    // CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL lowered (s3/station) a plain new would put them in PSRAM.
    static void* operator new(std::size_t n) { return IntAlloc<std::byte>{}.allocate(n); }
    static void operator delete(void* p, std::size_t n) { IntAlloc<std::byte>{}.deallocate(static_cast<std::byte*>(p), n); }
    static constexpr std::size_t RX_RING = 512, RX_MASK = RX_RING - 1;
    static constexpr std::size_t SMALL_RING = 256, SMALL_MASK = SMALL_RING - 1;
    static constexpr int HP_WIN = 4000, HP_HALF = HP_WIN / 2;
    // the HP-window and raw-statistic rings at q = 1; layout_and_rings divides them by q (Neon's Q12: at q = 4 the
    // detector's state is about a quarter, so sc500's fits in internal RAM beside Wi-Fi)
    static constexpr std::size_t HP_RING = 4096, ZRAW_RING = 8192;
    static constexpr std::int64_t RESUM_EVERY = 8192;
    static constexpr int FRAC_SYMS = 256;  // symbols best_frac scores  // samples between exact re-sums of the window sums

    const sc::Band* b = nullptr;
    double cfo_hz = 0.0;
    float cfar_thresh = static_cast<float>(sc::CFAR_THRESH);
    int sps = 5, D = 80, rrc_half = 20, uw_span = 75, n_pre_pairs = sc::N_PRE_POS + sc::N_PRE_NEG;
    // Decimation after the matched filter (Neon's Q3.1, local-evidence/esp32-consult): q = 1 as native; q = 4 runs
    // sc500 at 2 kHz (sps 5, as sc2000) from the RRC's output on. Every quantity below is in decimated samples:
    // sps, D, the HP window, pre, hold and the rings; Stage 1 filters at 8 kHz (rrc_half_full) and keeps every q-th.
    int q = 1, rrc_half_full = 20, hp_win = HP_WIN, hp_half = HP_HALF, pre_s = 0, max_slip = 4;
    double fsd = FS;
    int span = 0, off9 = 0, off11 = 0, refrac = 6400, lookback = 64, hold = 64;
    // CFAR body: pairs at body_base + m * body_P, m = 0..body_M (pair_offsets' body)
    int body_base = 0, body_P = 0, body_M = 0;

    std::array<float, 16> down_lut_r{}, down_lut_i{};
    std::vector<float> h_rrc_f;
    std::vector<cf> uw;                           // unique word, float
    std::vector<cf> uw_f;                         // its FFT
    std::vector<std::pair<int, int>> pre_offs;    // (sample offset, +1/-1), the 12 preamble pairs
    std::unique_ptr<Fft> fft_uw, fft_tot;

    std::size_t mf_ring_sz = 32768, mf_ring_mask = 32767, cfar_ring_sz = 16384, cfar_ring_mask = 16383;

    std::array<float, RX_RING> z_rx_r{}, z_rx_i{};
    ext_vector<cf> z_mf_ring;  // PSRAM on the S3: 1-2 MB
    std::array<float, SMALL_RING> zb_r_ring{}, zb_i_ring{}, mf_r_ring{}, mf_i_ring{};
    int_vector<cf> pair_ring;
    int_vector<float> norm2_ring;
    std::size_t hp_mask = HP_RING - 1, zraw_mask = ZRAW_RING - 1;
    // PSRAM on the S3 (64 KB each for sc2000, which ESP-IDF would otherwise put in internal RAM; 128 KB for sc500,
    // in PSRAM either way). With the CFAR body sum recursive they are read about 14 times a sample.
    ext_vector<float> hp_r_ring, hp_i_ring, var_ring;
    int_vector<float> z_raw_ring;
    std::array<float, BODY_MAX> body_r{}, body_i{}, body_v{};

    cf sum_pair{0.0f, 0.0f};
    float sum_norm2 = 0.0f;
    std::array<float, 50> med_hist{};
    std::size_t med_count = 0, med_pos = 0;
    float cur_med2 = 0.0f;

    std::int64_t n_in = 0, n_mf = 0, n_uw = 0, n_pair = 0, n_hp = 0, n_var = 0;

    bool has_cand = false;
    std::int64_t cand_idx = 0;
    float cand_z_sq = 0.0f;
    double cand_cfo = 0.0;
    std::int64_t refrac_until = 0;
    std::int64_t last_emit_idx = std::numeric_limits<std::int64_t>::min() / 2;
    float last_emit_z_sq = 0.0f;

    Impl(std::string_view band_name, double cfo, double thresh) : cfo_hz(cfo), cfar_thresh(static_cast<float>(thresh)) {
        b = sc::band(band_name);
        if (!b) throw std::invalid_argument("Unknown SC-FDE band");
        configure(1);

        // make_band_tables, computed in double once, kept as float
        uw.resize(static_cast<std::size_t>(b->n_uw));
        for (int k = 0; k < b->n_uw; ++k) {
            const double ang = -PI * static_cast<double>(k * k) / static_cast<double>(b->n_uw);
            uw[static_cast<std::size_t>(k)] = cf(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
        fft_uw = std::make_unique<Fft>(b->n_uw);
        fft_tot = std::make_unique<Fft>(b->n_tot());
        uw_f = uw;
        fft_uw->run(uw_f.data(), true);
        {
            const int sps_full = b->sps();
            const int half = b->rrc_half_syms * sps_full;
            std::vector<double> h(static_cast<std::size_t>(2 * half + 1));
            double sq = 0.0;
            for (int i = -half; i <= half; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(sps_full);
                const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(PI * t) / (PI * t));
                const double num = sinc * std::cos(PI * b->rrc_alpha * t);
                const double den = 1.0 - (2.0 * b->rrc_alpha * t) * (2.0 * b->rrc_alpha * t) + 1e-12;
                h[static_cast<std::size_t>(i + half)] = num / den;
                sq += (num / den) * (num / den);
            }
            h_rrc_f.resize(h.size());
            for (std::size_t i = 0; i < h.size(); ++i) h_rrc_f[i] = static_cast<float>(h[i] / std::sqrt(sq));
        }
        const double s2 = std::sqrt(2.0);
        for (std::size_t k = 0; k < 16; ++k) {
            const double ang = -2.0 * PI * sc::FC * static_cast<double>(k) / FS;
            down_lut_r[k] = static_cast<float>(std::cos(ang) * s2);
            down_lut_i[k] = static_cast<float>(std::sin(ang) * s2);
        }

        layout_and_rings();
        reset(cfo);
    }


    // The CFAR's pair offsets and the rings, from the constants configure() set (in decimated samples).
    void layout_and_rings() {
        pre_offs.clear();
        // pair_offsets: preamble pairs 0..11 (signs + x9, -, +, -), then the body at a cadence of n_frame / n_uw
        if (b->n_frame() % b->n_uw != 0) throw std::logic_error("SC-FDE frame is not a whole number of UW lengths");
        const int step_d = b->n_frame() / b->n_uw;
        const int n_blks = b->blks_per_cw + 2 * b->hdr_blks;
        for (int k = 0; k < sc::N_PRE_POS - 1; ++k) pre_offs.push_back({k * D, +1});
        pre_offs.push_back({(sc::N_PRE_POS - 1) * D, -1});
        pre_offs.push_back({sc::N_PRE_POS * D, +1});
        pre_offs.push_back({(sc::N_PRE_POS + 1) * D, -1});
        body_base = n_pre_pairs * D;
        body_P = step_d * D;
        body_M = n_blks;
        if (static_cast<std::size_t>(body_P) > BODY_MAX) throw std::logic_error("BODY_MAX too small");
        span = (n_pre_pairs + step_d * n_blks + 1) * D;
        off9 = (sc::N_PRE_POS - 1) * D;
        off11 = (sc::N_PRE_POS + 1) * D;

        const bool is2000 = (b->name == "sc2000");
        mf_ring_sz = (is2000 ? 131072 : 262144) / static_cast<std::size_t>(q);
        mf_ring_mask = mf_ring_sz - 1;
        cfar_ring_sz = (is2000 ? 16384 : 32768) / static_cast<std::size_t>(q);
        cfar_ring_mask = cfar_ring_sz - 1;
        z_mf_ring.assign(mf_ring_sz, cf(0.0f, 0.0f));
        pair_ring.assign(HP_RING / static_cast<std::size_t>(q), cf(0.0f, 0.0f));
        norm2_ring.assign(HP_RING / static_cast<std::size_t>(q), 0.0f);
        hp_mask = pair_ring.size() - 1;
        if (static_cast<std::size_t>(hp_win) >= pair_ring.size()) throw std::logic_error("HP ring too small");
        z_raw_ring.assign(ZRAW_RING / static_cast<std::size_t>(q), 0.0f);
        zraw_mask = z_raw_ring.size() - 1;
        if (static_cast<std::size_t>(hold + lookback + 2) >= z_raw_ring.size()) throw std::logic_error("ZRAW ring too small");
        hp_r_ring.assign(cfar_ring_sz, 0.0f);
        hp_i_ring.assign(cfar_ring_sz, 0.0f);
        var_ring.assign(cfar_ring_sz, 1e-18f);
    }

    void set_decimate(int q_) {
        const bool causal = hp_lag == 0;
        configure(q_);
        layout_and_rings();
        hp_lag = causal ? 0 : hp_half;
        reset(cfo_hz);
    }

    // The sample-rate-dependent constants for decimation q (1: native).
    void configure(int q_) {
        q = q_;
        fsd = FS / q;
        const int sps_full = b->sps();
        if (sps_full % q) throw std::invalid_argument("SC-FDE decimation must divide the samples per symbol");
        sps = sps_full / q;
        D = b->lag_samples() / q;
        rrc_half_full = b->rrc_half_syms * sps_full;
        rrc_half = rrc_half_full;  // Stage 1's delay, in input samples
        uw_span = (b->n_uw - 1) * sps;
        refrac = static_cast<int>(0.8 * fsd);
        lookback = static_cast<int>(std::llround(sc::FIRST_ARRIVAL_MS * 1e-3 * fsd));
        pre_s = b->pre_samples() / q;
        hold = std::max(lookback, pre_s);
        hp_win = HP_WIN / q, hp_half = hp_win / 2;
        max_slip = std::max(1, 4 / q);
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
        std::fill(pair_ring.begin(), pair_ring.end(), cf(0.0f, 0.0f));
        std::fill(norm2_ring.begin(), norm2_ring.end(), 0.0f);
        std::fill(hp_r_ring.begin(), hp_r_ring.end(), 0.0f);
        std::fill(hp_i_ring.begin(), hp_i_ring.end(), 0.0f);
        std::fill(var_ring.begin(), var_ring.end(), 1e-18f);
        std::fill(z_raw_ring.begin(), z_raw_ring.end(), 0.0f);
        body_r.fill(0.0f);
        body_i.fill(0.0f);
        body_v.fill(0.0f);
        sum_pair = cf(0.0f, 0.0f);
        sum_norm2 = 0.0f;
        med_hist.fill(0.0f);
        med_count = med_pos = 0;
        cur_med2 = 0.0f;
        n_in = n_mf = n_uw = n_pair = n_hp = n_var = 0;
        has_cand = false;
        cand_idx = 0;
        cand_z_sq = 0.0f;
        cand_cfo = 0.0;
        refrac_until = 0;
        last_emit_idx = std::numeric_limits<std::int64_t>::min() / 2;
        last_emit_z_sq = 0.0f;
    }

    float update_median_inplace(std::span<float> mag2s) {  // as native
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
        std::nth_element(htmp.begin(), htmp.begin() + static_cast<std::ptrdiff_t>(hmid),
                         htmp.begin() + static_cast<std::ptrdiff_t>(med_count));
        cur_med2 = htmp[hmid];
        return blk_med2;
    }

    // One CFAR index: the native Stage 5 for one sample, with the body sum kept per cadence phase.
    void cfar_one(std::int64_t idx, std::vector<Trigger>& out) {
        const float* hr = hp_r_ring.data();
        const float* hi = hp_i_ring.data();
        const float* vr = var_ring.data();
        const std::size_t msk = cfar_ring_mask;
        float pr = 0.0f, pi = 0.0f, pv = 0.0f;
        for (const auto& [off, sgn] : pre_offs) {
            const std::size_t r = static_cast<std::size_t>(idx + off) & msk;
            if (sgn > 0) pr += hr[r], pi += hi[r];
            else pr -= hr[r], pi -= hi[r];
            pv += vr[r];
        }
        const std::size_t slot = static_cast<std::size_t>(idx % body_P);
        float br, bi, bv;
        if ((idx / body_P) % RESUM == 0) {
            br = bi = bv = 0.0f;
            for (int m = 0; m <= body_M; ++m) {
                const std::size_t r = static_cast<std::size_t>(idx + body_base + m * body_P) & msk;
                br += hr[r], bi += hi[r], bv += vr[r];
            }
        } else {  // Body(idx) = Body(idx - P) - pair(idx - P + base) + pair(idx + base + M P)
            const std::size_t ro = static_cast<std::size_t>(idx - body_P + body_base) & msk;
            const std::size_t rn = static_cast<std::size_t>(idx + body_base + body_M * body_P) & msk;
            br = body_r[slot] - hr[ro] + hr[rn];
            bi = body_i[slot] - hi[ro] + hi[rn];
            bv = body_v[slot] - vr[ro] + vr[rn];
        }
        body_r[slot] = br, body_i[slot] = bi, body_v[slot] = bv;

        const float mr = pr + br, mi = pi + bi;
        const float z_raw = (mr * mr + mi * mi) / (pv + bv + 1e-18f);
        z_raw_ring[static_cast<std::size_t>(idx) & zraw_mask] = z_raw;
        float z_sq = 0.0f;
        if (z_raw >= cfar_thresh) {
            const std::size_t r9 = static_cast<std::size_t>(idx + off9) & msk;
            const std::size_t r11 = static_cast<std::size_t>(idx + off11) & msk;
            const float mfr = -(hr[r9] + hr[r11]), mfi = -(hi[r9] + hi[r11]);
            const float var_flip = vr[r9] + vr[r11];
            const float u_flip = (mfr * br + mfi * bi) / (std::sqrt(var_flip + 1e-18f) * (std::hypot(br, bi) + 1e-18f));
            if (u_flip >= 2.0f) z_sq = z_raw;
        }
        const bool open = idx >= refrac_until || (idx > last_emit_idx + pre_s && z_sq > last_emit_z_sq);
        if (z_sq >= cfar_thresh && open) {
            const double cfo_est = cfo_hz + static_cast<double>(std::atan2(mi, mr)) / (2.0 * PI * (D / fsd));
            if (!has_cand || z_sq > cand_z_sq) {
                has_cand = true;
                cand_idx = idx;
                cand_z_sq = z_sq;
                cand_cfo = cfo_est;
            }
        }
        if (has_cand && idx >= cand_idx + hold) {
            const float thresh_early = static_cast<float>(sc::FIRST_ARRIVAL_AMP_RATIO * sc::FIRST_ARRIVAL_AMP_RATIO) *
                                       z_raw_ring[static_cast<std::size_t>(cand_idx) & zraw_mask];
            std::int64_t idx_pick = cand_idx;
            for (std::int64_t j = cand_idx - lookback + 1; j < cand_idx; ++j) {
                if (j <= 0) continue;
                const float v = z_raw_ring[static_cast<std::size_t>(j) & zraw_mask];
                if (v >= thresh_early && v >= z_raw_ring[static_cast<std::size_t>(j - 1) & zraw_mask] &&
                    v >= z_raw_ring[static_cast<std::size_t>(j + 1) & zraw_mask]) {
                    idx_pick = j;
                    break;
                }
            }
            out.push_back(Trigger{std::string(b->name), idx_pick, cand_idx, cand_cfo, static_cast<double>(cand_z_sq)});
            refrac_until = cand_idx + refrac;
            last_emit_idx = cand_idx;
            last_emit_z_sq = cand_z_sq;
            has_cand = false;
        }
    }

    std::vector<Trigger> feed(std::span<const float> rx) {
        std::vector<Trigger> out;
        if (rx.empty()) return out;
        auto t0 = now_ticks();

        // Stage 1 (as native): downconvert, symmetric RRC into z_mf_ring
        const std::int64_t mf_start = n_mf;
        std::vector<float> mag2(rx.size());
        std::size_t mag_cnt = 0;
        const float h_center = h_rrc_f[static_cast<std::size_t>(rrc_half)];
        const float* hrrc = h_rrc_f.data();
        const std::size_t rh = static_cast<std::size_t>(rrc_half);
        for (float sf : rx) {
            const std::int64_t t = n_in++;
            const std::size_t ti = static_cast<std::size_t>(t) & RX_MASK;
            const std::size_t li = static_cast<std::size_t>(t) & 15U;
            z_rx_r[ti] = sf * down_lut_r[li];
            z_rx_i[ti] = sf * down_lut_i[li];
            if (t < rrc_half) continue;
            const std::int64_t t_mf = t - rrc_half;
            if (q > 1 && t_mf % q) continue;  // decimated: the matched filter's every q-th output only
            const std::size_t im = static_cast<std::size_t>(t_mf) & RX_MASK;
            float ar = z_rx_r[im] * h_center, ai = z_rx_i[im] * h_center;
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
            const std::int64_t o = t_mf / q;
            z_mf_ring[static_cast<std::size_t>(o) & mf_ring_mask] = cf(ar, ai);
            mag2[mag_cnt++] = ar * ar + ai * ai;
            n_mf = o + 1;
        }
        const float blk_med2 = update_median_inplace(std::span<float>(mag2.data(), mag_cnt));
        const float eff_med2 = std::max(cur_med2, 0.0625f * blk_med2);
        const float clip_lim2 = (eff_med2 > 1e-18f)
                                    ? (static_cast<float>(sc::CLIP_MEDIAN_MULT * sc::CLIP_MEDIAN_MULT) * eff_med2)
                                    : 1e30f;
        const float clip_lim = std::sqrt(clip_lim2);
        auto t1 = now_ticks();
        prof.mf += t1 - t0;

        // Stages 2-4 (as native): QRN clip, CFO phasor, sparse UW MF, lag-D pair, O(1) high-pass and variance;
        // then Stage 5 for each new CFAR index.
        const bool has_cfo = (cfo_hz != 0.0);
        const double w_cfo = -2.0 * PI * cfo_hz / fsd;
        cf rot = has_cfo ? phasor(w_cfo, mf_start) : cf(1.0f, 0.0f);
        const cf d_rot = has_cfo ? phasor(w_cfo, 1) : cf(1.0f, 0.0f);
        const int n_uw_taps = b->n_uw;
        std::uint64_t cfar_ticks = 0;
        for (std::int64_t t_mf = mf_start; t_mf < n_mf; ++t_mf) {
            const cf z0 = z_mf_ring[static_cast<std::size_t>(t_mf) & mf_ring_mask];
            float zr = z0.real(), zi = z0.imag();
            const float m2 = zr * zr + zi * zi;
            if (m2 > clip_lim2) {
                const float s = clip_lim / std::sqrt(m2);
                zr *= s;
                zi *= s;
            }
            const std::size_t zbi = static_cast<std::size_t>(t_mf) & SMALL_MASK;
            if (has_cfo) {
                zb_r_ring[zbi] = zr * rot.real() - zi * rot.imag();
                zb_i_ring[zbi] = zr * rot.imag() + zi * rot.real();
                rot *= d_rot;
            } else {
                zb_r_ring[zbi] = zr;
                zb_i_ring[zbi] = zi;
            }

            if (t_mf < uw_span) continue;
            const std::int64_t m = t_mf - uw_span;
            float ur = 0.0f, ui = 0.0f;
            for (int k = 0; k < n_uw_taps; ++k) {
                const std::size_t zk = static_cast<std::size_t>(m + k * sps) & SMALL_MASK;
                const float br = zb_r_ring[zk], bi = zb_i_ring[zk];
                const cf u = std::conj(uw[static_cast<std::size_t>(k)]);
                ur += br * u.real() - bi * u.imag();
                ui += br * u.imag() + bi * u.real();
            }
            const std::size_t mfi = static_cast<std::size_t>(m) & SMALL_MASK;
            mf_r_ring[mfi] = ur;
            mf_i_ring[mfi] = ui;
            n_uw = m + 1;

            if (m < D) continue;
            const std::int64_t t_p = m - D;
            const std::size_t mpi = static_cast<std::size_t>(t_p) & SMALL_MASK;
            const float mpr = mf_r_ring[mpi], mpim = mf_i_ring[mpi];
            const cf p(ur * mpr + ui * mpim, ui * mpr - ur * mpim);
            if (t_p >= hp_win) sum_pair -= pair_ring[static_cast<std::size_t>(t_p - hp_win) & hp_mask];
            pair_ring[static_cast<std::size_t>(t_p) & hp_mask] = p;
            sum_pair += p;
            n_pair = t_p + 1;
            // Exact re-sums of the window sums every RESUM_EVERY samples, so float error can't build up (native:
            // the pair sum only, once per feed call; its variance sum is double).
            if (n_pair >= hp_win && n_pair % RESUM_EVERY == 0) {
                cf s(0.0f, 0.0f);
                for (int k = 0; k < hp_win; ++k) s += pair_ring[static_cast<std::size_t>(n_pair - 1 - k) & hp_mask];
                sum_pair = s;
            }

            if (t_p < hp_lag) continue;
            const std::int64_t t_hp = t_p - hp_lag;
            const float inv_p = 1.0f / static_cast<float>(std::min<std::int64_t>(t_p + 1, hp_win));
            const cf pc = pair_ring[static_cast<std::size_t>(t_hp) & hp_mask];
            const float hpr = pc.real() - sum_pair.real() * inv_p;
            const float hpi = pc.imag() - sum_pair.imag() * inv_p;
            const std::size_t hidx = static_cast<std::size_t>(t_hp) & cfar_ring_mask;
            hp_r_ring[hidx] = hpr;
            hp_i_ring[hidx] = hpi;
            const float n2 = hpr * hpr + hpi * hpi;
            if (t_hp >= hp_win) sum_norm2 -= norm2_ring[static_cast<std::size_t>(t_hp - hp_win) & hp_mask];
            norm2_ring[static_cast<std::size_t>(t_hp) & hp_mask] = n2;
            sum_norm2 += n2;
            n_hp = t_hp + 1;
            if (n_hp >= hp_win && n_hp % RESUM_EVERY == 0) {
                float s = 0.0f;
                for (int k = 0; k < hp_win; ++k) s += norm2_ring[static_cast<std::size_t>(n_hp - 1 - k) & hp_mask];
                sum_norm2 = s;
            }

            if (t_hp < hp_lag) continue;
            const std::int64_t t_v = t_hp - hp_lag;
            const float cnt_v = static_cast<float>(std::min<std::int64_t>(t_hp + 1, hp_win));
            var_ring[static_cast<std::size_t>(t_v) & cfar_ring_mask] = std::max(sum_norm2 / cnt_v, 0.0f) + 1e-18f;
            n_var = t_v + 1;

            if (t_v < span) continue;
            const auto c0 = now_ticks();
            cfar_one(t_v - span, out);
            cfar_ticks += now_ticks() - c0;
        }
        const auto t2 = now_ticks();
        prof.cfar += cfar_ticks;
        prof.comb += (t2 - t1) - cfar_ticks;
        return out;
    }

    std::int64_t burst_end_sample(const Trigger& trigger, int n_cw) const {
        const int n_blks = n_cw * b->blks_per_cw + 2 * b->hdr_blks;
        const int total_syms = n_blks * b->n_frame() + 2 * b->n_uw;
        return trigger.start + pre_s + static_cast<std::int64_t>(total_syms) * sps + 16 / q;
    }

    // extract_syms_ring: one sample per symbol from the ring, de-rotated by f_hz, with a float rotator
    // The MF output at idx + f (decimated only, Neon's fix C): 4-tap cubic Lagrange interpolation; the 2 kHz ring
    // still holds sc500's +-250 Hz band four times over.
    cf interp(std::int64_t idx, float f) const {
        const float fl = std::floor(f);
        const std::int64_t n = idx + static_cast<std::int64_t>(fl);
        const float mu = f - fl;
        const float cm1 = -mu * (mu - 1) * (mu - 2) / 6, c0 = (mu + 1) * (mu - 1) * (mu - 2) / 2;
        const float c1 = -(mu + 1) * mu * (mu - 2) / 2, c2 = (mu + 1) * mu * (mu - 1) / 6;
        auto z = [&](std::int64_t k) { return z_mf_ring[static_cast<std::size_t>(k) & mf_ring_mask]; };
        return z(n - 1) * cm1 + z(n) * c0 + z(n + 1) * c1 + z(n + 2) * c2;
    }

    // The fractional timing in [-0.75, 0.75] decimated samples (8 kHz resolution at q = 4) that maximises the MF's
    // energy at the symbol instants over the first n symbols (Neon's fix C: q = 4 quantises the start to +-0.1 symbol).
    float best_frac(std::int64_t ptr, int n) const {
        float best = 0.0f;
        double top = -1.0;
        for (int k = -3; k <= 3; ++k) {
            const float f = 0.25f * static_cast<float>(k);
            double e = 0;
            for (int i = 0; i < n; ++i) e += std::norm(interp(ptr + static_cast<std::int64_t>(i) * sps, f));
            if (e > top) top = e, best = f;
        }
        return best;
    }

    std::vector<cf> extract_syms(std::int64_t ptr, int n_syms, double f_hz, float frac = 0.0f) const {
        const auto t0 = now_ticks();
        std::vector<cf> syms(static_cast<std::size_t>(n_syms));
        const double w = -2.0 * PI * f_hz / fsd;
        const cf step = phasor(w * sps, 1);
        cf rot;
        for (int i = 0; i < n_syms; ++i) {
            const std::int64_t idx = ptr + static_cast<std::int64_t>(i) * sps;
            if (frac == 0.0f) {
                if (i % ROT_RESEED == 0) rot = phasor(w, idx);
                syms[static_cast<std::size_t>(i)] = z_mf_ring[static_cast<std::size_t>(idx) & mf_ring_mask] * rot;
            } else {
                if (i % ROT_RESEED == 0) {  // the CFO's phase at the fractional sample time
                    const double a = std::remainder(w * (static_cast<double>(idx) + frac), 2.0 * PI);
                    rot = cf(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
                }
                syms[static_cast<std::size_t>(i)] = interp(idx, frac) * rot;
            }
            rot *= step;
        }
        prof.extract += now_ticks() - t0;
        return syms;
    }

    // equalize_blocks, in float
    EqF equalize(std::vector<cf> rx, int n_blks) const {
        const auto t0 = now_ticks();
        const int nu = b->n_uw, nb = b->n_blk, nt = b->n_tot(), nf = b->n_frame();
        const std::size_t NU = static_cast<std::size_t>(nu), NT = static_cast<std::size_t>(nt);
        std::vector<cf> H_u(static_cast<std::size_t>(n_blks + 1) * NU);
        auto compute_Hu = [&]() {
            for (int i = 0; i <= n_blks; ++i) {
                cf* row = &H_u[static_cast<std::size_t>(i) * NU];
                std::copy_n(rx.begin() + i * nf + nu, nu, row);
                fft_uw->run(row, true);
                for (int k = 0; k < nu; ++k) row[k] /= uw_f[static_cast<std::size_t>(k)];
            }
        };
        compute_Hu();

        std::vector<float> p_bin(NU, 0.0f);
        for (int i = 0; i <= n_blks; ++i)
            for (int k = 0; k < nu; ++k) p_bin[static_cast<std::size_t>(k)] += std::norm(H_u[i * NU + k]);
        for (float& v : p_bin) v /= static_cast<float>(n_blks + 1);
        std::vector<bool> hot(NU, false);
        if (nu >= 8) {
            const float med_p = median_f(p_bin);
            bool all_hot = true;
            for (int k = 0; k < nu; ++k) {
                hot[static_cast<std::size_t>(k)] = p_bin[static_cast<std::size_t>(k)] > 6.0f * med_p;
                if (!hot[static_cast<std::size_t>(k)]) all_hot = false;
            }
            if (all_hot) std::fill(hot.begin(), hot.end(), false);
        }

        cf d_fine(0.0f, 0.0f);
        for (int i = 0; i < n_blks; ++i)
            for (int k = 0; k < nu; ++k)
                if (!hot[static_cast<std::size_t>(k)]) d_fine += H_u[(i + 1) * NU + k] * std::conj(H_u[i * NU + k]);
        const double df_fine = (std::abs(d_fine) > 0.0f)
                                   ? (static_cast<double>(std::arg(d_fine)) / (2.0 * PI * (static_cast<double>(nf) / b->rate)))
                                   : 0.0;
        {
            const double w = -2.0 * PI * df_fine / b->rate;
            const cf step = phasor(w, 1);
            cf rot;
            for (std::size_t i = 0; i < rx.size(); ++i) {
                if (i % ROT_RESEED == 0) rot = phasor(w, static_cast<std::int64_t>(i));
                rx[i] *= rot;
                rot *= step;
            }
        }

        compute_Hu();
        for (int k = 0; k < nu; ++k) {
            if (!hot[static_cast<std::size_t>(k)]) continue;
            const int km = (k + nu - 1) % nu, kp = (k + 1) % nu;
            for (int i = 0; i <= n_blks; ++i) H_u[i * NU + k] = 0.5f * (H_u[i * NU + km] + H_u[i * NU + kp]);
        }
        std::vector<cf> h_t = H_u;
        for (int i = 0; i <= n_blks; ++i) fft_uw->run(&h_t[static_cast<std::size_t>(i) * NU], false);

        std::vector<float> dh_sum(static_cast<std::size_t>(n_blks), 0.0f);
        for (int i = 0; i < n_blks; ++i) {
            float s = 0.0f;
            for (int k = 0; k < nu; ++k) s += std::norm(h_t[(i + 1) * NU + k] - h_t[i * NU + k]);
            dh_sum[static_cast<std::size_t>(i)] = s;
        }

        float n0_sym = 1e-4f;
        if (nu >= 8) {
            std::vector<float> tap_pow(NU, 0.0f);
            for (int i = 0; i <= n_blks; ++i)
                for (int k = 0; k < nu; ++k) tap_pow[static_cast<std::size_t>(k)] += std::norm(h_t[i * NU + k]);
            for (float& v : tap_pow) v /= static_cast<float>(n_blks + 1);
            std::vector<int> ord(NU);
            for (int k = 0; k < nu; ++k) ord[static_cast<std::size_t>(k)] = k;
            std::sort(ord.begin(), ord.end(), [&](int a, int c) {
                return tap_pow[static_cast<std::size_t>(a)] < tap_pow[static_cast<std::size_t>(c)];
            });
            const float quiet = (tap_pow[static_cast<std::size_t>(ord[0])] + tap_pow[static_cast<std::size_t>(ord[1])] +
                                 tap_pow[static_cast<std::size_t>(ord[2])]) / 3.0f;
            n0_sym = std::max(quiet * static_cast<float>(nu), 1e-4f);
            std::vector<bool> keep(NU, false);
            for (int k = 0; k < nu; ++k) keep[static_cast<std::size_t>(k)] = tap_pow[static_cast<std::size_t>(k)] > 3.0f * quiet;
            keep[static_cast<std::size_t>(ord[NU - 1])] = true;
            keep[static_cast<std::size_t>(ord[NU - 2])] = true;
            for (int i = 0; i <= n_blks; ++i)
                for (int k = 0; k < nu; ++k)
                    if (!keep[static_cast<std::size_t>(k)]) h_t[i * NU + k] = cf(0.0f, 0.0f);
        } else {
            n0_sym = std::max(median_f(dh_sum) * 0.5f, 1e-3f);
        }

        std::vector<cf> Y_f(static_cast<std::size_t>(n_blks) * NT);
        std::vector<float> pow_f(NT, 0.0f);
        for (int i = 0; i < n_blks; ++i) {
            cf* row = &Y_f[static_cast<std::size_t>(i) * NT];
            std::copy_n(rx.begin() + i * nf + 2 * nu, nt, row);
            fft_tot->run(row, true);
            for (int k = 0; k < nt; ++k) pow_f[static_cast<std::size_t>(k)] += std::norm(row[k]);
        }
        for (float& v : pow_f) v /= static_cast<float>(n_blks) * static_cast<float>(nt);
        const float med_f = median_f(pow_f);
        std::vector<float> n0_f(NT);
        for (int k = 0; k < nt; ++k)
            n0_f[static_cast<std::size_t>(k)] = (pow_f[static_cast<std::size_t>(k)] > 6.0f * med_f) ? pow_f[static_cast<std::size_t>(k)] : n0_sym;

        EqF out;
        out.x_hat.resize(static_cast<std::size_t>(n_blks) * static_cast<std::size_t>(nb));
        out.mu.resize(static_cast<std::size_t>(n_blks));
        out.var.resize(static_cast<std::size_t>(n_blks));
        out.df_fine = df_fine;
        // decimated, a 4-symbol UW's equaliser gets one pre-cursor tap (Neon's fix A): all-causal, it can't
        // equalise a burst whose quantised start is late
        const int n_causal = (q > 1 && nu == 4) ? 3 : std::min(12, nu), n_pre = nu - n_causal;
        std::vector<cf> H_f(NT), YW(NT);
        for (int i = 0; i < n_blks; ++i) {
            std::fill(H_f.begin(), H_f.end(), cf(0.0f, 0.0f));
            for (int k = 0; k < n_causal; ++k) H_f[static_cast<std::size_t>(k)] = 0.5f * (h_t[i * NU + k] + h_t[(i + 1) * NU + k]);
            for (int k = 0; k < n_pre; ++k)
                H_f[static_cast<std::size_t>(nt - n_pre + k)] =
                    0.5f * (h_t[i * NU + n_causal + k] + h_t[(i + 1) * NU + n_causal + k]);
            const float dh = dh_sum[static_cast<std::size_t>(i)] / 12.0f;
            fft_tot->run(H_f.data(), true);
            float mu_acc = 0.0f;
            const cf* Y = &Y_f[static_cast<std::size_t>(i) * NT];
            for (int k = 0; k < nt; ++k) {
                const cf hf = H_f[static_cast<std::size_t>(k)];
                const cf W = std::conj(hf) / (std::norm(hf) + n0_f[static_cast<std::size_t>(k)] + dh + 1e-9f);
                YW[static_cast<std::size_t>(k)] = Y[k] * W;
                mu_acc += (W * hf).real();
            }
            fft_tot->run(YW.data(), false);
            std::copy_n(YW.begin(), nb, out.x_hat.begin() + static_cast<std::ptrdiff_t>(i) * nb);
            const float mu = std::clamp(mu_acc / static_cast<float>(nt), 1e-3f, 0.998f);
            out.mu[static_cast<std::size_t>(i)] = mu;
            out.var[static_cast<std::size_t>(i)] = std::max(mu * (1.0f - mu), 1e-3f);
        }
        prof.fde += now_ticks() - t0;
        return out;
    }

    HeaderF decode_header(const EqF& eq) const {  // as native, in float
        const auto t0 = now_ticks();
        const int h = b->hdr_blks, n_syms = b->hdr_syms_total(), nb = b->n_blk;
        std::vector<float> llr;
        llr.reserve(static_cast<std::size_t>(n_syms));
        auto push_blk = [&](int blk) {
            const float scale = 2.0f * eq.mu[static_cast<std::size_t>(blk)] / std::max(eq.var[static_cast<std::size_t>(blk)], 1e-3f);
            for (int k = 0; k < nb; ++k) llr.push_back(eq.x_hat[static_cast<std::size_t>(blk * nb + k)].real() * scale);
        };
        for (int i = 0; i < h; ++i) push_blk(i);
        for (int i = 0; i < h; ++i) push_blk(h + b->blks_per_cw + i);
        float llr_sq = 0.0f;
        for (float v : llr) llr_sq += v * v;
        const float denom = std::sqrt(static_cast<float>(n_syms) * std::max(llr_sq, 1e-18f));
        const bool is2000 = (b->name == "sc2000");
        const int n_w = is2000 ? sc::tables::HDR_WORDS_SC2000 : sc::tables::HDR_WORDS_SC500;
        const std::int8_t* cb = is2000 ? sc::tables::HDR_CB_SC2000.data() : sc::tables::HDR_CB_SC500.data();
        float best1 = -std::numeric_limits<float>::infinity(), best2 = best1;
        int best_i = 0;
        for (int w = 0; w < n_w; ++w) {
            const std::int8_t* row = cb + static_cast<std::size_t>(w) * static_cast<std::size_t>(n_syms);
            float s = 0.0f;
            for (int j = 0; j < n_syms; ++j) s += static_cast<float>(row[j]) * llr[static_cast<std::size_t>(j)];
            if (s > best1) best2 = best1, best1 = s, best_i = w;
            else if (s > best2) best2 = s;
        }
        const auto meta = is2000 ? sc::tables::HDR_META_SC2000[static_cast<std::size_t>(best_i)]
                                 : sc::tables::HDR_META_SC500[static_cast<std::size_t>(best_i)];
        prof.header += now_ticks() - t0;
        return HeaderF{sc::spec_by_index(b->name, meta[0]), meta[1], best1, best1 - best2, best1 / denom};
    }

    // demap_cw, with float LLRs for Gray QPSK and Gray square QAM (as constellation::llr's llr_qpsk / llr_square)
    std::vector<float> demap(const EqF& eq, int blk_off, const sc::Spec& s) const {
        const auto t0 = now_ticks();
        const auto* sub = solo::config::submode(s.submode_name);
        const auto* cs = solo::constellation::find(sub->constellation);
        const int m_bits = cs->m, nb = b->n_blk, bpc = b->blks_per_cw;
        const int n_syms = bpc * nb;
        const int total_bits = sub_per_cw(s, *b) * sub->coded_bits;
        std::vector<float> llr_int(static_cast<std::size_t>(n_syms) * static_cast<std::size_t>(m_bits));
        const bool gray = cs->name.starts_with("gray-qam");
        if (gray && m_bits <= 8) {
            const int k = m_bits / 2, n = 1 << k;
            std::array<float, 16> amp{}, d{};
            for (int l = 0; l < n; ++l) amp[static_cast<std::size_t>(l)] = static_cast<float>(cs->points[std::size_t(l) << k].real());
            constexpr float S0 = -2.0f * 1.41421356237309505f;
            for (int r = 0; r < bpc; ++r) {
                const int blk = blk_off + r;
                const float mu = eq.mu[static_cast<std::size_t>(blk)], var = eq.var[static_cast<std::size_t>(blk)];
                for (int c = 0; c < nb; ++c) {
                    const cf y = eq.x_hat[static_cast<std::size_t>(blk * nb + c)];
                    float* o = &llr_int[static_cast<std::size_t>((r * nb + c) * m_bits)];
                    if (m_bits == 2) {
                        const float sc_ = S0 / var;
                        o[0] = y.real() * mu * sc_;
                        o[1] = y.imag() * mu * sc_;
                        continue;
                    }
                    const float w = mu * mu / var;  // h = mu (real, > 0): z = y / mu
                    // Per axis: each level's exp once, against the axis's best level, shared by both halves of every
                    // bit; LLR = log(sum over bit 0 / sum over bit 1). The same log-sum-exp as llr_square in exact
                    // arithmetic (it takes a max per half); a half below 1e-30 of the best is floored, so |LLR|
                    // caps at 69, past the decoder's input clamp of 16.
                    for (const float t : {y.real() / mu, y.imag() / mu}) {
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int l = 0; l < n; ++l) {
                            const float e = t - amp[static_cast<std::size_t>(l)];
                            d[static_cast<std::size_t>(l)] = -w * e * e;
                            mx = std::max(mx, d[static_cast<std::size_t>(l)]);
                        }
                        for (int l = 0; l < n; ++l) d[static_cast<std::size_t>(l)] = exp_nonpos(d[static_cast<std::size_t>(l)] - mx);
                        for (int j = 0; j < k; ++j) {
                            float s0 = 0.0f, s1 = 0.0f;
                            for (int l = 0; l < n; ++l) ((l >> (k - 1 - j) & 1) ? s1 : s0) += d[static_cast<std::size_t>(l)];
                            *o++ = std::log(std::max(s0, 1e-30f) / std::max(s1, 1e-30f));
                        }
                    }
                }
            }
        } else {  // general constellations: constellation::llr's llr_general (exact log-sum-exp per bit), in float
            const std::size_t M = cs->points.size();
            std::vector<float> pr(M), pi(M), d(M), ping(M), pong(M), s0(static_cast<std::size_t>(m_bits)),
                s1(static_cast<std::size_t>(m_bits));
            for (std::size_t p = 0; p < M; ++p)
                pr[p] = static_cast<float>(cs->points[p].real()), pi[p] = static_cast<float>(cs->points[p].imag());
            // A half's sum is floored here, where native floors at 1e-300 in double: |LLR| caps at 69 rather than
            // 690, which changes nothing downstream (the LDPC decoder clamps its input at CH_CLAMP = 16).
            constexpr float FLOOR = 1e-30f;
            for (int r = 0; r < bpc; ++r) {
                const int blk = blk_off + r;
                const float mu = eq.mu[static_cast<std::size_t>(blk)], var = eq.var[static_cast<std::size_t>(blk)];
                for (int c = 0; c < nb; ++c) {
                    const cf y = eq.x_hat[static_cast<std::size_t>(blk * nb + c)];
                    float mx = -std::numeric_limits<float>::infinity();
                    for (std::size_t p = 0; p < M; ++p) {
                        const float dr = y.real() - mu * pr[p], di = y.imag() - mu * pi[p];
                        d[p] = -(dr * dr + di * di) / var;
                        mx = std::max(mx, d[p]);
                    }
                    for (std::size_t p = 0; p < M; ++p) ping[p] = exp_nonpos(d[p] - mx);
                    float *pa = ping.data(), *pb = pong.data();
                    std::size_t n = M;
                    for (int j = m_bits - 1; j >= 0; --j) {
                        float zeros = 0.0f, ones = 0.0f;
                        for (std::size_t q = 0; q < n; q += 2) {
                            pb[q / 2] = pa[q] + pa[q + 1];
                            zeros += pa[q];
                            ones += pa[q + 1];
                        }
                        s0[static_cast<std::size_t>(j)] = zeros;
                        s1[static_cast<std::size_t>(j)] = ones;
                        n /= 2;
                        std::swap(pa, pb);
                    }
                    float* o = &llr_int[static_cast<std::size_t>((r * nb + c) * m_bits)];
                    for (int j = 0; j < m_bits; ++j)
                        o[j] = std::log(std::max(s0[static_cast<std::size_t>(j)], FLOOR) /
                                        std::max(s1[static_cast<std::size_t>(j)], FLOOR));
                }
            }
        }
        // reverse transpose, as native
        std::vector<float> out(static_cast<std::size_t>(total_bits));
        int pos = 0;
        for (int r = 0; r < bpc && pos < total_bits; ++r)
            for (int c = 0; c < nb && pos < total_bits; ++c) {
                const std::size_t src = static_cast<std::size_t>((c * bpc + r) * m_bits);
                for (int bit = 0; bit < m_bits && pos < total_bits; ++bit) out[static_cast<std::size_t>(pos++)] = llr_int[src + static_cast<std::size_t>(bit)];
            }
        prof.demap += now_ticks() - t0;
        return out;
    }

    // estimate_sample_slip_ring, float, over the unique word's nonzero taps only
    int estimate_slip(std::int64_t ptr_ref, std::int64_t ptr_next, double cfo, int max_slip = 4) const {
        const auto t0 = now_ticks();
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        if (ptr_ref - max_slip < earliest || ptr_next + 2 * D + max_slip > n_mf) {
            prof.slip += now_ticks() - t0;
            return 0;
        }
        const int win = D + 2 * max_slip, len = win + D, m = len - D + 1;
        const double w = -2.0 * PI * cfo / fsd;
        const cf step = phasor(w, 1);
        std::vector<cf> seg(static_cast<std::size_t>(len));
        auto corr_mag = [&](std::int64_t ptr, std::vector<float>& out) {
            cf rot;
            for (int i = 0; i < len; ++i) {
                const std::int64_t idx = ptr - max_slip + i;
                if (i % ROT_RESEED == 0) rot = phasor(w, idx);
                seg[static_cast<std::size_t>(i)] = z_mf_ring[static_cast<std::size_t>(idx) & mf_ring_mask] * rot;
                rot *= step;
            }
            out.assign(static_cast<std::size_t>(m), 0.0f);
            for (int k = 0; k < m; ++k) {
                cf acc(0.0f, 0.0f);
                for (int q = 0; q < b->n_uw; ++q) acc += seg[static_cast<std::size_t>(k + q * sps)] * std::conj(uw[static_cast<std::size_t>(q)]);
                out[static_cast<std::size_t>(k)] = std::abs(acc);
            }
        };
        std::vector<float> mf_ref, mf_nxt;
        corr_mag(ptr_ref, mf_ref);
        corr_mag(ptr_next, mf_nxt);
        const int plen = 2 * max_slip + 1;
        std::vector<float> p_ref(static_cast<std::size_t>(plen)), p_nxt(static_cast<std::size_t>(plen));
        for (int i = 0; i < plen; ++i) {
            p_ref[static_cast<std::size_t>(i)] = mf_ref[static_cast<std::size_t>(i)] + mf_ref[static_cast<std::size_t>(D + i)];
            p_nxt[static_cast<std::size_t>(i)] = mf_nxt[static_cast<std::size_t>(i)] + mf_nxt[static_cast<std::size_t>(D + i)];
        }
        int best_lag = 0;
        float best_val = -1.0f;
        for (int lag = -max_slip; lag <= max_slip; ++lag) {
            float v = 0.0f;
            if (lag >= 0)
                for (int i = 0; i < plen - lag; ++i) v += p_ref[static_cast<std::size_t>(i)] * p_nxt[static_cast<std::size_t>(i + lag)];
            else
                for (int i = 0; i < plen + lag; ++i) v += p_ref[static_cast<std::size_t>(i - lag)] * p_nxt[static_cast<std::size_t>(i)];
            if (v > best_val) best_val = v, best_lag = lag;
        }
        prof.slip += now_ticks() - t0;
        return best_lag;
    }

    // LDPC graphs, built on first use per spec and kept (immutable, shared by every job).
    mutable std::map<const solo::codes::Spec*, std::unique_ptr<LdpcGraph>> graphs;
    // LDPC decoder states, reused: a job takes one whose only owner is this pool (use_count 1). One per graph is built
    // with the graphs (allocating one in a tick took 8 ms on the S3); more are made if jobs overlap.
    mutable std::vector<std::shared_ptr<LdpcPaced>> ldpc_pool;

    std::shared_ptr<LdpcPaced> take_ldpc(const LdpcGraph& g) const {
        std::shared_ptr<LdpcPaced> got;
        for (auto& d : ldpc_pool)
            if (d.use_count() == 1 && &d->graph() == &g && d->phi() == ldpc_phi) {
                got = d;
                break;
            }
        if (!got) got = ldpc_pool.emplace_back(std::make_shared<LdpcPaced>(g, ldpc_phi));
        // Keep at most one idle decoder a graph: the pool kept every decoder that overlapping jobs ever needed, and
        // grew by over 1 MB of PSRAM in four sessions until a board ran out (2026-11-30). Only this core takes
        // decoders, so one held by nobody but the pool (use_count 1) can be freed; one an offload job holds can't.
        std::vector<const LdpcGraph*> idle;
        std::erase_if(ldpc_pool, [&](const std::shared_ptr<LdpcPaced>& d) {
            if (d.use_count() != 1) return false;
            if (std::find(idle.begin(), idle.end(), &d->graph()) == idle.end()) {
                idle.push_back(&d->graph());
                return false;
            }
            return true;
        });
        return got;
    }
    int ldpc_layers = 1;  // LDPC layers per step_decode call (set_ldpc_layers)
    // How far the high-pass and variance windows reach ahead of the sample they serve: HP_HALF, centred as native;
    // 0, trailing (set_causal_windows), so the CFAR runs 2 HP_HALF = 0.5 s closer to the input.
    int hp_lag = HP_HALF;  // reset to hp_half by set_decimate
    Phi ldpc_phi = Phi::fast;

    const LdpcGraph& graph(const solo::codes::Spec& s) const {
        auto& g = graphs[&s];
        if (!g) {
            const auto t0 = now_ticks();
            g = std::make_unique<LdpcGraph>(s);
            prof.graph += now_ticks() - t0;
        }
        return *g;
    }

    // Every binary LDPC graph a header of this band can name, built here rather than in a decode tick (on the S3 a
    // first-use build made a 58 ms tick).
    void prebuild_graphs() const {
        for (int i = 0;; ++i) {
            const sc::Spec* sp = sc::spec_by_index(b->name, i);
            if (!sp) break;
            const auto& cs = solo::codes::spec(*solo::config::submode(sp->submode_name));
            if (!cs.polar && !cs.gf) take_ldpc(graph(cs));
        }
    }

    // Starts sub-codeword job.sub of the codeword in job.llr (decode_cw_llrs' loop body, paced). False if the LLRs
    // are too short for it, which fails the codeword as native does.
    bool start_sub(Job& job) const {
        const auto* sub = solo::config::submode(job.res.spec->submode_name);
        const auto& cspec = solo::codes::spec(*sub);
        const int n_sub = sub_per_cw(*job.res.spec, *b);
        const std::size_t off = static_cast<std::size_t>(job.sub * sub->coded_bits);
        if (off + static_cast<std::size_t>(sub->coded_bits) > job.llr.size()) {
            job.cw_ok = false;
            return false;
        }
        if (!job.ldpc) {
            const auto t0 = now_ticks();
            job.ldpc = take_ldpc(graph(cspec));
            prof.ldpc_alloc += now_ticks() - t0;
        }
        const auto t1 = now_ticks();
        job.ldpc->start(std::span<const float>(job.llr.data() + off, static_cast<std::size_t>(sub->coded_bits)),
                        job.crc_mask, job.cw * n_sub + job.sub);
        prof.ldpc_init += now_ticks() - t1;
        return true;
    }

    void begin_cw(Job& job, int cw, std::vector<float> llr, std::int64_t ptr) const {
        job.cw = cw;
        job.sub = 0;
        job.llr = std::move(llr);
        job.cw_ok = true;
        job.cw_data.clear();
        job.cw_ptr = ptr;
        if (!start_sub(job)) complete_cw(job);
    }

    // native's summarize_mus (scfde.cpp, Q31): the mean block MER, and how far the worst fifth falls below it
    static void finish_mer(PacedDecode& job) {
        if (job.block_mus.empty()) return;
        std::vector<double> mus = job.block_mus;
        double sum = 0.0;
        for (double m : mus) sum += m;
        const double mean_mu = std::clamp(sum / static_cast<double>(mus.size()), 1e-4, 0.999);
        const double mer_db = 10.0 * std::log10(mean_mu / (1.0 - mean_mu));
        const std::size_t q20_idx = mus.size() / 5U;
        std::nth_element(mus.begin(), mus.begin() + static_cast<std::ptrdiff_t>(q20_idx), mus.end());
        const double q20_mu = std::clamp(mus[q20_idx], 1e-4, 0.999);
        const double q20_db = 10.0 * std::log10(q20_mu / (1.0 - q20_mu));
        job.res.mer_db = mer_db;
        job.res.fade_db = std::max(0.0, mer_db - q20_db);
    }

    // A codeword's LDPC decode has finished: what native start_decode / step_decode do after decode_cw_llrs.
    void complete_cw(Job& job) const {
        const int cw = job.cw;
        job.cw = -1;
        if (cw == 0 && !job.cw_ok && !job.hdr_confident) {
            job.res.spec = nullptr;
            job.res.n_cw = 0;
            job.done = true;
            return;
        }
        job.res.payloads.push_back(std::move(job.cw_data));
        job.res.crc_ok.push_back(job.cw_ok);
        job.res.slips.push_back(0);
        job.res.cw_llrs.push_back(std::move(job.llr));
        job.cw_data = {};
        job.llr = {};
        if (cw == 0) {
            const int n_blks_0 = b->blks_per_cw + 2 * b->hdr_blks;
            job.next_cw = 1;
            job.ptr_ref = job.cw_ptr;
            job.ptr_next_nom = job.cw_ptr + static_cast<std::int64_t>(n_blks_0 * b->n_frame()) * sps;
            if (job.res.n_cw <= 1) {
                finish_mer(job);
                job.done = true;
            }
            return;
        }
        job.ptr_ref = job.cw_ptr;
        job.ptr_next_nom = job.cw_ptr + static_cast<std::int64_t>(b->blks_per_cw * b->n_frame()) * sps;
        if (++job.next_cw >= job.res.n_cw) {
            job.res.cfo = job.cfo;
            finish_mer(job);
            job.done = true;
        }
    }

    // As native start_decode up to codeword 0's soft bits; its LDPC decode runs in step_decode.
    // Per-call profiling: what one call cost, by stage, from the stage counters before and after it.
    static Prof::Call since(const Prof& a, std::uint64_t t0) {
        Prof::Call c;
        c.total = now_ticks() - t0;
        c.extract = prof.extract - a.extract, c.fde = prof.fde - a.fde, c.header = prof.header - a.header;
        c.demap = prof.demap - a.demap, c.ldpc = prof.ldpc - a.ldpc, c.slip = prof.slip - a.slip;
        c.ldpc_alloc = prof.ldpc_alloc - a.ldpc_alloc, c.ldpc_init = prof.ldpc_init - a.ldpc_init;
        return c;
    }

    Job start_decode(const Trigger& trigger, std::uint32_t crc_mask) const {
        const Prof before = prof;
        const auto t0 = now_ticks();
        Job job = start_decode_impl(trigger, crc_mask);
        const auto c = since(before, t0);
        if (c.total > prof.worst_start.total) prof.worst_start = c;
        return job;
    }

    bool step_decode(Job& job) const {
        const Prof before = prof;
        const bool in_ldpc = job.cw >= 0;
        const auto t0 = now_ticks();
        const bool worked = step_decode_impl(job);
        const auto c = since(before, t0);
        auto& w = in_ldpc ? prof.worst_step_ldpc : prof.worst_step_cw;
        if (c.total > w.total) w = c;
        return worked;
    }

    Job start_decode_impl(const Trigger& trigger, std::uint32_t crc_mask) const {
        Job job;
        job.trigger = trigger;
        job.crc_mask = crc_mask;
        job.res.band = trigger.band;
        job.res.start = trigger.start;
        job.res.cfo = trigger.cfo;
        job.res.z_sq = trigger.z_sq;
        job.cfo = trigger.cfo;
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        const std::int64_t ptr0 = trigger.start + pre_s;
        const int n_blks_0 = b->blks_per_cw + 2 * b->hdr_blks;
        const int seg0_syms = n_blks_0 * b->n_frame() + 2 * b->n_uw;
        if (ptr0 < earliest || ptr0 + static_cast<std::int64_t>(seg0_syms) * sps > n_mf) {
            job.done = true;
            return job;
        }
        if (q > 1) job.frac = best_frac(ptr0, std::min(seg0_syms, FRAC_SYMS));
        const auto eq0 = equalize(extract_syms(ptr0, seg0_syms, job.cfo, job.frac), n_blks_0);
        job.cfo += eq0.df_fine;
        const auto hdr = decode_header(eq0);
        job.res.cfo = job.cfo;
        job.res.header_score = hdr.score;
        job.res.header_margin = hdr.margin;
        job.res.header_corr = hdr.corr;
        job.hdr_confident = (hdr.score > 0.0f && hdr.corr >= 0.35f && (hdr.margin / hdr.score) >= 0.12f);
        job.res.spec = hdr.spec;
        job.res.n_cw = hdr.n_cw;
        if (!hdr.spec) {
            job.done = true;
            return job;
        }
        for (int r = 0; r < b->blks_per_cw; ++r) {
            job.block_mus.push_back(eq0.mu[static_cast<std::size_t>(b->hdr_blks + r)]);
        }
        begin_cw(job, 0, demap(eq0, b->hdr_blks, *hdr.spec), ptr0);
        return job;
    }

    // One unit of work: ldpc_layers layers of the codeword being decoded, or else the next codeword's slip,
    // equalization and soft bits once it has arrived (as native step_decode up to decode_cw_llrs). True if it did
    // work; false if the job is done or waiting for samples.
    bool step_decode_impl(Job& job) const {
        if (job.done) return false;
        if (job.cw >= 0) {
            // The codeword's LDPC decode: on the OffloadWorker when one is free (the worker's slice holds its own
            // reference to the pooled decoder, so the pool can't hand it to another job until the worker lets go),
            // else ldpc_layers layers a call here.
            bool fin = false;
            if (job.ldpc_job) {
                if (!offload_worker()->done(job.ldpc_job)) return false;  // still decoding: no work done here
                job.ldpc_job = 0;
                fin = true;
            } else if (offload_worker() && knobs().scfde_offload.load(std::memory_order_relaxed) && !job.ldpc->done()) {
                if ((job.ldpc_job = offload_worker()->try_start(
                         [](void* d) { return static_cast<LdpcPaced*>(d)->step(64); }, job.ldpc.get(), job.ldpc)))
                    return true;
            }
            if (!fin) {
                const auto t0 = now_ticks();
                const long l0 = job.ldpc->layers_run();
                fin = job.ldpc->step(ldpc_layers);
                prof.ldpc += now_ticks() - t0;
                prof.ldpc_layers += static_cast<std::uint64_t>(job.ldpc->layers_run() - l0);
                job.ldpc_layers += job.ldpc->layers_run() - l0;
                if (!fin) return true;
            }
            if (!job.ldpc->ok()) job.cw_ok = false;
            job.cw_data.insert(job.cw_data.end(), job.ldpc->payload().begin(), job.ldpc->payload().end());
            ++job.sub;
            if (job.sub < sub_per_cw(*job.res.spec, *b) && start_sub(job)) return true;
            complete_cw(job);
            return true;
        }
        if (!job.res.spec || job.next_cw >= job.res.n_cw) {
            job.done = true;
            return false;
        }
        const int cw_syms = b->blks_per_cw * b->n_frame() + 2 * b->n_uw;
        const std::int64_t cw_stride = static_cast<std::int64_t>(b->blks_per_cw * b->n_frame()) * sps;
        const std::int64_t need = job.ptr_next_nom + static_cast<std::int64_t>(cw_syms) * sps + 16 / q;
        if (n_mf < need) return false;
        const int cw = job.next_cw;
        const int ds = estimate_slip(job.ptr_ref, job.ptr_next_nom, job.cfo, max_slip);
        job.res.slips[static_cast<std::size_t>(cw - 1)] = ds;
        const std::int64_t ptr = job.ptr_next_nom + ds;
        const std::int64_t earliest = std::max<std::int64_t>(0, n_mf - static_cast<std::int64_t>(mf_ring_sz));
        if (ptr < earliest || ptr + static_cast<std::int64_t>(cw_syms) * sps > n_mf) {
            job.res.payloads.emplace_back();
            job.res.crc_ok.push_back(false);
            job.res.slips.push_back(0);
            job.res.cw_llrs.emplace_back();
            job.ptr_next_nom = ptr + cw_stride;
            if (++job.next_cw >= job.res.n_cw) {
                job.res.cfo = job.cfo;
                finish_mer(job);
                job.done = true;
            }
            return true;
        }
        const auto eq = equalize(extract_syms(ptr, cw_syms, job.cfo, job.frac), b->blks_per_cw);
        job.cfo += eq.df_fine;
        for (int r = 0; r < b->blks_per_cw; ++r) {
            job.block_mus.push_back(eq.mu[static_cast<std::size_t>(r)]);
        }
        begin_cw(job, cw, demap(eq, 0, *job.res.spec), ptr);
        return true;
    }
};

StreamDetectorF::StreamDetectorF(std::string_view band_name, double cfo_hz, double cfar_thresh)
    : impl_(std::make_unique<Impl>(band_name, cfo_hz, cfar_thresh)) {
    impl_->prebuild_graphs();
}
StreamDetectorF::~StreamDetectorF() = default;
void StreamDetectorF::reset(double cfo_hz) { impl_->reset(cfo_hz); }
std::int64_t StreamDetectorF::mf_samples() const { return impl_->n_mf; }
std::vector<Trigger> StreamDetectorF::feed(std::span<const float> rx_8k) { return impl_->feed(rx_8k); }
Job StreamDetectorF::start_decode(const Trigger& t, std::uint32_t m) const { return impl_->start_decode(t, m); }
bool StreamDetectorF::step_decode(Job& job) const { return impl_->step_decode(job); }
void StreamDetectorF::set_ldpc_layers(int n) { impl_->ldpc_layers = std::max(1, n); }
std::shared_ptr<LdpcPaced> StreamDetectorF::decoder(const solo::codes::Spec& s) const { return impl_->take_ldpc(impl_->graph(s)); }
void StreamDetectorF::set_ldpc_phi(Phi phi) {
    impl_->ldpc_phi = phi;
    std::erase_if(impl_->ldpc_pool, [&](const auto& d) { return d.use_count() == 1 && d->phi() != phi; });
    impl_->prebuild_graphs();  // decoder states for this phi
}
void StreamDetectorF::set_causal_windows(bool on) {
    impl_->hp_lag = on ? 0 : impl_->hp_half;
    impl_->reset(impl_->cfo_hz);
}
void StreamDetectorF::set_decimate(int q) {
    impl_->set_decimate(q);
    std::erase_if(impl_->ldpc_pool, [](const auto& d) { return d.use_count() == 1; });
    impl_->prebuild_graphs();
}
std::int64_t StreamDetectorF::burst_end_sample(const Trigger& t, int n_cw) const { return impl_->burst_end_sample(t, n_cw); }

}  // namespace sff
