// Paced LDPC decode; see ldpcf.hpp. Transcribed from native/core/ldpc/ldpc.cpp (Decoder, numpy_sum,
// phi_all_fast) and native/core/codes/codes.cpp (deinterleave_llr, pack, crc_matches) at b1a25ab.
#include "ldpcf.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ldpc/ldpc.hpp"

#ifdef __clang__
#pragma STDC FP_CONTRACT OFF  // as ldpc.cpp: the float sums must round as the native decoder's
#endif

namespace sff {

namespace dc = solo::codes;

namespace {

// ldpc.cpp's numpy_sum: a check's d messages over dmax slots, pairwise for a batch of one.
float numpy_sum(const float* a, int d, int n) {
    if (n < 8) {
        float res = 0.0f;
        for (int i = 0; i < d; ++i) res += a[i];
        return res;
    }
    auto val = [&](int i) { return i < d ? a[i] : 0.0f; };
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = val(j);
    int i = 8;
    for (; i < n - n % 8; i += 8)
        for (int j = 0; j < 8; ++j) r[j] += val(i + j);
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += val(i);
    return 0.0f + res;
}

// ldpc.cpp's phi_all_fast: -log(tanh(clip(x, 1e-7, 30) / 2)) in single precision, in place.
void phi_fast(float* v, std::size_t n) {
    constexpr float LOG2E = 1.442695041f, LN2_HI_F = 0.693145752f, LN2_LO_F = 1.42860677e-6f, SHIFT_F = 12582912.0f;
    constexpr float LN2_F = 0.693147182f;
    for (std::size_t i = 0; i < n; ++i) {
        auto pick = [](bool c, auto a, auto b) {
            using U = std::conditional_t<sizeof(a) == 8, std::uint64_t, std::uint32_t>;
            const U mask = -static_cast<U>(c);
            return std::bit_cast<decltype(a)>((std::bit_cast<U>(a) & mask) | (std::bit_cast<U>(b) & ~mask));
        };
        float x = v[i];
        x = pick(x < 1e-7f, 1e-7f, x);
        x = pick(x > 30.0f, 30.0f, x);
        const float h = x * 0.5f;
        const float m = x * LOG2E + SHIFT_F;
        const float kf = m - SHIFT_F;
        const float r = (x - kf * LN2_HI_F) - kf * LN2_LO_F;
        const float p = 1.0f + r * (-1.0f + r * (1.0f / 2 + r * (-1.0f / 6 + r * (1.0f / 24 + r * (-1.0f / 120 + r * (1.0f / 720))))));
        const std::int32_t k = static_cast<std::int32_t>(kf);
        const float e = std::bit_cast<float>(static_cast<std::uint32_t>(127 - k) << 23) * p;
        const float t_exp = (1.0f - e) / (1.0f + e);
        const float h2 = h * h;
        const float t_ser = h * (1.0f + h2 * (-1.0f / 3 + h2 * (2.0f / 15 + h2 * (-17.0f / 315))));
        const float t = pick(h < 0.125f, t_ser, t_exp);
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(t) - 0x3f3504f3u;
        const int kk = static_cast<std::int32_t>(bits) >> 23;
        const float mant = std::bit_cast<float>((bits & 0x7fffffu) + 0x3f3504f3u);
        const float sv = (mant - 1.0f) / (mant + 1.0f), s2 = sv * sv;
        const float q = 1.0f + s2 * (1.0f / 3 + s2 * (1.0f / 5 + s2 * (1.0f / 7 + s2 * (1.0f / 9))));
        v[i] = -(static_cast<float>(kk) * LN2_F + 2.0f * sv * q);
    }
}

constexpr float PHI_X_MIN = 1e-7f, PHI_X_MAX = 30.0f;  // native's clip
constexpr std::uint32_t PHI_BASE = 0x33800000u;          // bits of 2^-24, at or below PHI_X_MIN
constexpr int PHI_SHIFT = 23 - PHI_TABLE_BITS;
constexpr int PHI_OCTAVES = 29;                          // 2^-24 .. 2^5 = 32 > PHI_X_MAX
constexpr std::size_t PHI_N = (std::size_t{PHI_OCTAVES} << PHI_TABLE_BITS) + 1;

struct PhiTable {
    float v[PHI_N];
    PhiTable() {
        for (std::size_t i = 0; i < PHI_N; ++i) {
            const double x = std::bit_cast<float>(PHI_BASE + (static_cast<std::uint32_t>(i) << PHI_SHIFT));
            v[i] = static_cast<float>(-std::log(std::tanh(x / 2.0)));
        }
    }
};

const PhiTable& phi_tab() {
    static const PhiTable t;
    return t;
}

void fast_adapter(float* v, std::size_t n) { phi_fast(v, n); }

}  // namespace

void phi_table(float* v, std::size_t n) {
    const float* tab = phi_tab().v;
    constexpr float INV = 1.0f / static_cast<float>(1u << PHI_SHIFT);
    for (std::size_t i = 0; i < n; ++i) {
        const float x = std::min(std::max(v[i], PHI_X_MIN), PHI_X_MAX);  // NaN: as std::max/min leave it, clipped low
        const std::uint32_t off = std::bit_cast<std::uint32_t>(x) - PHI_BASE;
        const std::uint32_t k = off >> PHI_SHIFT;
        const float f = static_cast<float>(off & ((1u << PHI_SHIFT) - 1)) * INV;
        v[i] = tab[k] + f * (tab[k + 1] - tab[k]);
    }
}

LdpcGraph::LdpcGraph(const dc::Spec& s) : spec(&s) {
    if (s.polar || s.gf) throw std::invalid_argument(std::string(s.name) + " is not binary LDPC");
    // The code built here and dropped, as codes::ldpc_code builds it (qc_code(k, coded_bits)), not taken from that
    // cache: the cache keeps 4.5-17 KB per mode for good, in internal RAM on the S3 (116 KB for both bands).
    const auto code = solo::ldpc::qc_code(s.k, s.coded_bits);
    k = code.k;
    n_cols = code.n_cols();
    filler_end = code.kb * code.z;
    n_checks = code.mb * code.z;
    layers = code.mb;
    z = code.z;
    sent.assign(code.sent().begin(), code.sent().end());
    dmax = 0;
    chk_ptr.push_back(0);
    for (int r = 0; r < code.mb; ++r)
        for (int i = 0; i < z; ++i) {
            for (int c = 0; c < code.kb + code.mb; ++c)
                if (const int sh = code.shift(r, c); sh >= 0) var.push_back(c * z + (i + sh) % z);
            chk_ptr.push_back(static_cast<int>(var.size()));
            dmax = std::max(dmax, chk_ptr.back() - chk_ptr[chk_ptr.size() - 2]);
        }
    if (dmax > 128) throw std::invalid_argument("check degree above numpy's pairwise block");
    var_ptr.assign(static_cast<std::size_t>(n_cols) + 1, 0);
    for (int v : var) ++var_ptr[static_cast<std::size_t>(v) + 1];
    for (int v = 0; v < n_cols; ++v) var_ptr[static_cast<std::size_t>(v) + 1] += var_ptr[static_cast<std::size_t>(v)];
    var_edges.resize(var.size());
    std::vector<int> fill(var_ptr.begin(), var_ptr.end() - 1);
    for (int e = 0; e < static_cast<int>(var.size()); ++e) var_edges[static_cast<std::size_t>(fill[static_cast<std::size_t>(var[static_cast<std::size_t>(e)])]++)] = e;
    perm.assign(s.perm.begin(), s.perm.end());  // binary: soft_perm is the bit interleaver itself
    if (static_cast<int>(perm.size()) != s.coded_bits) throw std::logic_error("interleaver length");
}

LdpcPaced::LdpcPaced(const LdpcGraph& g, Phi phi)
    : g_(g), phi_(phi == Phi::fast ? fast_adapter : phi_table), phi_kind_(phi) {
    phi_tab();  // build the table outside any decode
    const std::size_t E = g.var.size(), N = static_cast<std::size_t>(g.n_cols);
    ch_.resize(N);
    tot_.resize(N);
    c2v_.resize(E);
    m_.resize(E);
    mag_.resize(E);
    ph_.resize(E);
    neg_.resize(E);
    hard_.resize(N);
}

void LdpcPaced::start(std::span<const float> soft, std::uint32_t crc_mask, int index, int iters) {
    if (static_cast<int>(soft.size()) != g_.spec->coded_bits) throw std::invalid_argument("soft: expected coded_bits");
    mask_ = crc_mask;
    index_ = index;
    iters_ = iters > 0 ? iters : dc::ldpc_iters();
    it_ = layer_ = 0;
    done_ = ok_ = converged_ = false;
    payload_.clear();
    // deinterleave_llr, then Decoder::decode's channel values and first totals (no messages yet: ch + 0)
    auto& deint = deint_;
    deint.resize(soft.size());
    for (std::size_t i = 0; i < soft.size(); ++i) deint[static_cast<std::size_t>(g_.perm[i])] = soft[i];
    std::fill(ch_.begin(), ch_.end(), 0.0f);
    for (std::size_t j = 0; j < g_.sent.size(); ++j)
        ch_[static_cast<std::size_t>(g_.sent[j])] = std::min(std::max(deint[j], -solo::ldpc::CH_CLAMP), solo::ldpc::CH_CLAMP);
    std::fill(ch_.begin() + g_.k, ch_.begin() + g_.filler_end, solo::ldpc::BIG);
    std::fill(c2v_.begin(), c2v_.end(), 0.0f);
    // Decoder::decode's first totals sum each variable's messages, all 0 here: the sum is +0, and ch + 0.0f is what
    // it gives (bit for bit, -0 included), without the gather over every edge.
    for (int v = 0; v < g_.n_cols; ++v) tot_[static_cast<std::size_t>(v)] = ch_[static_cast<std::size_t>(v)] + 0.0f;
}

bool LdpcPaced::step(int max_layers) {
    if (done_) return true;
    const int z = g_.z;
    float* c = c2v_.data();
    float* t = tot_.data();
    const int* var = g_.var.data();
    for (int n_run = 0; n_run < max_layers; ++n_run) {
        const int l = layer_;
        const int lo = g_.chk_ptr[static_cast<std::size_t>(l * z)], hi = g_.chk_ptr[static_cast<std::size_t>((l + 1) * z)];
        const int n = hi - lo;
        for (int e = lo; e < hi; ++e) m_[static_cast<std::size_t>(e)] = t[var[e]] - c[e];
        for (int e = lo; e < hi; ++e) {
            neg_[static_cast<std::size_t>(e)] = m_[static_cast<std::size_t>(e)] < 0;
            mag_[static_cast<std::size_t>(e)] = std::fabs(m_[static_cast<std::size_t>(e)]);
        }
        std::copy(mag_.begin() + lo, mag_.begin() + hi, ph_.begin() + lo);
        phi_(ph_.data() + lo, static_cast<std::size_t>(n));
        for (int q = l * z; q < (l + 1) * z; ++q) {
            const int e0 = g_.chk_ptr[static_cast<std::size_t>(q)], d = g_.chk_ptr[static_cast<std::size_t>(q) + 1] - e0;
            const float S = numpy_sum(&ph_[static_cast<std::size_t>(e0)], d, g_.dmax);
            std::uint8_t sneg = 0;
            for (int e = e0; e < e0 + d; ++e) sneg ^= neg_[static_cast<std::size_t>(e)];
            for (int e = e0; e < e0 + d; ++e) {
                mag_[static_cast<std::size_t>(e)] = S - ph_[static_cast<std::size_t>(e)];
                neg_[static_cast<std::size_t>(e)] ^= sneg;
            }
        }
        phi_(mag_.data() + lo, static_cast<std::size_t>(n));
        for (int e = lo; e < hi; ++e) {
            c[e] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(mag_[static_cast<std::size_t>(e)]) ^
                                        (std::uint32_t{neg_[static_cast<std::size_t>(e)]} << 31));
            t[var[e]] = m_[static_cast<std::size_t>(e)] + c[e];
        }
        ++layers_run_;
        if (++layer_ < g_.layers) continue;
        // end of an iteration: the syndrome stop, as Decoder::decode
        layer_ = 0;
        ++it_;
        for (int v = 0; v < g_.n_cols; ++v) hard_[static_cast<std::size_t>(v)] = t[v] < 0;
        bool good = true;
        for (int q = 0; q < g_.n_checks && good; ++q) {
            std::uint8_t par = 0;
            for (int e = g_.chk_ptr[static_cast<std::size_t>(q)]; e < g_.chk_ptr[static_cast<std::size_t>(q) + 1]; ++e)
                par ^= hard_[static_cast<std::size_t>(var[e])];
            good = par == 0;
        }
        converged_ = good;
        if (good || it_ >= iters_) {
            finish();
            return true;
        }
    }
    return false;
}

void LdpcPaced::finish() {
    // codes::payloads: pack the info bits XOR the scrambler, then the CRC under the mask
    const auto& s = *g_.spec;
    const auto pn = dc::scrambler(s.k, dc::scramble_seed(index_));
    const int framed = s.payload_bytes + s.crc_bits / 8;
    std::vector<std::uint8_t> data(static_cast<std::size_t>(framed), 0);
    for (std::size_t i = 0; i < data.size() * 8; ++i) {
        const std::uint8_t bit = tot_[i] < 0;
        data[i / 8] |= static_cast<std::uint8_t>(((bit ^ pn[i]) & 1) << (7 - i % 8));
    }
    const auto payload = std::span<const std::uint8_t>(data).first(static_cast<std::size_t>(s.payload_bytes));
    ok_ = converged_ && dc::with_crc(payload, s.crc_bits, mask_) == data;
    data.resize(static_cast<std::size_t>(s.payload_bytes));
    payload_ = std::move(data);
    done_ = true;
}

}  // namespace sff
