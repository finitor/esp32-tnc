// Paced float32 GF(M) LDPC decode; see gfldpcf.hpp. Transcribed from native/core/gfldpc/gfldpc.cpp
// (Decoder::decode, mul_norm, wht) and native/core/codes/codes.cpp (gf_decoder's cut, decode_gf, payloads) at b1a25ab.
#include "gfldpcf.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "gfldpc/gfldpc.hpp"

namespace sff {

namespace dc = solo::codes;

namespace {

constexpr float FLOOR = 1e-20f;  // as gfldpc.cpp

// v *= w, then scaled to a maximum of 1, floored at FLOOR (gfldpc.cpp's mul_norm)
void mul_norm(float* v, const float* w, int q) {
    float mx = 0.0f;
    for (int a = 0; a < q; ++a) mx = std::max(mx, v[a] *= w[a]);
    const float k = mx > 0.0f ? 1.0f / mx : 1.0f;
    for (int a = 0; a < q; ++a) v[a] = std::max(v[a] * k, FLOOR);
}

void wht(float* a, int q) {  // gfldpc.cpp's, in float
    for (int h = 1; h < q; h *= 2)
        for (int i = 0; i < q; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float x = a[j], y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
}

}  // namespace

GfGraph::GfGraph(const dc::Spec& s) : spec(&s) {
    if (!s.gf) throw std::invalid_argument(std::string(s.name) + " is not GF(M)");
    // the code as codes::gf_decoder(s) holds it: the mother code cut to the codeword's symbols. Built here, copied
    // and dropped (not codes::gf_code's cache, which keeps it in internal RAM on the S3).
    const solo::gfldpc::Code mother(s.bits_per_cu, s.gf->n, s.gf->n0, s.gf->dmax, s.gf->var, s.gf->h);
    const auto code = mother.cut(dc::n_sym(s));
    p = code.p, q = code.q, n = code.n, m = code.m, dmax = code.dmax;
    var.assign(code.var.begin(), code.var.end());
    h.assign(code.h.begin(), code.h.end());
    mul = code.gf().mul;
    inv = code.gf().inv;
    info = code.info();
    k_sym = static_cast<int>(info.size());
    std::vector<std::vector<int>> cols(static_cast<std::size_t>(n));
    for (int e = 0; e < m * dmax; ++e)
        if (var[static_cast<std::size_t>(e)] >= 0) cols[static_cast<std::size_t>(var[static_cast<std::size_t>(e)])].push_back(e);
    col_ptr.push_back(0);
    for (const auto& c : cols) {
        col_edges.insert(col_edges.end(), c.begin(), c.end());
        col_ptr.push_back(static_cast<int>(col_edges.size()));
    }
    for (auto v : s.perm)  // codes' soft_perm: the symbol interleaver, q values a symbol
        for (int a = 0; a < q; ++a) perm.push_back(static_cast<int>(v) * q + a);
}

GfPaced::GfPaced(const GfGraph& g) : g_(g) {
    const std::size_t E = static_cast<std::size_t>(g.m * g.dmax), q = static_cast<std::size_t>(g.q);
    int dv = 0;
    for (int v = 0; v < g.n; ++v) dv = std::max(dv, g.col_ptr[static_cast<std::size_t>(v) + 1] - g.col_ptr[static_cast<std::size_t>(v)]);
    ch_.resize(static_cast<std::size_t>(g.n) * q);
    c2v_.resize(E * q);
    v2c_.resize(E * q);
    fwd_.resize(static_cast<std::size_t>(std::max(g.dmax, dv) + 1) * q);
    tmp_.resize(q);
    W_.resize(static_cast<std::size_t>(g.dmax) * q);
    cf_.resize(static_cast<std::size_t>(g.dmax) * q);
    ct_.resize(q);
    hard_.resize(static_cast<std::size_t>(g.n));
}

void GfPaced::start(std::span<const float> soft, std::uint32_t crc_mask, int index) {
    const int q = g_.q, n = g_.n;
    if (soft.size() != static_cast<std::size_t>(n * q)) throw std::invalid_argument("GfPaced: expected n * q soft values");
    mask_ = crc_mask;
    index_ = index;
    iters_ = dc::GF_ITERS;
    it_ = 0, phase_ = 0, pos_ = 0;
    done_ = ok_ = converged_ = false;
    payload_.clear();
    // deinterleave_llr, then exp(ll - its max) per symbol, floored (Decoder::decode's channel values)
    std::vector<float> deint(soft.size());
    for (std::size_t i = 0; i < soft.size(); ++i) deint[static_cast<std::size_t>(g_.perm[i])] = soft[i];
    for (int v = 0; v < n; ++v) {
        const float* l = deint.data() + v * q;
        const float mx = *std::max_element(l, l + q);
        for (int a = 0; a < q; ++a) ch_[static_cast<std::size_t>(v * q + a)] = std::max(std::exp(l[a] - mx), FLOOR);
    }
    std::fill(c2v_.begin(), c2v_.end(), 1.0f);
}

// A symbol's posterior decision and its edges' messages (the others' product, sum 1), as Decoder::decode
void GfPaced::symbols_pass_one(int v) {
    const int q = g_.q;
    const int* es = &g_.col_edges[static_cast<std::size_t>(g_.col_ptr[static_cast<std::size_t>(v)])];
    const int d = g_.col_ptr[static_cast<std::size_t>(v) + 1] - g_.col_ptr[static_cast<std::size_t>(v)];
    float* fwd = fwd_.data();
    std::copy_n(&ch_[static_cast<std::size_t>(v * q)], q, fwd);
    for (int j = 0; j < d; ++j) {
        std::copy_n(fwd + j * q, q, fwd + (j + 1) * q);
        mul_norm(fwd + (j + 1) * q, &c2v_[static_cast<std::size_t>(es[j] * q)], q);
    }
    const float* post = fwd + d * q;
    hard_[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(std::max_element(post, post + q) - post);
    std::fill(tmp_.begin(), tmp_.end(), 1.0f);
    for (int j = d - 1; j >= 0; --j) {
        float* mm = &v2c_[static_cast<std::size_t>(es[j] * q)];
        float s = 0.0f;
        for (int a = 0; a < q; ++a) s += mm[a] = fwd[j * q + a] * tmp_[static_cast<std::size_t>(a)];
        const float k = 1.0f / s;
        for (int a = 0; a < q; ++a) mm[a] *= k;
        if (j) mul_norm(tmp_.data(), &c2v_[static_cast<std::size_t>(es[j] * q)], q);
    }
}

// One check's messages, in the Walsh-Hadamard domain (Decoder::decode's checks, in float)
void GfPaced::check_one(int r) {
    const int q = g_.q, D = g_.dmax;
    const auto* mul = g_.mul.data();
    const auto* inv = g_.inv.data();
    for (int d = 0; d < D; ++d) {
        const int e = r * D + d;
        float* w = &W_[static_cast<std::size_t>(d * q)];
        if (g_.var[static_cast<std::size_t>(e)] < 0) {
            std::fill(w, w + q, 1.0f);
            continue;
        }
        const int hi = inv[g_.h[static_cast<std::size_t>(e)]];
        const float* mm = &v2c_[static_cast<std::size_t>(e * q)];
        for (int y = 0; y < q; ++y) w[y] = mm[mul[hi * q + y]];
        wht(w, q);
    }
    std::copy(W_.begin(), W_.begin() + q, cf_.begin());
    for (int d = 1; d < D; ++d)
        for (int a = 0; a < q; ++a) cf_[static_cast<std::size_t>(d * q + a)] = cf_[static_cast<std::size_t>((d - 1) * q + a)] * W_[static_cast<std::size_t>(d * q + a)];
    std::fill(ct_.begin(), ct_.end(), 1.0f);
    for (int d = D - 1; d >= 0; --d) {
        const int e = r * D + d;
        if (g_.var[static_cast<std::size_t>(e)] >= 0) {
            float R[32];
            for (int a = 0; a < q; ++a) R[a] = (d ? cf_[static_cast<std::size_t>((d - 1) * q + a)] : 1.0f) * ct_[static_cast<std::size_t>(a)];
            wht(R, q);
            const int hv = g_.h[static_cast<std::size_t>(e)];
            float* mm = &c2v_[static_cast<std::size_t>(e * q)];
            float mx = 0.0f;
            for (int a = 0; a < q; ++a) mx = std::max(mx, R[mul[hv * q + a]]);
            const float k = mx > 0.0f ? 1.0f / mx : 1.0f;
            for (int a = 0; a < q; ++a) mm[a] = std::max(std::max(R[mul[hv * q + a]], 0.0f) * k, FLOOR);
        }
        for (int a = 0; a < q; ++a) ct_[static_cast<std::size_t>(a)] *= W_[static_cast<std::size_t>(d * q + a)];
    }
}

bool GfPaced::syndrome_ok() const {  // gfldpc::Code::syndrome_ok
    const int q = g_.q;
    for (int r = 0; r < g_.m; ++r) {
        unsigned acc = 0;
        for (int d = 0; d < g_.dmax; ++d) {
            const int v = g_.var[static_cast<std::size_t>(r * g_.dmax + d)];
            if (v >= 0) acc ^= g_.mul[static_cast<std::size_t>(g_.h[static_cast<std::size_t>(r * g_.dmax + d)] * q + hard_[static_cast<std::size_t>(v)])];
        }
        if (acc) return false;
    }
    return true;
}

bool GfPaced::step(long max_edges) {
    if (done_) return true;
    long spent = 0;
    while (spent < max_edges) {
        if (phase_ == 0) {
            const int v = pos_++;
            symbols_pass_one(v);
            spent += g_.col_ptr[static_cast<std::size_t>(v) + 1] - g_.col_ptr[static_cast<std::size_t>(v)];
            if (pos_ < g_.n) continue;
            pos_ = 0;
            converged_ = syndrome_ok();
            if (converged_ || it_ == iters_) {
                finish();
                return true;
            }
            ++it_;
            phase_ = 1;
        } else {
            check_one(pos_++);
            spent += g_.dmax;
            if (pos_ < g_.m) continue;
            pos_ = 0;
            phase_ = 0;
        }
    }
    return false;
}

void GfPaced::finish() {
    // decode_gf: the information symbols, unpacked MSB first, the first k bits; then payloads' pack and CRC
    const auto& s = *g_.spec;
    std::vector<std::uint8_t> bits(static_cast<std::size_t>(g_.k_sym * g_.p));
    for (int j = 0; j < g_.k_sym; ++j) {
        const std::uint8_t sym = hard_[static_cast<std::size_t>(g_.info[static_cast<std::size_t>(j)])];
        for (int b = 0; b < g_.p; ++b) bits[static_cast<std::size_t>(j * g_.p + b)] = (sym >> (g_.p - 1 - b)) & 1;
    }
    const auto pn = dc::scrambler(s.k, dc::scramble_seed(index_));
    const int framed = s.payload_bytes + s.crc_bits / 8;
    std::vector<std::uint8_t> data(static_cast<std::size_t>(framed), 0);
    for (std::size_t i = 0; i < data.size() * 8; ++i)
        data[i / 8] |= static_cast<std::uint8_t>(((bits[i] ^ pn[i]) & 1) << (7 - i % 8));
    const auto pl = std::span<const std::uint8_t>(data).first(static_cast<std::size_t>(s.payload_bytes));
    ok_ = converged_ && dc::with_crc(pl, s.crc_bits, mask_) == data;
    data.resize(static_cast<std::size_t>(s.payload_bytes));
    payload_ = std::move(data);
    done_ = true;
}

}  // namespace sff
