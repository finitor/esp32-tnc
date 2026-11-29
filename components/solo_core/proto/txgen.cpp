// Streaming float32 TX; see txgen.hpp. Transcribed from native/core/cpm/cpm.cpp (tones, modulate),
// native/core/connect/connect.cpp (modulate_raw) and native/core/scfde/scfde.cpp (modulate_raw, make_band_tables) at
// b1a25ab.
#include "txgen.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <string>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "connect/connect.hpp"
#include "connect/connect_tables.hpp"
#include "constellation/constellation.hpp"
#include "scfde/scfde_tables.hpp"
#include "txcond.hpp"

namespace sff {

namespace {
constexpr double PI = std::numbers::pi;
constexpr double FS = 8000.0;
constexpr std::size_t CHUNK = 4000, OV = 512;  // the engine's streaming TX (engine.cpp: TX_CHUNK, OV)
}  // namespace

// ---------------------------------------------------------------- CPM tones

CpmTonesSource::CpmTonesSource(const solo::cpm::Grid& g, std::vector<int> sym, double glide)
    : g_(g), sym_(std::move(sym)), ring_(history()) {
    ng_ = static_cast<int>(glide * g.T);
    if (ng_ > 1) {  // the Hanning kernel's cumulative weights (tones' w_pref)
        std::vector<double> w(static_cast<std::size_t>(ng_));
        double sum = 0.0;
        for (int j = 0; j < ng_; ++j) sum += w[static_cast<std::size_t>(j)] = 0.5 - 0.5 * std::cos(2 * PI * (j + 1) / (ng_ + 1));
        w_pref_.assign(static_cast<std::size_t>(ng_) + 1, 0.0);
        for (int j = 0; j < ng_; ++j) w_pref_[static_cast<std::size_t>(j) + 1] = w_pref_[static_cast<std::size_t>(j)] + w[static_cast<std::size_t>(j)] / sum;
    }
    n_ramp_ = static_cast<int>(solo::tables::CPM.ramp_s * FS);
}

float CpmTonesSource::sample_at(std::int64_t i) {
    const std::int64_t T = g_.T, L = static_cast<std::int64_t>(size());
    double a;
    if (ng_ > 1) {
        const std::int64_t half_hi = (ng_ - 1) / 2, half_lo = half_hi - (ng_ - 1);
        const std::int64_t hi = i + half_hi, lo = i + half_lo;
        const std::int64_t s_lo = std::clamp<std::int64_t>(lo, 0, L - 1) / T, s_hi = std::clamp<std::int64_t>(hi, 0, L - 1) / T;
        if (s_lo == s_hi) {
            a = sym_[static_cast<std::size_t>(s_lo)];
        } else {
            const int split = static_cast<int>(hi - s_hi * T + 1);
            const double wh = w_pref_[static_cast<std::size_t>(split)];
            a = sym_[static_cast<std::size_t>(s_hi)] * wh + sym_[static_cast<std::size_t>(s_lo)] * (1.0 - wh);
        }
    } else {
        a = sym_[static_cast<std::size_t>(i / T)];
    }
    acc_ += g_.f0 + a * g_.rate;  // native's cumsum, here wrapped to one cycle (cos(2 pi acc / FS) is periodic)
    if (acc_ >= FS) acc_ -= FS;
    float x = static_cast<float>(std::numbers::sqrt2) * std::cos(static_cast<float>(2 * PI * (acc_ / FS)));
    const std::int64_t from_end = L - 1 - i;
    if (i < n_ramp_ || from_end < n_ramp_) {  // the ramps at each end
        const std::int64_t j = std::min(i, from_end);
        x *= static_cast<float>((1 - std::cos(PI * (static_cast<double>(j) + 0.5) / n_ramp_)) / 2);
    }
    return x;
}

void CpmTonesSource::fill(std::size_t i0, std::size_t n, float* out) {
    const std::int64_t a = static_cast<std::int64_t>(i0), b = a + static_cast<std::int64_t>(n);
    if (a + static_cast<std::int64_t>(ring_.size()) < next_) throw std::logic_error("CpmTonesSource: read too far back");
    // samples already made come from the history ring; new ones are made in order, into out and the ring
    for (std::int64_t i = a; i < b; ++i) {
        if (i < next_) {
            out[i - a] = ring_[static_cast<std::size_t>(i) % ring_.size()];
        } else {
            const float v = sample_at(next_);
            ring_[static_cast<std::size_t>(next_) % ring_.size()] = v;
            out[i - a] = v;
            ++next_;
        }
    }
}

std::vector<int> cpm_data_symbols(const solo::cpm::Spec& s, const std::vector<std::vector<std::uint8_t>>& coded, bool dup) {
    namespace cpm = solo::cpm;
    const auto& g = cpm::grid_of(s);
    const int n_data = static_cast<int>(coded.size()) - 1 - dup;
    std::vector<int> stream;
    for (const auto& c : coded) {
        const auto t = cpm::to_tones(g, c);
        stream.insert(stream.end(), t.begin(), t.end());
    }
    const auto L = cpm::layout(g, static_cast<int>(stream.size()));
    std::vector<int> sym(static_cast<std::size_t>(L.n));
    for (std::size_t i = 0; i < L.sync_rows.size(); ++i) sym[static_cast<std::size_t>(L.sync_rows[i])] = L.sync_tones[i];
    const auto h = cpm::header_symbols(g, cpm::header_value(s.index, n_data, dup));
    for (const auto& rows : L.hdr_rows)
        for (std::size_t i = 0; i < rows.size(); ++i) sym[static_cast<std::size_t>(rows[i])] = h[i];
    for (std::size_t i = 0; i < L.data_rows.size(); ++i) sym[static_cast<std::size_t>(L.data_rows[i])] = stream[i];
    return sym;
}

const solo::codes::Spec& connect_code_spec(const solo::cpm::Grid& g) {
    namespace ct = solo::connect::tables;
    const bool c8 = g.name == "c8r50";
    // connect.cpp's connect_spec. Static, one per grid: codes caches a code by its Spec's address, so a Spec on the
    // stack would hand the second grid the first one's polar code (it did: CONNECT c16r25 came out 92 symbols long).
    static const solo::codes::Spec SPEC_C8R50{"connect-c8r50-12b", true, solo::connect::CTL_K, 240, 3, 24,
                                                solo::connect::PAYLOAD_BYTES, ct::PERM_C8R50, ct::INFO_POS_C8R50, nullptr};
    static const solo::codes::Spec SPEC_C16R25{"connect-c16r25-12b", true, solo::connect::CTL_K, 360, 4, 24,
                                                 solo::connect::PAYLOAD_BYTES, ct::PERM_C16R25, ct::INFO_POS_C16R25, nullptr};
    return c8 ? SPEC_C8R50 : SPEC_C16R25;
}

std::vector<int> connect_symbols(std::span<const std::uint8_t> payload12, const solo::cpm::Grid& g) {
    namespace ct = solo::connect::tables;
    const bool c8 = g.name == "c8r50";
    const auto coded = solo::codes::encode(connect_code_spec(g), payload12, 0, 0, 0);
    const auto data_tones = solo::cpm::to_tones(g, coded);
    const auto st = c8 ? std::span<const int>(ct::SYNC_C8R50) : std::span<const int>(ct::SYNC_C16R25);
    std::vector<int> seq(st.begin(), st.end());
    seq.insert(seq.end(), data_tones.begin(), data_tones.end());
    return seq;
}

// ---------------------------------------------------------------- SC-FDE

ScfdeSource::ScfdeSource(const solo::scfde::Spec& s, const std::vector<std::vector<std::uint8_t>>& payloads,
                         std::uint32_t crc_mask) {
    namespace sc = solo::scfde;
    using cd = std::complex<double>;
    const int n_cw = static_cast<int>(payloads.size());
    if (n_cw < 1 || n_cw > sc::MAX_CW) throw std::invalid_argument("SC-FDE requires 1..8 codewords");
    const auto* b = sc::band(s.band);
    const auto* sub = solo::config::submode(s.submode_name);
    const auto& cspec = solo::codes::spec(*sub);
    const auto* cs = solo::constellation::find(sub->constellation);
    const int m_bits = cs->m, n_cap = b->blks_per_cw * b->n_blk;
    const int n_sub = std::max(1, n_cap / std::max(1, sub->coded_bits / cs->m));  // scfde.cpp's sub_per_cw
    const int sub_pb = solo::codes::payload_bytes(*sub);
    std::vector<cd> uw(static_cast<std::size_t>(b->n_uw));
    for (int k = 0; k < b->n_uw; ++k) uw[static_cast<std::size_t>(k)] = std::polar(1.0, -PI * static_cast<double>(k * k) / b->n_uw);
    // each CW: n_sub sub-codewords, transposed (blks_per_cw, n_blk, m) -> (n_blk, blks_per_cw, m), mapped
    std::vector<std::vector<cd>> cw_syms(static_cast<std::size_t>(n_cw));
    for (int cw = 0; cw < n_cw; ++cw) {
        std::vector<std::uint8_t> bits_pad(static_cast<std::size_t>(n_cap * m_bits), 0);
        const auto& pl = payloads[static_cast<std::size_t>(cw)];
        std::size_t bit_off = 0;
        for (int si = 0; si < n_sub; ++si) {
            std::vector<std::uint8_t> sub_pl(static_cast<std::size_t>(sub_pb), 0);
            const std::size_t src = static_cast<std::size_t>(si * sub_pb);
            if (src < pl.size()) std::copy_n(pl.begin() + static_cast<std::ptrdiff_t>(src), std::min<std::size_t>(sub_pb, pl.size() - src), sub_pl.begin());
            const auto coded = solo::codes::encode(cspec, sub_pl, 0, crc_mask, cw * n_sub + si);
            for (std::size_t i = 0; i < coded.size() && bit_off < bits_pad.size(); ++i) bits_pad[bit_off++] = coded[i];
        }
        std::vector<std::uint8_t> bits_int(static_cast<std::size_t>(n_cap * m_bits), 0);
        for (int i = 0; i < b->blks_per_cw; ++i)
            for (int j = 0; j < b->n_blk; ++j)
                for (int bit = 0; bit < m_bits; ++bit)
                    bits_int[static_cast<std::size_t>((j * b->blks_per_cw + i) * m_bits + bit)] = bits_pad[static_cast<std::size_t>((i * b->n_blk + j) * m_bits + bit)];
        cw_syms[static_cast<std::size_t>(cw)] = solo::constellation::modulate(bits_int, *cs);
    }
    // the header word for (index, n_cw)
    const bool is2000 = b->name == "sc2000";
    const int n_w = is2000 ? sc::tables::HDR_WORDS_SC2000 : sc::tables::HDR_WORDS_SC500, n_hs = b->hdr_syms_total();
    const std::int8_t* cb = is2000 ? sc::tables::HDR_CB_SC2000.data() : sc::tables::HDR_CB_SC500.data();
    int hdr_row = -1;
    for (int w = 0; w < n_w; ++w) {
        const auto meta = is2000 ? sc::tables::HDR_META_SC2000[static_cast<std::size_t>(w)] : sc::tables::HDR_META_SC500[static_cast<std::size_t>(w)];
        if (meta[0] == s.index && meta[1] == n_cw) { hdr_row = w; break; }
    }
    if (hdr_row < 0) throw std::runtime_error("SC-FDE header word missing");
    const std::int8_t* hseq = cb + static_cast<std::size_t>(hdr_row) * static_cast<std::size_t>(n_hs);
    const int half_h = b->hdr_blks * b->n_blk;
    // preamble, then [UW, UW, block] for HDR1, CW0, HDR2, CW1.., then [UW, UW]
    std::vector<cd> syms;
    for (int i = 0; i < sc::N_PRE_POS; ++i) syms.insert(syms.end(), uw.begin(), uw.end());
    for (int i = 0; i < sc::N_PRE_NEG; ++i) for (cd u : uw) syms.push_back(-u);
    auto append_block = [&](const cd* blk) {
        syms.insert(syms.end(), uw.begin(), uw.end());
        syms.insert(syms.end(), uw.begin(), uw.end());
        syms.insert(syms.end(), blk, blk + b->n_blk);
    };
    std::vector<cd> hblk(static_cast<std::size_t>(b->n_blk));
    for (int hb = 0; hb < b->hdr_blks; ++hb) {
        for (int k = 0; k < b->n_blk; ++k) hblk[static_cast<std::size_t>(k)] = cd(hseq[hb * b->n_blk + k], 0.0);
        append_block(hblk.data());
    }
    for (int r = 0; r < b->blks_per_cw; ++r) append_block(cw_syms[0].data() + r * b->n_blk);
    for (int hb = 0; hb < b->hdr_blks; ++hb) {
        for (int k = 0; k < b->n_blk; ++k) hblk[static_cast<std::size_t>(k)] = cd(hseq[half_h + hb * b->n_blk + k], 0.0);
        append_block(hblk.data());
    }
    for (int cw = 1; cw < n_cw; ++cw)
        for (int r = 0; r < b->blks_per_cw; ++r) append_block(cw_syms[static_cast<std::size_t>(cw)].data() + r * b->n_blk);
    syms.insert(syms.end(), uw.begin(), uw.end());
    syms.insert(syms.end(), uw.begin(), uw.end());
    syms_.reserve(syms.size());
    for (const auto& v : syms) syms_.emplace_back(static_cast<float>(v.real()), static_cast<float>(v.imag()));
    // the RRC (make_band_tables), unit energy
    sps_ = b->sps();
    half_ = b->rrc_half_syms * sps_;
    std::vector<double> h(static_cast<std::size_t>(2 * half_ + 1));
    double sq = 0;
    for (int i = -half_; i <= half_; ++i) {
        const double t = static_cast<double>(i) / sps_;
        const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(PI * t) / (PI * t));
        const double num = sinc * std::cos(PI * b->rrc_alpha * t);
        const double den = 1.0 - (2.0 * b->rrc_alpha * t) * (2.0 * b->rrc_alpha * t) + 1e-12;
        h[static_cast<std::size_t>(i + half_)] = num / den;
        sq += (num / den) * (num / den);
    }
    h_.resize(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) h_[i] = static_cast<float>(h[i] / std::sqrt(sq));
    n_out_ = syms_.size() * static_cast<std::size_t>(sps_);
    for (int k = 0; k < 16; ++k) {  // the 1500 Hz up-mix, period 16 at 8 kHz, times sqrt 2
        const double ang = 2.0 * PI * sc::FC * k / FS;
        up_r_[k] = static_cast<float>(std::cos(ang) * std::numbers::sqrt2);
        up_i_[k] = static_cast<float>(std::sin(ang) * std::numbers::sqrt2);
    }
}

void ScfdeSource::fill(std::size_t i0, std::size_t n, float* out) {
    // bb[i] = sum_k h[i + half - k sps] syms[k] (convolve_same of the upsampled symbols), then Re(bb up_lut[i % 16])
    const std::int64_t S = static_cast<std::int64_t>(syms_.size());
    for (std::size_t q = 0; q < n; ++q) {
        const std::int64_t i = static_cast<std::int64_t>(i0 + q);
        const std::int64_t base = i + half_;
        const std::int64_t k_lo = std::max<std::int64_t>(0, (base - 2 * half_ + sps_ - 1) / sps_), k_hi = std::min(S - 1, base / sps_);
        float br = 0.0f, bi = 0.0f;
        for (std::int64_t k = k_lo; k <= k_hi; ++k) {
            const float hv = h_[static_cast<std::size_t>(base - k * sps_)];
            br += hv * syms_[static_cast<std::size_t>(k)].real();
            bi += hv * syms_[static_cast<std::size_t>(k)].imag();
        }
        const std::size_t l = static_cast<std::size_t>(i) & 15U;
        out[q] = br * up_r_[l] - bi * up_i_[l];
    }
}

// ---------------------------------------------------------------- the streaming conditioning

TxStream::TxStream(std::unique_ptr<TxSource> src, Kind kind, const solo::scfde::Spec* sc, const solo::cpm::Grid* g, int cap)
    : src_(std::move(src)), kind_(kind), sc_(sc), g_(g), cap_(cap) {}

std::vector<float> TxStream::chunk() {
    const std::size_t total = src_->size();
    if (pos_ >= total) return {};
    const std::size_t c0 = pos_, c1 = std::min(total, c0 + CHUNK);
    const std::size_t lo = c0 > OV ? c0 - OV : 0, hi = std::min(total, c1 + OV);
    std::vector<float> slice(hi - lo);
    src_->fill(lo, hi - lo, slice.data());
    const auto cond = kind_ == Kind::scfde ? scfde_condition_f(*sc_, slice) : cpm_bandpass_f(*g_, slice, cap_);
    pos_ = c1;
    return {cond.begin() + static_cast<std::ptrdiff_t>(c0 - lo), cond.begin() + static_cast<std::ptrdiff_t>(c1 - lo)};
}

}  // namespace sff
