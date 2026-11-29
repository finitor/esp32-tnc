// SC-FDE band/spec metadata and LLR re-decoding (float32 detector/TX live in proto/scfdef and proto/txgen).
#include "scfde/scfde.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "constellation/constellation.hpp"
#include "util/mat.hpp"

namespace solo::scfde {

namespace {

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

int sub_per_cw(const Spec& s, const Band& b) {
    const auto* sub = config::submode(s.submode_name);
    const auto* cs = constellation::find(sub->constellation);
    const int n_cap = b.blks_per_cw * b.n_blk;
    const int n_syms_need = sub->coded_bits / cs->m;
    return std::max(1, n_cap / std::max(1, n_syms_need));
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

}  // namespace solo::scfde
