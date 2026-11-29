// Codec over ldpc::, gfldpc::, and polar::: CRC framing, PN9 scrambler,
// interleavers, burst order (spread/despread), encode, and batched decodes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "config/config.hpp"
#include "gfldpc/gfldpc.hpp"
#include "ldpc/ldpc.hpp"
#include "polar/polar.hpp"
#include "tables/cpm.hpp"
#include "util/mat.hpp"

namespace solo::codes {

inline constexpr int PLAIN = -1;  // burst position meaning "not scrambled"

std::uint16_t crc16(std::span<const std::uint8_t> data);  // CRC-16/CCITT-FALSE
std::uint32_t crc24(std::span<const std::uint8_t> data, std::uint32_t crc = 0xFFFFFF);  // CRC-24C
std::uint32_t crc32(std::span<const std::uint8_t> data);  // zlib's

// payload + its n_crc-bit CRC (16, 24 or 32) XORed with mask, big-endian.
std::vector<std::uint8_t> with_crc(std::span<const std::uint8_t> payload, int n_crc, std::uint32_t mask = 0);

int scramble_seed(int index);
std::vector<std::uint8_t> scrambler(int k, int seed = 0x1FF);  // PN9, k bits

template <typename Row>
int crc_bits(const Row& r) {
    if (r.code == "polar") return 24;
    return r.k >= 512 ? 32 : 16;
}

template <typename Row>
int payload_bytes(const Row& r) {
    return (r.k - crc_bits(r)) / 8;
}

template <typename Row>
int rv_cycle(const Row& r) {
    return r.code == "polar" ? 1 : 4;
}

struct Spec {
    std::string_view name;
    bool polar;  // else LDPC, binary or (gf) GF(M)
    int k, coded_bits, bits_per_cu, crc_bits, payload_bytes;
    std::span<const std::uint16_t> perm, info_pos;  // interleaver; polar info set
    const tables::GfTable* gf = nullptr;  // GF(M): its mother code
};

inline int n_sym(const Spec& s) { return s.coded_bits / s.bits_per_cu; }
inline int soft_len(const Spec& s) { return s.gf ? n_sym(s) << s.bits_per_cu : s.coded_bits; }

const Spec& spec(const config::Submode& s);  // s an element of config::SUBMODES
const Spec& spec(const tables::CpmSpec& s);  // s an element of tables::CPM_SPECS or CPM_CTL

const ldpc::Code& ldpc_code(const Spec& s);
const polar::PolarCode& polar_code(const Spec& s);
const ldpc::Decoder& ldpc_decoder(const Spec& s, int extent = 0);
const polar::SCLDecoder& polar_decoder(const Spec& s);
const gfldpc::Code& gf_code(const Spec& s);
const gfldpc::Decoder& gf_decoder(const Spec& s, int extent = 0);
inline constexpr int GF_ITERS = 50;

inline constexpr int POLAR_LIST = 8;
inline constexpr int DEFAULT_ITERS = 25;
int ldpc_iters();

int rv_cycle(const Spec& s);
int buffer_len(const Spec& s);
std::vector<int> rv_positions(const Spec& s, int rv);

std::vector<std::uint8_t> info_bits(const Spec& s, std::span<const std::uint8_t> payload, std::uint32_t crc_mask = 0,
                                    int index = 0);
Mat<std::uint8_t> encode_info(const Spec& s, const Mat<std::uint8_t>& bits, int rv = 0);
std::vector<std::uint8_t> encode(const Spec& s, std::span<const std::uint8_t> payload, int rv = 0,
                                 std::uint32_t crc_mask = 0, int index = 0);
std::vector<double> flip(const Spec& s, int index, int rv = 0);
std::vector<double> plain(const Spec& s, std::span<const double> soft, int index, int rv = 0);

template <typename T>
std::vector<T> spread(std::span<const T> coded, int n_cw, int m, int group = 0) {
    const std::size_t n = coded.size() / n_cw, syms = n / m;
    std::vector<T> out(coded.size());
    if (group > 0 && group < n_cw) {
        for (int a = 0; a < n_cw; a += group) {
            const int g = std::min(group, n_cw - a);
            const auto part = spread<T>(coded.subspan(a * n, g * n), g, m);
            std::copy(part.begin(), part.end(), out.begin() + static_cast<std::ptrdiff_t>(a * n));
        }
        return out;
    }
    for (int c = 0; c < n_cw; ++c)
        for (std::size_t j = 0; j < syms; ++j)
            for (int b = 0; b < m; ++b) out[(j * n_cw + c) * m + b] = coded[c * n + j * m + b];
    return out;
}

template <typename T>
std::vector<T> despread(std::span<const T> x, int n_cw, int m, int group = 0) {
    const std::size_t n = x.size() / n_cw, syms = n / m;
    std::vector<T> out(x.size());
    if (group > 0 && group < n_cw) {
        for (int a = 0; a < n_cw; a += group) {
            const int g = std::min(group, n_cw - a);
            const auto part = despread<T>(x.subspan(a * n, g * n), g, m);
            std::copy(part.begin(), part.end(), out.begin() + static_cast<std::ptrdiff_t>(a * n));
        }
        return out;
    }
    for (int c = 0; c < n_cw; ++c)
        for (std::size_t j = 0; j < syms; ++j)
            for (int b = 0; b < m; ++b) out[c * n + j * m + b] = x[(j * n_cw + c) * m + b];
    return out;
}

struct Payload {
    std::vector<std::uint8_t> data;
    bool ok;
};

std::vector<Payload> payloads(const Spec& s, const Mat<std::uint8_t>& bits, std::span<const std::uint8_t> converged,
                              std::span<const std::uint32_t> masks = {}, std::span<const int> index = {});

struct Info {
    Mat<std::uint8_t> bits;
    std::vector<std::uint8_t> ok;
};

Info decode_llrs(const Spec& s, const Mat<float>& llr, int iters = 0,
                 std::span<const std::uint32_t> masks = {},
                 std::span<const int> index = {});
std::vector<Payload> decode_many(const Spec& s, const Mat<float>& soft, std::span<const std::uint32_t> masks = {},
                                 std::span<const int> index = {});
const std::vector<int>& polar_order(const Spec& s);

}  // namespace solo::codes
