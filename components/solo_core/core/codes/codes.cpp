#include "codes/codes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "tables/cpm.hpp"
#include "tables/format.hpp"

namespace solo::codes {

namespace {

template <std::uint32_t Poly, int Bits>
constexpr std::array<std::uint32_t, 256> msb_table() {
    constexpr std::uint32_t top = 1u << (Bits - 1), mask = (1u << Bits) - 1;
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i << (Bits - 8);
        for (int j = 0; j < 8; ++j) c = (c & top) ? ((c << 1) ^ Poly) & mask : (c << 1) & mask;
        t[i] = c;
    }
    return t;
}

constexpr auto CRC16 = msb_table<0x1021, 16>();
constexpr auto CRC24 = msb_table<0xB2B117, 24>();

constexpr std::array<std::uint32_t, 256> crc32_table() {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int j = 0; j < 8; ++j) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[i] = c;
    }
    return t;
}
constexpr auto CRC32 = crc32_table();

}  // namespace

std::uint16_t crc16(std::span<const std::uint8_t> data) {
    std::uint32_t crc = 0xFFFF;
    for (auto b : data) crc = ((crc << 8) & 0xFFFF) ^ CRC16[((crc >> 8) ^ b) & 0xFF];
    return static_cast<std::uint16_t>(crc);
}

std::uint32_t crc24(std::span<const std::uint8_t> data, std::uint32_t crc) {
    for (auto b : data) crc = ((crc << 8) & 0xFFFFFF) ^ CRC24[((crc >> 16) ^ b) & 0xFF];
    return crc;
}

std::uint32_t crc32(std::span<const std::uint8_t> data) {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (auto b : data) crc = CRC32[(crc ^ b) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

std::vector<std::uint8_t> with_crc(std::span<const std::uint8_t> payload, int n_crc, std::uint32_t mask) {
    std::uint32_t c;
    if (n_crc == 16) c = (crc16(payload) ^ mask) & 0xFFFF;
    else if (n_crc == 24) c = (crc24(payload) ^ mask) & 0xFFFFFF;
    else if (n_crc == 32) c = crc32(payload) ^ mask;
    else throw std::invalid_argument("n_crc must be 16, 24 or 32");
    std::vector<std::uint8_t> out(payload.begin(), payload.end());
    for (int shift = n_crc - 8; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>(c >> shift));
    return out;
}

int scramble_seed(int index) {
    if (index == PLAIN) return 0;
    if (index < 0) throw std::invalid_argument("burst position must be >= 0 or PLAIN");
    return 1 + static_cast<int>((static_cast<std::uint64_t>(index) * 0x9E3779B1u) % 511);
}

std::vector<std::uint8_t> scrambler(int k, int seed) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(k));
    unsigned reg = static_cast<unsigned>(seed);
    for (auto& o : out) {
        const unsigned bit = ((reg >> 8) ^ (reg >> 4)) & 1;
        o = static_cast<std::uint8_t>(bit);
        reg = ((reg << 1) | bit) & 0x1FF;
    }
    return out;
}

// --- the codec ---------------------------------------------------------------

namespace {

std::vector<Spec> build_specs() {
    std::vector<Spec> v;
    for (std::size_t i = 0; i < config::SUBMODES.size(); ++i) {
        const auto& s = config::SUBMODES[i];
        v.push_back({s.name, s.code == "polar", s.k, s.coded_bits, s.bits_per_cu, s.crc_bits, s.payload_bytes,
                     tables::FORMATS[i].perm, tables::FORMATS[i].info_pos});
    }
    for (auto table : {tables::CPM_SPECS, tables::CPM_CTL})
        for (const auto& s : table) {
            const bool polar = s.code == "polar";
            const int crc = crc_bits(s);
            int bits = 0;
            for (const auto& g : tables::CPM_GRIDS)
                if (g.name == s.grid) bits = g.bits;
            v.push_back({s.name, polar, s.k, s.coded_bits, bits, crc, payload_bytes(s), s.perm,
                         polar ? polar::ga_info_pos(s.k, s.coded_bits) : std::span<const std::uint16_t>{},
                         s.code == "gf" ? &s.gf : nullptr});
        }
    return v;
}

const std::vector<Spec>& specs() {
    static const std::vector<Spec> v = build_specs();
    return v;
}

struct Codecs {
    std::optional<ldpc::Code> code, mother;
    std::optional<gfldpc::Code> gf;
    std::map<int, std::unique_ptr<gfldpc::Decoder>> gf_dec;
    std::optional<std::vector<int>> soft_perm;
    std::optional<polar::PolarCode> polar;
    std::map<int, std::unique_ptr<ldpc::Decoder>> ldpc;
    std::unique_ptr<polar::SCLDecoder> scl;
    std::optional<std::vector<int>> order;
};
std::mutex cache_mutex;
std::map<const Spec*, Codecs> cache;

const ldpc::Code& mother_code(const Spec& s) {
    const auto& code = ldpc_code(s);
    std::lock_guard lock(cache_mutex);
    auto& c = cache[&s];
    if (!c.mother) c.mother = code.mother();
    return *c.mother;
}

template <typename T>
T at(std::span<const T> v, std::size_t row, std::size_t rows, T dflt) {
    if (v.empty()) return dflt;
    if (v.size() == 1) return v[0];
    if (v.size() != rows) throw std::invalid_argument("per-row argument: expected 1 or one per row");
    return v[row];
}

std::uint32_t mask_at(std::span<const std::uint32_t> m, std::size_t b, std::size_t rows) { return at(m, b, rows, std::uint32_t{0}); }
int index_at(std::span<const int> i, std::size_t b, std::size_t rows) { return at(i, b, rows, static_cast<int>(b)); }

int crc_bytes(const Spec& s) { return s.crc_bits / 8; }
int framed_bytes(const Spec& s) { return s.payload_bytes + crc_bytes(s); }

std::vector<std::uint8_t> pack(const Spec& s, const std::uint8_t* bits, const std::uint8_t* pn) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(framed_bytes(s)), 0);
    for (std::size_t i = 0; i < out.size() * 8; ++i)
        out[i / 8] |= static_cast<std::uint8_t>(((bits[i] ^ (pn ? pn[i] : 0)) & 1) << (7 - i % 8));
    return out;
}

bool crc_matches(const Spec& s, const std::vector<std::uint8_t>& data, std::uint32_t mask) {
    const auto payload = std::span(data).first(static_cast<std::size_t>(s.payload_bytes));
    return with_crc(payload, s.crc_bits, mask) == data;
}

std::vector<std::uint8_t> pn_at(const Spec& s, int index) { return scrambler(s.k, scramble_seed(index)); }

const std::vector<int>& soft_perm(const Spec& s) {
    std::lock_guard lock(cache_mutex);
    auto& c = cache[&s];
    if (!c.soft_perm) {
        std::vector<int> p;
        const int q = s.gf ? 1 << s.bits_per_cu : 1;
        for (auto v : s.perm)
            for (int a = 0; a < q; ++a) p.push_back(v * q + a);
        c.soft_perm = std::move(p);
    }
    return *c.soft_perm;
}

Mat<float> deinterleave_llr(const Spec& s, const Mat<float>& llr) {
    if (static_cast<int>(llr.cols) != soft_len(s))
        throw std::invalid_argument(std::string(s.name) + ": expected (B, soft_len)");
    const auto& perm = soft_perm(s);
    Mat<float> out(llr.rows, llr.cols);
    for (std::size_t b = 0; b < llr.rows; ++b)
        for (std::size_t i = 0; i < llr.cols; ++i) out[b][perm[i]] = llr[b][i];
    return out;
}

Info decode_gf(const Spec& s, const gfldpc::Decoder& dec, const Mat<float>& deint) {
    const auto d = dec.decode(deint, GF_ITERS);
    const auto& info = dec.code().info();
    Mat<std::uint8_t> u(d.hard.rows, info.size());
    for (std::size_t b = 0; b < u.rows; ++b)
        for (std::size_t j = 0; j < info.size(); ++j) u[b][j] = d.hard[b][info[j]];
    const auto bits = gfldpc::unpack(u, s.bits_per_cu);
    Info out{Mat<std::uint8_t>(u.rows, static_cast<std::size_t>(s.k)), d.ok};
    for (std::size_t b = 0; b < u.rows; ++b) std::copy_n(bits[b], s.k, out.bits[b]);
    return out;
}

void reorder_paths(const Spec& s, Mat<std::uint8_t>& paths) {
    const auto& order = polar_order(s);
    const std::size_t k = order.size();
    std::vector<std::uint8_t> tmp(k);
    for (std::size_t r = 0; r < paths.rows; ++r)
        for (std::size_t off = 0; off + k <= paths.cols; off += k) {
            std::uint8_t* p = paths[r] + off;
            for (std::size_t j = 0; j < k; ++j) tmp[j] = p[order[j]];
            std::copy(tmp.begin(), tmp.end(), p);
        }
}

Info decode_code_order(const Spec& s, const ldpc::Decoder* dec, const Mat<float>& deint, int iters,
                       std::span<const std::uint32_t> masks, std::span<const int> index) {
    if (dec) {
        auto r = dec->decode(deint, iters);
        return {std::move(r.bits), std::move(r.ok)};
    }
    const auto& scl = polar_decoder(s);
    auto r = scl.decode(deint);
    reorder_paths(s, r.paths);
    const std::size_t B = deint.rows, L = static_cast<std::size_t>(scl.list_size()), k = static_cast<std::size_t>(s.k);
    Info out{Mat<std::uint8_t>(B, k), std::vector<std::uint8_t>(B, 0)};
    for (std::size_t b = 0; b < B; ++b) {
        const auto pn = pn_at(s, index_at(index, b, B));
        const std::uint32_t m = mask_at(masks, b, B);
        std::size_t pick = 0;
        for (std::size_t l = 0; l < L; ++l)
            if (crc_matches(s, pack(s, r.paths[b] + l * k, pn.data()), m)) {
                pick = l;
                out.ok[b] = 1;
                break;
            }
        std::copy_n(r.paths[b] + pick * k, k, out.bits[b]);
    }
    return out;
}

}  // namespace

const Spec& spec(const config::Submode& s) { return specs().at(config::row(s)); }

const Spec& spec(const tables::CpmSpec& s) {
    const std::less<const tables::CpmSpec*> lt;
    std::size_t at = config::SUBMODES.size();
    for (auto table : {tables::CPM_SPECS, tables::CPM_CTL}) {
        if (!lt(&s, table.data()) && lt(&s, table.data() + table.size()))
            return specs()[at + static_cast<std::size_t>(&s - table.data())];
        at += table.size();
    }
    throw std::invalid_argument(std::string(s.name) + ": not a tables::CPM_SPECS or CPM_CTL row");
}

const gfldpc::Code& gf_code(const Spec& s) {
    if (!s.gf) throw std::invalid_argument(std::string(s.name) + " is not GF(M)");
    std::lock_guard lock(cache_mutex);
    auto& c = cache[&s];
    if (!c.gf) c.gf.emplace(s.bits_per_cu, s.gf->n, s.gf->n0, s.gf->dmax, s.gf->var, s.gf->h);
    return *c.gf;
}

const gfldpc::Decoder& gf_decoder(const Spec& s, int extent) {
    const auto& code = gf_code(s);
    std::lock_guard lock(cache_mutex);
    auto& d = cache[&s].gf_dec[extent];
    if (!d) d = std::make_unique<gfldpc::Decoder>(code.cut(extent ? extent >> s.bits_per_cu : n_sym(s)));
    return *d;
}

const ldpc::Code& ldpc_code(const Spec& s) {
    if (s.polar || s.gf) throw std::invalid_argument(std::string(s.name) + " is not LDPC");
    std::lock_guard lock(cache_mutex);
    auto& c = cache[&s];
    if (!c.code) c.code = ldpc::qc_code(s.k, s.coded_bits);
    return *c.code;
}

const ldpc::Decoder& ldpc_decoder(const Spec& s, int extent) {
    const auto& code = ldpc_code(s);
    std::lock_guard lock(cache_mutex);
    auto& d = cache[&s].ldpc[extent];
    if (!d) d = std::make_unique<ldpc::Decoder>(extent ? code.mother(extent) : code);
    return *d;
}

namespace {

Codecs& polar_entry(const Spec& s) {
    if (!s.polar) throw std::invalid_argument(std::string(s.name) + " is not polar");
    auto& c = cache[&s];
    if (!c.polar) c.polar.emplace(s.k, s.coded_bits, s.info_pos);
    return c;
}

}  // namespace

const polar::PolarCode& polar_code(const Spec& s) {
    std::lock_guard lock(cache_mutex);
    return *polar_entry(s).polar;
}

const polar::SCLDecoder& polar_decoder(const Spec& s) {
    std::lock_guard lock(cache_mutex);
    auto& c = polar_entry(s);
    if (!c.scl) c.scl = std::make_unique<polar::SCLDecoder>(*c.polar, POLAR_LIST);
    return *c.scl;
}

int rv_cycle(const Spec& s) { return s.polar ? 1 : 4; }

int buffer_len(const Spec& s) {
    if (s.gf) return s.gf->n << s.bits_per_cu;
    return s.polar ? s.coded_bits : mother_code(s).n;
}

namespace {

std::vector<int> rv_symbols(const Spec& s, int rv) {
    const int n = n_sym(s), c = rv_cycle(s);
    std::vector<int> out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) out[i] = (((rv % c) + c) % c * n + i) % s.gf->n;
    return out;
}

}  // namespace

std::vector<int> rv_positions(const Spec& s, int rv) {
    if (s.gf) {
        const int q = 1 << s.bits_per_cu;
        std::vector<int> out;
        for (int v : rv_symbols(s, rv))
            for (int a = 0; a < q; ++a) out.push_back(v * q + a);
        return out;
    }
    const int n = s.coded_bits, c = rv_cycle(s), L = buffer_len(s);
    std::vector<int> out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) out[i] = s.polar ? i : (((rv % c) + c) % c * n + i) % L;
    return out;
}

std::vector<std::uint8_t> info_bits(const Spec& s, std::span<const std::uint8_t> payload, std::uint32_t crc_mask,
                                    int index) {
    if (static_cast<int>(payload.size()) != s.payload_bytes)
        throw std::invalid_argument(std::string(s.name) + " carries " + std::to_string(s.payload_bytes) + " bytes, got " +
                                    std::to_string(payload.size()));
    const auto framed = with_crc(payload, s.crc_bits, crc_mask);
    auto bits = pn_at(s, index);
    for (std::size_t i = 0; i < framed.size() * 8; ++i) bits[i] ^= (framed[i / 8] >> (7 - i % 8)) & 1;
    return bits;
}

Mat<std::uint8_t> encode_info(const Spec& s, const Mat<std::uint8_t>& bits, int rv) {
    if (s.gf) {
        const auto& c = gf_code(s);
        const auto x = c.encode(gfldpc::pack(bits, s.bits_per_cu, c.k()));
        const auto pos = rv_symbols(s, rv);
        Mat<std::uint8_t> sent(x.rows, pos.size());
        for (std::size_t b = 0; b < x.rows; ++b)
            for (std::size_t i = 0; i < pos.size(); ++i) sent[b][i] = x[b][pos[s.perm[i]]];
        return gfldpc::unpack(sent, s.bits_per_cu);
    }
    Mat<std::uint8_t> coded;
    if (rv && !s.polar) {
        const auto full = mother_code(s).encode(bits);
        const auto pos = rv_positions(s, rv);
        coded = Mat<std::uint8_t>(bits.rows, pos.size());
        for (std::size_t b = 0; b < bits.rows; ++b)
            for (std::size_t j = 0; j < pos.size(); ++j) coded[b][j] = full[b][pos[j]];
    } else if (s.polar) {
        const auto& order = polar_order(s);
        Mat<std::uint8_t> in(bits.rows, bits.cols);
        for (std::size_t b = 0; b < bits.rows; ++b)
            for (std::size_t j = 0; j < order.size(); ++j) in[b][j] = bits[b][static_cast<std::size_t>(order[j])];
        coded = polar_code(s).encode(in);
    } else {
        coded = ldpc_code(s).encode(bits);
    }
    Mat<std::uint8_t> out(coded.rows, coded.cols);
    for (std::size_t b = 0; b < coded.rows; ++b)
        for (std::size_t i = 0; i < coded.cols; ++i) out[b][i] = coded[b][s.perm[i]];
    return out;
}

std::vector<std::uint8_t> encode(const Spec& s, std::span<const std::uint8_t> payload, int rv, std::uint32_t crc_mask,
                                 int index) {
    Mat<std::uint8_t> info(1, static_cast<std::size_t>(s.k));
    info.data = info_bits(s, payload, crc_mask, index);
    return encode_info(s, info, rv).data;
}

std::vector<double> flip(const Spec& s, int index, int rv) {
    Mat<std::uint8_t> info(1, static_cast<std::size_t>(s.k));
    info.data = pn_at(s, index);
    const auto coded = encode_info(s, info, rv);
    std::vector<double> out(coded.data.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = 1.0 - 2.0 * coded.data[i];
    return out;
}

std::vector<double> plain(const Spec& s, std::span<const double> soft, int index, int rv) {
    if (static_cast<int>(soft.size()) != soft_len(s))
        throw std::invalid_argument(std::string(s.name) + ": expected soft_len values");
    std::vector<double> out(soft.size());
    if (!s.gf) {
        const auto fl = flip(s, index, rv);
        for (std::size_t i = 0; i < soft.size(); ++i) out[i] = fl[i] * soft[i];
        return out;
    }
    Mat<std::uint8_t> info(1, static_cast<std::size_t>(s.k));
    info.data = pn_at(s, index);
    const auto sc = gfldpc::pack(encode_info(s, info, rv), s.bits_per_cu, n_sym(s));
    const int q = 1 << s.bits_per_cu;
    for (int i = 0; i < n_sym(s); ++i)
        for (int w = 0; w < q; ++w) out[i * q + w] = soft[i * q + (w ^ sc[0][i])];
    return out;
}

std::vector<Payload> payloads(const Spec& s, const Mat<std::uint8_t>& bits, std::span<const std::uint8_t> converged,
                              std::span<const std::uint32_t> masks, std::span<const int> index) {
    if (static_cast<int>(bits.cols) < 8 * framed_bytes(s) || converged.size() != bits.rows)
        throw std::invalid_argument(std::string(s.name) + ": payloads shape");
    std::vector<Payload> out;
    for (std::size_t b = 0; b < bits.rows; ++b) {
        auto data = pack(s, bits[b], pn_at(s, index_at(index, b, bits.rows)).data());
        const bool ok = converged[b] && crc_matches(s, data, mask_at(masks, b, bits.rows));
        data.resize(static_cast<std::size_t>(s.payload_bytes));
        out.push_back({std::move(data), ok});
    }
    return out;
}

int ldpc_iters() { return DEFAULT_ITERS; }

Info decode_llrs(const Spec& s, const Mat<float>& llr, int iters, std::span<const std::uint32_t> masks,
                 std::span<const int> index) {
    if (s.gf) return decode_gf(s, gf_decoder(s), deinterleave_llr(s, llr));
    return decode_code_order(s, s.polar ? nullptr : &ldpc_decoder(s), deinterleave_llr(s, llr),
                             iters > 0 ? iters : ldpc_iters(), masks, index);
}

std::vector<Payload> decode_many(const Spec& s, const Mat<float>& soft, std::span<const std::uint32_t> masks,
                                 std::span<const int> index) {
    const auto d = decode_llrs(s, soft, 0, masks, index);
    return payloads(s, d.bits, d.ok, masks, index);
}

const std::vector<int>& polar_order(const Spec& s) {
    const int nb = 8 * s.payload_bytes;
    std::vector<int> out(static_cast<std::size_t>(s.k));
    for (int j = 0; j < s.k; ++j) out[static_cast<std::size_t>(j)] = j < nb ? nb - 1 - j : j;
    std::lock_guard lock(cache_mutex);
    auto& c = cache[&s];
    if (!c.order) c.order = std::move(out);
    return *c.order;
}

}  // namespace solo::codes
