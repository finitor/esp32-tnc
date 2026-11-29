// data2g/wire.py: Solo's wire-format codecs.
#include "wire/wire.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <zlib.h>

namespace solo::wire {

namespace {

struct ModeEntry {
    std::uint8_t mode6;
    std::string_view name;
};

constexpr std::array<ModeEntry, 19> MODE_TABLE = {{
    // sc2000 (band 0)
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 0), "sc2000-qpsk-r1/5"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 1), "sc2000-qpsk-r1/3"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 2), "sc2000-qpsk-r1/2"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 3), "sc2000-qpsk-r2/3"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 4), "sc2000-16qam-r1/2"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 5), "sc2000-16qam-r2/3"},
    {static_cast<std::uint8_t>((BAND_SC2000 << 4) | 6), "sc2000-64l-r3/4"},
    // sc500 (band 1)
    {static_cast<std::uint8_t>((BAND_SC500 << 4) | 0), "sc500-qpsk-r1/5"},
    {static_cast<std::uint8_t>((BAND_SC500 << 4) | 1), "sc500-qpsk-r1/3"},
    {static_cast<std::uint8_t>((BAND_SC500 << 4) | 2), "sc500-qpsk-r1/2"},
    {static_cast<std::uint8_t>((BAND_SC500 << 4) | 3), "sc500-qpsk-r3/4"},
    {static_cast<std::uint8_t>((BAND_SC500 << 4) | 4), "sc500-16qam-r1/2"},
    // cpm (band 2)
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 0), "fsk32r62-r1/3"},
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 1), "fsk32r62-r1/2"},
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 2), "fsk8r50-r1/3"},
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 3), "fsk8r50-r1/2"},
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 4), "fsk16r25-r1/3"},
    {static_cast<std::uint8_t>((BAND_CPM << 4) | 5), "fsk16r25-r1/2"},
    // tier1 (band 3)
    {static_cast<std::uint8_t>((BAND_TIER1 << 4) | 0), "tier1-c16r25"},
}};

constexpr std::string_view C0 = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
constexpr std::string_view C1 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
constexpr std::string_view C2 = "0123456789";
constexpr std::string_view C345 = " ABCDEFGHIJKLMNOPQRSTUVWXYZ";

std::string normalize_call(std::string_view call) {
    std::size_t a = 0;
    std::size_t b = call.size();
    while (a < b && std::isspace(static_cast<unsigned char>(call[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(call[b - 1]))) --b;
    std::string out;
    out.reserve(b - a);
    for (std::size_t i = a; i < b; ++i) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(call[i]))));
    }
    return out;
}

std::uint32_t crc32_bytes(const std::uint8_t* data, std::size_t len) {
    uLong c = ::crc32(0L, Z_NULL, 0);
    if (len > 0) {
        c = ::crc32(c, reinterpret_cast<const Bytef*>(data), static_cast<uInt>(len));
    }
    return static_cast<std::uint32_t>(c & 0xFFFFFFFFUL);
}

int find_char(std::string_view alphabet, char ch) {
    const auto pos = alphabet.find(ch);
    return pos == std::string_view::npos ? -1 : static_cast<int>(pos);
}

}  // namespace

std::uint8_t pack_mode6(int band, int index) {
    if (band < 0 || band >= 4 || index < 0 || index >= 16) {
        throw std::invalid_argument("mode6 out of range");
    }
    return static_cast<std::uint8_t>((band << 4) | index);
}

std::pair<int, int> unpack_mode6(int mode6) {
    if (mode6 < 0 || mode6 >= 64) {
        throw std::invalid_argument("mode6 out of range");
    }
    return {(mode6 >> 4) & 3, mode6 & 0xF};
}

std::optional<std::string_view> mode6_to_name(int mode6) {
    for (const auto& e : MODE_TABLE) {
        if (static_cast<int>(e.mode6) == mode6) return e.name;
    }
    return std::nullopt;
}

std::optional<std::uint8_t> name_to_mode6(std::string_view name) {
    for (const auto& e : MODE_TABLE) {
        if (e.name == name) return e.mode6;
    }
    return std::nullopt;
}

std::uint32_t hash_call(std::string_view call) {
    const std::string norm = normalize_call(call);
    return crc32_bytes(reinterpret_cast<const std::uint8_t*>(norm.data()), norm.size());
}

std::pair<std::uint32_t, bool> pack_call32(std::string_view call) {
    const std::string raw = normalize_call(call);
    if (raw.empty() || raw == "CQ") {
        return {0U, false};
    }

    std::string base = raw;
    int ssid = 0;
    const auto dash = raw.rfind('-');
    if (dash != std::string::npos) {
        const std::string left = raw.substr(0, dash);
        const std::string right = raw.substr(dash + 1);
        const bool all_digits = !right.empty() && std::all_of(right.begin(), right.end(), [](unsigned char ch) {
            return std::isdigit(ch) != 0;
        });
        if (all_digits && left.find('-') == std::string::npos && right.size() <= 2) {
            const int parsed = std::stoi(right);
            if (parsed >= 0 && parsed <= 15) {
                base = left;
                ssid = parsed;
            } else {
                return {hash_call(raw), true};
            }
        } else {
            return {hash_call(raw), true};
        }
    }

    int d_idx = -1;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(base[i]))) {
            d_idx = static_cast<int>(i);
        }
    }
    if (d_idx < 0 || base.size() > 6) {
        return {hash_call(raw), true};
    }

    std::string padded;
    if (d_idx == 1) {
        padded = " " + base;
    } else if (d_idx == 2) {
        padded = base;
    } else {
        return {hash_call(raw), true};
    }
    if (padded.size() > 6) {
        return {hash_call(raw), true};
    }
    padded.append(6 - padded.size(), ' ');

    const int i0 = find_char(C0, padded[0]);
    const int i1 = find_char(C1, padded[1]);
    const int i2 = find_char(C2, padded[2]);
    const int i3 = find_char(C345, padded[3]);
    const int i4 = find_char(C345, padded[4]);
    const int i5 = find_char(C345, padded[5]);
    if (i0 < 0 || i1 < 0 || i2 < 0 || i3 < 0 || i4 < 0 || i5 < 0) {
        return {hash_call(raw), true};
    }
    if (padded[3] == ' ' && padded[4] == ' ' && padded[5] == ' ') {
        return {hash_call(raw), true};
    }

    std::uint32_t v28 = static_cast<std::uint32_t>(i0);
    v28 = v28 * 36U + static_cast<std::uint32_t>(i1);
    v28 = v28 * 10U + static_cast<std::uint32_t>(i2);
    v28 = v28 * 27U + static_cast<std::uint32_t>(i3);
    v28 = v28 * 27U + static_cast<std::uint32_t>(i4);
    v28 = v28 * 27U + static_cast<std::uint32_t>(i5);
    return {((v28 + 1U) << 4) | static_cast<std::uint32_t>(ssid & 0xF), false};
}

std::optional<std::string> unpack_call32(std::uint32_t u32, bool is_hash) {
    if (is_hash) return std::nullopt;
    if (u32 == 0U) return std::string();
    const std::uint32_t ssid = u32 & 0xFU;
    const std::uint32_t shifted = u32 >> 4;
    if (shifted == 0U) {
        throw std::invalid_argument("Invalid packed call32");
    }
    std::uint32_t v = shifted - 1U;
    const std::uint32_t i5 = v % 27U; v /= 27U;
    const std::uint32_t i4 = v % 27U; v /= 27U;
    const std::uint32_t i3 = v % 27U; v /= 27U;
    const std::uint32_t i2 = v % 10U; v /= 10U;
    const std::uint32_t i1 = v % 36U; v /= 36U;
    const std::uint32_t i0 = v;
    if (i0 >= C0.size()) {
        throw std::invalid_argument("Invalid packed call32 overflow");
    }
    std::string base;
    base.push_back(C0[i0]);
    base.push_back(C1[i1]);
    base.push_back(C2[i2]);
    base.push_back(C345[i3]);
    base.push_back(C345[i4]);
    base.push_back(C345[i5]);
    const std::string trimmed = normalize_call(base);
    if (ssid != 0U) {
        return trimmed + "-" + std::to_string(ssid);
    }
    return trimmed;
}

bool call_matches(std::uint32_t u32, bool is_hash, std::string_view candidate) {
    if (is_hash) return u32 == hash_call(candidate);
    const auto [cand_u32, cand_hash] = pack_call32(candidate);
    return !cand_hash && (u32 == cand_u32);
}

ConnectFrame ConnectFrame::build(
    std::string_view caller,
    std::string_view callee,
    std::uint32_t nonce_in,
    int cap_in,
    int t_turn10_in,
    int ctype_in,
    bool chat_mode,
    bool deep_floor) {
    const auto [c_u32, c_hash] = pack_call32(caller);
    const auto [d_u32, d_hash] = pack_call32(callee);
    const std::uint8_t f = static_cast<std::uint8_t>(
        (c_hash ? FLAG_CALLER_HASH : 0U) |
        (d_hash ? FLAG_CALLEE_HASH : 0U) |
        (chat_mode ? FLAG_CHAT_MODE : 0U) |
        (deep_floor ? FLAG_DEEP_FLOOR : 0U));
    return ConnectFrame{
        c_u32,
        d_u32,
        static_cast<std::uint16_t>(nonce_in & 0xFFFFU),
        static_cast<std::uint8_t>(cap_in),
        static_cast<std::uint8_t>(t_turn10_in),
        static_cast<std::uint8_t>(ctype_in),
        WIRE_VERSION,
        f,
    };
}

std::uint32_t ConnectFrame::session_key() const {
    const std::array<std::uint8_t, 10> raw = {
        static_cast<std::uint8_t>((caller_u32 >> 24) & 0xFFU),
        static_cast<std::uint8_t>((caller_u32 >> 16) & 0xFFU),
        static_cast<std::uint8_t>((caller_u32 >> 8) & 0xFFU),
        static_cast<std::uint8_t>(caller_u32 & 0xFFU),
        static_cast<std::uint8_t>((callee_u32 >> 24) & 0xFFU),
        static_cast<std::uint8_t>((callee_u32 >> 16) & 0xFFU),
        static_cast<std::uint8_t>((callee_u32 >> 8) & 0xFFU),
        static_cast<std::uint8_t>(callee_u32 & 0xFFU),
        static_cast<std::uint8_t>((nonce >> 8) & 0xFFU),
        static_cast<std::uint8_t>(nonce & 0xFFU),
    };
    return crc32_bytes(raw.data(), raw.size());
}

std::array<std::uint8_t, 12> ConnectFrame::pack() const {
    if (ctype >= 4 || version >= 8 || cap >= 4 || t_turn10 >= 32 || flags >= 16) {
        throw std::invalid_argument("ConnectFrame field out of range");
    }
    // 96-bit big-endian layout:
    // [ctype:2][version:3][cap:2][caller_u32:32][callee_u32:32][nonce:16][t_turn10:5][flags:4]
    // Split into high 32 bits (bits 95..64) and low 64 bits (bits 63..0).
    const std::uint64_t hi32 =
        (static_cast<std::uint64_t>(ctype) << 30) |
        (static_cast<std::uint64_t>(version) << 27) |
        (static_cast<std::uint64_t>(cap) << 25) |
        (static_cast<std::uint64_t>(caller_u32) >> 7);
    const std::uint64_t lo64 =
        (static_cast<std::uint64_t>(caller_u32 & 0x7FU) << 57) |
        (static_cast<std::uint64_t>(callee_u32) << 25) |
        (static_cast<std::uint64_t>(nonce) << 9) |
        (static_cast<std::uint64_t>(t_turn10) << 4) |
        static_cast<std::uint64_t>(flags);

    std::array<std::uint8_t, 12> out{};
    out[0] = static_cast<std::uint8_t>((hi32 >> 24) & 0xFFU);
    out[1] = static_cast<std::uint8_t>((hi32 >> 16) & 0xFFU);
    out[2] = static_cast<std::uint8_t>((hi32 >> 8) & 0xFFU);
    out[3] = static_cast<std::uint8_t>(hi32 & 0xFFU);
    for (int i = 0; i < 8; ++i) {
        out[4 + i] = static_cast<std::uint8_t>((lo64 >> (56 - 8 * i)) & 0xFFU);
    }
    return out;
}

ConnectFrame ConnectFrame::unpack(const std::array<std::uint8_t, 12>& b) {
    const std::uint32_t hi32 =
        (static_cast<std::uint32_t>(b[0]) << 24) |
        (static_cast<std::uint32_t>(b[1]) << 16) |
        (static_cast<std::uint32_t>(b[2]) << 8) |
        static_cast<std::uint32_t>(b[3]);
    std::uint64_t lo64 = 0;
    for (int i = 0; i < 8; ++i) {
        lo64 = (lo64 << 8) | static_cast<std::uint64_t>(b[4 + i]);
    }
    ConnectFrame cf;
    cf.flags = static_cast<std::uint8_t>(lo64 & 0xFU);
    cf.t_turn10 = static_cast<std::uint8_t>((lo64 >> 4) & 0x1FU);
    cf.nonce = static_cast<std::uint16_t>((lo64 >> 9) & 0xFFFFU);
    cf.callee_u32 = static_cast<std::uint32_t>((lo64 >> 25) & 0xFFFFFFFFULL);
    const std::uint32_t caller_lo7 = static_cast<std::uint32_t>((lo64 >> 57) & 0x7FU);
    const std::uint32_t caller_hi25 = hi32 & 0x01FFFFFFU;
    cf.caller_u32 = (caller_hi25 << 7) | caller_lo7;
    cf.cap = static_cast<std::uint8_t>((hi32 >> 25) & 0x3U);
    cf.version = static_cast<std::uint8_t>((hi32 >> 27) & 0x7U);
    cf.ctype = static_cast<std::uint8_t>((hi32 >> 30) & 0x3U);
    return cf;
}

std::uint32_t tier1_key(std::uint32_t session_key, int direction, int slot_epoch) {
    return (session_key ^
            ((static_cast<std::uint32_t>(direction) & 1U) << 27) ^
            ((static_cast<std::uint32_t>(slot_epoch) & 0x7FFU) << 16)) &
           0x0FFFFFFFU;
}

std::uint16_t pack_connect_ack(int mode6, int cap_agreed, int t_turn_q) {
    if (mode6 < 0 || mode6 >= 64 || cap_agreed < 0 || cap_agreed >= 4 || t_turn_q < 0 || t_turn_q >= 4) {
        throw std::invalid_argument("CONNECT_ACK field out of range");
    }
    return static_cast<std::uint16_t>((RTYPE_CONNECT_ACK << 10) | (mode6 << 4) | (cap_agreed << 2) | t_turn_q);
}

std::uint16_t pack_data_ack(int cum, int mode6) {
    if (mode6 < 0 || mode6 >= 64) {
        throw std::invalid_argument("DATA_ACK mode6 out of range");
    }
    return static_cast<std::uint16_t>((RTYPE_DATA_ACK << 10) | ((cum & 0xF) << 6) | mode6);
}

std::uint16_t pack_data_nack(int cw_mask, int mode6) {
    if (cw_mask < 0 || cw_mask >= 16 || mode6 < 0 || mode6 >= 64) {
        throw std::invalid_argument("DATA_NACK field out of range");
    }
    return static_cast<std::uint16_t>((RTYPE_DATA_NACK << 10) | (cw_mask << 6) | mode6);
}

std::uint16_t pack_session_ctl(int subop, int arg) {
    if (subop < 0 || subop >= 8 || arg < 0 || arg >= 128) {
        throw std::invalid_argument("SESSION_CTL field out of range");
    }
    return static_cast<std::uint16_t>((RTYPE_SESSION_CTL << 10) | (subop << 7) | arg);
}

std::uint16_t pack_connect_nak(int reason, int nonce) {
    return pack_session_ctl(SUBOP_CONNECT_NAK, ((nonce & 0xF) << 3) | (reason & 0x7));
}

std::uint16_t pack_disc(int epoch, int reason) {
    return pack_session_ctl(SUBOP_DISC, ((reason & 0x7) << 4) | (epoch & 0xF));
}

std::uint16_t pack_disc_ack(int epoch, int reason) {
    return pack_session_ctl(SUBOP_DISC_ACK, ((reason & 0x7) << 4) | (epoch & 0xF));
}

std::uint16_t pack_keepalive(int epoch) {
    return pack_session_ctl(SUBOP_KEEPALIVE, epoch & 0x7F);
}

std::uint16_t pack_keepalive_ack(int epoch) {
    return pack_session_ctl(SUBOP_KEEPALIVE_ACK, epoch & 0x7F);
}

Tier1Reply unpack_tier1_reply(int word12) {
    if (word12 < 0 || word12 >= 4096) {
        throw std::invalid_argument("word12 out of range");
    }
    const int rtype = (word12 >> 10) & 3;
    const int body = word12 & 0x3FF;
    Tier1Reply r;
    if (rtype == RTYPE_CONNECT_ACK) {
        r.rtype = "CONNECT_ACK";
        r.mode6 = (body >> 4) & 0x3F;
        r.mode_name = mode6_to_name(r.mode6);
        r.cap_agreed = (body >> 2) & 3;
        r.t_turn_q = body & 3;
        r.t_turn_s = T_TURN_Q_SECONDS[static_cast<std::size_t>(r.t_turn_q)];
        return r;
    }
    if (rtype == RTYPE_DATA_ACK) {
        r.rtype = "DATA_ACK";
        r.cum_low = (body >> 6) & 0xF;
        r.mode6 = body & 0x3F;
        r.mode_name = mode6_to_name(r.mode6);
        return r;
    }
    if (rtype == RTYPE_DATA_NACK) {
        r.rtype = "DATA_NACK";
        r.cw_mask = (body >> 6) & 0xF;
        r.mode6 = body & 0x3F;
        r.mode_name = mode6_to_name(r.mode6);
        return r;
    }
    const int subop = (body >> 7) & 7;
    const int arg = body & 0x7F;
    if (subop == SUBOP_CONNECT_NAK) {
        r.rtype = "CONNECT_NAK";
        r.reason = arg & 7;
        r.nonce_low = (arg >> 3) & 0xF;
        return r;
    }
    if (subop == SUBOP_DISC) {
        r.rtype = "DISC";
        r.reason = (arg >> 4) & 7;
        r.epoch = arg & 0xF;
        return r;
    }
    if (subop == SUBOP_DISC_ACK) {
        r.rtype = "DISC_ACK";
        r.reason = (arg >> 4) & 7;
        r.epoch = arg & 0xF;
        return r;
    }
    if (subop == SUBOP_KEEPALIVE) {
        r.rtype = "KEEPALIVE";
        r.epoch = arg;
        return r;
    }
    if (subop == SUBOP_KEEPALIVE_ACK) {
        r.rtype = "KEEPALIVE_ACK";
        r.epoch = arg;
        return r;
    }
    r.rtype = "RESERVED";
    r.subop = subop;
    r.arg = arg;
    return r;
}

}  // namespace solo::wire
