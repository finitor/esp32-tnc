// data2g/wire.py: Solo's wire-format codecs (docs/wire-proposal.md).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace solo::wire {

inline constexpr std::uint8_t WIRE_VERSION = 1;

// --- 1. Unified 6-bit mode identifier ----------------------------------------

inline constexpr std::uint8_t BAND_SC2000 = 0;
inline constexpr std::uint8_t BAND_SC500 = 1;
inline constexpr std::uint8_t BAND_CPM = 2;
inline constexpr std::uint8_t BAND_TIER1 = 3;

std::uint8_t pack_mode6(int band, int index);
std::pair<int, int> unpack_mode6(int mode6);
std::optional<std::string_view> mode6_to_name(int mode6);
std::optional<std::uint8_t> name_to_mode6(std::string_view name);

// --- 2. 28-bit ITU Amateur Callsign + 4-bit SSID (or 32-bit CRC-32 hash) -----

std::uint32_t hash_call(std::string_view call);
std::pair<std::uint32_t, bool> pack_call32(std::string_view call);
std::optional<std::string> unpack_call32(std::uint32_t u32, bool is_hash);
bool call_matches(std::uint32_t u32, bool is_hash, std::string_view candidate);

// --- 3. 12-Byte (96-bit) CONNECT Frame ---------------------------------------

inline constexpr std::uint8_t CTYPE_CONNECT = 0;
inline constexpr std::uint8_t CTYPE_CQ = 1;
inline constexpr std::uint8_t CTYPE_PING = 2;

inline constexpr std::uint8_t FLAG_CALLER_HASH = 0x8;
inline constexpr std::uint8_t FLAG_CALLEE_HASH = 0x4;
inline constexpr std::uint8_t FLAG_CHAT_MODE = 0x2;
inline constexpr std::uint8_t FLAG_DEEP_FLOOR = 0x1;

struct ConnectFrame {
    std::uint32_t caller_u32 = 0;
    std::uint32_t callee_u32 = 0;
    std::uint16_t nonce = 0;
    std::uint8_t cap = 2;
    std::uint8_t t_turn10 = 5;
    std::uint8_t ctype = CTYPE_CONNECT;
    std::uint8_t version = WIRE_VERSION;
    std::uint8_t flags = 0;

    static ConnectFrame build(
        std::string_view caller,
        std::string_view callee,
        std::uint32_t nonce,
        int cap = 2,
        int t_turn10 = 5,
        int ctype = CTYPE_CONNECT,
        bool chat_mode = false,
        bool deep_floor = false);

    bool caller_is_hash() const { return (flags & FLAG_CALLER_HASH) != 0; }
    bool callee_is_hash() const { return (flags & FLAG_CALLEE_HASH) != 0; }
    std::optional<std::string> caller_str() const { return unpack_call32(caller_u32, caller_is_hash()); }
    std::optional<std::string> callee_str() const { return unpack_call32(callee_u32, callee_is_hash()); }

    std::uint32_t session_key() const;
    std::array<std::uint8_t, 12> pack() const;
    static ConnectFrame unpack(const std::array<std::uint8_t, 12>& bytes);
    bool operator==(const ConnectFrame&) const = default;
};

std::uint32_t tier1_key(std::uint32_t session_key, int direction, int slot_epoch);

// --- 4. 12-Bit TailBitingTrellis12 Reply Codebook ----------------------------

inline constexpr std::uint8_t RTYPE_CONNECT_ACK = 0;
inline constexpr std::uint8_t RTYPE_DATA_ACK = 1;
inline constexpr std::uint8_t RTYPE_DATA_NACK = 2;
inline constexpr std::uint8_t RTYPE_SESSION_CTL = 3;

inline constexpr std::uint8_t SUBOP_CONNECT_NAK = 0;
inline constexpr std::uint8_t SUBOP_DISC = 1;
inline constexpr std::uint8_t SUBOP_DISC_ACK = 2;
inline constexpr std::uint8_t SUBOP_KEEPALIVE = 3;
inline constexpr std::uint8_t SUBOP_KEEPALIVE_ACK = 4;

// CONNECT_NAK reason codes (3 bits)
inline constexpr std::uint8_t NAK_VERSION = 1;
inline constexpr std::uint8_t NAK_NOT_LISTENING = 2;
inline constexpr std::uint8_t NAK_BUSY = 3;
inline constexpr std::uint8_t NAK_REFUSED = 4;

// DISC / DISC_ACK reason codes (3 bits)
inline constexpr std::uint8_t DISC_CLIENT = 0;
inline constexpr std::uint8_t DISC_IDLE = 1;
inline constexpr std::uint8_t DISC_LINK_FAILED = 2;

inline constexpr std::array<double, 4> T_TURN_Q_SECONDS = {0.3, 0.5, 1.0, 1.5};

std::uint16_t pack_connect_ack(int mode6, int cap_agreed, int t_turn_q);
std::uint16_t pack_data_ack(int cum, int mode6);
std::uint16_t pack_data_nack(int cw_mask, int mode6);
std::uint16_t pack_session_ctl(int subop, int arg);
std::uint16_t pack_connect_nak(int reason, int nonce);
std::uint16_t pack_disc(int epoch, int reason = DISC_CLIENT);
std::uint16_t pack_disc_ack(int epoch, int reason = DISC_CLIENT);
std::uint16_t pack_keepalive(int epoch);
std::uint16_t pack_keepalive_ack(int epoch);

struct Tier1Reply {
    std::string rtype;
    int mode6 = -1;
    std::optional<std::string_view> mode_name;
    int cap_agreed = -1;
    int t_turn_q = -1;
    double t_turn_s = 0.0;
    int cum_low = -1;
    int cw_mask = -1;
    int reason = -1;
    int nonce_low = -1;
    int epoch = -1;
    int subop = -1;
    int arg = -1;
};

Tier1Reply unpack_tier1_reply(int word12);

}  // namespace solo::wire
