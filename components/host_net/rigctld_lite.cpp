#include "rigctld_lite.hpp"

#include <charconv>
#include <cstdlib>
#include <string>

namespace solo::esp32 {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

std::string_view next_tok(std::string_view& s) {
    s = trim(s);
    const std::size_t sp = s.find_first_of(" \t");
    if (sp == std::string_view::npos) {
        std::string_view out = s;
        s = {};
        return out;
    }
    std::string_view out = s.substr(0, sp);
    s.remove_prefix(sp);
    s = trim(s);
    return out;
}

std::optional<std::uint32_t> parse_hz(std::string_view tok) {
    if (tok.empty()) return std::nullopt;
    // Hamlib sends either integer Hz ("7074000") or float ("7074000.000000").
    std::string buf(tok);
    char* end = nullptr;
    const double v = std::strtod(buf.c_str(), &end);
    if (!end || *end != '\0' || !(v >= 100000.0 && v <= 1000000000.0)) return std::nullopt;
    return static_cast<std::uint32_t>(v + 0.5);
}

// Minimal Hamlib protocol v1 dump_state block matching rigctld (model 2).
constexpr const char* DUMP_STATE =
    "1\n"            // protocol version
    "2\n"            // rig model (NET rigctl)
    "0\n"            // ITU region
    "1800000.000000 54000000.000000 0x20004 -1 -1 0x1 0x1\n"
    "0 0 0 0 0 0 0\n"
    "1800000.000000 54000000.000000 0x20004 1000 100000 0x1 0x1\n"
    "0 0 0 0 0 0 0\n"
    "0x20004 1\n"
    "0 0\n"
    "0x20004 500\n"
    "0x20004 2400\n"
    "0 0\n"
    "0\n"
    "0\n"
    "0\n"
    "0\n"
    "0x0\n"
    "0x0\n"
    "0x0\n"
    "0x0\n"
    "0x0\n"
    "0x0\n"
    "done\n";

}  // namespace

RigReply RigctldLite::handle_line(std::string_view line) {
    RigReply rep;
    std::string_view rest = trim(line);
    if (rest.empty()) return rep;

    const std::string_view cmd = next_tok(rest);
    if (cmd == "q" || cmd == "Q" || cmd == "\\quit") {
        rep.close = true;
        return rep;
    }
    if (cmd == "f" || cmd == "\\get_freq") {
        rep.text = std::to_string(state_.rx_hz.load(std::memory_order_relaxed)) + "\n";
        return rep;
    }
    if (cmd == "F" || cmd == "\\set_freq") {
        if (state_.ptt_modem.load(std::memory_order_acquire)) {
            rep.text = "RPRT -1\n";  // refuse QSY while actively transmitting
            return rep;
        }
        const auto hz = parse_hz(next_tok(rest));
        if (!hz) {
            rep.text = "RPRT -1\n";
            return rep;
        }
        state_.rx_hz.store(*hz, std::memory_order_relaxed);
        state_.tx_hz.store(*hz, std::memory_order_relaxed);
        rep.freq_changed_hz = *hz;
        rep.text = "RPRT 0\n";
        return rep;
    }
    if (cmd == "m" || cmd == "\\get_mode") {
        const bool pkt = state_.pkt_usb.load(std::memory_order_relaxed);
        const std::uint32_t pb = state_.passband_hz.load(std::memory_order_relaxed);
        rep.text = std::string(pkt ? "PKTUSB\n" : "USB\n") + std::to_string(pb) + "\n";
        return rep;
    }
    if (cmd == "M" || cmd == "\\set_mode") {
        const std::string_view mode = next_tok(rest);
        const std::string_view pb_tok = next_tok(rest);
        if (mode == "PKTUSB" || mode == "USB") {
            state_.pkt_usb.store(mode == "PKTUSB", std::memory_order_relaxed);
            if (!pb_tok.empty()) {
                int pb = 0;
                auto [ptr, ec] = std::from_chars(pb_tok.data(), pb_tok.data() + pb_tok.size(), pb);
                if (ec == std::errc{} && pb > 0) {
                    state_.passband_hz.store(static_cast<std::uint32_t>(pb), std::memory_order_relaxed);
                }
            }
            rep.text = "RPRT 0\n";
        } else {
            rep.text = "RPRT -1\n";
        }
        return rep;
    }
    if (cmd == "t" || cmd == "\\get_ptt") {
        rep.text = state_.ptt_modem.load(std::memory_order_acquire) ? "1\n" : "0\n";
        return rep;
    }
    if (cmd == "T" || cmd == "\\set_ptt") {
        const std::string_view arg = next_tok(rest);
        if (arg == "0") {
            rep.text = "RPRT 0\n";  // no-op release
        } else {
            // Solo owns keying while reserved (matches RigService::reserve_modem).
            rep.text = "RPRT -1\n";
        }
        return rep;
    }
    if (cmd == "v" || cmd == "\\get_vfo") {
        rep.text = "VFOA\n";
        return rep;
    }
    if (cmd == "\\chk_vfo") {
        rep.text = "0\n";
        return rep;
    }
    if (cmd == "\\dump_state") {
        rep.text = DUMP_STATE;
        return rep;
    }
    rep.text = "RPRT -11\n";  // RIG_ENIMPL
    return rep;
}

}  // namespace solo::esp32
