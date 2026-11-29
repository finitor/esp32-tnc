// Lightweight Hamlib NET rigctld (model 2) text-protocol facade for ESP32-S3.
// Runs on Core 0 inside host_net's select() loop; shares atomic RadioState with Core 1 & link8k.
#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace solo::esp32 {

struct RadioState {
    std::atomic<std::uint32_t> rx_hz{7074000u};
    std::atomic<std::uint32_t> tx_hz{7074000u};
    std::atomic<std::uint32_t> passband_hz{500u};
    std::atomic<bool> pkt_usb{true};      // true: PKTUSB, false: USB
    std::atomic<bool> ptt_modem{false};   // owned by Core 1 SoloEngine
    std::atomic<bool> modem_busy{false};  // true while a Solo session is active
};

struct RigReply {
    std::string text;
    bool close = false;
    std::optional<std::uint32_t> freq_changed_hz;  // set on successful F / \set_freq
};

class RigctldLite {
public:
    explicit RigctldLite(RadioState& state) : state_(state) {}

    RigReply handle_line(std::string_view line);

private:
    RadioState& state_;
};

}  // namespace solo::esp32
