// Portable POSIX/lwIP select() TCP server for Solo on ESP32-S3 (Core 0).
// Serves VARA/Solo command (:8300), data (:8301), KISS (:8100), rigctld (:4532),
// and optional raw 8 kHz int16 LE mono PCM audio monitor (:8302) without Qt,
// bridging to Core 1 via HostBridge and updating link8k frequency on QSY.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "audio_mon.hpp"
#include "host_bridge.hpp"
#include "rigctld_lite.hpp"
#include "tnc/tnc.hpp"

namespace solo::esp32 {

struct HostNetConfig {
    std::string bind_addr = "0.0.0.0";
    std::uint16_t cmd_port = 8300;    // 0 to disable
    std::uint16_t data_port = 8301;   // 0 to disable
    std::uint16_t kiss_port = 8100;   // 0 to disable
    std::uint16_t rig_port = 4532;    // 0 to disable
    std::uint16_t audio_port = 8302;  // raw 8 kHz s16le mono monitor tap (0 to disable)
    // Optional callback fired on Core 0 whenever rigctld changes frequency.
    std::function<void(std::uint32_t hz)> on_freq_change;
};

class HostNet {
public:
    HostNet(HostBridge& bridge, RadioState& radio, HostNetConfig cfg = {}, AudioMonRing* audio_mon = nullptr);
    ~HostNet();

    HostNet(const HostNet&) = delete;
    HostNet& operator=(const HostNet&) = delete;

    // Bind & listen on all configured ports (returns false on socket/bind failure).
    bool start();
    void stop();

    // Run one select() + outbound flush cycle (bounded by timeout_ms).
    void poll_once(int timeout_ms = 5);

    std::uint16_t cmd_port() const { return bound_cmd_; }
    std::uint16_t data_port() const { return bound_data_; }
    std::uint16_t kiss_port() const { return bound_kiss_; }
    std::uint16_t rig_port() const { return bound_rig_; }
    std::uint16_t audio_port() const { return bound_audio_; }

private:
    enum class Role : std::uint8_t { Cmd, Data, Kiss, Rig, Audio };
    struct Client {
        int fd = -1;
        Role role = Role::Cmd;
        std::string line_buf;
        solo::tnc::KissDecoder kiss;
        std::vector<std::uint8_t> audio_pend;  // Audio: the unsent tail of a frame a partial send() left
    };

    int open_listener(std::uint16_t port, std::uint16_t& bound_out);
    void accept_on(int lfd, Role role);
    void read_client(int fd);
    void close_client(int fd);
    void flush_outbound();
    void flush_audio();
    static bool send_all(int fd, const void* data, std::size_t len);

    HostBridge& bridge_;
    RigctldLite rig_;
    HostNetConfig cfg_;
    AudioMonRing* audio_mon_ = nullptr;

    int l_cmd_ = -1, l_data_ = -1, l_kiss_ = -1, l_rig_ = -1, l_audio_ = -1;
    std::uint16_t bound_cmd_ = 0, bound_data_ = 0, bound_kiss_ = 0, bound_rig_ = 0, bound_audio_ = 0;
    std::map<int, Client> clients_;
    std::map<std::int64_t, std::pair<int, std::vector<std::uint8_t>>> kiss_acks_;
    std::int64_t next_ack_id_ = 1;
};

}  // namespace solo::esp32
