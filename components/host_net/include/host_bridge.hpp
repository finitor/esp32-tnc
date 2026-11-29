// Core 0 (host_net) <-> Core 1 (SoloHost + SoloEngineF) message bridge.
//
// Keeps SoloHost and SoloEngineF strictly single-threaded on Core 1 while Core 0
// serves TCP sockets. Applies back-pressure in both directions (never drops
// session bytes, KISS frames, or ACKs when queues are full).
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "solo_host/solo_host.hpp"

namespace solo::esp32 {

struct ToModemMsg {
    enum class Kind : std::uint8_t { CmdLine, DataIn, KissFrame, KissCmd, ClientGone, DialReport };
    Kind kind = Kind::CmdLine;
    int port = 0;
    int kiss_cmd = 0;
    std::optional<std::int64_t> ack_id;
    std::string text;
    std::vector<std::uint8_t> bytes;
};

struct FromModemMsg {
    enum class Kind : std::uint8_t { OutCmd, OutData, OutKiss, OutAck };
    Kind kind = Kind::OutCmd;
    int port = 0;
    std::int64_t ack_id = 0;
    std::string text;
    std::vector<std::uint8_t> bytes;
};

class HostBridge {
public:
    static constexpr std::size_t MAX_QUEUE = 128;

    // Core 0 check: true when inbound queue is full (host_net pauses recv on Data sockets
    // so TCP flow control applies back-pressure instead of dropping bytes).
    bool in_full() const {
        std::lock_guard lk(m_in_);
        return in_.size() >= MAX_QUEUE;
    }

    // Core 0 producer -> Core 1 consumer
    bool push_to_modem(ToModemMsg msg) {
        std::lock_guard lk(m_in_);
        if (in_.size() >= MAX_QUEUE) return false;
        in_.push_back(std::move(msg));
        return true;
    }

    // Core 1 consumer: apply all queued host messages into SoloHost before step().
    void drain_to_host(solo::solo_host::SoloHost& host) {
        std::deque<ToModemMsg> batch;
        {
            std::lock_guard lk(m_in_);
            batch.swap(in_);
        }
        for (auto& m : batch) {
            switch (m.kind) {
                case ToModemMsg::Kind::CmdLine:
                    host.command(m.text);
                    break;
                case ToModemMsg::Kind::DataIn:
                    if (!m.bytes.empty()) host.data_in(m.bytes);
                    break;
                case ToModemMsg::Kind::KissFrame:
                    host.kiss_frame(std::move(m.bytes), m.port, m.ack_id);
                    break;
                case ToModemMsg::Kind::KissCmd:
                    host.kiss_command(m.kiss_cmd, m.bytes, m.port);
                    break;
                case ToModemMsg::Kind::ClientGone:
                    host.client_gone();
                    break;
                case ToModemMsg::Kind::DialReport:
                    host.report(std::move(m.text));
                    break;
            }
        }
    }

    // Core 1 producer: move as many pending SoloHost outputs to Core 0 as fit in MAX_QUEUE.
    // Any items that don't fit stay in SoloHost (back-pressure, zero dropped bytes/frames).
    void flush_from_host(solo::solo_host::SoloHost& host) {
        if (host.out_cmd.empty() && host.out_data.empty() && host.out_kiss.empty() && host.out_acks.empty()) return;
        std::lock_guard lk(m_out_);

        std::size_t moved = 0;
        while (moved < host.out_cmd.size() && out_.size() < MAX_QUEUE) {
            FromModemMsg m;
            m.kind = FromModemMsg::Kind::OutCmd;
            m.text = std::move(host.out_cmd[moved]);
            out_.push_back(std::move(m));
            ++moved;
        }
        if (moved > 0) host.out_cmd.erase(host.out_cmd.begin(), host.out_cmd.begin() + static_cast<std::ptrdiff_t>(moved));

        if (!host.out_data.empty() && out_.size() < MAX_QUEUE) {
            FromModemMsg m;
            m.kind = FromModemMsg::Kind::OutData;
            m.bytes = std::move(host.out_data);
            out_.push_back(std::move(m));
            host.out_data.clear();
        }

        moved = 0;
        while (moved < host.out_kiss.size() && out_.size() < MAX_QUEUE) {
            FromModemMsg m;
            m.kind = FromModemMsg::Kind::OutKiss;
            m.port = host.out_kiss[moved].first;
            m.bytes = std::move(host.out_kiss[moved].second);
            out_.push_back(std::move(m));
            ++moved;
        }
        if (moved > 0) host.out_kiss.erase(host.out_kiss.begin(), host.out_kiss.begin() + static_cast<std::ptrdiff_t>(moved));

        moved = 0;
        while (moved < host.out_acks.size() && out_.size() < MAX_QUEUE) {
            FromModemMsg m;
            m.kind = FromModemMsg::Kind::OutAck;
            m.port = host.out_acks[moved].first;
            m.ack_id = host.out_acks[moved].second;
            out_.push_back(std::move(m));
            ++moved;
        }
        if (moved > 0) host.out_acks.erase(host.out_acks.begin(), host.out_acks.begin() + static_cast<std::ptrdiff_t>(moved));
    }

    // Core 0 consumer: take all outbound messages from Core 1.
    std::deque<FromModemMsg> take_from_modem() {
        std::deque<FromModemMsg> batch;
        std::lock_guard lk(m_out_);
        batch.swap(out_);
        return batch;
    }

private:
    mutable std::mutex m_in_, m_out_;
    std::deque<ToModemMsg> in_;
    std::deque<FromModemMsg> out_;
};

}  // namespace solo::esp32
