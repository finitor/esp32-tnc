// Solo broadcast, the host side (docs/broadcast-host-contract.md): the BCAST commands, KISS ports 0-15 and their
// queues, the ACKMODE acknowledgements, and the HEARD / LOST / DROPPED / MISSED reports Ragtime reads, over a
// BroadcastBackend the engine provides. The on-air side (burst format, group keys, channel access) is the backend's.
// The backend's shape is a proposal (seam Q14) until the engine implements it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "arq/frames.hpp"

namespace solo::solo_host {

inline constexpr int BCAST_PORTS = 16;                // KISS ports 0-15, as Data2G's KissLink
inline constexpr std::string_view PORT0_GROUP = "KISS 0";  // port 0's group, always open

// A broadcast burst the engine heard.
struct HeardBurst {
    std::optional<int> key;            // its group's key; none: the group couldn't be read (MISSED)
    std::optional<std::string> call;   // the sender, when the burst names it
    std::vector<arq::Bytes> frames;    // whole frames, in order
    int lost = 0;                      // frames lost
    std::string submode;
    int n_cw = 0;
    std::optional<double> snr;
};

// What the engine provides for broadcast.
class BroadcastBackend {
public:
    virtual ~BroadcastBackend() = default;
    // A group's on-air key; throws std::invalid_argument if the name can't be sent.
    virtual int open_group(const std::string& group, const std::optional<std::string>& from_call) = 0;
    virtual void close_group(int key) = 0;
    // Largest single frame (or summed batch of frames) accepted by submit() for `mode` (0 if unsupported).
    // Modes whose single-burst payload is smaller split oversized frames across consecutive bursts (Q28, Q30).
    virtual std::size_t burst_capacity(const std::string& mode) const = 0;
    // A burst of whole frames for one group in one mode; sent when channel access allows. Returns its id.
    virtual std::int64_t submit(int key, const std::string& mode, std::vector<arq::Bytes> frames, bool dup) = 0;
    virtual std::vector<std::int64_t> take_sent() = 0;      // bursts that finished transmitting
    virtual std::vector<HeardBurst> take_heard() = 0;       // bursts heard since the last call
    virtual void set_access(int persist, double slot_s) = 0;  // KISS P and SLOTTIME
};

class BroadcastPorts {
public:
    // Opens port 0 (PORT0_GROUP) in `default_mode`, which a newly opened port also gets.
    BroadcastPorts(BroadcastBackend& backend, std::string default_mode);

    // The words after "BCAST" -> the reply line; nullopt for WRONG. `modes`: the names MODES lists for the cap.
    std::optional<std::string> command(const std::vector<std::string>& args, const std::vector<std::string>& modes);
    // A KISS data frame for `port` (ack: an ACKMODE frame's id, echoed once its burst has gone out).
    void frame(arq::Bytes frame, int port, std::optional<std::int64_t> ack);
    // KISS P (2), SLOTTIME (3) and SETHARDWARE (6) "MODE [AUTO] [DUP] mode"; the rest ignored.
    void kiss_command(int cmd, arq::ByteView payload, int port, const std::vector<std::string>& modes);
    // After every block: hand the backend the next burst when none is in flight and no session is up; collect what
    // went out and what was heard.
    void after_step(bool session_up);
    // The client is gone: ports 1-15 close (their queued frames DROPPED, in port order), port 0 to its defaults.
    void reset();

    std::vector<std::string> take_events();                        // command-port lines
    std::vector<std::pair<int, arq::Bytes>> take_kiss();           // (port, frame) heard
    std::vector<std::pair<int, std::int64_t>> take_acks();         // (port, ack) gone out

    struct Port {
        std::string group;
        std::optional<std::string> from_call;
        std::string mode;
        bool shift = false;  // AUTO: accepted, the backend's to honour (seam Q14)
        bool dup = false;
        int key = 0;
    };
    const std::map<int, Port>& ports() const { return ports_; }
    std::size_t queued() const { return queue_.size(); }
    std::size_t in_flight() const { return inflight_.size(); }  // bursts handed to the engine, not yet sent

private:
    struct Queued {
        int port;
        arq::Bytes frame;
        std::optional<std::int64_t> ack;
    };
    bool set_mode(int n, const std::string& mode, bool shift, bool dup, const std::vector<std::string>& modes);
    void close(int n);
    void drop_port(int n);

    BroadcastBackend& backend_;
    std::string default_mode_;
    int persist_ = 63;     // KISS P: a slot is taken with probability (P + 1) / 256 (Data2G's KissLink default)
    double slot_s_ = 1.0;  // KISS SLOTTIME, s (KissLink's SLOT_S)
    std::map<int, Port> ports_;
    std::deque<Queued> queue_;
    std::map<std::int64_t, std::vector<std::pair<int, std::int64_t>>> inflight_;  // burst id -> (port, ack)s
    std::vector<std::string> events_;
    std::vector<std::pair<int, arq::Bytes>> kiss_;
    std::vector<std::pair<int, std::int64_t>> acks_;
};

}  // namespace solo_host
