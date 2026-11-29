// Solo's VARA / Data2G host protocol adapter (docs/continuing-sessions.md §4).
//
// Translates command-port lines, data-port bytes, and session events into the exact
// wire protocol expected by Ragtime and VARA clients, sitting behind app::StationModem
// (docs/station-modem-seam.md) over any SessionBackend (SoloEngine in Phase 3, or a
// mock backend in unit tests).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "arq/session.hpp"
#include "solo_host/broadcast.hpp"

namespace solo::solo_host {

inline constexpr double ALIVE_S = 60.0;
inline constexpr double BUFFER_REPEAT_S = 30.0;
inline constexpr double VOLUME_MIN_DB = -60.0;
inline constexpr double VOLUME_MAX_DB = 0.0;
inline constexpr double DIAL_TIMEOUT_S = 1.0;
inline constexpr int CONNECT_TRIES = 6;
inline constexpr int MAX_RETRIES = 20;
inline constexpr const char* VERSION = "Data2G " DATA2G_VERSION;

std::optional<int> bw_cap(std::string_view cmd);
bool ignored(std::string_view cmd);

// Solo's MODES / CHANNELS / THRESHOLD lines for the given bandwidth cap (0=500, 1=1200, 2=2300),
// ordered narrowest first, using Solo's real LADDER mode names verbatim.
std::vector<std::string> mode_lines(int cap);

// Result of a partial outbound stream cancel (SessionBackend::clean_tx, Q13/Q30).
struct CleanTxResult {
    std::int64_t dropped_from = 0;  // stream offset of first cancelled byte
    std::int64_t dropped_to = 0;    // stream offset past last cancelled byte
    std::int64_t kept_from = 0;     // stream offset of first remaining unacked byte
    std::int64_t kept_to = 0;       // stream offset past last remaining unacked byte
};

// Minimal session backend interface that SoloEngine implements for SoloHost.
class SessionBackend {
public:
    virtual ~SessionBackend() = default;

    virtual double now() const = 0;
    virtual arq::SessionState state() const = 0;
    virtual const std::string& call() const = 0;
    virtual const std::vector<std::string>& aliases() const = 0;
    virtual const std::string& peer() const = 0;
    virtual int session_cap() const = 0;
    virtual bool is_caller() const = 0;
    virtual bool chat() const = 0;
    virtual double idle_close_s() const = 0;
    virtual std::optional<double> session_snr() const = 0;
    virtual bool channel_busy() const = 0;
    // Active TX data-rung submode (nullptr if not transmitting or transmitting tier1 control).
    virtual const std::string* tx_submode() const = 0;
    // Unsent + unacked bytes in the outbound session stream.
    virtual std::int64_t buffered_bytes() const = 0;
    virtual std::int64_t tx_bytes() const = 0;
    virtual std::int64_t rx_bytes() const = 0;

    // Throws std::invalid_argument on empty/invalid callsign.
    virtual void set_call(const std::string& call, const std::vector<std::string>& aliases) = 0;
    virtual void listen(bool on) = 0;
    // Throws std::runtime_error if a session is already under way, std::invalid_argument on bad peer.
    virtual void connect(const std::string& peer, int cap, std::optional<int> tries = std::nullopt) = 0;
    virtual void disconnect() = 0;
    virtual void abort() = 0;
    virtual void set_chat(bool on) = 0;
    virtual void set_idle_close(std::optional<double> s) = 0;
    virtual void write(arq::ByteView data) = 0;
    // Partial stream cancel: drop outbound bytes not yet committed to air from `upto` onward (or all
    // uncommitted bytes when nullopt) and report the dropped and kept ranges, or return nullopt if any
    // requested byte has already been transmitted (seam Q13, Q30).
    virtual std::optional<CleanTxResult> clean_tx(std::optional<std::int64_t> /*upto*/) { return std::nullopt; }
    virtual arq::Bytes read() = 0;
    // Events since last call: "CONNECTED <peer>" or "DISCONNECTED <reason> [detail]".
    virtual std::vector<std::string> take_events() = 0;
};

class SoloHost {
public:
    explicit SoloHost(SessionBackend& backend);

    void command(std::string_view line, std::string_view peer = {});
    void client_gone();
    // Operator abort: false (and nothing sent) when no session is under way.
    bool abort_session();
    void data_in(arq::ByteView data);
    void after_step(bool ptt);
    // KISS from the station: a data frame for `port` (ack: an ACKMODE id), or a KISS command. Without a broadcast
    // attached (`bcast` null) frames are dropped, as before phase 5.
    void kiss_frame(arq::Bytes frame, int port, std::optional<std::int64_t> ack);
    void kiss_command(int cmd, arq::ByteView payload, int port);
    // Station-generated report for command clients (e.g. DIAL <hz>).
    void report(std::string line) { out_cmd.push_back(std::move(line)); }
    bool session_up() const;

    SessionBackend& backend;
    bool listening = false;
    bool data2g = false;
    bool announce_ptt = true;  // SoloModem sets false (Transmitter announces PTT)
    int cap = 2;
    double output_volume = 0.0;
    std::vector<std::string> out_cmd;
    arq::Bytes out_data;
    std::vector<std::pair<int, arq::Bytes>> out_kiss;          // (port, frame) heard
    std::vector<std::pair<int, std::int64_t>> out_acks;        // (port, ACKMODE id) gone out
    // The host side of broadcast (docs/broadcast-host-contract.md); null until the engine provides a
    // BroadcastBackend, and then BCAST answers WRONG as before.
    BroadcastPorts* bcast = nullptr;

private:
    struct Limbo {
        std::int64_t f = 0;      // host offset of kept_from
        std::int64_t t = 0;      // host offset of kept_to
        std::int64_t eng_f = 0;  // engine tx_bytes() at kept_from
        std::int64_t eng_t = 0;  // engine tx_bytes() at kept_to
    };
    void finish_limbo();
    static std::vector<std::string> mode_names(int cap);  // the names mode_lines(cap) lists
    bool ptt_ = false;
    bool busy_ = false;
    bool up_ = false;
    std::optional<std::string> mode_;
    std::optional<std::int64_t> buffer_;
    double buffer_t_ = 0.0;
    double alive_ = 0.0;
    std::optional<int> retries_;
    std::int64_t clean_dropped_ = 0;
    std::optional<Limbo> limbo_;
};

}  // namespace solo_host
