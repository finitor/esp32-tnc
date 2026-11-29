// ESP32-S3 port's copy of Solo's engine (native/core/solo/engine.{hpp,cpp} at b1a25ab, renamed sff::SoloEngineF), to
// move onto the float ports a receive path at a time (ports/esp32/README.md, the engine port); mac/bench_engine runs
// it against native's in a continuing session. Native's own header follows.
//
// Solo: one station's engine. Feed it 10 ms of receive audio at 8 kHz, get 10 ms of transmit audio
// back; it runs the CONNECT, the data bursts and their acknowledgements, keepalives, and DISC.
//
// Two modes:
// 1. Simulator mode (6-arg constructor): fixed payload one-shot exchange used by apps/solo_endpoint.cpp
//    for 64 B / 1024 B channel benchmarks (wire v1; differs from v4 998b7415 on CONNECT version bits and
//    connected()=false on close).
// 2. Continuing-session mode (4-arg constructor): implements solo_host::SessionBackend for solo-host
//    (behind app::StationModem) with unbounded streams (>64 KiB modular 16-bit offsets),
//    CONNECTED_IDLE, either-side TX initiation, KEEPALIVE/KEEPALIVE_ACK, IDLE_CLOSE_S/LINK_LOST_S,
//    DISC reason codes, CONNECT_NAK, PEER_RECONNECTED, set_tx_latency(), and burst-log hooks.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "arq/engine.hpp"
#include "solo_host/solo_host.hpp"

namespace sff {

// Where the port engine's time goes, by section: totals since the start, and the last step's (the board reports the
// slowest step's). Ticks of eprof_ticks (cycles on the S3; set it to read the engine's profile; unset, zero).
struct EngineProf {
    enum Section { tx_build, tx_cond, scfde_feed, scfde_decode, conn, cpm_find, cpm_rx, cpm_finish, cpm_decode, tier1, track, rx_trim, N };
    std::uint64_t total[N] = {}, step[N] = {};
    static const char* name(int s) {
        static const char* n[N] = {"TX build", "TX conditioning", "SC-FDE feed", "SC-FDE decode", "CONNECT", "CPM search",
                                   "CPM receive", "CPM finish", "CPM decode", "tier-1", "tracker feed", "RX trim"};
        return n[s];
    }
};
EngineProf& eprof();
extern std::uint64_t (*eprof_ticks)();
// Adds the scope's time to a section.
struct EScope {
    EngineProf::Section s;
    std::uint64_t t0;
    explicit EScope(EngineProf::Section sec) : s(sec), t0(eprof_ticks()) {}
    ~EScope() {
        const std::uint64_t dt = eprof_ticks() - t0;
        eprof().total[s] += dt, eprof().step[s] += dt;
    }
};

using namespace solo;  // the port copy reaches the native modules it hasn't replaced yet


class SoloEngineF final : public solo_host::SessionBackend, public solo_host::BroadcastBackend {
public:
    static constexpr int BLOCK = 80;  // samples per step(): 10 ms at config::FS (8 kHz)

    // Simulator mode (one-shot fixed-payload exchange, used by solo-endpoint).
    SoloEngineF(int idx, std::string call, std::vector<std::uint8_t> payload, int cap, std::uint64_t seed, bool pep);

    // Continuing-session host mode (used by SoloModem / tests).
    SoloEngineF(std::string call, int cap, std::uint64_t seed, bool pep = true);

    ~SoloEngineF() override;
    SoloEngineF(SoloEngineF&&) noexcept;
    SoloEngineF& operator=(SoloEngineF&&) noexcept;

    // --- Simulator accessors (also valid in continuing-session mode) ---
    bool connected() const;
    const std::vector<std::uint8_t>& got() const;  // the peer's bytes delivered so far
    bool sent_acked() const;                       // our payload acknowledged in full
    bool closed() const;                           // the session is over (DISC done)

    void start_connect(std::string callee, int cap);  // the caller: CONNECT to `callee` with width cap `cap`
    void start_disconnect();                          // the caller: DISC

    // One 10 ms block: BLOCK receive samples in (8 kHz), BLOCK transmit samples out (silence when not sending).
    std::array<double, BLOCK> step(std::span<const double> rx_8k);

    // --- Station / Transmitter integration ---
    struct TxChunk {
        std::shared_ptr<const std::vector<double>> audio;
        bool open = false;  // true on first part of a streamed burst (Step::tx_burst + tx_open)
        bool end = false;   // true on final part of a streamed burst (Step::tx_more + tx_end)
    };
    bool ptt() const;
    void set_stream_tx(bool on);  // true for Station's streaming Transmitter hand-over (tx_open/tx_more/tx_end)
    std::vector<TxChunk> take_tx_chunks();
    bool take_tx_abort();
    void set_ptt_delay(double s);
    void set_tx_latency(double s);  // thread-safe (called from transmit thread)
    void set_on_burst(std::function<void(const arq::BurstHeard&)> cb);
    void set_on_decoded(std::function<void(int decoded, int failed)> cb);

    // --- solo_host::SessionBackend ---
    double now() const override;
    arq::SessionState state() const override;
    const std::string& call() const override;
    const std::vector<std::string>& aliases() const override;
    const std::string& peer() const override;
    int session_cap() const override;
    bool is_caller() const override;
    bool chat() const override;
    double idle_close_s() const override;
    std::optional<double> session_snr() const override;
    bool channel_busy() const override;
    const std::string* tx_submode() const override;
    std::int64_t buffered_bytes() const override;
    std::int64_t tx_bytes() const override;
    std::int64_t rx_bytes() const override;

    void set_call(const std::string& call, const std::vector<std::string>& aliases) override;
    void listen(bool on) override;
    void connect(const std::string& peer, int cap, std::optional<int> tries = std::nullopt) override;
    void disconnect() override;
    void abort() override;
    void set_chat(bool on) override;
    void set_idle_close(std::optional<double> s) override;
    void write(arq::ByteView data) override;
    std::optional<solo_host::CleanTxResult> clean_tx(std::optional<std::int64_t> upto) override;
    arq::Bytes read() override;
    std::vector<std::string> take_events() override;

    // --- solo_host::BroadcastBackend (Phase 5, seam Q14) ---
    int open_group(const std::string& group, const std::optional<std::string>& from_call) override;
    void close_group(int key) override;
    std::size_t burst_capacity(const std::string& mode) const override;
    std::int64_t submit(int key, const std::string& mode, std::vector<arq::Bytes> frames, bool dup) override;
    std::vector<std::int64_t> take_sent() override;
    std::vector<solo_host::HeardBurst> take_heard() override;
    void set_access(int persist, double slot_s) override;
    // The widest session this station calls with (0: 500 Hz, 1: 1 kHz, 2: 2.3 kHz, the default): a host's wider BW
    // command is clamped to it. The ESP32-S3 station keeps to 500 Hz, the width its benches cover.
    void set_max_cap(int cap);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sff
