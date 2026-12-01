// ESP32-S3 float32 Solo station engine (continuing-session host mode): implements
// solo_host::SessionBackend and solo_host::BroadcastBackend. Feed it 10 ms of receive
// audio at 8 kHz, get 10 ms of transmit audio back; it runs CONNECT, data bursts and
// acknowledgements, keepalives, DISC, and broadcast.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "arq/engine.hpp"
#include "solo_host/solo_host.hpp"
#include "offload.hpp"

namespace sff {

// Where the port engine's time goes, by section: totals since the start, and the last step's (the board reports the
// slowest step's). Ticks of eprof_ticks (cycles on the S3; set it to read the engine's profile; unset, zero).
struct EngineProf {
    enum Section { tx_build, tx_cond, scfde_feed, scfde_decode, conn, cpm_find, cpm_rx, cpm_finish, cpm_decode, tier1, track, rx_trim, chase, N };
    std::uint64_t total[N] = {}, step[N] = {};
    static const char* name(int s) {
        static const char* n[N] = {"TX build", "TX conditioning", "SC-FDE feed", "SC-FDE decode", "CONNECT", "CPM search",
                                   "CPM receive", "CPM finish", "CPM decode", "tier-1", "tracker feed", "RX trim",
                                   "chase combine"};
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

using namespace solo;

class SoloEngineF final : public solo_host::SessionBackend, public solo_host::BroadcastBackend {
public:
    static constexpr int BLOCK = 80;  // samples per step(): 10 ms at config::FS (8 kHz)

    SoloEngineF(std::string call, int cap, std::uint64_t seed, bool pep = true);
    ~SoloEngineF() override;

    // One 10 ms block: BLOCK receive samples in (8 kHz), BLOCK transmit samples out (silence when not sending).
    std::array<double, BLOCK> step(std::span<const double> rx_8k);

    bool ptt() const;
    void set_tx_latency(double s);  // thread-safe (called from transmit thread)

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
    // The widest session this station calls with (0: 500 Hz, 1: 1 kHz, 2: 2.3 kHz, the default).
    void set_max_cap(int cap);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sff
