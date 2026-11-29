// A 500 Hz station's DSP, everything at once, a 10 ms tick at a time (ESP32-S3 study, not product code): to answer
// whether it all fits one S3 core. The ports run as SoloEngine schedules their native counterparts (engine.cpp at
// b1a25ab), simplified to one listening state that hears everything (AGENTS.md section 8: a station must hear what
// can arrive at any time):
//   SC-FDE sc500: StreamDetectorF fed every tick; its paced decode (scfdef_loop's engine rule: one step and one
//     start a tick; the port's configuration: phi table, trailing windows, suppression on a strong header).
//   c8r50 and c16r25: one connectf Tracker each, fed every tick, shared by the CONNECT listener and the CPM search
//     (no drop_before: the CPM search reads further back; the ring overwrites the oldest rows).
//   CONNECT listening: every 250 ms, alternating grids, connectf's search, then its fine stage a part a tick
//     (c1f::ReceiveScan) and the polar decode in a tick of its own.
//   CPM data: each grid searched every 0.3 s, staggered (the engine's cadence, a 16000-sample cap), the search and a
//     wait candidate's late lock as a FindF, one stage a tick, late_lock_f when a wait
//     candidate's second header copy is in, a locked burst's ReceiveF stepped every tick, then its data CWs decoded
//     (GfPaced, a budget of edges a tick), the control word (polar) and measure_f.
//   Tier-1 DISC scan: every 0.75 s, tier1f over the last window, 4 keys, paced (t1f::Scan, units a tick).
// TX: the conditioning's plan and work buffer are reserved at construction (txcond's tx_reserve).
// Memory on the S3: set c1f::big_alloc to PSRAM before constructing (the c8r50 tracker ring, 110 KB, is under
// CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL and otherwise takes internal RAM: s3/station, 2026-11-28).
// The stream is held whole (from sample 0): a real station would keep a ring; the study streams are a minute.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "connectf.hpp"
#include "cpmf.hpp"
#include "cpmfind.hpp"
#include "ext_alloc.hpp"
#include "gfldpcf.hpp"
#include "scfdef.hpp"
#include "tier1f.hpp"

namespace sff {

struct StationBudget {
    int scfde_layers = 6;      // LDPC layers a tick (5 ms of a 10 ms tick on sc500 with the phi table)
    int cpm_rows = 12;         // ReceiveF rows a step: a refine is 2 x 25 placements x its rows (about 0.2 ms a row
                               // on the S3), so 5 a step finished it 15-19 s after the burst (bench_station,
                               // 2026-11-28); the 164 ms steps were refine's first step, now paced by rows itself
    long gf_edges = 3000;      // GF(M) edges a tick
    int fine_points = 4;       // CPM search fine-stage points a tick (24 at once made 3 ms steps on a loaded M1)
    int read_rows = 8, read_cands = 4;  // CPM header reads a tick: rows, then header words (242 ms coherent reads
                                         // in one tick on the S3 at b2d1344)
    int tier1_units = 1;       // tier-1 scan units a tick (t1f::Scan: a coarse scan is 5)
    // The background slot runs only while the last 100 ticks used under bg_load of a core (busiest-second control;
    // the scans keep contiguous windows, so they catch up when the load falls). ticks_per_second: now_ticks' rate.
    double bg_load = 0.70;
    double ticks_per_second = 1e9;
    std::size_t reserve_samples = 0;  // the stream's length if known: one allocation (growth by doubling in PSRAM
                                      // would need old + new at once, 6 MB for a 100 s stream)
};

struct WorkStats {
    std::uint64_t total = 0, worst = 0;
    long calls = 0;
    void add(std::uint64_t t) { total += t, worst = std::max(worst, t), ++calls; }
};

struct StationStats {
    WorkStats scfde_feed, scfde_decode, tracker, connect, cpm_find, cpm_rx, cpm_decode, tier1, tick;
    // their parts, for the long single calls: find_f / late_lock_f; ReceiveF steps / finish; CONNECT's scan / polar
    // decode; GF(M) start / steps; the control word's polar decode / measure
    // (find_call: every FindF stage, searches and late locks alike, and find_stage by stage: detect, read, coherent
    // read, fine; late_lock is no longer used)
    WorkStats find_stage[4];
    WorkStats find_call, late_lock, rx_step, rx_finish, conn_scan, conn_decode, gf_start, gf_step, ctl_decode, measure;
    ext_vector<std::uint64_t> per_tick;  // every tick's total, for the busiest second (PSRAM on the S3: it isn't hot,
                                         // and 10,000 ticks are 80 KB)
    // the busiest 100 ticks: their total, last tick, and each workload's part (scfde_feed, scfde_decode, tracker,
    // connect, cpm_find, cpm_rx, cpm_decode, tier1, in that order)
    static constexpr std::size_t N_WORK = 8;
    std::uint64_t busiest_total = 0;
    int busiest_end_tick = 0;
    std::array<std::uint64_t, N_WORK> busiest_parts{};
    long bg_skipped = 0;  // ticks whose background unit waited for the load to fall
    int scfde_cw_ok = 0, cpm_cw_ok = 0, cpm_locks = 0, connects = 0, tier1_hits = 0;
    std::vector<std::uint32_t> payload_hashes;  // every CW and CONNECT decoded, in order
};

// What the station listens for, as the engine's phases do (engine.cpp's step):
//   all: everything at once (a worst case no phase reaches);
//   listen: IDLE / LISTEN: SC-FDE, the CONNECT listener every 250 ms, the broadcast CPM search every 0.75 s (one grid a
//     call); no tier-1;
//   session: CONNECTED_IDLE: SC-FDE, the CPM data search every 0.5 s, tier-1 every 0.75 s unless a burst is being
//     received, a CONNECT scan every 2 s.
enum class StationProfile { all, listen, session };
inline const char* profile_name(StationProfile p) {
    return p == StationProfile::all ? "all" : p == StationProfile::listen ? "listen" : "session";
}

class Station {
public:
    explicit Station(const StationBudget& b = {}, StationProfile p = StationProfile::all);
    ~Station();
    // The next 80 samples (10 ms at 8 kHz).
    void tick(std::span<const float> block);
    const StationStats& stats() const { return st_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    StationStats st_;
};

// TX, one transmission at a time: the engine's streaming chunks, one chunk per call (as the engine conditions one
// per 0.5 s, more often only when stream_tx_ looks ahead). Times every chunk.
struct TxRun {
    std::string name;
    double audio_s = 0;
    std::uint64_t total = 0, worst_chunk = 0, build = 0;
    int chunks = 0;
};
std::vector<TxRun> station_tx();

}  // namespace sff
