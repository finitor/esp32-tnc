// Run-time knobs and the decode-offload hook shared by the port engine (enginef) and its SC-FDE detector (scfdef).
// Defined in enginef.cpp. Portable: with no worker set (the Mac benches), every decode runs inline as before.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>

namespace sff {

// Run-time switches for load experiments, set from the board's maintenance port ("knob <name> <value>").
struct Knobs {
    std::atomic<int> rx_trim_slack{5 * 8000};  // samples past 30 s before the receive buffer is trimmed (80..40000)
    std::atomic<int> t1_incremental{1};        // paced tier-1 searches skip starts a finished search already covered
    std::atomic<int> gf_offload{1};            // CPM data codewords' GF(M) decodes run on the OffloadWorker
    std::atomic<int> scfde_offload{1};         // SC-FDE codewords' LDPC decodes run on the OffloadWorker
};
Knobs& knobs();

// Somewhere other than the engine's core to run a paced decode to its end: the board sets one (main.cpp: a
// low-priority task on the other core). One job at a time; a caller that finds it busy decodes inline.
struct OffloadWorker {
    virtual ~OffloadWorker() = default;
    // Starts calling slice() until it returns true (done) or the job is cancelled. Returns the job's id, or 0 when the
    // worker is busy. slice() must touch only state that the engine's core leaves alone until done(id).
    virtual std::uint32_t try_start(std::function<bool()> slice) = 0;
    virtual bool done(std::uint32_t id) = 0;         // job id finished (or was cancelled)
    virtual void cancel_wait(std::uint32_t id) = 0;  // stop job id; returns once the worker no longer runs it
};
void set_offload_worker(OffloadWorker* w);
OffloadWorker* offload_worker();

}  // namespace sff
