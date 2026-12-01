// Float32 port of Solo's SC-FDE reception for embedded targets (ESP32-S3 study, not product code).
//
// Ports scfde::StreamDetector as the engine uses it: feed() every block, then start_decode() (header and
// codeword 0's soft bits) and step_decode(), straight from the matched-filter ring. Paced finer than native: each
// step_decode() runs a few LDPC layers (proto/ldpcf, bit-exact with codes::decode_many), or equalizes the next
// codeword, where native decodes a whole codeword per call; decisions are the same, they arrive later. Same stages, same
// thresholds and the same decisions as native/core/scfde/scfde.cpp; different arithmetic, which the port's parity
// rule allows (same strategy, wire-compatible, not bit-exact; the user, 2026-11-28):
//   1. float32 throughout, where the native code mixes in double (per-symbol cos/sin, the FDE, the header search,
//      running sums). On the S3 a double multiply-add costs 158 cycles against 12 for float.
//   2. The detector's CFAR body sum (pairs at a fixed frame cadence, 23 to 47 of them) is kept as a running sum per
//      phase of the cadence: O(1) per sample in place of one read per pair from rings that sit in PSRAM on the S3.
//      Recomputed exactly every RESUM-th update, so float error can't build up. The 12 preamble pairs stay direct.
//   3. Running sums for the high-pass and variance windows are float, re-summed exactly every 8192 samples (the
//      native code re-sums only the pair sum and keeps the variance sum in double).
//   4. Phase rotations use float rotators, reseeded from an exact angle every block, in place of cos/sin per symbol.
//   5. FFTs are radix-2 float (all SC-FDE sizes are powers of two: 4, 16, 64) with precomputed twiddles, in place of
//      pocketfft, which builds a plan, with allocations, on every call.
//   6. The sample-slip correlator uses only the unique word's nonzero taps (every sps-th), which is the same sum.
//   7. Bit LLRs are float: Gray QPSK and Gray square QAM as constellation::llr's closed forms, other
//      constellations (64-point) its exact log-sum-exp (expf/logf). Native's double general path took about 0.6 s a
//      codeword on the S3, mostly for false triggers whose header read as sc2000-64l.
// The LDPC decode is proto/ldpcf: native's decoder, transcribed so it can stop between layers.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "ldpcf.hpp"
#include "scfde/scfde.hpp"

namespace sff {

using solo::scfde::PacedDecode;
using solo::scfde::Trigger;

// A paced decode: native's PacedDecode state, plus the codeword in its LDPC decode.
struct Job : PacedDecode {
    bool hdr_confident = false;
    int cw = -1;   // codeword whose LDPC decode is running, -1 for none
    int sub = 0;   // its sub-codeword
    std::int64_t cw_ptr = 0;
    std::vector<float> llr;
    bool cw_ok = true;
    std::vector<std::uint8_t> cw_data;
    std::shared_ptr<LdpcPaced> ldpc;  // from the detector's pool, for the job's codewords
    long ldpc_layers = 0;             // LDPC layers this job has run
    std::uint32_t ldpc_job = 0;       // the OffloadWorker's job running ldpc to its end (0: decoding inline)
    float frac = 0.0f;                // decimated only: the burst's fractional timing, in decimated samples
};

class StreamDetectorF {
public:
    StreamDetectorF(std::string_view band_name, double cfo_hz, double cfar_thresh = solo::scfde::CFAR_THRESH);
    ~StreamDetectorF();

    void reset(double cfo_hz);
    std::int64_t mf_samples() const;
    // 8 kHz audio, any block length (the engine's are 80 or 800 samples).
    std::vector<Trigger> feed(std::span<const float> rx_8k);
    Job start_decode(const Trigger& trigger, std::uint32_t crc_mask = 0) const;
    bool step_decode(Job& job) const;  // true if it did work this call
    void set_ldpc_layers(int n);       // LDPC layers per step_decode call (default 1)
    void set_ldpc_phi(Phi phi);        // LDPC phi (default Phi::fast, bit-exact with native)
    // A float LDPC decoder for `s` from the detector's pool (its graph shared with the jobs'), not in use by any job;
    // the engine's chase-combining decodes with it instead of native's double-precision decode_many.
    std::shared_ptr<LdpcPaced> decoder(const solo::codes::Spec& s) const;
    // Trailing high-pass and variance windows in place of native's centred ones: triggers 0.5 s sooner, detection
    // no longer as native's (judged by rates, mac/bench_scfdef). Resets the detector. Default off.
    void set_causal_windows(bool on);
    // Decimate after the matched filter by q (1: as native; 4: sc500 at 2 kHz, sps 5, as sc2000; Neon's Q3.1).
    // Sample positions (triggers, mf_samples, burst_end_sample) are then in decimated samples. Call before feed.
    void set_decimate(int q);
    std::int64_t burst_end_sample(const Trigger& trigger, int n_cw) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stage timers, summed over calls, in the clock's ticks (set now_ticks before use).
struct Prof {
    std::uint64_t mf = 0, comb = 0, cfar = 0;                          // feed: RRC filter; UW MF to variance; CFAR
    std::uint64_t extract = 0, fde = 0, header = 0, demap = 0, ldpc = 0, slip = 0;  // decode
    std::uint64_t ldpc_layers = 0;  // LDPC layers run (a count, not ticks)
    std::uint64_t graph = 0;        // building LDPC graphs (StreamDetectorF construction)
    std::uint64_t ldpc_alloc = 0, ldpc_init = 0;  // a job's LDPC state allocated; a codeword's LDPC started
    // The costliest single calls, with where their time went (ticks; for profiling one tick).
    struct Call {
        std::uint64_t total = 0, extract = 0, fde = 0, header = 0, demap = 0, ldpc = 0, slip = 0, ldpc_alloc = 0,
                      ldpc_init = 0;
    };
    Call worst_start;    // start_decode
    Call worst_step_cw;  // step_decode equalizing the next codeword
    Call worst_step_ldpc;  // step_decode running LDPC layers
};
extern Prof prof;
extern std::uint64_t (*now_ticks)();

}  // namespace sff
