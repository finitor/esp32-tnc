// Float32 port of the CPM data receiver's primitives for embedded targets (ESP32-S3 study, not product code).
//
// Step 1: cpm::energies and cpm::bins (native/core/cpm/cpm.cpp at b1a25ab): each symbol row mixed to baseband and
// its first nb bins of a T-point DFT. Different arithmetic (the port's rule: same strategy, not bit-exact):
//   1. float32 mixing with a rotator reseeded per row from a double one (native: double rotator, per row reseed by
//      cos/sin; its FFT is float already);
//   2. the T-point DFT as 5 interleaved power-of-two FFTs (T = 5 x 2^a: 160 for c8r50, 320 for c16r25) combined for
//      the nb bins wanted only, in place of pocketfft's full transform.
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cpm/cpm.hpp"

namespace sff {

using cf = std::complex<float>;

// A (rows x cols) row-major float matrix, as Mat<double> is for native.
template <typename T>
struct Grid2 {
    std::size_t rows = 0, cols = 0;
    std::vector<T> data;
    Grid2() = default;
    Grid2(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c) {}
    T* operator[](std::size_t r) { return data.data() + r * cols; }
    const T* operator[](std::size_t r) const { return data.data() + r * cols; }
};

// cpm::energies: n_sym rows from `start`, |bins 0 .. m + 2 extra - 1|^2, the lowest `extra` bins below f0.
Grid2<float> energies_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t start, int n_sym,
                        double cfo, int extra = 0);
// cpm::bins: the complex bins 0 .. m - 1.
Grid2<cf> bins_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t start, int n_sym, double cfo);

// Step 2: cpm's tone_gain (the square law's scale, or per-tone gains and offsets where tones have floors of their
// own), its statistics in double over float energies.
struct ToneGainF {
    float scale = 0.0f;
    std::vector<float> gain, off;
    bool flat() const { return gain.empty(); }
    float at(float e, int k) const { return flat() ? e * scale : e * gain[static_cast<std::size_t>(k)] - off[static_cast<std::size_t>(k)]; }
};
ToneGainF tone_gain_f(const Grid2<float>& E);
// cpm.cpp's median_rest and tone_floors (their statistics in double), for the lock search (cpmfind).
double median_rest_f(const Grid2<float>& E);
std::vector<double> tone_floors_f(const Grid2<float>& E, double n0);

// cpm::refine, paced: the same two stages of a 5 x 5 grid of placements (timing steps T/16 then T/64, CFO steps
// R/16 then R/64), each placement's likelihood over the burst's first refine_symbols rows (known sync and header
// tones scored on their tone, the rest log-summed over tones), the first best kept as native's. Each placement is
// energies at its own start and CFO (native mixes once per stage and rotates; the same values in exact arithmetic),
// so no stage-sized buffers; rows are scored a budget at a time. x must hold the window (native's Stream waits for
// refine_need_ samples), and must not move between steps.
struct RefineDecim;
// RefineF scores placements on the burst decimated to 1,600 (c16r25) or 4,000 (c8r50) samples a second, mixed to
// baseband once (Neon's Q1.1, local-evidence/esp32-consult); false: at 8 kHz, as native. For benches' A/B.
inline bool refine_decimate = true;
// RefineF's search (Neon's Q1.3 and Q1.4, checked natively on fsk16r25 across fading, CFO and QRM cells with no CW
// lost, local-evidence/esp32-consult/2026-11-28-neon-q1-refine-sweep.md): a separable stage (the timing line, then
// the CFO line at its best, then the four diagonals: 13 placements, not 25), and stage 0 on every third row plus the
// known rows across the whole span. false: native's full grid, every row.
inline bool refine_separable = true;
// The stride is off: in the engine's sessions (mac/bench_engine 5 0) it lost every CPM burst the port received, though
// bench_cpmf and Neon's sweep passed it (2026-11-28; open, local-evidence/esp32-consult).
inline bool refine_stride = false;

class RefineF {
public:
    RefineF(const solo::cpm::Grid& g, const solo::cpm::Spec& spec, int n_data, bool dup, std::int64_t s0, double cfo);
    // Scores up to max_rows rows of placements; true once done (then result()).
    bool step(std::span<const float> x, int max_rows);
    bool done() const { return done_; }
    std::pair<std::int64_t, double> result() const { return {bs_, bc_}; }
    // Samples x must hold, from 0 (as native Stream's refine_need_).
    std::int64_t need() const { return need_; }

private:
    void begin_stage();
    const solo::cpm::Grid& g_;
    int n_ = 0;
    std::vector<int> known_;
    ToneGainF tg_;
    bool have_tg_ = false;
    Grid2<float> E0_;  // the lock placement's energies, filled a budget of rows a step
    int e0_rows_ = 0;
    std::int64_t s0_ = 0, bs_ = 0, need_ = 0;
    double cfo0_ = 0, bc_ = 0, bv_ = 0;
    int stage_ = 0;
    std::vector<int> rows_all_, rows_s0_;  // a stage's rows: all; stage 0's when strided
    std::size_t rpos_ = 0;                 // the next row, in the stage's row list
    std::vector<std::pair<int, int>> order_;  // the stage's placements (i, j), in scoring order
    std::size_t oi_ = 0;
    int phase_ = 0, best_i_ = 2;
    bool ev_[5][5] = {};
    bool extend_order();
    std::int64_t st_ = 0, s_ = 0;
    double sf_ = 0, f_ = 0, acc_ = 0;
    double v_[5][5] = {};
    bool centre_known_ = false, done_ = false;
    std::shared_ptr<RefineDecim> dec_;  // set when refine_decimate and the grid allows it
    // rows' energies [r0, r1) at full-rate start `start` (row r0) and CFO cfo, into E (rows r1 - r0)
    Grid2<float> rows_energies(std::span<const float> x, std::int64_t start, int rows, double cfo);
};

// Step 3: a lock's burst received as it arrives (native cpm::Stream with a paced refine, then receive_refined):
// RefineF first; once it is done, the burst's rows' energies and complex bins as their samples arrive, a budget
// of rows per call; at finish, the soft values: symbol log-likelihoods for the data slots (symbol_ll), and the
// control slots on the coherent metric (dd_soft of dd_metric with no posteriors), coh_ctl's default. x is the
// receiver's buffer from sample 0 of the lock's coordinates; it may grow between calls, never move.
struct ReceivedF {
    const solo::cpm::Spec* spec = nullptr;
    int n_cw = 0, n_ctl_slots = 0;
    bool dup = false;
    std::vector<std::vector<float>> soft;  // per slot, mapping order (as native Received::soft)
    Grid2<float> E;                        // the data rows' tone energies (measure's input)
    double cfo = 0;
    std::int64_t start = 0, refined_start = 0;
    double refined_cfo = 0;
};

class ReceiveF {
public:
    ReceiveF(const solo::cpm::Grid& g, const solo::cpm::Lock& lock);
    // Up to max_rows rows of work (refine's or the burst's); true once everything finish needs is in.
    bool step(std::span<const float> x, int max_rows);
    // The burst's soft values; step() must have returned true.
    ReceivedF finish() const;
    // finish() in parts: the head (counts, energies), then each slot's soft values, k = 0, 1, ... in order (the
    // control slot's coherent metric is the costly one: 162 ms finishes on the S3 at b2d1344).
    ReceivedF finish_head() const;
    void finish_slot(ReceivedF& r, int k) const;
    std::int64_t end() const { return lock_.end; }

private:
    const solo::cpm::Grid& g_;
    solo::cpm::Lock lock_;
    RefineF refine_;
    int n_rows_ = 0, next_row_ = 0;
    std::pair<std::int64_t, double> at_{};
    Grid2<float> E_;  // all n_rows_ rows
    Grid2<cf> Z_;
};

// Step 5: cpm::measure on a burst's data-row energies (ReceivedF::E): per-symbol SNR, the Es/N0 estimate (a carrier's
// tones scaled to the quietest quarter's floor) and the Doppler spread, statistics in double.
struct MeasureF {
    double snr_est = 0, spread_est = 0, frames = 0;
    std::vector<double> snr;
};
MeasureF measure_f(const solo::cpm::Grid& g, const Grid2<float>& E, int n_sym);

// Not paced: RefineF run to its end (mac parity).
std::pair<std::int64_t, double> refine_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t s0, double cfo,
                                         const solo::cpm::Spec& spec, int n_data, bool dup);

}  // namespace sff
