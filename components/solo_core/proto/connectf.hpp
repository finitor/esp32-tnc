// Float32 prototype of Solo's idle CONNECT listener for embedded targets (ESP32-S3 study, not product code).
// Self-contained (std only), so the same file builds on the Mac and under ESP-IDF.
//
// Ports, per grid (c8r50, c16r25): cpm::CoarseTrack (feed/rows), connect::receive_tracked's sync-share search and
// pre-gate, and finish_receive's front end (3-CFO fine sync on tone LLRs, data tone energies, cpm::llrs' bit LLRs).
// The polar decode stays the caller's (codes::decode_many on the Mac; polar::SCLDecoder, float already, on the S3).
//
// One change of method: the tracker's zero-padded 4T-point rfft per symbol and phase becomes direct correlations at
// the 4 nb bins it keeps, over T/4 sub-blocks with an absolute phase reference. A bin's frequency is (i + q/4) R, so
// its phase advances by a 16th root of unity per sub-block: exact, and all four timing phases share the sub-blocks.
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace c1f {

struct GridP {
    const char* name;
    int T, m, bits;           // samples per symbol, tones, bits per tone
    double rate, f0, fs;      // symbol rate, lowest tone, sample rate
    double llr_eps, floor_sigmas;
    std::span<const int> sync;  // 32 sync tones
    int n_data;                 // data symbols (coded bits / bits)
    int extra;                  // bins searched each side (ceil(reach / rate)); the engine's reach is 35 Hz
    double pregate_num;         // pre-gate numerator over nb (1.75 c8r50, 1.65 c16r25)
};
inline constexpr int N_SYNC = 32;

// Coarse rows: for each absolute sub-block index b (sample b * T/4), the row of the symbol starting there:
// 4 * nb shares (q-major), once the symbol is whole.
struct Detection {
    bool pregate = false;
    double share = -1;
    std::int64_t start = 0;  // absolute
    double cfo = 0;
    // filled when pregate passes:
    double fine_score = 0, fine_cfo = 0;
    std::vector<float> bit_llrs;  // n_data * bits, mapping order
    bool reused = false;          // the previous pass's result (same start and CFO, same samples)
};

// Allocator for the tracker's row ring (the largest buffer): malloc by default; PSRAM on the S3.
extern void* (*big_alloc)(std::size_t);
extern void (*big_free)(void*);

class Tracker {
public:
    explicit Tracker(const GridP& g);
    ~Tracker();
    Tracker(const Tracker&) = delete;
    Tracker& operator=(const Tracker&) = delete;
    // x holds stream samples [x0, x0 + x.size()); computes rows for every new whole symbol.
    void feed(std::span<const float> x, std::int64_t x0);
    // Reset streaming state in place without freeing/reallocating ring_.
    void reset();
    // Drop rows starting before sample s.
    void drop_before(std::int64_t s);
    const float* row(std::int64_t b) const;  // nullptr if not held
    int nb() const { return nb_; }
    std::size_t held_rows() const { return n_; }
    std::size_t ring_bytes() const { return cap_ * static_cast<std::size_t>(4 * nb_) * sizeof(float); }
    std::size_t overflows() const { return overflow_; }

    // receive_tracked's cache of the last fine pass (its start and CFO decide it: the samples there are fixed)
    mutable bool has_last = false;
    mutable Detection last;

private:
    const GridP& g_;
    int nb_, SB_;
    // per bin (4 nb): Goertzel coefficient 2 cos w, and A = e^{-i w (SB - 1)}, B = e^{-i w SB}, so that a sub-block's
    // sum_n x[n] e^{-i w n} = A s[SB-1] - B s[SB-2]
    std::vector<float> gc_, Ar_, Ai_, Br_, Bi_;
    std::vector<int> fidx_;          // per bin: 4 i + q (its frequency in R/4 units, absolute)
    std::int64_t next_sb_ = 0;       // next sub-block to correlate
    std::int64_t warm_sb_ = 0;       // first sub-block correlated (rows start 3 after it)
    std::vector<float> part_;        // 4 sub-blocks' partials, ring by sub-block index (re, im interleaved, 4 nb)
    float* ring_ = nullptr;          // cap_ rows of 4 nb shares, by row index mod cap_
    std::size_t cap_ = 0, n_ = 0, overflow_ = 0;
    std::int64_t b0_ = 0;            // row index of the oldest held row
};

// connect::receive_tracked over candidate starts [lo_abs, hi_abs) with the default CFO grid (+-25 Hz, R/4 steps).
// x: the stream from sample x0 (needed for the fine stage only).
Detection receive_tracked(const GridP& g, const Tracker& tr, std::span<const float> x, std::int64_t x0,
                          std::int64_t lo_abs, std::int64_t hi_abs);

// receive_tracked resumable: the constructor runs the sync search (over the tracker's rows: they must be held now);
// then step() runs the fine stage a part at a time (each of the 3 CFO passes, then the data symbols' bit LLRs), the
// same arithmetic in the same order, with the same stream x (it may have grown, never moved). receive_tracked runs
// one to completion; the station loop steps one a tick (the whole fine stage in one call made 82 ms ticks on the S3).
class ReceiveScan {
public:
    ReceiveScan(const GridP& g, const Tracker& tr, std::span<const float> x, std::int64_t x0, std::int64_t lo_abs,
                std::int64_t hi_abs);
    bool step(std::span<const float> x);  // true once done
    bool done() const { return done_; }
    const Detection& result() const { return out_; }

private:
    const GridP* g_;
    const Tracker* tr_;
    std::int64_t x0_, total_ = 0, rel_ = 0;
    Detection out_;
    bool done_ = false;
    int pass_ = 0;
    double best_fine_ = -std::numeric_limits<double>::infinity(), best_cfo_ = 0;
    std::vector<float> E_, scratch_;
};

// Stage timers in the clock's ticks (set now_ticks before use).
struct Prof {
    std::uint64_t feed = 0, search = 0, fine = 0;
    std::uint64_t f_kernel = 0, f_corr = 0, f_llr = 0, f_bits = 0;  // parts of fine
};
extern Prof prof;
extern std::uint64_t (*now_ticks)();

}  // namespace c1f
