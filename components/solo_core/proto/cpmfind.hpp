// Float32 port of the CPM data receiver's lock search (ESP32-S3 study, not product code), step 4 of the CPM receive
// port: cpm::find as the engine calls it (front sync rows, reach 35 Hz, the default floors, with a CoarseTrack, wait
// candidates on), its header reads (read_header; lock_header's coherent second chance, coh_read_header) and
// late_lock. Transcribed from native/core/cpm/cpm.cpp at b1a25ab.
//
// Different from native: the coarse stage reads proto/connectf's Tracker (the CONNECT listener's, one per grid,
// the same rows in the same layout: per symbol at T/4 steps, 4 nb shares, q-major) rather than cpm::CoarseTrack; the
// fine stage and the header reads use proto/cpmf's float energies and bins; float tone metrics; no memo of
// repeated fine searches and header reads (native's CoarseTrack keeps them; results unchanged either way).
#pragma once

#include <cstdint>
#include <complex>
#include <optional>
#include <vector>
#include <span>

#include "connectf.hpp"
#include "cpm/cpm.hpp"
#include "cpmf.hpp"

namespace sff {

// cpm::detect (front sync rows) on the tracker's rows over x's samples [a, b) (x from stream sample x0), then the
// fine timing / CFO stage. Start relative to x. With keep = [lo, hi), the fine stage is skipped (the coarse
// detection returned) when its start can't land in [lo, hi): the fine stage moves it by T/8 at most, and find_f drops
// a start outside its range, so its results don't change (the station loop's search ran the fine stage on most
// calls in noise for a start it then dropped: 2026-11-28).
solo::cpm::Detection detect_f(const solo::cpm::Grid& g, const c1f::Tracker& tr, std::span<const float> x,
                                std::int64_t x0, std::int64_t a, std::int64_t b, double floor,
                                std::optional<std::pair<std::int64_t, std::int64_t>> keep = std::nullopt);

solo::cpm::Header read_header_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t s0, double cfo,
                                  int copies);
solo::cpm::Header coh_read_header_f(const solo::cpm::Grid& g, std::span<const float> x, std::int64_t s0,
                                      double cfo, int copies);

// cpm::find(g, x, nullopt, 35.0, true, lo, hi, wait, &track, x0) as the engine calls it; positions relative to x.
std::optional<solo::cpm::Lock> find_f(const solo::cpm::Grid& g, const c1f::Tracker& tr, std::span<const float> x,
                                        std::int64_t x0, std::int64_t lo, std::int64_t hi, bool wait);
// cpm::late_lock: a waiting candidate's lock from both header copies.
std::optional<solo::cpm::Lock> late_lock_f(const solo::cpm::Grid& g, std::span<const float> x,
                                             const solo::cpm::Lock& cand);

struct HeaderCand;
// The coarse detection's per-(q, phase) bests, filled a timing phase at a time.
struct CoarseAcc {
    struct PhaseBest { bool any = false; double s = -1.0; int dk = 0; std::int64_t j = 0, first = 0; };
    PhaseBest res[4][4];
};
// read_header_f (coherent = false) or coh_read_header_f, resumable: step() first takes the header span's energies
// (or complex bins) up to max_rows rows a step, then the whole-header part (tone LLRs; or the powers and n0) in a
// step of its own, then up to max_cands header words a step, in the reads' order. The same arithmetic, but the rows
// in chunks (each chunk's row rotator starts afresh: the last bits).
class HeaderReadF {
public:
    HeaderReadF(const solo::cpm::Grid& g, std::int64_t s0, double cfo, int copies, bool coherent);
    bool step(std::span<const float> x, int max_rows, int max_cands);
    const solo::cpm::Header& result() const { return best_; }

private:
    void score(double score, const HeaderCand& c, double front);
    const solo::cpm::Grid* g_;
    std::int64_t s0_;
    double cfo_;
    int copies_, span_ = 0, rows_ = 0;
    bool coh_, prepared_ = false, done_ = false;
    std::size_t k_ = 0;
    solo::cpm::Header best_{};
    double front_ = 0.0, n0_ = 0.0;
    Grid2<float> E_, L_, E_all_, Ea_, Eb_;
    Grid2<std::complex<float>> Z_, Za_, Zb_;
    std::vector<double> nba_, nbb_;
    std::vector<int> ra_, ta_, rb_, tbv_, cached_ra_, cached_rb_;
};

// detect_f's fine stage, resumable: step() evaluates up to max_points timing x CFO points (up to 24 in all, each a
// row DFT of every front sync row), in detect_f's order; result() once done.
class FineF {
public:
    FineF(const solo::cpm::Grid& g, const solo::cpm::Detection& coarse);
    bool step(std::span<const float> x, int max_points);
    const solo::cpm::Detection& result() const { return best_; }

private:
    const solo::cpm::Grid* g_;
    solo::cpm::Detection best_;
    std::vector<std::int64_t> dts_;
    int ndt_ = 0;
    std::vector<char> evaled_;
    std::vector<std::pair<int, int>> queue_;  // (CFO index, timing index)
    std::size_t next_ = 0;
    bool second_ = false, done_ = false, first_pt_ = true;
    double top_ = 0, c_best_ = 0;
    std::int64_t s_best_ = 0;
    int best_qi_ = 2, best_di_ = 0;
};

// find_f and late_lock_f as resumable stages, one a step(): the detection's coarse and fine stages, the header's incoherent
// read, its coherent read when the pre-gate passes; after a one-copy read that fails with both copies in, the same
// two reads of both (late_lock). find_f and late_lock_f run one to completion; the station loop steps one a tick, so
// a search's header reads don't land in one tick (332 ms on the S3, 2026-11-28). The same x each step, or the same
// stream grown: a stage reads only samples the previous checks found present.
class FindF {
public:
    FindF(const solo::cpm::Grid& g, const c1f::Tracker& tr, std::int64_t x0, std::int64_t lo, std::int64_t hi, bool wait);
    FindF(const solo::cpm::Grid& g, const solo::cpm::Lock& cand);  // late_lock of a waiting candidate
    void set_fine_points(int n) { fine_points_ = n; }  // fine-stage points a step (default: all at once)
    void set_read_budget(int rows, int cands) { read_rows_ = rows, read_cands_ = cands; }  // header reads, a step
    bool step(std::span<const float> x);  // true once done
    bool done() const { return done_; }
    int stage() const { return static_cast<int>(stage_); }  // the next step's: 0 detect (coarse), 1 read, 2 coherent
                                                            // read, 3 detect's fine stage
    const std::optional<solo::cpm::Lock>& result() const { return out_; }

private:
    enum class Stage { detect, read, coherent, fine };
    void check_detection(std::int64_t len);
    void fail_read(std::int64_t len);
    void locked(const solo::cpm::Header& h);
    const solo::cpm::Grid* g_;
    const c1f::Tracker* tr_ = nullptr;
    std::int64_t x0_ = 0, lo_ = 0, hi_ = 0;
    bool wait_ = false;
    Stage stage_ = Stage::detect;
    int copies_ = 1;
    solo::cpm::Detection d_{};
    solo::cpm::Header h_{};
    solo::cpm::Lock cand_{};
    std::optional<solo::cpm::Lock> out_;
    bool done_ = false;
    std::optional<FineF> fine_;
    int fine_points_ = 1 << 20;
    std::optional<HeaderReadF> read_;
    CoarseAcc coarse_;
    int coarse_ph_ = 0;
    std::int64_t ca_ = 0, cb_ = 0;
    int read_rows_ = 1 << 20, read_cands_ = 1 << 20;
};

// The connectf grid parameters for a CPM data grid (the tracker needs T, m, rate, f0 and the 35 Hz reach).
c1f::GridP tracker_grid(const solo::cpm::Grid& g);

}  // namespace sff
