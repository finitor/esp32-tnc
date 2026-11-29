// A 500 Hz station's DSP a tick at a time; see station.hpp.
#include "station.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "cpm/cpm.hpp"
#include "scfdef_loop.hpp"
#include "tier1/tier1.hpp"
#include "txcond.hpp"
#include "txgen.hpp"

namespace sff {

namespace cpm = solo::cpm;
namespace dc = solo::codes;

namespace {
constexpr std::uint32_t SESSION_MASK = 0x5A5A;     // the SC-FDE bench's CRC mask (scfdef vectors)
// Cadences in 10 ms ticks, from the engine (engine.cpp at b1a25ab, SoloEngine's step):
constexpr int CONNECT_EVERY = 25;          // LISTEN: a grid's CONNECT scan every 250 ms, alternating (bench_listen)
constexpr int CONNECT_EVERY_SESSION = 200; // CONNECTED_IDLE: a CONNECT scan every 2.0 s (after the first peer data)
constexpr int TIER1_EVERY = 75;            // CONNECTED_IDLE: the DISC / keepalive scan every 0.75 s, skipped while
                                           // a burst is being received (the engine's !channel_busy())
constexpr std::int64_t PAUSE_KEEP = 8000;  // samples: what a paused scan still covers before now (1 s)
constexpr std::int64_t TIER1_WINDOW = 6000;
constexpr std::int64_t TIER1_CATCHUP = 4;  // windows a deferred tier-1 scan may cover  // candidate starts searched a scan (+-0.375 s)
constexpr std::int64_t CPM_SEARCH_CAP = 24000;  // try_rx_bcast_cpm's cap a search (3 s)
constexpr int CPM_BCAST_EVERY = 75;        // IDLE / LISTEN: try_rx_bcast_cpm every 0.75 s, one grid a call
constexpr int CPM_DATA_EVERY = 50;         // CONNECTED_IDLE: try_rx_data on the 0.5 s tick (here one grid a call)
constexpr std::size_t TX_CHUNK = 4000 + 2 * 512;   // the engine's TX conditioning chunk with its overlap
// Debug logs on the Mac only (STATION_LOCK_DEBUG, STATION_T1_DEBUG); never on the S3's tick.
inline bool debug_env(const char* name) {
#ifdef ESP_PLATFORM
    (void)name;
    return false;
#else
    return std::getenv(name) != nullptr;
#endif
}
const std::array<std::uint32_t, 4> TIER1_KEYS = {0x1234u, 0x11234u, 0x21234u, 0x31234u};
}  // namespace

struct Station::Impl {
    StationBudget b;
    ext_vector<float> x;  // the stream from sample 0 (PSRAM on the S3)
    int ticks = 0;

    // SC-FDE
    StreamDetectorF sc{"sc500", 0.0};
    std::vector<Trigger> pend;
    std::vector<Job> jobs;
    std::int64_t active_end = 0;
    std::vector<std::int64_t> noted;

    // the two CPM grids: tracker, CONNECT listener, CPM data search
    struct Grid {
        const cpm::Grid* g;
        c1f::GridP gp;
        std::unique_ptr<c1f::Tracker> tr;
        std::int64_t conn_scan = 0, cpm_scan = 0;
        bool conn_due = false, find_due = false;  // a CONNECT scan / CPM search is due (its cadence came round)
        std::optional<cpm::Lock> lock;
        std::optional<FindF> find;  // a search or late lock in progress
        std::optional<c1f::ReceiveScan> conn;  // a CONNECT scan's fine stage in progress
        std::optional<c1f::Detection> conn_dec;  // a pre-gated CONNECT waiting for its polar decode
        std::unique_ptr<ReceiveF> rx;
    };
    std::array<Grid, 2> grids;
    struct CpmDecode {
        ReceivedF r;
        const cpm::Grid* g = nullptr;
        int next = 0;
        std::unique_ptr<GfPaced> gf;
        bool tail_done = false;
        std::unique_ptr<ReceiveF> rx;  // until every slot's soft values are in
        int slots = 0;
    };
    std::optional<CpmDecode> cpm_dec;
    std::map<const dc::Spec*, std::unique_ptr<GfGraph>> gf_graphs;

    t1f::GridC16 g16;
    std::optional<t1f::Scan> t1;
    bool t1_due = false;
    std::int64_t t1_hi_ = 0;  // the last tier-1 window's end: the next starts there (at most TIER1_WINDOW back)
    static constexpr int N_JOBS = 5;  // CONNECT x 2 grids, CPM search x 2 grids, tier-1
    int bg_next_ = 0;


    StationProfile profile;

    // The engine's update_channel_busy: an SC-FDE trigger pending or decoding, or a confirmed CPM lock.
    bool channel_busy() const {
        if (!jobs.empty() || !pend.empty()) return true;
        for (const auto& G : grids)
            if (G.lock && !G.lock->wait) return true;
        return false;
    }

    explicit Impl(const StationBudget& bb, StationProfile p) : b(bb), profile(p) {
        tx_reserve(TX_CHUNK);  // first, while internal RAM is whole (112 KB on the S3)
        if (b.reserve_samples) x.reserve(b.reserve_samples);
        sc.set_ldpc_layers(b.scfde_layers);
        sc.set_ldpc_phi(Phi::table);
        sc.set_causal_windows(true);
        const char* names[2] = {"c8r50", "c16r25"};
        for (int i = 0; i < 2; ++i) {
            grids[static_cast<std::size_t>(i)].g = cpm::grid(names[i]);
            grids[static_cast<std::size_t>(i)].gp = tracker_grid(*grids[static_cast<std::size_t>(i)].g);
            grids[static_cast<std::size_t>(i)].tr = std::make_unique<c1f::Tracker>(grids[static_cast<std::size_t>(i)].gp);
        }
        const auto& gt = *cpm::grid(solo::tier1::GRID_NAME);
        g16 = {gt.f0, gt.rate, static_cast<double>(solo::config::FS), solo::tables::CPM.llr_eps, cpm::FLOOR_SIGMAS};
        for (const auto& s : solo::tables::CPM_SPECS) {  // the CPM data codes' graphs, built here, not in a tick
            const auto& cs = dc::spec(s);
            if (cs.gf) gf_graphs[&cs] = std::make_unique<GfGraph>(cs);
        }
    }

    void scfde_note(const Job& j) {  // the engine's scfde_active_end_, with the port's strong-header rule
        const bool hdr = j.res.spec && j.res.header_score > 0.0 && j.res.header_corr >= 0.5 &&
                         j.res.header_margin / j.res.header_score >= 0.5;
        if (!hdr && (!j.res.spec || j.res.crc_ok.empty() || !j.res.crc_ok[0])) return;
        if (std::find(noted.begin(), noted.end(), j.trigger.start) != noted.end()) return;
        noted.push_back(j.trigger.start);
        active_end = std::max<std::int64_t>(active_end, sc.burst_end_sample(j.trigger, j.res.n_cw) - 1200);
        std::erase_if(pend, [&](const Trigger& t) { return t.start < active_end; });
    }

    void scfde_finish(const Job& j, StationStats& st) {
        for (std::size_t k = 0; k < j.res.crc_ok.size(); ++k)
            if (j.res.crc_ok[k]) ++st.scfde_cw_ok, st.payload_hashes.push_back(fnv(j.res.payloads[k]));
    }

    void scfde_decode_tick(StationStats& st) {
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const bool worked = sc.step_decode(jobs[j]);
            scfde_note(jobs[j]);
            if (jobs[j].done) {
                scfde_finish(jobs[j], st);
                jobs.erase(jobs.begin() + static_cast<std::ptrdiff_t>(j));
                if (!worked) {
                    --j;
                    continue;
                }
            }
            if (worked) break;
        }
        for (std::size_t j = 0; j < pend.size(); ++j) {
            if (sc.mf_samples() < sc.burst_end_sample(pend[j], 1)) continue;
            auto job = sc.start_decode(pend[j], SESSION_MASK);
            pend.erase(pend.begin() + static_cast<std::ptrdiff_t>(j));
            scfde_note(job);
            if (job.done) scfde_finish(job, st);
            else jobs.push_back(std::move(job));
            break;
        }
    }

    void cpm_decode_tick(StationStats& st) {
        auto& d = *cpm_dec;
        if (d.rx) {  // a slot's soft values a tick
            const auto t0 = now_ticks();
            d.rx->finish_slot(d.r, d.slots++);
            if (d.slots == d.r.n_cw) d.rx.reset();
            st.rx_finish.add(now_ticks() - t0);
            return;
        }
        const int n_data = d.r.n_cw - d.r.n_ctl_slots;
        if (d.next < n_data) {
            if (!d.gf) {
                const auto& cs = dc::spec(*d.r.spec);
                const auto t0 = now_ticks();
                d.gf = std::make_unique<GfPaced>(*gf_graphs.at(&cs));
                d.gf->start(d.r.soft[static_cast<std::size_t>(d.r.n_ctl_slots + d.next)], 0, d.next + 1);
                st.gf_start.add(now_ticks() - t0);
            }
            const auto t0 = now_ticks();
            const bool fin = d.gf->step(b.gf_edges);
            st.gf_step.add(now_ticks() - t0);
            if (!fin) return;
            if (d.gf->ok()) ++st.cpm_cw_ok, st.payload_hashes.push_back(fnv(d.gf->payload()));
            d.gf.reset();
            ++d.next;
            return;
        }
        // the control word (polar) and measure, as step_pending_cpm_decode finishes
        const auto& c_ctl = dc::spec(cpm::ctl(*d.g));
        const auto& csv = d.r.soft[0];
        solo::Mat<float> cmf(1, csv.size());
        std::copy(csv.begin(), csv.end(), cmf[0]);
        const std::array<int, 1> cidx = {0};
        auto t0 = now_ticks();
        (void)dc::decode_many(c_ctl, cmf, {}, cidx);
        st.ctl_decode.add(now_ticks() - t0);
        t0 = now_ticks();
        (void)measure_f(*d.g, d.r.E, static_cast<int>(d.r.E.rows));
        st.measure.add(now_ticks() - t0);
        cpm_dec.reset();
    }

    void tick(std::span<const float> blk, StationStats& st) {
        const auto t_tick = now_ticks();
        const auto before = work_totals(st);
        x.insert(x.end(), blk.begin(), blk.end());
        const std::int64_t end = static_cast<std::int64_t>(x.size());
        const std::span<const float> xs(x.data(), x.size());
        ++ticks;

        auto t0 = now_ticks();  // SC-FDE detection
        for (const auto& t : sc.feed(blk))
            if (t.start >= active_end) pend.push_back(t);
        st.scfde_feed.add(now_ticks() - t0);

        t0 = now_ticks();  // the trackers
        for (auto& G : grids) G.tr->feed(xs, 0);
        st.tracker.add(now_ticks() - t0);

        // Background work (Neon's Q2, local-evidence/esp32-consult): the CONNECT listener, the CPM search and late
        // locks, and the tier-1 scan. Their cadences only mark work due; one unit of one of them runs a tick, round-
        // robin, so they never stack in one tick or one second (they had: 74% CPM search + 28% tier-1 in one second
        // of noise on the S3). While the channel is busy (the engine's rule: an SC-FDE trigger pending or decoding,
        // or a confirmed CPM lock), no new CONNECT scan or CPM search starts: on one half-duplex channel a CONNECT or a
        // second burst sent then collides with the one being received. Their scan points move up to within
        // PAUSE_KEEP of now, so the first scan afterwards still covers the burst's last second.
        const bool busy = channel_busy();
        const int conn_every = profile == StationProfile::session ? CONNECT_EVERY_SESSION : CONNECT_EVERY;
        const int n_conn = profile == StationProfile::session ? 2 : 1;  // LISTEN alternates grids; a session takes both
        if (ticks % conn_every == 0)
            for (int ci = 0; ci < n_conn; ++ci) grids[static_cast<std::size_t>(((ticks / conn_every) + ci) & 1)].conn_due = true;
        const int cpm_every = profile == StationProfile::session ? CPM_DATA_EVERY : CPM_BCAST_EVERY;
        if (ticks % cpm_every == 0) grids[static_cast<std::size_t>((ticks / cpm_every) & 1)].find_due = true;
        const bool t1_on = profile == StationProfile::all || (profile == StationProfile::session && !busy);
        if (debug_env("STATION_T1_DEBUG") && profile == StationProfile::session && ticks % TIER1_EVERY == 0)
            std::fprintf(stderr, "t1 %d %s pend %zu jobs %zu\n", ticks, t1_on ? "scan" : "skip", pend.size(), jobs.size());
        if (t1_on && ticks % TIER1_EVERY == 0) t1_due = true;
        if (busy)
            for (auto& G : grids) {
                const std::int64_t T = G.gp.T, total = static_cast<std::int64_t>(c1f::N_SYNC + G.gp.n_data) * T;
                G.conn_scan = std::max(G.conn_scan, end - total + 1 - PAUSE_KEEP);
                if (!G.lock) G.cpm_scan = std::max(G.cpm_scan, end - cpm::hdr_span(*G.g, 1) - PAUSE_KEEP);
                G.conn_due = false;
                if (!G.lock) G.find_due = false;
            }

        // the jobs, in round-robin order: CONNECT on each grid, the CPM search or late lock on each grid, tier-1
        auto conn_ready = [&](Grid& G) { return G.conn_dec || G.conn || (G.conn_due && !busy); };
        auto find_ready = [&](Grid& G) {
            return G.find || (G.find_due && !busy && !G.lock) || (G.lock && G.lock->wait && end >= G.lock->header_end);
        };
        auto t1_ready = [&] { return t1 || (t1_due && !busy); };
        int job = -1;
        // over the budget for the last second (the 99 ticks before this one, and this one so far): no background unit
        const double so_far = static_cast<double>(win_total_ - win_tick_[static_cast<std::size_t>((ticks + 0) % 100)] +
                                                  (now_ticks() - t_tick));
        const bool bg_room = so_far < b.bg_load * b.ticks_per_second;
        if (!bg_room) ++st.bg_skipped;
        for (int k = 0; k < N_JOBS && job < 0 && bg_room; ++k) {
            const int c = (bg_next_ + k) % N_JOBS;
            const bool ready = c < 2 ? conn_ready(grids[static_cast<std::size_t>(c)])
                               : c < 4 ? find_ready(grids[static_cast<std::size_t>(c - 2)]) : t1_ready();
            if (ready) job = c;
        }
        if (job >= 0) bg_next_ = (job + 1) % N_JOBS;

        t0 = now_ticks();
        if (job == 0 || job == 1) {  // CONNECT: the polar decode, a fine-stage part, or a new scan's search
            auto& G = grids[static_cast<std::size_t>(job)];
            if (G.conn_dec) {
                const auto tdc = now_ticks();
                const auto& d = *G.conn_dec;
                solo::Mat<float> soft(1, d.bit_llrs.size());
                std::copy(d.bit_llrs.begin(), d.bit_llrs.end(), soft[0]);
                const auto dec = dc::decode_many(connect_code_spec(*G.g), soft);
                if (!dec.empty() && dec[0].ok) ++st.connects, st.payload_hashes.push_back(fnv(dec[0].data));
                G.conn_dec.reset();
                st.conn_decode.add(now_ticks() - tdc);
            } else if (G.conn) {
                const auto tsc = now_ticks();
                const bool fin = G.conn->step(xs);
                st.conn_scan.add(now_ticks() - tsc);
                if (fin) {
                    if (G.conn->result().pregate) G.conn_dec = G.conn->result();
                    G.conn.reset();
                }
            } else {
                G.conn_due = false;
                const std::int64_t T = G.gp.T, total = static_cast<std::int64_t>(c1f::N_SYNC + G.gp.n_data) * T, hi = end - total + 1;
                if (hi > G.conn_scan) {
                    const std::int64_t lo = std::max<std::int64_t>(0, G.conn_scan - T);
                    G.conn_scan = hi;
                    const auto tsc = now_ticks();
                    G.conn.emplace(G.gp, *G.tr, xs, 0, lo, hi);
                    st.conn_scan.add(now_ticks() - tsc);
                    if (G.conn->done()) {
                        if (G.conn->result().pregate) G.conn_dec = G.conn->result();
                        G.conn.reset();
                    }
                }
            }
        }
        st.connect.add(now_ticks() - t0);

        t0 = now_ticks();
        if (job == 2 || job == 3) {  // the CPM search or a late lock: a FindF stage
            auto& H = grids[static_cast<std::size_t>(job - 2)];
            if (!H.find && H.lock && H.lock->wait && end >= H.lock->header_end) {
                H.find.emplace(*H.g, *H.lock);
                H.find->set_read_budget(b.read_rows, b.read_cands);
            } else if (!H.find) {
                H.find_due = false;
                const std::int64_t hi = std::min(end - cpm::hdr_span(*H.g, 1), H.cpm_scan + CPM_SEARCH_CAP);
                if (hi > H.cpm_scan) {
                    H.find.emplace(*H.g, *H.tr, 0, H.cpm_scan, hi, true);
                    H.find->set_fine_points(b.fine_points);
                    H.find->set_read_budget(b.read_rows, b.read_cands);
                    H.cpm_scan = hi;
                }
            }
            if (H.find) {
                const int stage = H.find->stage();
                const auto tf = now_ticks();
                const bool fin = H.find->step(xs);
                st.find_call.add(now_ticks() - tf);
                st.find_stage[stage].add(now_ticks() - tf);
                if (fin) {
                    H.lock = H.find->result(), H.find.reset();
                    if (H.lock && debug_env("STATION_LOCK_DEBUG"))
                        std::fprintf(stderr, "lock %s %s tick %d start %.2f s end %.2f s n_data %d wait %d\n", profile_name(profile),
                                     H.g->name.data(), ticks, H.lock->start / 8000.0, H.lock->end / 8000.0, H.lock->n_data,
                                     H.lock->wait ? 1 : 0);
                }
            }
        }
        st.cpm_find.add(now_ticks() - t0);

        t0 = now_ticks();  // locked bursts' receive
        for (auto& G : grids) {
            if (!G.lock || G.lock->wait || G.find) continue;
            if (!G.rx) G.rx = std::make_unique<ReceiveF>(*G.g, *G.lock);
            const auto ts = now_ticks();
            const bool rx_done = G.rx->step(xs, b.cpm_rows);
            st.rx_step.add(now_ticks() - ts);
            if (rx_done && !cpm_dec) {
                CpmDecode dd;
                const auto tf = now_ticks();
                dd.r = G.rx->finish_head();
                st.rx_finish.add(now_ticks() - tf);
                dd.rx = std::move(G.rx);  // its slots' soft values, one a tick, before the decodes
                dd.g = G.g;
                ++st.cpm_locks;
                G.cpm_scan = std::max(G.cpm_scan, G.lock->end - static_cast<std::int64_t>(G.g->T));
                if (debug_env("STATION_LOCK_DEBUG"))
                    std::fprintf(stderr, "release %s %s tick %d\n", profile_name(profile), G.g->name.data(), ticks);
                G.lock.reset();
                G.rx.reset();
                if (dd.r.n_cw - dd.r.n_ctl_slots > 0) cpm_dec = std::move(dd);
            }
        }
        st.cpm_rx.add(now_ticks() - t0);
        if (debug_env("STATION_RX_DEBUG") && profile == StationProfile::all)
            std::fprintf(stderr, "rx %d %llu\n", ticks, static_cast<unsigned long long>(now_ticks() - t0));

        t0 = now_ticks();  // decodes: CPM's pending one, then SC-FDE's
        if (cpm_dec) cpm_decode_tick(st);
        st.cpm_decode.add(now_ticks() - t0);
        t0 = now_ticks();
        scfde_decode_tick(st);
        st.scfde_decode.add(now_ticks() - t0);

        t0 = now_ticks();  // the tier-1 DISC scan: a unit when it's the background job; windows contiguous
        if (job == 4) {
            if (!t1) {
                t1_due = false;
                const std::int64_t L = static_cast<std::int64_t>(t1f::L) * t1f::T;
                // from the last scan's end, so a scan the load deferred leaves no gap (up to TIER1_CATCHUP windows
                // back: a station starved for longer accepts the gap; b5fe3d3's all profile missed a reply that way)
                const std::int64_t hi = end - L;
                const std::int64_t lo = t1_hi_ > 0 ? std::max(t1_hi_, hi - TIER1_CATCHUP * TIER1_WINDOW) : hi - TIER1_WINDOW;
                if (lo >= 0 && hi > lo) t1.emplace(g16, lo, hi, 0.0, TIER1_KEYS, t1f::THRESH_1E6), t1_hi_ = hi;
            }
            if (t1 && t1->step(xs, b.tier1_units)) {
                if (t1->result()) ++st.tier1_hits;
                t1.reset();
            }
        }
        st.tier1.add(now_ticks() - t0);

        const auto dt = now_ticks() - t_tick;
        st.tick.add(dt);
        st.per_tick.push_back(dt);
        // the busiest second's breakdown: each workload's share over the last 100 ticks, kept where the total peaks
        const auto after = work_totals(st);
        auto& slot = win_[static_cast<std::size_t>(ticks % 100)];
        for (std::size_t w = 0; w < N_WORK; ++w) {
            win_sum_[w] -= slot[w];
            slot[w] = after[w] - before[w];
            win_sum_[w] += slot[w];
        }
        win_total_ += dt;
        win_total_ -= win_tick_[static_cast<std::size_t>(ticks % 100)];
        win_tick_[static_cast<std::size_t>(ticks % 100)] = dt;
        if (win_total_ > st.busiest_total) {
            st.busiest_total = win_total_, st.busiest_end_tick = ticks;
            st.busiest_parts = win_sum_;
        }
    }

    static constexpr std::size_t N_WORK = StationStats::N_WORK;
    static std::array<std::uint64_t, N_WORK> work_totals(const StationStats& st) {
        return {st.scfde_feed.total, st.scfde_decode.total, st.tracker.total, st.connect.total, st.cpm_find.total,
                st.cpm_rx.total, st.cpm_decode.total, st.tier1.total};
    }
    std::array<std::array<std::uint64_t, N_WORK>, 100> win_{};
    std::array<std::uint64_t, N_WORK> win_sum_{};
    std::array<std::uint64_t, 100> win_tick_{};
    std::uint64_t win_total_ = 0;
};

Station::Station(const StationBudget& b, StationProfile p) : impl_(std::make_unique<Impl>(b, p)) {}
Station::~Station() = default;
void Station::tick(std::span<const float> block) { impl_->tick(block, st_); }

std::vector<TxRun> station_tx() {
    std::vector<TxRun> out;
    auto run = [&](const std::string& name, auto&& make, TxStream::Kind kind, const solo::scfde::Spec* sp,
                   const cpm::Grid* g) {
        TxRun r;
        r.name = name;
        auto t0 = now_ticks();
        TxStream ts(make(), kind, sp, g, 0);
        r.build = now_ticks() - t0;
        r.audio_s = static_cast<double>(ts.size()) / 8000.0;
        while (!ts.done()) {
            t0 = now_ticks();
            (void)ts.chunk();
            const auto dt = now_ticks() - t0;
            r.total += dt, r.worst_chunk = std::max(r.worst_chunk, dt), ++r.chunks;
        }
        out.push_back(r);
    };
    {
        const auto* sp = solo::scfde::spec("sc500-qpsk-r1/2");
        std::vector<std::vector<std::uint8_t>> pls(4, std::vector<std::uint8_t>(static_cast<std::size_t>(solo::scfde::payload_bytes(*sp)), 0x3C));
        run("sc500-qpsk-r1/2 x4", [&] { return std::make_unique<ScfdeSource>(*sp, pls, SESSION_MASK); }, TxStream::Kind::scfde, sp, nullptr);
    }
    {
        const auto& sp = *cpm::spec("fsk8r50-r1/2");
        const auto& g = cpm::grid_of(sp);
        const auto& c_ctl = dc::spec(cpm::ctl(g));
        const auto& c_dat = dc::spec(sp);
        std::vector<std::vector<std::uint8_t>> coded{dc::encode(c_ctl, std::vector<std::uint8_t>(static_cast<std::size_t>(c_ctl.payload_bytes), 1), 0, 0, 0)};
        for (int i = 0; i < 3; ++i) coded.push_back(dc::encode(c_dat, std::vector<std::uint8_t>(static_cast<std::size_t>(c_dat.payload_bytes), 0x5A), 0, 0, i + 1));
        run("fsk8r50-r1/2 x3", [&] { return std::make_unique<CpmTonesSource>(g, cpm_data_symbols(sp, coded, false), cpm::tx_filter(g, 0).glide); },
            TxStream::Kind::cpm, nullptr, &g);
    }
    {
        const auto& g = *cpm::grid("c8r50");
        const std::vector<std::uint8_t> pl(12, 0x42);
        run("CONNECT c8r50", [&] { return std::make_unique<CpmTonesSource>(g, connect_symbols(pl, g), cpm::tx_filter(g, 0).glide); },
            TxStream::Kind::cpm, nullptr, &g);
    }
    {
        const auto& g = *cpm::grid(solo::tier1::GRID_NAME);
        solo::tier1::Cache cache;
        const auto seq = cache.trellis(0x1234u).encode_tones(0x5A5);
        const std::vector<int> sym(seq.begin(), seq.end());
        run("tier-1 reply", [&] { return std::make_unique<CpmTonesSource>(g, sym, cpm::tx_filter(g, 0).glide); }, TxStream::Kind::cpm, nullptr, &g);
    }
    return out;
}

}  // namespace sff
