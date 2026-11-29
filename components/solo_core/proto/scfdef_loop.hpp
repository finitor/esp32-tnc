// The engine's SC-FDE receive loop (SoloEngine::try_rx_scfde / step_pending_scfde_decode at b1a25ab), for the
// native scfde::StreamDetector or sff::StreamDetectorF, shared by mac/bench_scfdef.cpp and the S3 project so both
// run the same loop. Per 10 ms block: feed; step one paced decode (the engine's budget: a codeword for native, a
// few LDPC layers for the port); then start one waiting trigger whose first codeword has arrived; and drop
// triggers inside a burst whose codeword 0 decoded (the engine's scfde_active_end_). After the stream, decodes run to the end; bursts are reported by start. Blocks are timed with
// sff::now_ticks.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "scfde/scfde.hpp"
#include "scfdef.hpp"

namespace sff {

inline std::uint32_t fnv(const std::vector<std::uint8_t>& v) {
    std::uint32_t h = 2166136261u;
    for (auto b : v) h = (h ^ b) * 16777619u;
    return h;
}

struct Burst {  // one finished decode
    Trigger trig;
    std::string spec;  // "-" when the header gave none
    int n_cw = 0;
    std::vector<int> ok;
    std::vector<std::uint32_t> hash;  // payload hash per CW, 0 when its CRC failed
    double cfo_end = 0;
    std::int64_t done_mf = 0;  // mf_samples() when the decode finished
    long ldpc_layers = 0;      // LDPC layers it ran (paced port only)
    bool hdr_confident = false;  // the header test start_decode applies (score, corr, margin)
    double hdr_corr = 0, hdr_ratio = 0;  // header correlation, margin / score
};

struct Run {
    std::vector<Trigger> trigs;
    std::vector<Burst> bursts;
    std::uint64_t feed_ticks = 0, decode_ticks = 0, worst_block_ticks = 0, worst_decode_ticks = 0;
    std::size_t blocks = 0;
    std::int64_t worst_latency = 0;  // samples from a decoded burst's end to its decode finishing
};

inline constexpr std::size_t BLOCK = 80;  // 10 ms at 8 kHz

struct LoopOpts {
    // Prototype of an engine rule, not the engine (2026-11-28 study): a strong header sets active_end at once, as a
    // decoded codeword 0 does, so re-triggers inside a burst whose codeword 0 fails are dropped too. Off: what the
    // engine does. start_decode's own test (corr >= 0.35, margin / score >= 0.12) let false triggers through that
    // claimed up to 8 CWs and hid real bursts behind them; the thresholds below separate them on bench_scfdef's
    // white-noise sweep (real bursts: corr >= 0.52, ratio >= 0.53; false ones passing the engine test: corr <= 0.48,
    // ratio <= 0.47 on sc500). Provisional: set on the sweep they are judged on, no fading.
    bool suppress_on_header = false;
    double suppress_corr = 0.5, suppress_ratio = 0.5;
};

// get(i, out) writes samples [i, i + BLOCK) to out; n is the stream length.
template <typename Det, typename Sample, typename Get>
Run run_engine(Det& det, std::size_t n, Get get, std::uint32_t mask, const LoopOpts& opt = {}) {
    Run r;
    std::vector<Trigger> pend;
    using Job = decltype(det.start_decode(std::declval<const Trigger&>(), mask));
    std::vector<Job> jobs;
    auto finish = [&](const auto& j) {
        Burst b;
        b.trig = j.trigger;
        b.spec = j.res.spec ? std::string(j.res.spec->name) : std::string("-");
        b.n_cw = j.res.n_cw;
        for (std::size_t k = 0; k < j.res.crc_ok.size(); ++k) {
            b.ok.push_back(j.res.crc_ok[k]);
            b.hash.push_back(j.res.crc_ok[k] ? fnv(j.res.payloads[k]) : 0u);
        }
        b.cfo_end = j.res.cfo;
        b.done_mf = det.mf_samples();
        b.hdr_corr = j.res.header_corr;
        b.hdr_ratio = j.res.header_score > 0.0 ? j.res.header_margin / j.res.header_score : 0.0;
        b.hdr_confident = j.res.header_score > 0.0 && j.res.header_corr >= 0.35 &&
                          j.res.header_margin / j.res.header_score >= 0.12;
        if constexpr (requires { j.ldpc; })
            b.ldpc_layers = j.ldpc_layers;
        if (j.res.spec)
            r.worst_latency = std::max<std::int64_t>(r.worst_latency, b.done_mf - det.burst_end_sample(j.trigger, j.res.n_cw));
        r.bursts.push_back(std::move(b));
    };
    // The engine's scfde_active_end_: once a burst's codeword 0 decodes, triggers that start before its end (less
    // 1200 samples) are dropped, waiting or new. The engine sets it for multi-CW bursts; a single-CW burst that
    // decodes ends the receive in a session, so here it sets it too (the bench has no session to end).
    std::int64_t active_end = 0;
    std::vector<std::int64_t> noted;  // jobs (by trigger start) whose codeword 0 has set active_end
    auto note = [&](const auto& j) {
        const bool hdr = opt.suppress_on_header && j.res.spec && j.res.header_score > 0.0 &&
                         j.res.header_corr >= opt.suppress_corr &&
                         j.res.header_margin / j.res.header_score >= opt.suppress_ratio;
        if (!hdr && (!j.res.spec || j.res.crc_ok.empty() || !j.res.crc_ok[0])) return;
        if (std::find(noted.begin(), noted.end(), j.trigger.start) != noted.end()) return;
        noted.push_back(j.trigger.start);
        active_end = std::max<std::int64_t>(active_end, det.burst_end_sample(j.trigger, j.res.n_cw) - 1200);
        std::erase_if(pend, [&](const Trigger& t) { return t.start < active_end; });
    };
    // One tick's decode work, as the engine's step_pending_scfde_decode then try_rx_scfde: step one job (a codeword
    // for native, a few LDPC layers for the port), then start one waiting trigger whose first codeword has arrived.
    // True if it did work.
    auto decode_tick = [&]() {
        bool worked_any = false;
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const bool worked = det.step_decode(jobs[j]);
            note(jobs[j]);
            if (jobs[j].done) {
                finish(jobs[j]);
                jobs.erase(jobs.begin() + static_cast<std::ptrdiff_t>(j));
                if (!worked) {
                    --j;
                    continue;
                }
            }
            if (worked) {
                worked_any = true;
                break;
            }
        }
        for (std::size_t j = 0; j < pend.size(); ++j) {
            if (det.mf_samples() < det.burst_end_sample(pend[j], 1)) continue;
            auto job = det.start_decode(pend[j], mask);
            pend.erase(pend.begin() + static_cast<std::ptrdiff_t>(j));
            note(job);
            if (job.done) finish(job);
            else jobs.push_back(std::move(job));
            worked_any = true;
            break;
        }
        return worked_any;
    };
    Sample buf[BLOCK];
    for (std::size_t i = 0; i + BLOCK <= n; i += BLOCK) {
        get(i, buf);
        const auto t0 = now_ticks();
        auto trigs = det.feed(std::span<const Sample>(buf, BLOCK));
        const auto t1 = now_ticks();
        for (auto& t : trigs) {
            r.trigs.push_back(t);
            if (t.start >= active_end) pend.push_back(t);
        }
        decode_tick();
        const auto t2 = now_ticks();
        r.feed_ticks += t1 - t0;
        r.decode_ticks += t2 - t1;
        r.worst_block_ticks = std::max<std::uint64_t>(r.worst_block_ticks, t2 - t0);
        r.worst_decode_ticks = std::max<std::uint64_t>(r.worst_decode_ticks, t2 - t1);
        ++r.blocks;
    }
    // The stream has ended: let paced decodes finish (no more samples arrive), then close what still waits.
    for (;;) {
        const auto t1 = now_ticks();
        const bool worked = decode_tick();
        const auto t2 = now_ticks();
        r.decode_ticks += t2 - t1;
        r.worst_decode_ticks = std::max<std::uint64_t>(r.worst_decode_ticks, t2 - t1);
        if (!worked) break;
    }
    for (auto& j : jobs) finish(j);
    // Paced decodes can finish in a different order from native's: report bursts by start.
    std::stable_sort(r.bursts.begin(), r.bursts.end(), [](const Burst& x, const Burst& y) {
        return x.trig.start != y.trig.start ? x.trig.start < y.trig.start : x.trig.peak_start < y.trig.peak_start;
    });
    return r;
}

}  // namespace sff
