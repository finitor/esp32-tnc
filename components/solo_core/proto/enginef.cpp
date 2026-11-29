// Solo's station engine: one station, either role, stepped 10 ms (80 samples at 8 kHz) at a time.
//
// Two modes share one engine core:
// 1. Simulator mode (continuing_ == false, 6-arg constructor): SoloStation for apps/solo_endpoint.cpp
//    and the 64 B / 1024 B channel benchmarks (wire v1).
// 2. Continuing-session host mode (continuing_ == true, 4-arg constructor): implements solo_host::SessionBackend
//    for solo-host (behind app::StationModem) per docs/continuing-sessions.md.
#include "enginef.hpp"

#include "connectf.hpp"
#include "cpmf.hpp"
#include "cpmfind.hpp"
#include "gfldpcf.hpp"
#include "scfdef.hpp"
#include "tier1f.hpp"
#include "txcond.hpp"
#include "txgen.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "codes/codes.hpp"
#include "config/config.hpp"
#include "connect/connect.hpp"
#include "cpm/cpm.hpp"
#include "dsp/dsp.hpp"
#include "scfde/scfde.hpp"
#include "tier1/tier1.hpp"
#include "util/mat.hpp"
#include "wire/wire.hpp"

namespace sff {
using namespace solo;  // the port copy reaches the native modules it hasn't replaced yet


std::uint64_t zero_eticks() { return 0; }
std::uint64_t (*eprof_ticks)() = zero_eticks;
EngineProf& eprof() {
    static EngineProf p;
    return p;
}

namespace {

constexpr int BLOCK_8K = 80;
// How far past its 30 s the receive buffer may grow while jobs hold it (a lock streams a whole burst: the longest,
// a 24 s fsk16r25 broadcast, fits); beyond it they are dropped. The buffer's capacity is reserved for it.
constexpr std::size_t RX_HOLD_LIMIT = 32 * 8000;

// The port's SC-FDE detector in the station's configuration (proto/station: the phi table, trailing detector windows,
// LDPC layers a decode step).
constexpr int SCFDE_LDPC_LAYERS = 6;
constexpr int SC500_DECIMATE = 4;  // q for sc500's detector (1: native's 8 kHz)
std::unique_ptr<sff::StreamDetectorF> make_scfde_detector(const char* band, double cfo) {
    auto d = std::make_unique<sff::StreamDetectorF>(band, cfo);
    d->set_ldpc_layers(SCFDE_LDPC_LAYERS);
    d->set_ldpc_phi(sff::Phi::table);
    d->set_causal_windows(true);
    // sc500 decimated to 2 kHz after its matched filter (Neon's Q3.1 with fixes A and C; Q12): about a quarter of the
    // detector's state, which fits in internal RAM beside Wi-Fi, and about a third of its per-sample CPU
    if (std::string_view(band) == "sc500") d->set_decimate(SC500_DECIMATE);
    return d;
}

// The port's tracker parameters for a grid (Tracker keeps a reference: one per grid, for the program's life).
const c1f::GridP& tracker_params(const char* gname) {
    static std::map<std::string, c1f::GridP> m;
    auto it = m.find(gname);
    if (it == m.end()) it = m.emplace(gname, tracker_grid(*cpm::grid(gname))).first;
    return it->second;
}

// A CONNECT scan's result on the port (proto/connectf's ReceiveScan): the polar decode, and measure on the data rows
// (the engine picks its first rung from the CONNECT's SNR and spread). start relative to x.
std::optional<connect::ReceiveResult> connect_decode_f(const c1f::Detection& d, std::span<const float> x, std::int64_t x0,
                                                       const char* gname) {
    const auto& gp = tracker_params(gname);
    if (!d.pregate) return std::nullopt;
    const auto& g = *cpm::grid(gname);
    Mat<float> soft(1, d.bit_llrs.size());
    std::copy(d.bit_llrs.begin(), d.bit_llrs.end(), soft[0]);
    const auto dec = codes::decode_many(connect_code_spec(g), soft);
    if (dec.empty() || !dec[0].ok || static_cast<int>(dec[0].data.size()) != connect::PAYLOAD_BYTES) return std::nullopt;
    const std::int64_t rel = d.start - x0;
    const auto E = energies_f(g, x, rel + static_cast<std::int64_t>(c1f::N_SYNC) * g.T, gp.n_data, d.fine_cfo);
    const auto meas = measure_f(g, E, gp.n_data);
    connect::ReceiveResult out;
    out.grid = gname;
    for (int i = 0; i < connect::PAYLOAD_BYTES; ++i) out.payload[static_cast<std::size_t>(i)] = dec[0].data[static_cast<std::size_t>(i)];
    out.start = rel;
    out.cfo = d.fine_cfo;
    out.sync_score = d.fine_score;
    out.snr_est = meas.snr_est;
    out.spread_est = meas.spread_est;
    return out;
}

// native cpm::receive (a whole lock at once) on the port: ReceiveF run to its end over x (x doesn't move meanwhile)
ReceivedF receive_now(const cpm::Grid& g, std::span<const float> x, const cpm::Lock& lk) {
    EScope es(EngineProf::cpm_finish);
    ReceiveF rx(g, lk);
    for (int i = 0; i < 4 && !rx.step(x, 1 << 20); ++i) {}  // bounded, as LockRx::finish
    return rx.finish();
}

// tier-1's grid on the port
const t1f::GridC16& t1_grid() {
    static const t1f::GridC16 g16 = [] {
        const auto& gt = *cpm::grid(tier1::GRID_NAME);
        return t1f::GridC16{gt.f0, gt.rate, static_cast<double>(config::FS), tables::CPM.llr_eps, cpm::FLOOR_SIGMAS};
    }();
    return g16;
}
tier1::MultiKeyResult to_multi(const t1f::Result& r) {
    tier1::MultiKeyResult out;
    out.key_index = r.key_index;
    out.rx.msg = r.msg, out.rx.score = r.score, out.rx.start = r.start, out.rx.cfo = r.cfo;
    return out;
}
// Paced tier-1 (the engine's T1Job): units of t1f::Scan a tick, and how long a finished scan's result waits for its
// call site to ask again. A whole search took up to 389 ms in one step on the S3 (2026-11-28, s3a_5_stream).
constexpr int T1_UNITS = 3;
constexpr double T1_KEEP_S = 1.0;

// The port's GF(M) LDPC graph per code (built once), and the paced decode's budget.
constexpr long GF_EDGES = 3000;  // edges a tick (proto/station's budget)
// the CPM search's budgets a stage (proto/station's): fine-stage points; header-read rows, then header words
constexpr int CPM_FINE_POINTS = 4, CPM_READ_ROWS = 8, CPM_READ_CANDS = 4;
const GfGraph& gf_graph(const codes::Spec& cs) {
    static std::map<const codes::Spec*, std::unique_ptr<GfGraph>> m;
    auto& g = m[&cs];
    if (!g) g = std::make_unique<GfGraph>(cs);
    return *g;
}

// native StreamDetector::receive (a whole burst at once), from the port's paced decode run to its end
scfde::ReceiveResult scfde_receive(const sff::StreamDetectorF& det, const scfde::Trigger& t, std::uint32_t mask) {
    auto job = det.start_decode(t, mask);
    while (!job.done) det.step_decode(job);
    return job.res;
}
constexpr double FS = static_cast<double>(config::FS);
constexpr double TURN_S = 0.40;
constexpr std::int64_t REPLY_WINDOW_HI = 16000;
constexpr double RESYNC_OFFSET_S = 0.25;
constexpr int RESYNC_CFO_STEPS = 1;
constexpr int CPM_STEP_UP_STREAK = 2;
constexpr int CPM_STEP_UP_BACKOFF_MAX = 3;
constexpr int PAD_EDGE = static_cast<int>(0.05 * FS);

// Continuing-session timers (docs/continuing-sessions.md §3.1)
constexpr double IDLE_CLOSE_DEFAULT_S = 300.0;
constexpr double CALLEE_IDLE_MARGIN_S = 15.0;  // caller initiates DISC(IDLE) first when both share TIMEOUT
constexpr double IDLE_RX_GRACE_S = 45.0;       // defer DISC(IDLE) for one slow sc500/fsk retry cycle after heard/lost peer burst (Q23)
constexpr double LINK_LOST_S = 90.0;
constexpr double ACTIVE_LINK_LOST_S = 180.0;   // mid-transfer / initial step-down LINK_LOST budget (Q18)
constexpr double KEEPALIVE_LO_S = 15.0;
constexpr double KEEPALIVE_HI_S = 30.0;
constexpr double WAKE_GUARD_S = 3.5;           // covers peer turnaround + CPM/SC-FDE preamble+header lock (Q17 #5)
constexpr double WAKE_JITTER_S = 1.0;
constexpr double BUSY_LIMIT_S = 60.0;          // upper bound on caller BUSY wait in CONNECTED_IDLE (Q17 #1)
constexpr double COALESCE_S = 0.10;
constexpr int DISC_TRIES = 3;
constexpr double DISC_BUDGET_S = 29.0;
constexpr int DEFAULT_CONNECT_TRIES = 6;
constexpr int MAX_NO_PROGRESS_BURSTS = 6;
constexpr std::uint32_t BCAST_CRC_MASK = 0xB5C4U;
constexpr std::uint8_t BCAST_MAGIC = 0xB1U;
constexpr std::uint8_t BCAST_FRAG_MAGIC = 0xB2U;  // fragmented single-frame broadcast burst (Q28)
constexpr std::size_t BCAST_MAX_FRAME_BYTES = 255U;  // Solo's largest single broadcast frame (split across bursts when needed, Q28)
constexpr double BCAST_REASM_TIMEOUT_S = 60.0;
constexpr double BCAST_CONT_WINDOW_S = 1.0;    // hold channel for back-to-back sender bursts (Q27)
constexpr int BCAST_CONT_MAX = 8;              // max consecutive continuation bursts before p-persistence

int bcast_group_key(std::string_view group) {
    std::uint32_t h = 2166136261U;
    for (unsigned char c : group) {
        h ^= c;
        h *= 16777619U;
    }
    const int k = static_cast<int>(h & 0x7FFFFFFFU);
    return k == 0 ? 1 : k;
}

std::string upper_call(std::string_view s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    std::string out;
    out.reserve(b - a);
    for (std::size_t i = a; i < b; ++i) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

std::uint64_t unwrap_u16(std::uint16_t wire, std::uint64_t ref) {
    const std::int16_t delta = static_cast<std::int16_t>(wire - static_cast<std::uint16_t>(ref & 0xFFFFU));
    const std::int64_t out = static_cast<std::int64_t>(ref) + static_cast<std::int64_t>(delta);
    return out < 0 ? 0ULL : static_cast<std::uint64_t>(out);
}

const char* disc_reason_str(int reason) {
    if (reason == wire::DISC_CLIENT) return "CLIENT";
    if (reason == wire::DISC_IDLE) return "IDLE";
    if (reason == wire::DISC_LINK_FAILED) return "LINK_FAILED";
    return "PEER";
}

const char* nak_reason_str(int reason) {
    if (reason == wire::NAK_VERSION) return "VERSION";
    if (reason == wire::NAK_NOT_LISTENING) return "NOT_LISTENING";
    if (reason == wire::NAK_BUSY) return "BUSY";
    return "REFUSED";
}

struct Rung {
    const char* name;
    bool is_scfde;
    int n_cw;        // 64 B burst CW count
    int max_cw;      // multi-burst max CW count (keeps burst <= 25 s)
    double air_s;    // 64 B burst duration
    int min_cap;
    bool bulk_only;  // high-rate modes used only when payload > 64 B
};

constexpr std::array<Rung, 18> LADDER = {{
    {"sc2000-64l-r3/4",   true,  1, 8,  1.3, 2, true},   // 0
    {"sc2000-16qam-r2/3", true,  1, 8,  1.3, 2, true},   // 1
    {"sc2000-16qam-r1/2", true,  1, 8,  1.3, 2, true},   // 2
    {"sc2000-qpsk-r2/3",  true,  1, 8,  1.3, 2, true},   // 3
    {"sc2000-qpsk-r1/2",  true,  1, 8,  1.3, 2, false},  // 4
    {"sc2000-qpsk-r1/3",  true,  1, 8,  1.3, 2, false},  // 5
    {"sc2000-qpsk-r1/5",  true,  2, 8,  2.3, 2, false},  // 6
    {"sc500-16qam-r1/2",  true,  1, 8,  2.5, 0, true},   // 7
    {"sc500-qpsk-r3/4",   true,  1, 8,  2.5, 0, false},  // 8
    {"sc500-qpsk-r1/2",   true,  1, 8,  2.5, 0, true},   // 9
    {"sc500-qpsk-r1/3",   true,  2, 8,  4.6, 0, false},  // 10
    {"sc500-qpsk-r1/5",   true,  3, 8,  6.7, 0, false},  // 11
    {"fsk32r62-r1/2",     false, 2, 7,  8.6, 2, true},   // 12
    {"fsk32r62-r1/3",     false, 2, 7,  8.6, 2, false},  // 13
    {"fsk8r50-r1/2",      false, 2, 3, 16.5, 0, true},   // 14
    {"fsk8r50-r1/3",      false, 2, 3, 16.5, 0, false},  // 15
    {"fsk16r25-r1/2",     false, 2, 2, 24.3, 0, true},   // 16
    {"fsk16r25-r1/3",     false, 2, 2, 24.3, 0, false},  // 17
}};

int rung_from_name(std::string_view name) {
    for (int i = 0; i < static_cast<int>(LADDER.size()); ++i) {
        if (name == LADDER[static_cast<std::size_t>(i)].name) return i;
    }
    return -1;
}

int rung_from_mode6(int m6) {
    const auto nm = wire::mode6_to_name(m6);
    if (!nm.has_value()) return 5;
    const int idx = rung_from_name(*nm);
    return idx >= 0 ? idx : 5;
}

std::uint8_t mode6_of_rung(int r) {
    return *wire::name_to_mode6(LADDER[static_cast<std::size_t>(r)].name);
}

bool is_scfde_rung(int r) { return LADDER[static_cast<std::size_t>(r)].is_scfde; }

double cpm_step_up_min_snr(std::string_view from, std::string_view to, double spread) {
    constexpr double NO = std::numeric_limits<double>::infinity();
    if (from == "fsk32r62-r1/3" && to == "fsk32r62-r1/2") return spread <= 0.5 ? -9.0 : -2.0;
    if (from == "fsk32r62-r1/2" && to.starts_with("sc2000")) return spread <= 8.0 ? 1.0 : NO;
    if (from == "fsk8r50-r1/3" && to == "fsk8r50-r1/2") return spread <= 0.5 ? -13.0 : -4.0;
    if ((from == "fsk8r50-r1/2" || from == "fsk8r50-r1/3") && to == "fsk32r62-r1/3") return -10.3;
    if (from == "fsk16r25-r1/3" && to == "fsk16r25-r1/2") return spread <= 0.5 ? -13.2 : -7.0;
    if ((from == "fsk16r25-r1/2" || from == "fsk16r25-r1/3") && to == "fsk8r50-r1/3") return -10.0;
    return NO;
}

bool cpm_step_up_possible(std::string_view from, std::string_view to, double spread = 0.0) {
    return std::isfinite(cpm_step_up_min_snr(from, to, spread));
}

const char* cpm_grid_name(std::string_view rung) {
    if (rung.starts_with("fsk32r62")) return "c32r62";
    if (rung.starts_with("fsk8r50")) return "c8r50";
    return "c16r25";
}

bool is_sc2000_rung(int r) { return is_scfde_rung(r) && LADDER[static_cast<std::size_t>(r)].min_cap >= 2; }
bool is_sc500_rung(int r) { return is_scfde_rung(r) && LADDER[static_cast<std::size_t>(r)].min_cap == 0; }

int rung_cw_payload_bytes(int rung) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    if (r.is_scfde) return scfde::payload_bytes(*scfde::spec(r.name));
    return codes::spec(*cpm::spec(r.name)).payload_bytes;
}

int rung_multi_hdr_bytes(int rung, bool continuing = false) {
    // Simulator: SC-FDE (tx_off:2, peer_ack:2, my_rx_mask:2) = 6; CPM (tx_off:2, peer_ack:2) = 4.
    // Continuing: adds 2-byte exact data_len (8 for SC-FDE, 6 for CPM) since sc2000-64l-r3/4 holds >255 B/CW.
    const int base = LADDER[static_cast<std::size_t>(rung)].is_scfde ? 6 : 4;
    return continuing ? (base + 2) : base;
}

std::vector<std::uint64_t> select_tx_offsets(int rung, std::uint64_t tx_written, std::uint64_t tx_ack_bytes,
                                             std::uint16_t peer_rx_mask, int peer_ack_rung, bool continuing = false) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    const int net_pb = std::max(1, rung_cw_payload_bytes(rung) - rung_multi_hdr_bytes(rung, continuing));
    const std::uint16_t mask = (peer_ack_rung == rung) ? peer_rx_mask : 0U;
    std::vector<std::uint64_t> offs;
    offs.reserve(static_cast<std::size_t>(r.max_cw));
    for (int k = 0; static_cast<int>(offs.size()) < r.max_cw; ++k) {
        const std::uint64_t off = tx_ack_bytes + static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(net_pb);
        if (off >= tx_written) break;
        if (k >= 1 && k <= 16 && ((mask >> (k - 1)) & 1U) != 0U) continue;
        offs.push_back(off);
    }
    if (offs.empty()) offs.push_back(tx_written);
    return offs;
}

int choose_n_cw(int rung, std::size_t rem_bytes, bool multi_burst, bool continuing = false) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    if (!multi_burst) return r.n_cw;
    if (rem_bytes == 0) return 1;
    const int net_pb = std::max(1, rung_cw_payload_bytes(rung) - rung_multi_hdr_bytes(rung, continuing));
    const int need = static_cast<int>((rem_bytes + static_cast<std::size_t>(net_pb) - 1) / static_cast<std::size_t>(net_pb));
    return std::clamp(need, 1, r.max_cw);
}

double burst_air_s(int rung, std::size_t rem_bytes, bool multi_burst, bool continuing = false) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    if (!multi_burst) return r.air_s;
    const int n_cw = choose_n_cw(rung, rem_bytes, true, continuing);
    if (r.is_scfde) return scfde::burst_seconds(*scfde::spec(r.name), n_cw);
    return cpm::burst_seconds(*cpm::spec(r.name), 1 + n_cw, false);
}

// The port's raw TX builds (proto/txgen's sources: the whole burst here, as native's builds; bench_txgen: within
// -139 dB of native's) and its chunk conditioning (proto/txcond, PEP from the analytic signal it already has).
// A transmission's raw samples, made a chunk at a time as the engine conditions them (step 2), not whole at build
// time: a whole fsk8r50 data burst took 1.34 s in one step on the S3 (2026-11-28, board run s3b_5_prof).
using TxSrc = std::shared_ptr<sff::TxSource>;
TxSrc scfde_raw_f(const scfde::Spec& sp, const std::vector<std::vector<std::uint8_t>>& cws, std::uint32_t mask) {
    return std::make_shared<sff::ScfdeSource>(sp, cws, mask);
}
TxSrc cpm_raw_f(const cpm::Spec& sp, const std::vector<std::vector<std::uint8_t>>& coded, int cap) {
    const auto& g = cpm::grid_of(sp);
    return std::make_shared<sff::CpmTonesSource>(g, sff::cpm_data_symbols(sp, coded, false), cpm::tx_filter(g, cap).glide);
}
TxSrc tones_raw_f(const cpm::Grid& g, std::span<const int> seq, int cap) {
    return std::make_shared<sff::CpmTonesSource>(g, std::vector<int>(seq.begin(), seq.end()), cpm::tx_filter(g, cap).glide);
}
TxSrc connect_raw_f(std::span<const std::uint8_t> payload, const char* grid, int cap) {
    const auto& g = *cpm::grid(grid);
    return std::make_shared<sff::CpmTonesSource>(g, sff::connect_symbols(payload, g), cpm::tx_filter(g, cap).glide);
}
// A chunk conditioned on the port, normalised to PEP 1 (pep) or unit RMS, as native's condition / bandpass and
// normalize_tx.
std::vector<double> condition_chunk_f(const cpm::Grid* g, const scfde::Spec* sp, int cap, std::span<const double> slice, bool pep) {
    EScope es(EngineProf::tx_cond);
    const std::vector<float> xf(slice.begin(), slice.end());
    auto c = g ? sff::cpm_bandpass_f(*g, xf, cap) : sff::scfde_condition_f(*sp, xf);  // unit RMS
    if (pep) {
        const float pk = sff::tx_last_peak();
        if (pk > 1e-12f)
            for (float& v : c) v /= pk;
    }
    return std::vector<double>(c.begin(), c.end());
}

int pick_initial_rung(std::string_view connect_grid, double snr_est, double spread_est, int cap, bool pep, bool bulk) {
    const int fsk8 = (bulk && spread_est <= 0.5) ? 14 : 15;
    const int fsk16 = (bulk && spread_est <= 0.5) ? 16 : 17;
    if (cap == 0) {
        if (connect_grid == "c16r25" || snr_est < -10.5) return (snr_est < -13.0) ? fsk16 : fsk8;
        if (bulk && snr_est >= 8.0 && spread_est <= 0.5) return 7;
        if (snr_est >= 5.0 && spread_est <= 1.5) return 8;
        if (bulk && snr_est >= -1.0 && (spread_est <= 1.5 || snr_est >= 4.0)) return 9;
        if (bulk && snr_est >= -2.5) return 10;
        if (snr_est >= -6.0) return 11;
        return fsk8;
    }
    if (connect_grid == "c16r25") return (snr_est < -11.5) ? fsk16 : fsk8;
    if (spread_est >= 11.0) return 13;
    if (bulk) {
        if (snr_est >= 8.5 && spread_est <= 0.5) return 0;
        if (snr_est >= 6.5 && spread_est <= 0.5) return 1;
        if (snr_est >= 2.5 && spread_est <= 1.0) return 3;
        if (snr_est >= 1.8 && spread_est <= 2.0) return 4;
    }
    if (snr_est >= 6.0 && spread_est <= 2.5) return 4;
    if (snr_est >= -1.0) return 5;
    const double r2_floor = pep
        ? (bulk ? ((spread_est <= 0.5) ? -3.0 : ((spread_est <= 2.5) ? -2.5 : -1.0))
                : ((spread_est >= 0.5) ? -1.0 : -2.5))
        : -6.5;
    if (snr_est >= r2_floor) return 6;
    if (snr_est >= -10.5) {
        const bool fast_cpm = bulk && ((snr_est >= -7.5 && spread_est <= 0.5) || (snr_est >= -6.5 && spread_est <= 2.0));
        return fast_cpm ? 12 : 13;
    }
    return fsk8;
}

struct EncodedBurst {
    TxSrc src;  // the raw transmission, streamed
    const cpm::Grid* stream_grid = nullptr;
    const scfde::Spec* stream_scfde = nullptr;
};

EncodedBurst encode_data_burst(int rung, std::span<const std::uint8_t> data, std::uint64_t data_base_off,
                               std::uint64_t tx_written, std::uint32_t crc_mask, int cap,
                               bool multi_burst, bool continuing, std::uint64_t tx_off_base, std::uint64_t peer_ack,
                               std::uint16_t my_rx_mask, std::uint16_t peer_rx_mask, int peer_ack_rung,
                               std::map<std::pair<int, std::uint64_t>, std::vector<std::uint8_t>>& cw_cache) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    std::vector<std::uint64_t> offs;
    int n_cw = r.n_cw;
    if (multi_burst) {
        offs = select_tx_offsets(rung, tx_written, tx_off_base, peer_rx_mask, peer_ack_rung, continuing);
        n_cw = static_cast<int>(offs.size());
    }
    bool any_fresh = false;
    if (multi_burst && r.is_scfde) {
        for (std::uint64_t off : offs) {
            if (cw_cache.find({rung, off}) == cw_cache.end()) { any_fresh = true; break; }
        }
    }

    auto fill_cw = [&](std::vector<std::uint8_t>& ch, int pb, int i) {
        ch.assign(static_cast<std::size_t>(pb), 0);
        if (!multi_burst) {
            const std::size_t off = static_cast<std::size_t>(i * pb);
            if (off < data.size()) {
                const std::size_t n = std::min(static_cast<std::size_t>(pb), data.size() - off);
                std::memcpy(ch.data(), data.data() + off, n);
            }
            return;
        }
        const std::uint64_t off = offs[static_cast<std::size_t>(i)];
        const bool force_fresh_ack = (!any_fresh && i == n_cw - 1);
        if (r.is_scfde && !force_fresh_ack && off < tx_written) {
            auto it = cw_cache.find({rung, off});
            if (it != cw_cache.end() && it->second.size() == static_cast<std::size_t>(pb)) {
                ch = it->second;
                return;
            }
        }
        const int hdr_b = rung_multi_hdr_bytes(rung, continuing);
        const int net_pb = pb - hdr_b;
        ch[0] = static_cast<std::uint8_t>(off & 0xFFU);
        ch[1] = static_cast<std::uint8_t>((off >> 8) & 0xFFU);
        ch[2] = static_cast<std::uint8_t>(peer_ack & 0xFFU);
        ch[3] = static_cast<std::uint8_t>((peer_ack >> 8) & 0xFFU);
        if (r.is_scfde) {
            ch[4] = static_cast<std::uint8_t>(my_rx_mask & 0xFFU);
            ch[5] = static_cast<std::uint8_t>((my_rx_mask >> 8) & 0xFFU);
        }
        std::size_t n = 0;
        if (off < tx_written && off >= data_base_off) {
            const std::size_t rel = static_cast<std::size_t>(off - data_base_off);
            if (rel < data.size()) {
                n = std::min(static_cast<std::size_t>(net_pb), data.size() - rel);
                std::memcpy(ch.data() + hdr_b, data.data() + rel, n);
            }
        }
        if (continuing) {
            ch[static_cast<std::size_t>(hdr_b - 2)] = static_cast<std::uint8_t>(n & 0xFFU);
            ch[static_cast<std::size_t>(hdr_b - 1)] = static_cast<std::uint8_t>((n >> 8) & 0xFFU);
        }
        if (r.is_scfde && off < tx_written) {
            cw_cache[{rung, off}] = ch;
        }
    };

    if (r.is_scfde) {
        const auto* sp = scfde::spec(r.name);
        const int pb = scfde::payload_bytes(*sp);
        std::vector<std::vector<std::uint8_t>> chunks(static_cast<std::size_t>(n_cw));
        for (int i = 0; i < n_cw; ++i) fill_cw(chunks[static_cast<std::size_t>(i)], pb, i);
        return {scfde_raw_f(*sp, chunks, crc_mask), nullptr, sp};
    }
    const auto* sp = cpm::spec(r.name);
    const auto& g = cpm::grid_of(*sp);
    const auto& ctl_sp = cpm::ctl(g);
    const auto& c_ctl = codes::spec(ctl_sp);
    const auto& c_dat = codes::spec(*sp);

    std::vector<std::uint8_t> ctl_pl(static_cast<std::size_t>(c_ctl.payload_bytes), 0);
    ctl_pl[0] = static_cast<std::uint8_t>(rung & 0xFF);
    if (multi_burst && ctl_pl.size() >= 5) {
        ctl_pl[1] = static_cast<std::uint8_t>(peer_ack & 0xFFU);
        ctl_pl[2] = static_cast<std::uint8_t>((peer_ack >> 8) & 0xFFU);
        ctl_pl[3] = static_cast<std::uint8_t>(my_rx_mask & 0xFFU);
        ctl_pl[4] = static_cast<std::uint8_t>((my_rx_mask >> 8) & 0xFFU);
    }
    std::vector<std::vector<std::uint8_t>> coded;
    coded.reserve(static_cast<std::size_t>(1 + n_cw));
    coded.push_back(codes::encode(c_ctl, ctl_pl, 0, 0, 0));

    const int pb = c_dat.payload_bytes;
    for (int i = 0; i < n_cw; ++i) {
        std::vector<std::uint8_t> ch;
        fill_cw(ch, pb, i);
        coded.push_back(codes::encode(c_dat, ch, 0, 0, i + 1));
    }
    return {cpm_raw_f(*sp, coded, cap), &g, nullptr};
}

std::size_t bcast_single_burst_capacity(int r) {
    if (r < 0 || r >= static_cast<int>(LADDER.size())) return 0;
    const auto& entry = LADDER[static_cast<std::size_t>(r)];
    const std::size_t raw_cap = static_cast<std::size_t>(entry.max_cw) * static_cast<std::size_t>(rung_cw_payload_bytes(r));
    // Solo's CPM broadcast layout carries the broadcast header in the separate control CW (no extra airtime),
    // so one CPM burst carries up to max_cw * pb - 3 raw frame bytes after varint framing overhead (Q22).
    if (!entry.is_scfde) return raw_cap > 3U ? (raw_cap - 3U) : 0U;
    const std::size_t reserve = std::min<std::size_t>(32U, std::max<std::size_t>(20U, raw_cap / 8U));
    return raw_cap > reserve ? (raw_cap - reserve) : 0U;
}

EncodedBurst encode_bcast_burst(int rung, int group_key, std::string_view sender,
                                const std::vector<arq::Bytes>& frames, int cap,
                                std::uint8_t frag_id = 0, std::uint8_t frag_idx = 0,
                                std::uint8_t frag_count = 0) {
    const auto& r = LADDER[static_cast<std::size_t>(rung)];
    const int pb = rung_cw_payload_bytes(rung);
    const std::size_t max_bytes = static_cast<std::size_t>(r.max_cw) * static_cast<std::size_t>(pb);

    const bool is_frag = (frag_id != 0U && frag_count >= 2U);
    const std::size_t n_frames = is_frag ? 1U : std::min<std::size_t>(frames.size(), 255U);
    const std::size_t call_len = std::min<std::size_t>(sender.size(), 16U);
    const std::uint32_t gk = static_cast<std::uint32_t>(group_key);
    std::vector<std::uint8_t> hdr;
    hdr.reserve((is_frag ? 8U : 7U) + call_len);
    hdr.push_back(is_frag ? BCAST_FRAG_MAGIC : BCAST_MAGIC);
    hdr.push_back(static_cast<std::uint8_t>(gk & 0xFFU));
    hdr.push_back(static_cast<std::uint8_t>((gk >> 8) & 0xFFU));
    hdr.push_back(static_cast<std::uint8_t>((gk >> 16) & 0xFFU));
    hdr.push_back(static_cast<std::uint8_t>((gk >> 24) & 0xFFU));
    if (is_frag) {
        hdr.push_back(frag_id);
        hdr.push_back(static_cast<std::uint8_t>(((frag_idx & 0x0FU) << 4) | (frag_count & 0x0FU)));
    } else {
        hdr.push_back(static_cast<std::uint8_t>(n_frames));
    }
    hdr.push_back(static_cast<std::uint8_t>(call_len));
    for (std::size_t i = 0; i < call_len; ++i) hdr.push_back(static_cast<std::uint8_t>(sender[i]));

    // Solo's CPM broadcast layout places the header in the separate control CW (ctl_pl[1..]), leaving
    // the full max_cw * pb data CW bytes for frame payloads (Q22).
    std::vector<std::uint8_t> stream;
    stream.reserve(std::min<std::size_t>(max_bytes, 512));
    if (r.is_scfde) stream.insert(stream.end(), hdr.begin(), hdr.end());

    std::size_t packed = 0;
    for (std::size_t i = 0; i < n_frames && i < frames.size(); ++i) {
        const auto& f = frames[i];
        const std::size_t flen = f.size();
        const std::size_t vlen = (flen < 128U) ? 1U : 2U;
        if (stream.size() + vlen + flen > max_bytes) break;
        if (flen < 128U) {
            stream.push_back(static_cast<std::uint8_t>(flen));
        } else {
            stream.push_back(static_cast<std::uint8_t>((flen & 0x7FU) | 0x80U));
            stream.push_back(static_cast<std::uint8_t>((flen >> 7) & 0x7FU));
        }
        stream.insert(stream.end(), f.begin(), f.end());
        ++packed;
    }
    if (!is_frag) {
        hdr[5] = static_cast<std::uint8_t>(packed);
        if (r.is_scfde) stream[5] = static_cast<std::uint8_t>(packed);
    }

    const int n_cw = std::clamp(
        static_cast<int>((stream.size() + static_cast<std::size_t>(pb) - 1U) / static_cast<std::size_t>(pb)),
        1, r.max_cw);
    std::vector<std::vector<std::uint8_t>> chunks(
        static_cast<std::size_t>(n_cw), std::vector<std::uint8_t>(static_cast<std::size_t>(pb), 0));
    for (int i = 0; i < n_cw; ++i) {
        const std::size_t off = static_cast<std::size_t>(i * pb);
        if (off < stream.size()) {
            const std::size_t n = std::min(static_cast<std::size_t>(pb), stream.size() - off);
            std::memcpy(chunks[static_cast<std::size_t>(i)].data(), stream.data() + off, n);
        }
    }
    if (r.is_scfde) {
        const auto* sp = scfde::spec(r.name);
        return {scfde_raw_f(*sp, chunks, BCAST_CRC_MASK), nullptr, sp};
    }
    const auto* sp = cpm::spec(r.name);
    const auto& g = cpm::grid_of(*sp);
    const auto& ctl_sp = cpm::ctl(g);
    const auto& c_ctl = codes::spec(ctl_sp);
    const auto& c_dat = codes::spec(*sp);
    std::vector<std::uint8_t> ctl_pl(static_cast<std::size_t>(c_ctl.payload_bytes), 0);
    ctl_pl[0] = static_cast<std::uint8_t>(0x80U | (rung & 0x3FU));
    const std::size_t copy_hdr = std::min(hdr.size(), ctl_pl.size() - 1U);
    std::memcpy(ctl_pl.data() + 1, hdr.data(), copy_hdr);
    std::vector<std::vector<std::uint8_t>> coded;
    coded.reserve(static_cast<std::size_t>(1 + n_cw));
    coded.push_back(codes::encode(c_ctl, ctl_pl, 0, 0, 0));
    for (int i = 0; i < n_cw; ++i) {
        coded.push_back(codes::encode(c_dat, chunks[static_cast<std::size_t>(i)], 0, BCAST_CRC_MASK, i + 1));
    }
    return {cpm_raw_f(*sp, coded, cap), &g, nullptr};
}

enum class Phase {
    IDLE,
    LISTEN,
    TX_PENDING,
    WAIT_CONN_ACK,
    WAIT_DATA,
    WAIT_PEER_DATA,
    WAIT_DATA_ACK,
    CONNECTED_IDLE,
    WAIT_DISC,
    WAIT_DISC_ACK,
    CLOSED,
};

// A confirmed CPM lock's receive on the port: its own float copy of the burst from just before the lock (it grows,
// never moves, as ReceiveF needs) and the paced ReceiveF over it.
constexpr int CPM_RX_ROWS = 20;  // ReceiveF rows a tick (proto/station's budget)
// A confirmed lock's receive. It reads the engine's receive buffer through a view from abs_base (the stream position
// of its x[0]) to the buffer's end, given each call, rather than a copy of its own: on the S3 a 24 s broadcast's copy
// (about 0.8 MB, twice that while the vector grew) ran PSRAM out and aborted the engine (2026-11-29, board B). Trims
// wait while a lock streams (rx_jobs_active), so abs_base stays in the buffer.
struct LockRx {
    std::int64_t abs_base = 0;
    std::unique_ptr<ReceiveF> rx;
    bool done = false;
    void step(std::span<const float> x) {
        EScope es(EngineProf::cpm_rx);
        if (!done) done = rx->step(x, CPM_RX_ROWS);
    }
    ReceivedF finish(std::span<const float> x) {
        EScope es(EngineProf::cpm_finish);
        // bounded: a buffer that ends before the lock's end never reports done (finish takes what there is)
        for (int i = 0; i < 4 && !rx->step(x, 1 << 20); ++i) {}
        return rx->finish();
    }
};

struct CpmState {
    std::unique_ptr<c1f::Tracker> track;  // the port's coarse rows (proto/connectf), shared by CONNECT and CPM
    std::optional<c1f::ReceiveScan> conn_scan;               // a CONNECT scan in progress (paced)
    std::optional<connect::ReceiveResult> conn_result;      // a decoded CONNECT, for the next search call
    std::optional<FindF> find;  // a CPM search (or, find_late, a waiting candidate's late lock) in progress (paced)
    bool find_late = false;
    std::optional<cpm::Lock> lock;
    std::unique_ptr<LockRx> stream;  // a confirmed lock's receive on the port (was cpm::Stream)
    std::int64_t stream_fed = 0;
    std::int64_t abs_start = 0;
    std::int64_t abs_end = 0;
    std::int64_t abs_hdr_end = 0;
    std::int64_t scanned = 0;
    std::int64_t conn_scanned = 0;
};

class SoloStation {
public:
    // Simulator mode constructor (bit-identical to 998b7415).
    SoloStation(int idx, std::string call, std::vector<std::uint8_t> payload, int cap, std::uint64_t seed, bool pep)
        : idx_(idx),
          continuing_(false),
          call_(std::move(call)),
          payload_(std::move(payload)),
          multi_burst_(payload_.size() > 64),
          cap_(cap),
          agreed_cap_(cap),
          pep_(pep),
          rng_(seed) {
        phase_ = (idx == 0) ? Phase::IDLE : Phase::LISTEN;
        is_caller_ = (idx == 0);
        tx_written_ = payload_.size();
        nonce_ = draw_nonce();
        rx_f_.reserve(static_cast<std::size_t>(30 * config::FS) + RX_HOLD_LIMIT + 4000 + BLOCK_8K);
        reset_cpm_tracks();
    }

    // Continuing-session host mode constructor.
    SoloStation(std::string call, int cap, std::uint64_t seed, bool pep)
        : idx_(0),
          continuing_(true),
          call_(upper_call(call)),
          multi_burst_(true),
          cap_(cap),
          agreed_cap_(cap),
          pep_(pep),
          rng_(seed) {
        phase_ = Phase::IDLE;
        nonce_ = draw_nonce();
        rx_f_.reserve(static_cast<std::size_t>(30 * config::FS) + RX_HOLD_LIMIT + 4000 + BLOCK_8K);
        reset_cpm_tracks();
    }

    // --- Simulator accessors ---
    bool connected() const { return connected_; }
    const std::vector<std::uint8_t>& got() const { return got_; }
    bool sent_acked() const { return sent_acked_; }
    bool closed() const { return closed_; }

    void start_connect(std::string callee, int cap) {
        cap = std::min(cap, max_cap_);
        cap_ = cap;
        agreed_cap_ = cap;
        callee_ = std::move(callee);
        send_connect();
    }

    void start_disconnect() {
        if (continuing_) {
            disconnect();
            return;
        }
        if (closed_ || phase_ == Phase::WAIT_DISC_ACK || phase_ == Phase::CLOSED || phase_ == Phase::TX_PENDING) return;
        send_disc();
    }

    // --- Station / Transmitter helpers ---
    bool ptt() const {
        return tx_pos_ < tx_buf_.size() || tx_raw_pos_ < tx_raw_size();
    }
    void set_stream_tx(bool on) { stream_tx_ = on; }
    std::vector<SoloEngineF::TxChunk> take_tx_chunks() { return std::exchange(tx_chunks_, {}); }
    bool take_tx_abort() { return std::exchange(tx_abort_pending_, false); }
    void set_ptt_delay(double s) { ptt_delay_s_ = std::max(0.0, s); }
    void set_tx_latency(double s) { tx_latency_s_.store(std::max(0.0, s), std::memory_order_relaxed); }
    void set_on_burst(std::function<void(const arq::BurstHeard&)> cb) { on_burst_ = std::move(cb); }
    void set_on_decoded(std::function<void(int, int)> cb) { on_decoded_ = std::move(cb); }

    // --- SessionBackend methods ---
    double now() const { return now_; }
    arq::SessionState state() const {
        if (!continuing_) {
            if (phase_ == Phase::IDLE) return arq::SessionState::IDLE;
            if (phase_ == Phase::LISTEN) return arq::SessionState::LISTEN;
            if (phase_ == Phase::WAIT_CONN_ACK) return arq::SessionState::CONNECTING;
            if (phase_ == Phase::WAIT_DISC_ACK) return arq::SessionState::DISCONNECTING;
            if (phase_ == Phase::CLOSED) return arq::SessionState::CLOSED;
            return arq::SessionState::CONNECTED;
        }
        const Phase p = (phase_ == Phase::TX_PENDING) ? pending_tx_next_ : phase_;
        switch (p) {
            case Phase::IDLE: return arq::SessionState::IDLE;
            case Phase::LISTEN: return arq::SessionState::LISTEN;
            case Phase::WAIT_CONN_ACK: return arq::SessionState::CONNECTING;
            case Phase::WAIT_DISC_ACK: return arq::SessionState::DISCONNECTING;
            case Phase::CLOSED: return arq::SessionState::CLOSED;
            case Phase::WAIT_DATA:
            case Phase::WAIT_PEER_DATA:
            case Phase::WAIT_DATA_ACK:
            case Phase::CONNECTED_IDLE:
            case Phase::WAIT_DISC:
            case Phase::TX_PENDING:
                return connected_ ? arq::SessionState::CONNECTED : arq::SessionState::CONNECTING;
        }
        return arq::SessionState::IDLE;
    }
    const std::string& call() const { return call_; }
    const std::vector<std::string>& aliases() const { return aliases_; }
    const std::string& peer() const { return peer_; }
    int session_cap() const { return agreed_cap_; }
    bool is_caller() const { return is_caller_; }
    bool chat() const { return chat_; }
    double idle_close_s() const { return idle_close_s_; }
    std::optional<double> session_snr() const { return session_snr_; }
    bool channel_busy() const { return channel_busy_now_.load(std::memory_order_relaxed); }
    const std::string* tx_submode() const { return active_tx_submode_ ? &*active_tx_submode_ : nullptr; }
    std::int64_t buffered_bytes() const {
        return static_cast<std::int64_t>(tx_written_ >= tx_ack_bytes_ ? (tx_written_ - tx_ack_bytes_) : 0ULL);
    }
    std::int64_t tx_bytes() const { return static_cast<std::int64_t>(tx_ack_bytes_); }
    std::int64_t rx_bytes() const { return static_cast<std::int64_t>(rx_delivered_); }

    void set_call(const std::string& call, const std::vector<std::string>& aliases) {
        const std::string c = upper_call(call);
        if (c.empty() || c.size() > 16) throw std::invalid_argument("invalid callsign");
        for (char ch : c) {
            if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '/') {
                throw std::invalid_argument("invalid callsign char");
            }
        }
        std::vector<std::string> norm_aliases;
        for (const auto& a : aliases) {
            const std::string na = upper_call(a);
            if (!na.empty()) norm_aliases.push_back(na);
        }
        call_ = c;
        aliases_ = std::move(norm_aliases);
    }

    void listen(bool on) {
        if (on) {
            if (phase_ == Phase::IDLE || phase_ == Phase::CLOSED) {
                closed_ = false;
                connected_ = false;
                clear_rx();
                phase_ = Phase::LISTEN;
                last_scan_t_ = now_;
            }
        } else {
            if (phase_ == Phase::LISTEN || phase_ == Phase::CLOSED) {
                closed_ = false;
                clear_rx();
                phase_ = Phase::IDLE;
            }
        }
    }

    void connect(const std::string& peer, int cap, std::optional<int> tries) {
        const auto st = state();
        if (st == arq::SessionState::CONNECTING || st == arq::SessionState::CONNECTED ||
            st == arq::SessionState::DISCONNECTING) {
            throw std::runtime_error("session already under way");
        }
        const std::string p = upper_call(peer);
        if (p.empty()) throw std::invalid_argument("empty peer callsign");
        reset_session_state();
        is_caller_ = true;
        idx_ = 0;
        peer_ = p;
        callee_ = p;
        cap = std::min(cap, max_cap_);  // the station's widest (set_max_cap), whatever the host asked for
        cap_ = cap;
        agreed_cap_ = cap;
        max_connect_tries_ = tries.value_or(DEFAULT_CONNECT_TRIES);
        nonce_ = draw_nonce();
        send_connect();
    }

    void disconnect() {
        const auto st = state();
        if (st != arq::SessionState::CONNECTED) return;
        want_disc_ = true;
        want_disc_reason_ = wire::DISC_CLIENT;
        if (phase_ == Phase::CONNECTED_IDLE && tx_written_ == tx_ack_bytes_) {
            initiate_disc(want_disc_reason_);
        }
    }

    void abort() {
        const bool was_tx = (tx_pos_ < tx_buf_.size()) || (tx_raw_pos_ < tx_raw_size()) ||
                            has_pending_tx_ || !tx_chunks_.empty();
        if (was_tx) tx_abort_pending_ = true;
        tx_chunks_.clear();
        last_stream_chunk_t_ = -1.0;
        tx_buf_.clear();
        tx_pos_ = 0;
        tx_src_.reset();
        tx_raw_pos_ = 0;
        tx_stream_grid_ = nullptr;
        tx_stream_scfde_ = nullptr;
        has_pending_tx_ = false;
        has_pending_build_ = false;
        pending_build_kind_ = TxBuildKind::NONE;
        active_bcast_tx_id_ = 0;
        active_bcast_emit_sent_ = false;
        last_bcast_tx_end_t_ = -1.0;
        bcast_cont_count_ = 0;
        active_tx_submode_.reset();
        reset_session_state();
        clear_rx();
        phase_ = Phase::IDLE;
        closed_ = false;
    }

    void set_chat(bool on) { chat_ = on; }
    void set_idle_close(std::optional<double> s) { idle_close_s_ = s.value_or(IDLE_CLOSE_DEFAULT_S); }

    void write(arq::ByteView data) {
        if (data.empty()) return;
        const bool was_empty = (tx_written_ == tx_ack_bytes_);
        payload_.insert(payload_.end(), data.begin(), data.end());
        tx_written_ += data.size();
        if (was_empty) {
            tx_queued_at_ = now_;
            if (continuing_ && !is_caller_ && phase_ == Phase::CONNECTED_IDLE) {
                arm_callee_wake();
            }
        }
    }

    std::optional<solo_host::CleanTxResult> clean_tx(std::optional<std::int64_t> upto) {
        if (!continuing_) return std::nullopt;
        std::uint64_t committed = tx_ack_bytes_;
        for (std::uint64_t end_off : tx_sent_ends_) {
            if (end_off > committed) committed = end_off;
        }
        for (const auto& [key, cw] : tx_cw_cache_) {
            const int hdr_b = rung_multi_hdr_bytes(key.first, continuing_);
            std::uint64_t n_in_cw = static_cast<std::uint64_t>(std::max(1, rung_cw_payload_bytes(key.first) - hdr_b));
            if (continuing_ && cw.size() >= static_cast<std::size_t>(hdr_b)) {
                n_in_cw = static_cast<std::uint64_t>(cw[static_cast<std::size_t>(hdr_b - 2)]) |
                          (static_cast<std::uint64_t>(cw[static_cast<std::size_t>(hdr_b - 1)]) << 8);
            }
            const std::uint64_t cw_end = std::min(tx_written_, key.second + n_in_cw);
            if (cw_end > committed) committed = cw_end;
        }
        committed = std::min(committed, tx_written_);

        std::uint64_t cut = committed;
        if (upto.has_value()) {
            if (*upto < 0 || static_cast<std::uint64_t>(*upto) < committed) return std::nullopt;
            cut = std::min(tx_written_, static_cast<std::uint64_t>(*upto));
        } else if (committed >= tx_written_) {
            return std::nullopt;
        }
        const std::uint64_t old_written = tx_written_;
        const std::size_t keep_len = static_cast<std::size_t>(cut - tx_base_off_);
        if (keep_len < payload_.size()) payload_.resize(keep_len);
        tx_written_ = cut;
        return solo_host::CleanTxResult{
            static_cast<std::int64_t>(cut),
            static_cast<std::int64_t>(old_written),
            static_cast<std::int64_t>(tx_ack_bytes_),
            static_cast<std::int64_t>(tx_written_),
        };
    }

    arq::Bytes read() {
        return std::exchange(rx_out_, {});
    }

    std::vector<std::string> take_events() {
        return std::exchange(events_, {});
    }

    // --- BroadcastBackend methods (Phase 5, seam Q14) ---
    int open_group(const std::string& group, const std::optional<std::string>& from_call) {
        if (group.empty() || group.size() > 64) throw std::invalid_argument("invalid broadcast group");
        for (unsigned char ch : group) {
            if (ch < 0x20 || ch == 0x7F) throw std::invalid_argument("invalid broadcast group char");
        }
        std::optional<std::string> norm_call;
        if (from_call.has_value()) {
            const std::string c = upper_call(*from_call);
            if (c.empty() || c.size() > 16) throw std::invalid_argument("invalid broadcast callsign");
            for (char ch : c) {
                if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '/') {
                    throw std::invalid_argument("invalid broadcast callsign char");
                }
            }
            norm_call = c;
        }
        const int key = bcast_group_key(group);
        auto& entry = bcast_groups_[key];
        ++entry.refcount;
        if (norm_call.has_value()) entry.from_call = norm_call;
        return key;
    }

    void close_group(int key) {
        auto it = bcast_groups_.find(key);
        if (it == bcast_groups_.end()) return;
        if (--it->second.refcount <= 0) bcast_groups_.erase(it);
    }

    std::size_t burst_capacity(const std::string& mode) const {
        const int r = rung_from_name(mode);
        if (r < 0) return 0;
        const std::size_t single = bcast_single_burst_capacity(r);
        // Narrow modes fragment frames larger than one burst across consecutive bursts in submit() (Q28),
        // so every valid mode accepts frames up to Solo's BCAST_MAX_FRAME_BYTES limit.
        return single > 0U ? std::max<std::size_t>(single, BCAST_MAX_FRAME_BYTES) : 0U;
    }

    std::int64_t submit(int key, const std::string& mode, std::vector<arq::Bytes> frames, bool /*dup*/) {
        const int r = rung_from_name(mode);
        if (r < 0 || frames.empty()) throw std::invalid_argument("invalid broadcast submit");
        const std::int64_t id = ++bcast_next_id_;
        std::string sender = call_;
        if (auto it = bcast_groups_.find(key); it != bcast_groups_.end() && it->second.from_call.has_value()) {
            sender = *it->second.from_call;
        }
        const std::size_t single_cap = bcast_single_burst_capacity(r);
        const auto& entry = LADDER[static_cast<std::size_t>(r)];
        const std::size_t max_bytes = static_cast<std::size_t>(entry.max_cw) * static_cast<std::size_t>(rung_cw_payload_bytes(r));
        const std::size_t call_len = std::min<std::size_t>(sender.size(), 16U);
        const std::size_t stream_cap = entry.is_scfde ? (max_bytes - (7U + call_len)) : max_bytes;

        std::vector<BcastTxJob> jobs;
        std::vector<arq::Bytes> batch;
        std::size_t batch_bytes = 0;
        auto flush_batch = [&]() {
            if (batch.empty()) return;
            jobs.push_back(BcastTxJob{id, key, r, sender, std::move(batch), false, 0, 0, 0});
            batch.clear();
            batch_bytes = 0;
        };

        for (auto& f : frames) {
            const std::size_t vlen = (f.size() < 128U) ? 1U : 2U;
            if (f.size() > single_cap || vlen + f.size() > stream_cap) {
                flush_batch();
                const std::size_t chunk_cap = std::max<std::size_t>(1U, single_cap);
                const std::size_t n_frags = std::min<std::size_t>(15U, (f.size() + chunk_cap - 1U) / chunk_cap);
                if (++bcast_frag_seq_ == 0U) bcast_frag_seq_ = 1U;
                const std::uint8_t fid = bcast_frag_seq_;
                for (std::size_t fi = 0; fi < n_frags; ++fi) {
                    const std::size_t off = fi * chunk_cap;
                    const std::size_t len = std::min(chunk_cap, f.size() - off);
                    arq::Bytes part(f.begin() + static_cast<std::ptrdiff_t>(off),
                                    f.begin() + static_cast<std::ptrdiff_t>(off + len));
                    jobs.push_back(BcastTxJob{id, key, r, sender, {std::move(part)}, false, fid,
                                              static_cast<std::uint8_t>(fi),
                                              static_cast<std::uint8_t>(n_frags)});
                }
            } else {
                if (!batch.empty() && batch_bytes + vlen + f.size() > stream_cap) flush_batch();
                batch_bytes += vlen + f.size();
                batch.push_back(std::move(f));
            }
        }
        flush_batch();
        if (!jobs.empty()) jobs.back().emit_sent = true;
        for (auto& j : jobs) bcast_tx_queue_.push_back(std::move(j));
        return id;
    }

    std::vector<std::int64_t> take_sent() {
        return std::exchange(bcast_sent_, {});
    }

    std::vector<solo_host::HeardBurst> take_heard() {
        return std::exchange(bcast_heard_, {});
    }

    void set_max_cap(int c) { max_cap_ = std::clamp(c, 0, 2); }
    void set_access(int persist, double slot_s) {
        bcast_persist_ = std::clamp(persist, 0, 255);
        bcast_slot_s_ = std::max(0.01, slot_s);
    }

    std::array<double, BLOCK_8K> step(std::span<const double> rx_8k) {
        now_ += static_cast<double>(BLOCK_8K) / FS;
        std::array<double, BLOCK_8K> out{};
        t1_pending_ = false;

        // 1a. Build deferred TX burst on a fresh tick
        if (has_pending_build_) {
            has_pending_build_ = false;
            materialize_pending_tx();
        }

        // 1b. Start scheduled TX if due
        if (has_pending_tx_ && now_ >= pending_tx_time_) {
            has_pending_tx_ = false;
            tx_stream_grid_ = pending_tx_grid_;
            tx_stream_scfde_ = pending_tx_scfde_;
            tx_stream_cap_ = pending_tx_cap_;
            active_tx_submode_ = pending_tx_submode_;
            // every transmission streams: each build sets a grid or an SC-FDE spec
            tx_src_ = std::move(pending_tx_src_);
            tx_raw_pos_ = 0;
            tx_buf_.clear();
            tx_pos_ = 0;
            last_stream_chunk_t_ = -1.0;
            next_phase_after_tx_ = pending_tx_next_;
        }

        // 2. Streaming CPM/SC-FDE TX conditioning (0.5 s chunks; look-ahead when stream_tx_ is enabled)
        constexpr std::size_t TX_CHUNK = 4000;
        const std::size_t tx_rem = (tx_buf_.size() > tx_pos_) ? (tx_buf_.size() - tx_pos_) : 0U;
        const bool want_chunk = (tx_stream_grid_ != nullptr || tx_stream_scfde_ != nullptr) &&
                                (tx_raw_pos_ < tx_raw_size()) &&
                                (stream_tx_
                                     ? (tx_raw_pos_ == 0 ||
                                        (tx_rem <= TX_CHUNK && (now_ - last_stream_chunk_t_) >= 0.11))
                                     : (tx_pos_ >= tx_buf_.size()));
        if (want_chunk) {
            constexpr std::size_t OV = 512;
            const std::size_t c_start = tx_raw_pos_;
            const std::size_t c_end = std::min(tx_raw_size(), c_start + TX_CHUNK);
            const std::size_t s_lo = (c_start > OV) ? (c_start - OV) : 0;
            const std::size_t s_hi = std::min(tx_raw_size(), c_end + OV);
            std::vector<double> slice_buf;
            {
                EScope es(EngineProf::tx_build);
                std::vector<float> f(s_hi - s_lo);
                tx_src_->fill(s_lo, f.size(), f.data());  // at most 2 OV behind the last chunk's end (history 2048)
                slice_buf.assign(f.begin(), f.end());
            }
            const std::span<const double> slice(slice_buf);
            auto bp = condition_chunk_f(tx_stream_grid_, tx_stream_scfde_, tx_stream_cap_, slice, pep_);
            const std::size_t trim_l = c_start - s_lo;
            const std::size_t kept = c_end - c_start;
            const bool is_final = (c_end >= tx_raw_size());
            if (stream_tx_) {
                const std::size_t lead = (c_start == 0)
                    ? (static_cast<std::size_t>(std::llround(ptt_delay_s_ * FS)) + static_cast<std::size_t>(PAD_EDGE))
                    : 0U;
                const std::size_t trail = is_final ? static_cast<std::size_t>(PAD_EDGE) : 0U;
                std::vector<double> chunk(lead + kept + trail, 0.0);
                std::copy(bp.begin() + static_cast<std::ptrdiff_t>(trim_l),
                          bp.begin() + static_cast<std::ptrdiff_t>(trim_l + kept),
                          chunk.begin() + static_cast<std::ptrdiff_t>(lead));
                if (tx_pos_ >= tx_buf_.size()) {
                    tx_buf_.clear();
                    tx_pos_ = 0;
                } else if (tx_pos_ >= TX_CHUNK) {
                    tx_buf_.erase(tx_buf_.begin(), tx_buf_.begin() + static_cast<std::ptrdiff_t>(tx_pos_));
                    tx_pos_ = 0;
                }
                tx_buf_.insert(tx_buf_.end(), chunk.begin(), chunk.end());
                const bool is_open = (c_start == 0) && !is_final;
                const bool is_end = (c_start > 0) && is_final;
                tx_chunks_.push_back(SoloEngineF::TxChunk{
                    std::make_shared<const std::vector<double>>(std::move(chunk)), is_open, is_end});
                last_stream_chunk_t_ = now_;
            } else {
                tx_buf_.clear();
                if (c_start == 0) tx_buf_.insert(tx_buf_.end(), PAD_EDGE, 0.0);
                tx_buf_.insert(tx_buf_.end(), bp.begin() + static_cast<std::ptrdiff_t>(trim_l),
                               bp.begin() + static_cast<std::ptrdiff_t>(trim_l + kept));
                if (is_final) tx_buf_.insert(tx_buf_.end(), PAD_EDGE, 0.0);
                tx_pos_ = 0;
            }
            tx_raw_pos_ = c_end;
        }

        // 3. If transmitting, emit 80 TX samples (half-duplex: ignore RX)
        if (tx_pos_ < tx_buf_.size()) {
            const std::size_t end = std::min(tx_buf_.size(), tx_pos_ + static_cast<std::size_t>(BLOCK_8K));
            for (std::size_t i = tx_pos_; i < end; ++i) out[i - tx_pos_] = tx_buf_[i];
            tx_pos_ = end;
            const bool done_tx = (tx_pos_ >= tx_buf_.size()) && ((tx_stream_grid_ == nullptr && tx_stream_scfde_ == nullptr) || tx_raw_pos_ >= tx_raw_size());
            if (done_tx) {
                tx_buf_.clear();
                tx_pos_ = 0;
                tx_src_.reset();
                tx_raw_pos_ = 0;
                tx_stream_grid_ = nullptr;
                tx_stream_scfde_ = nullptr;
                active_tx_submode_.reset();
                if (active_bcast_tx_id_ > 0) {
                    if (active_bcast_emit_sent_) bcast_sent_.push_back(active_bcast_tx_id_);
                    active_bcast_tx_id_ = 0;
                    active_bcast_emit_sent_ = false;
                    last_bcast_tx_end_t_ = now_;
                    bcast_next_slot_t_ = now_;  // hold channel for immediate back-to-back continuation (Q27)
                }
                last_air_end_ = now_;
                clear_rx();
                phase_ = next_phase_after_tx_;
                last_scan_t_ = now_;
                const double tlat = tx_latency();
                if (phase_ == Phase::WAIT_CONN_ACK || phase_ == Phase::WAIT_DISC_ACK) {
                    // On a real host (stream_tx_ / tlat > 0), the peer's station adds a symmetric
                    // TX lead + PTT release + radio turnaround (~0.5-0.7 s) on top of our own tx_latency() (Q26).
                    const double peer_lat = (stream_tx_ || tlat > 0.0) ? std::max(0.5, tlat) : 0.0;
                    ack_check_at_ = now_ + TURN_S + tlat + tier1::burst_seconds() + 0.15;
                    wait_until_ = now_ + TURN_S + tlat + peer_lat + tier1::burst_seconds() + 1.0;
                } else if (phase_ == Phase::WAIT_DATA_ACK) {
                    const double j_lo = (continuing_ && !is_caller_) ? 4.5 : 0.5;
                    const double j_hi = (continuing_ && !is_caller_) ? 9.0 : (continuing_ ? 2.5 : 2.0);
                    ack_check_at_ = now_ + TURN_S + tlat + tier1::burst_seconds() + 0.15;
                    const std::size_t peer_rem = continuing_
                        ? 1U
                        : ((got_.size() < payload_.size()) ? (payload_.size() - got_.size()) : 1U);
                    const double peer_retx_s = 3.5 + burst_air_s(next_rung(rung_), peer_rem, multi_burst_, continuing_) + 2.5;
                    wait_until_ = now_ + TURN_S + tlat + peer_retx_s + draw_real(j_lo, j_hi);
                } else if (phase_ == Phase::WAIT_PEER_DATA) {
                    ack_check_at_ = now_ + TURN_S + tlat + tier1::burst_seconds() + 0.15;
                    const std::size_t peer_rem = continuing_
                        ? 1024U
                        : ((got_.size() < payload_.size()) ? (payload_.size() - got_.size()) : 1U);
                    wait_until_ = now_ + TURN_S + tlat + burst_air_s(rung_, peer_rem, multi_burst_, continuing_) + 2.0 + draw_real(0.0, 1.0);
                } else if (phase_ == Phase::CONNECTED_IDLE) {
                    on_enter_connected_idle();
                } else if (phase_ == Phase::WAIT_DISC) {
                    last_idle_t1_scan_t_ = now_;
                } else if (phase_ == Phase::CLOSED) {
                    finish_close();
                }
            }
            channel_busy_now_.store(false, std::memory_order_relaxed);
            return out;
        }

        // 3b. Update fast/floor RX energy tracker (50 ms burst carrier sense for CONNECTED_IDLE, Q17 #5)
        {
            double p_blk = 0.0;
            for (double s : rx_8k) p_blk += s * s;
            p_blk /= static_cast<double>(std::max<std::size_t>(1, rx_8k.size()));
            // On solo-host (stream_tx_), Station zeroes RX while Transmitter plays the TX tail + PTT-off
            // delay; ignore pure-zero muted blocks during startup/TX-tail so they never poison rx_floor_pwr_
            // to 0 and trap rx_energy_busy() for ~25 s when the radio's noise floor returns (Q24 #1).
            const bool tx_tail_muted = stream_tx_ && (p_blk <= 1e-15) &&
                                       (now_ < 2.0 || (now_ - last_air_end_) < std::max(1.5, tx_latency() + 1.0));
            if (!tx_tail_muted) {
                rx_fast_pwr_ = (rx_pwr_inited_) ? (0.75 * rx_fast_pwr_ + 0.25 * p_blk) : p_blk;
                if (!rx_pwr_inited_) {
                    rx_floor_pwr_ = p_blk;
                    rx_pwr_inited_ = true;
                } else if (p_blk > 1e-15 && p_blk < rx_floor_pwr_) {
                    rx_floor_pwr_ = 0.90 * rx_floor_pwr_ + 0.10 * p_blk;
                } else if (rx_floor_pwr_ >= 1e-10 && p_blk <= 3.0 * rx_floor_pwr_) {
                    // Steady noise/QRM within ~5 dB of floor: adapt within ~2 s.
                    rx_floor_pwr_ = 0.995 * rx_floor_pwr_ + 0.005 * p_blk;
                } else if (p_blk > 1e-15) {
                    // Active burst (>+5 dB above floor): freeze/creep at ~100 s time constant so a 25 s burst
                    // never fools the floor (BUSY_LIMIT_S bounds a permanent carrier).
                    rx_floor_pwr_ = 0.9999 * rx_floor_pwr_ + 0.0001 * p_blk;
                }
            }
        }

        // 3b. Append RX audio into bounded 30 s ring
        for (double v : rx_8k) rx_f_.push_back(static_cast<float>(v));
        rx_total_samps_ += static_cast<std::int64_t>(rx_8k.size());
        // Every grid's tracker keeps up a block at a time: fed only on its grid's turn, a tracker caught up about 16 s
        // of audio in one step (1.18 s on the S3, 2026-11-28, s3a_5_stream). The rows are the same either way.
        for (auto& [gname, cs] : cpm_) {
            if (!cs.track) continue;
            EScope es(EngineProf::track);
            cs.track->feed(rx_f_, rx_origin_);
        }
        constexpr std::size_t MAX_RX = 30 * config::FS;
        step_conn_scans();
        step_cpm_finds();
        step_t1_jobs();
        constexpr std::size_t RX_HOLD_MAX = 5 * config::FS;  // a tier-1 search may hold a trim this long, then drops
        if (rx_f_.size() > MAX_RX + RX_HOLD_MAX) t1_jobs_.clear();
        // Every job that holds the buffer, a lock's stream included, goes past RX_HOLD_LIMIT: the buffer's growth is
        // bounded (its capacity is reserved for this at construction, so it never reallocates).
        if (rx_f_.size() > MAX_RX + RX_HOLD_LIMIT) {
            drop_rx_jobs();
            for (auto& [gname, cs] : cpm_) cs.stream.reset(), cs.lock.reset();
        }
        if (rx_f_.size() > MAX_RX + 4000 && !rx_jobs_active()) {
            EScope es(EngineProf::rx_trim);
            const std::size_t drop = rx_f_.size() - MAX_RX;
            rx_f_.erase(rx_f_.begin(), rx_f_.begin() + static_cast<std::ptrdiff_t>(drop));
            rx_origin_ += static_cast<std::int64_t>(drop);
        }

        // 3c. Feed stateful L2-resident SC-FDE detector every 10 ms block
        const bool in_data_rx = (phase_ == Phase::WAIT_DATA || phase_ == Phase::WAIT_PEER_DATA ||
                                 phase_ == Phase::WAIT_DATA_ACK || phase_ == Phase::CONNECTED_IDLE ||
                                 phase_ == Phase::WAIT_DISC);
        const bool bcast_rx = continuing_ && !bcast_groups_.empty() &&
                              (phase_ == Phase::IDLE || phase_ == Phase::LISTEN);
        const bool want_conn_ack_scfde = (phase_ == Phase::WAIT_CONN_ACK && cap_ >= 2);
        // In WAIT_DISC the peer only retransmits its last rung or steps down, never steps up to SC-FDE (Q16).
        const bool scfde_up = (phase_ != Phase::WAIT_DISC) && multi_burst_ &&
                              !is_scfde_rung(rung_) && is_scfde_rung(prev_rung(rung_)) &&
                              cpm_step_up_possible(LADDER[static_cast<std::size_t>(rung_)].name,
                                                   LADDER[static_cast<std::size_t>(prev_rung(rung_))].name,
                                                   std::max(0.0, last_cpm_spread_ - 2.5));
        const bool bcast_in_session = continuing_ && !bcast_groups_.empty() && in_data_rx && (phase_ != Phase::WAIT_DISC);
        const bool scfde_listen = (in_data_rx && ((is_scfde_rung(rung_) && (agreed_cap_ == 0 || is_sc2000_rung(rung_))) || scfde_up)) || bcast_rx || bcast_in_session;
        if (want_conn_ack_scfde || scfde_listen) {
            const char* want_band = (!want_conn_ack_scfde && (bcast_rx ? (cap_ == 0) : (agreed_cap_ == 0))) ? "sc500" : "sc2000";
            const double det_cfo = bcast_rx ? 0.0 : peer_cfo_;
            if (!scfde_det_ || scfde_band_ != want_band) {
                scfde_band_ = want_band;
                scfde_det_ = make_scfde_detector(want_band, det_cfo);
                scfde_det_dirty_ = false;
                scfde_pending_.clear();
                scfde_wait_end_.clear();
                pending_scfde_decs_.clear();
                scfde_active_end_ = 0;
            } else if (scfde_det_dirty_) {
                // Reuse the existing StreamDetectorF via reset() instead of freeing and re-allocating its
                // ~2 MB z_mf_ring in PSRAM and rebuilding LDPC graphs (~380 ms) on every turnaround.
                scfde_det_->reset(det_cfo);
                scfde_det_dirty_ = false;
                scfde_pending_.clear();
                scfde_wait_end_.clear();
                pending_scfde_decs_.clear();
                scfde_active_end_ = 0;
            }
            std::array<float, BLOCK_8K> rx_f{};
            for (std::size_t i = 0; i < rx_8k.size() && i < rx_f.size(); ++i) rx_f[i] = static_cast<float>(rx_8k[i]);
            EScope es(EngineProf::scfde_feed);
            const auto trigs = scfde_det_->feed(std::span<const float>(rx_f.data(), std::min(rx_8k.size(), rx_f.size())));
            for (const auto& t : trigs) {
                if (t.start < scfde_active_end_) continue;
                scfde_pending_.push_back(t);
                scfde_wait_end_.push_back(scfde_det_->burst_end_sample(t, 1));
            }
        }

        // 3d. Advance any confirmed CPM lock's cpm::Stream on a fresh 10 ms tick
        if (in_data_rx || bcast_rx) {
            const std::int64_t rx_end_abs = rx_origin_ + static_cast<std::int64_t>(rx_f_.size());
            for (auto& [gname, cs] : cpm_) {
                if (!cs.lock.has_value() || cs.lock->wait) continue;
                if (!cs.stream) {
                    const std::int64_t base_rel = std::max<std::int64_t>(0, cs.abs_start - rx_origin_ - 512);
                    if (cs.abs_start - rx_origin_ < 0) {
                        cs.lock.reset();
                        continue;
                    }
                    cpm::Lock lk_rel = *cs.lock;
                    lk_rel.start = (cs.abs_start - rx_origin_) - base_rel;
                    lk_rel.end = (cs.abs_end - rx_origin_) - base_rel;
                    lk_rel.header_end = (cs.abs_hdr_end - rx_origin_) - base_rel;
                    cs.stream = std::make_unique<LockRx>();
                    cs.stream->abs_base = rx_origin_ + base_rel;
                    cs.stream->rx = std::make_unique<ReceiveF>(*cpm::grid(gname.c_str()), lk_rel);
                    cs.stream->step(rx_view(cs.stream->abs_base));
                    cs.stream_fed = rx_end_abs;
                } else if (rx_end_abs > cs.stream_fed) {
                    cs.stream->step(rx_view(cs.stream->abs_base));
                    cs.stream_fed = rx_end_abs;
                }
            }
            if (step_pending_cpm_decode() || step_pending_scfde_decode()) {
                update_channel_busy();
                return out;
            }
        }

        if (!bcast_reasm_.empty()) sweep_bcast_reasm();
        update_channel_busy();

        // 4. State machine
        if (phase_ == Phase::IDLE) {
            const bool conn_tick = continuing_ && (now_ - last_scan_t_ >= 0.25);
            if (conn_tick) {
                last_scan_t_ = now_;
                const char* gname = ((scan_tick_++ & 1) == 0) ? "c8r50" : "c16r25";
                try_rx_connect_idle_nak(gname);
                if (phase_ != Phase::IDLE) return out;
            }
            if (bcast_rx) {
                if (scfde_due()) try_rx_bcast_scfde();
                const double bcast_cadence = rx_preamble_active() ? 0.50 : 0.75;
                if (!conn_tick && now_ - last_bcast_cpm_scan_t_ >= bcast_cadence && (now_ - last_scan_t_ >= 0.12)) {
                    last_bcast_cpm_scan_t_ = now_;
                    try_rx_bcast_cpm();
                }
                if (try_tx_bcast()) return out;
            }
        } else if (phase_ == Phase::LISTEN) {
            const bool conn_tick = (now_ - last_scan_t_ >= 0.25);
            if (conn_tick) {
                last_scan_t_ = now_;
                const char* gname = ((scan_tick_++ & 1) == 0) ? "c8r50" : "c16r25";
                if (try_rx_connect(std::nullopt, gname)) return out;
            }
            if (bcast_rx) {
                if (scfde_due()) try_rx_bcast_scfde();
                const double bcast_cadence = rx_preamble_active() ? 0.50 : 0.75;
                if (!conn_tick && now_ - last_bcast_cpm_scan_t_ >= bcast_cadence && (now_ - last_scan_t_ >= 0.12)) {
                    last_bcast_cpm_scan_t_ = now_;
                    try_rx_bcast_cpm();
                }
                if (try_tx_bcast()) return out;
            }
        } else if (phase_ == Phase::WAIT_CONN_ACK) {
            if (scfde_due() && try_rx_scfde_connect_ack()) {
                clear_rx();
                on_caller_connected();
                return out;
            }
            if (now_ >= ack_check_at_) {
                constexpr std::array<double, 3> cfos = {0.0, 25.0, -25.0};
                const double f_try = cfos[static_cast<std::size_t>(conn_ack_cfo_idx_)];
                if (continuing_) {
                    const std::int64_t hi_max = static_cast<std::int64_t>(rx_f_.size()) -
                                                static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
                    if (hi_max > 0) {
                        const std::int64_t hi = std::min<std::int64_t>(hi_max, reply_window_hi());
                        const std::array<std::uint32_t, 2> keys = {
                            wire::tier1_key(session_key_, 1, 0),
                            wire::tier1_key(session_key_, 1, 1),
                        };
                        const std::array<double, 1> f1 = {f_try};
                        const auto mk = t1_paced(T1Site::conn_ack, 0, hi, f1, keys, false);
                        if (t1_pending_) return out;
                        if (mk.has_value()) {
                            const auto d = wire::unpack_tier1_reply(mk->rx.msg);
                            if (mk->key_index == 0 && d.rtype == "CONNECT_ACK") {
                                connected_ = true;
                                agreed_cap_ = d.cap_agreed;
                                peer_cfo_ = mk->rx.cfo;
                                rung_ = rung_from_mode6(d.mode6);
                                emit_burst_log("tier1", 1, false, std::nullopt, 1, 0);
                                clear_rx();
                                on_caller_connected();
                                return out;
                            }
                            if (mk->key_index == 1 && d.rtype == "CONNECT_NAK" &&
                                d.nonce_low == static_cast<int>(nonce_ & 0xFU)) {
                                clear_rx();
                                close_with_reason(nak_reason_str(d.reason));
                                return out;
                            }
                        }
                    }
                } else {
                    const std::array<double, 1> c1 = {f_try};
                    const auto res = try_rx_tier1(1, 0, c1);
                    if (t1_pending_) return out;
                    if (res.has_value()) {
                        const auto d = wire::unpack_tier1_reply(res->msg);
                        if (d.rtype == "CONNECT_ACK") {
                            connected_ = true;
                            agreed_cap_ = d.cap_agreed;
                            peer_cfo_ = res->cfo;
                            rung_ = rung_from_mode6(d.mode6);
                            clear_rx();
                            send_data(Phase::WAIT_PEER_DATA);
                            return out;
                        }
                    }
                }
                ++conn_ack_cfo_idx_;
                if (conn_ack_cfo_idx_ >= static_cast<int>(cfos.size())) {
                    conn_ack_cfo_idx_ = 0;
                    if (now_ >= wait_until_) {
                        clear_rx();
                        if (continuing_ && conn_attempt_ >= max_connect_tries_) {
                            close_with_reason("NO_ANSWER");
                        } else {
                            send_connect();
                        }
                    } else {
                        // Simulator mode (zero station latency) starts the final 3-CFO sweep 0.28 s before
                        // wait_until_ to preserve 3a8d69f's awgn-21 retry cadence; real/continuing stations
                        // run the final 3-CFO sweep at/after wait_until_ so a delayed ACK is never truncated (Q26).
                        const bool sim_fast_cadence = !continuing_ && !stream_tx_ && tx_latency() == 0.0;
                        ack_check_at_ = sim_fast_cadence ? std::max(now_ + 0.15, wait_until_ - 0.28) : wait_until_;
                    }
                } else {
                    // Space the 3 CFO tier-1 checks so they don't stack in 3 consecutive 10 ms ticks (Q20).
                    ack_check_at_ = now_ + 0.15;
                }
            }
        } else if (phase_ == Phase::CONNECTED_IDLE) {
            if (check_session_watchdogs()) return out;
            const bool tick = (now_ - last_scan_t_ >= 0.50);
            if (tick) {
                last_scan_t_ = now_;
                ++scan_tick_;
            }
            if (tick ? try_rx_data() : (scfde_due() && try_rx_scfde())) {
                on_rx_data_complete(false);
                return out;
            }
            // Staggered tier1 scan (+0.25 s, every 0.75 s): DISC / KEEPALIVE / KEEPALIVE_ACK.
            // Skip while actively receiving a data burst (half-duplex peer cannot send tier-1 simultaneously, Q20).
            const bool t1_due = !tick && !channel_busy() && now_ - last_idle_t1_scan_t_ >= 0.75 && (now_ - last_scan_t_ >= 0.20);
            if (t1_due || t1_running(T1Site::idle_t1)) {  // a running search is asked each tick: no late reply
                if (t1_due) last_idle_t1_scan_t_ = now_;
                if (try_rx_idle_tier1(t1_due)) return out;
            }
            // Staggered CONNECT scan (+0.35 s): every 0.75 s before first peer data (so a lost
            // CONNECT_ACK retry is answered inside the caller's reply window), every 2.0 s thereafter.
            const double conn_scan_period = (!is_caller_ && rx_delivered_ == 0) ? 0.75 : 2.0;
            if (!tick && now_ - last_idle_conn_scan_t_ >= conn_scan_period && (now_ - last_scan_t_ >= 0.35)) {
                last_idle_conn_scan_t_ = now_;
                if (try_rx_connect_connected()) {
                    return out;
                }
            }
            // Keepalive reply timeout
            if (is_caller_ && keepalive_pending_ && now_ >= keepalive_deadline_) {
                keepalive_pending_ = false;
                schedule_next_keepalive();
            }
            // Outbound TX initiation from CONNECTED_IDLE
            if (want_disc_ && tx_written_ == tx_ack_bytes_) {
                initiate_disc(want_disc_reason_);
                return out;
            }
            const bool busy_rx = rx_preamble_active() || rx_energy_busy();
            if (!busy_rx) busy_wait_since_ = -1.0;
            const bool caller_clear = !busy_rx || (busy_wait_since_ >= 0.0 && now_ - busy_wait_since_ >= BUSY_LIMIT_S);
            if (tx_written_ > tx_ack_bytes_) {
                const double coalesce = chat_ ? 0.0 : COALESCE_S;
                if (is_caller_) {
                    if (!keepalive_pending_ && now_ >= tx_queued_at_ + coalesce) {
                        if (caller_clear) {
                            busy_wait_since_ = -1.0;
                            clear_rx();
                            send_continuing_data();
                            return out;
                        }
                        if (busy_wait_since_ < 0.0) busy_wait_since_ = now_;
                    }
                } else {
                    if (!busy_rx && now_ >= std::max(tx_queued_at_ + coalesce, wake_ready_at_)) {
                        ++wake_tries_;
                        clear_rx();
                        send_continuing_data();
                        return out;
                    }
                }
            } else if (is_caller_ && !keepalive_pending_ && now_ >= next_keepalive_at_) {
                if (caller_clear) {
                    busy_wait_since_ = -1.0;
                    send_keepalive();
                    return out;
                }
                if (busy_wait_since_ < 0.0) busy_wait_since_ = now_;
            }
        } else if (phase_ == Phase::WAIT_DATA) {
            const bool tick = now_ - last_scan_t_ >= 0.50;
            if (tick) {
                last_scan_t_ = now_;
                ++scan_tick_;
                resync_due_ = idx_ == 1 && got_.empty() && (scan_tick_ % 2 == 0);
            }
            if (tick ? try_rx_data() : (scfde_due() && try_rx_scfde())) {
                on_rx_data_complete(false);
            } else if (!tick && resync_due_ && now_ - last_scan_t_ >= RESYNC_OFFSET_S) {
                resync_due_ = false;
                if (rx_f_.size() >= static_cast<std::size_t>(2.8 * FS) && try_rx_connect(peer_cfo_)) {
                    return out;
                }
            }
        } else if (phase_ == Phase::WAIT_PEER_DATA) {
            if (continuing_ && check_session_watchdogs()) return out;
            const bool tick = now_ - last_scan_t_ >= 0.50;
            if (tick) {
                last_scan_t_ = now_;
                ++scan_tick_;
            }
            if (tick ? try_rx_data() : (scfde_due() && try_rx_scfde())) {
                on_rx_data_complete(true);
                return out;
            }
            const bool disc_due = continuing_ && !tick && !channel_busy() && now_ - last_idle_t1_scan_t_ >= 0.75 && (now_ - last_scan_t_ >= 0.20);
            if (disc_due || t1_running(T1Site::disc_only)) {  // a running search is asked each tick: no late reply
                if (disc_due) last_idle_t1_scan_t_ = now_;
                if (try_rx_disc_only(false, disc_due)) return out;
            }
            // a running ACK search is asked each tick (not only on the 0.5 s scan tick): no late answer
            if (multi_burst_ && (continuing_ || got_.size() >= payload_.size()) && (tick || t1_running(T1Site::rx_t1_linked)) &&
                now_ >= ack_check_at_) {
                if (try_handle_data_ack()) return out;
            }
            if (tick && now_ >= wait_until_ && !rx_preamble_active() && !t1_pending_) {
                if (continuing_ && on_data_timeout()) return out;
                step_down_rung();
                clear_rx();
                if (continuing_) send_continuing_data();
                else send_data(Phase::WAIT_PEER_DATA);
            }
        } else if (phase_ == Phase::WAIT_DATA_ACK) {
            if (continuing_ && check_session_watchdogs()) return out;
            const bool tick = now_ - last_scan_t_ >= 0.50;
            if (tick) {
                last_scan_t_ = now_;
                ++scan_tick_;
            }
            if (tick ? try_rx_data() : (scfde_due() && try_rx_scfde())) {
                on_rx_data_complete(false);
                return out;
            }
            const bool disc_due = continuing_ && !tick && !channel_busy() && now_ - last_idle_t1_scan_t_ >= 0.75 && (now_ - last_scan_t_ >= 0.20);
            if (disc_due || t1_running(T1Site::disc_only)) {  // a running search is asked each tick: no late reply
                if (disc_due) last_idle_t1_scan_t_ = now_;
                if (try_rx_disc_only(false, disc_due)) return out;
            }
            if ((tick || t1_running(T1Site::rx_t1_linked)) && now_ >= ack_check_at_) {  // as WAIT_PEER_DATA
                if (try_handle_data_ack()) return out;
            }
            if (tick && now_ >= wait_until_ && !rx_preamble_active() && !t1_pending_) {
                if (continuing_ && on_data_timeout()) return out;
                step_down_rung();
                clear_rx();
                if (continuing_) send_continuing_data();
                else send_data(Phase::WAIT_DATA_ACK);
            }
        } else if (phase_ == Phase::WAIT_DISC) {
            // Stay receptive to peer data retransmissions in case our final ACK was lost (Q12).
            const bool tick = (now_ - last_scan_t_ >= 0.50);
            if (tick) {
                last_scan_t_ = now_;
                ++scan_tick_;
            }
            if (tick ? try_rx_data() : (scfde_due() && try_rx_scfde())) {
                on_rx_data_complete(false);
                return out;
            }
            const bool disc_due = idx_ == 1 && !tick && now_ - last_idle_t1_scan_t_ >= 0.75 && (now_ - last_scan_t_ >= 0.20);
            if (disc_due || t1_running(T1Site::idle_disc)) {  // a running search is asked each tick: no late reply
                if (disc_due) last_idle_t1_scan_t_ = now_;
                const std::int64_t hi = static_cast<std::int64_t>(rx_f_.size()) - static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
                if (hi > 0) {
                    const std::int64_t lo = std::max<std::int64_t>(0, hi - 8000);
                    const std::array<std::uint32_t, 4> keys = {
                        wire::tier1_key(session_key_, 0, 51),
                        wire::tier1_key(session_key_, 0, 52),
                        wire::tier1_key(session_key_, 0, 53),
                        wire::tier1_key(session_key_, 0, 54),
                    };
                    const std::array<double, 1> f1 = {peer_cfo_};
                    const auto mk = t1_paced(T1Site::idle_disc, lo, hi, f1, keys, disc_due);
                    if (mk.has_value()) {
                        const int ep = static_cast<int>(mk->key_index) + 1;
                        const auto d = wire::unpack_tier1_reply(mk->rx.msg);
                        if (d.rtype == "DISC") {
                            const auto t1_key = wire::tier1_key(session_key_, 1, 60 + ep);
                            clear_rx();
                            schedule_tx_tier1(wire::pack_disc_ack(ep, d.reason), t1_key, agreed_cap_, TURN_S, Phase::CLOSED);
                        }
                    }
                }
            }
        } else if (phase_ == Phase::WAIT_DISC_ACK) {
            if (continuing_ && now_ - last_heard_ >= LINK_LOST_S) {
                close_with_reason(std::string(disc_reason_str(disc_reason_)) + " unconfirmed");
                return out;
            }
            if (now_ >= wait_until_) {
                const int pdir = continuing_ ? peer_dir() : 1;
                const auto res = try_rx_tier1_linked(pdir, 60 + disc_attempt_, 0);
                if (t1_pending_) return out;
                if (res.has_value()) {
                    const auto d = wire::unpack_tier1_reply(res->msg);
                    if (d.rtype == "DISC_ACK") {
                        if (continuing_) close_with_reason(disc_reason_str(disc_reason_));
                        else {
                            phase_ = Phase::CLOSED;
                            closed_ = true;
                        }
                        return out;
                    }
                }
                if (continuing_ && try_rx_disc_only(/*simultaneous=*/true)) return out;
                if (t1_pending_) return out;
                clear_rx();
                send_disc();
            }
        }

        return out;
    }

private:
    int my_dir() const { return is_caller_ ? 0 : 1; }
    int peer_dir() const { return is_caller_ ? 1 : 0; }
    double tx_latency() const { return tx_latency_s_.load(std::memory_order_relaxed); }
    std::int64_t reply_window_hi() const {
        const double tlat = tx_latency();
        const double peer_lat = (stream_tx_ || tlat > 0.0) ? std::max(0.5, tlat) : 0.0;
        return REPLY_WINDOW_HI + static_cast<std::int64_t>(std::llround((tlat + peer_lat) * FS));
    }

    bool matches_my_call(std::uint32_t u32, bool is_hash) const {
        if (wire::call_matches(u32, is_hash, call_)) return true;
        for (const auto& a : aliases_) {
            if (wire::call_matches(u32, is_hash, a)) return true;
        }
        return false;
    }

    void update_channel_busy() {
        const bool b = !scfde_pending_.empty() || !pending_scfde_decs_.empty() || has_confirmed_cpm_lock();
        channel_busy_now_.store(b, std::memory_order_relaxed);
    }

    void emit_burst_log(std::string_view submode, int n_cw, bool lost, std::optional<double> snr_db,
                        int decoded, int failed) {
        last_rx_activity_t_ = now_;
        if (on_burst_) {
            arq::BurstHeard bh;
            bh.t = now_;
            bh.submode = std::string(submode);
            bh.n_cw = n_cw;
            bh.lost = lost;
            bh.snr_db = lost ? std::nullopt : snr_db;
            on_burst_(bh);
        }
        if (on_decoded_ && !lost) {
            on_decoded_(decoded, failed);
        }
    }

    void reset_session_state() {
        connected_ = false;
        sent_acked_ = false;
        closed_ = false;
        peer_.clear();
        callee_.clear();
        payload_.clear();
        got_.clear();
        rx_out_.clear();
        rx_ooo_.clear();
        tx_base_off_ = 0;
        tx_written_ = 0;
        tx_ack_bytes_ = 0;
        tx_sent_ends_.clear();
        rx_delivered_ = 0;
        peer_rx_mask_ = 0;
        peer_ack_rung_ = -1;
        tx_cw_cache_.clear();
        scfde_soft_bank_.clear();
        scfde_ever_ok_ = false;
        scfde_floor_retries_ = 0;
        init_spread_est_ = 0.0;
        scfde_mer_ewma_ = 0.0;
        scfde_mer_inited_ = false;
        scfde_fade_ewma_ = 0.0;
        scfde_fade_inited_ = false;
        clean_streak_ = 0;
        streak_rung_ = -1;
        cpm_meas_.reset();
        last_cpm_spread_ = 0.0;
        stepup_from_ = -1;
        stepup_to_ = -1;
        stepup_fails_.fill(0);
        session_snr_.reset();
        conn_attempt_ = 0;
        disc_attempt_ = 0;
        want_disc_ = false;
        want_disc_reason_ = wire::DISC_CLIENT;
        disc_reason_ = wire::DISC_CLIENT;
        pending_close_reason_.clear();
        keepalive_epoch_ = 0;
        keepalive_pending_ = false;
        wake_tries_ = 0;
        no_progress_bursts_ = 0;
        busy_wait_since_ = -1.0;
        tier1_cache_.clear_all();
    }

    void close_with_reason(std::string reason) {
        connected_ = false;
        closed_ = true;
        phase_ = Phase::CLOSED;
        clear_rx();
        events_.push_back("DISCONNECTED " + reason);
    }

    void finish_close() {
        connected_ = false;
        closed_ = true;
        if (continuing_ && !pending_close_reason_.empty()) {
            events_.push_back("DISCONNECTED " + pending_close_reason_);
            pending_close_reason_.clear();
        }
    }

    std::uint16_t draw_nonce() {
        // Portable across libc++ / libstdc++ (Q21): mt19937_64 output is standardized, std::uniform_* is not.
        return static_cast<std::uint16_t>(1U + (rng_() % 0xFFFEU));
    }

    double draw_real(double lo, double hi) {
        // Exact 53-bit uniform draw in [lo, hi), portable across libc++ / libstdc++ (Q21).
        const double u01 = static_cast<double>(rng_() >> 11) * 0x1.0p-53;
        return lo + (hi - lo) * u01;
    }

    void schedule_next_keepalive() {
        next_keepalive_at_ = now_ + draw_real(KEEPALIVE_LO_S, KEEPALIVE_HI_S);
    }

    void arm_callee_wake() {
        const int shift = std::min(wake_tries_, 4);
        wake_ready_at_ = std::max(now_, last_air_end_ + WAKE_GUARD_S + draw_real(0.0, WAKE_JITTER_S * static_cast<double>(1 << shift)));
    }

    void on_enter_connected_idle() {
        last_idle_t1_scan_t_ = now_;
        last_idle_conn_scan_t_ = now_;
        if (is_caller_) {
            if (keepalive_pending_) {
                // Start the KEEPALIVE_ACK deadline after our KEEPALIVE finishes transmitting
                // (covers callee's 0.75 s idle scan cadence + TURN_S + tx_latency + tier1 burst + margin).
                keepalive_deadline_ = now_ + 0.75 + TURN_S + tx_latency() + tier1::burst_seconds() + 2.5;
            } else {
                schedule_next_keepalive();
            }
        } else if (tx_written_ > tx_ack_bytes_) {
            arm_callee_wake();
        }
    }

    void on_caller_connected() {
        last_heard_ = now_;
        last_data_t_ = now_;
        last_rx_activity_t_ = now_;
        if (continuing_) {
            events_.push_back("CONNECTED " + peer_);
            if (tx_written_ > tx_ack_bytes_) {
                send_continuing_data();
            } else {
                phase_ = Phase::CONNECTED_IDLE;
                last_scan_t_ = now_;
                on_enter_connected_idle();
            }
        } else {
            send_data(Phase::WAIT_PEER_DATA);
        }
    }

    bool check_session_watchdogs() {
        const bool active_xfer = (phase_ == Phase::WAIT_DATA_ACK || phase_ == Phase::WAIT_PEER_DATA ||
                                  tx_written_ > tx_ack_bytes_ || !rx_ooo_.empty() ||
                                  (rx_delivered_ == 0 && tx_ack_bytes_ == 0) ||
                                  (now_ - last_rx_activity_t_ < 120.0));
        const double link_lost_s = active_xfer ? ACTIVE_LINK_LOST_S : LINK_LOST_S;
        if (now_ - last_heard_ >= link_lost_s) {
            close_with_reason("LINK_LOST");
            return true;
        }
        const double effective_idle_s = is_caller_ ? idle_close_s_ : (idle_close_s_ + CALLEE_IDLE_MARGIN_S);
        const double rx_grace_s = std::min(IDLE_RX_GRACE_S, idle_close_s_ * 0.5);
        if (phase_ == Phase::CONNECTED_IDLE && !channel_busy() && !rx_preamble_active() && !rx_energy_busy() &&
            rx_ooo_.empty() &&
            now_ - last_data_t_ >= effective_idle_s && now_ - last_rx_activity_t_ >= rx_grace_s) {
            initiate_disc(wire::DISC_IDLE);
            return true;
        }
        return false;
    }

    bool on_data_timeout() {
        const int nxt = next_rung(rung_);
        if (nxt == rung_) {
            if (++no_progress_bursts_ >= MAX_NO_PROGRESS_BURSTS) {
                close_with_reason("LINK_FAILED no progress");
                return true;
            }
        }
        return false;
    }

    void initiate_disc(int reason) {
        disc_reason_ = reason;
        disc_attempt_ = 0;
        disc_started_at_ = now_;
        want_disc_ = false;
        clear_rx();
        send_disc();
    }

    void send_keepalive() {
        ++keepalive_epoch_;
        const int ep = keepalive_epoch_ & 0x7F;
        const auto key = wire::tier1_key(session_key_, 0, 30 + (ep & 7));
        keepalive_pending_ = true;
        keepalive_deadline_ = now_ + 2.0 * tier1::burst_seconds() + TURN_S + tx_latency() + 4.0;
        clear_rx();
        schedule_tx_tier1(wire::pack_keepalive(ep), key, agreed_cap_, 0.0, Phase::CONNECTED_IDLE);
    }

    void send_continuing_data(double turn_s = TURN_S) {
        const auto offs = select_tx_offsets(rung_, tx_written_, tx_ack_bytes_, peer_rx_mask_, peer_ack_rung_, true);
        const int net_pb = std::max(1, rung_cw_payload_bytes(rung_) - rung_multi_hdr_bytes(rung_, true));
        const std::uint64_t last_off = offs.empty() ? tx_written_ : offs.back();
        const std::uint64_t end_off = std::min(tx_written_, last_off + static_cast<std::uint64_t>(net_pb));
        if (end_off > tx_ack_bytes_ &&
            std::find(tx_sent_ends_.begin(), tx_sent_ends_.end(), end_off) == tx_sent_ends_.end()) {
            tx_sent_ends_.push_back(end_off);
        }
        bool any_left_after = false;
        if (last_off < tx_written_) {
            const std::uint16_t mask = (peer_ack_rung_ == rung_) ? peer_rx_mask_ : 0U;
            for (int k = 0; ; ++k) {
                const std::uint64_t off = tx_ack_bytes_ + static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(net_pb);
                if (off >= tx_written_) break;
                if (off <= last_off) continue;
                if (k >= 1 && k <= 16 && ((mask >> (k - 1)) & 1U) != 0U) continue;
                any_left_after = true;
                break;
            }
        }
        const Phase next_p = (tx_written_ == tx_ack_bytes_)
            ? Phase::CONNECTED_IDLE
            : ((!any_left_after && rx_ooo_.empty()) ? Phase::WAIT_DATA_ACK : Phase::WAIT_PEER_DATA);
        send_data(next_p, turn_s);
    }

    bool try_rx_disc_only(bool simultaneous = false, bool restart = true) {
        const std::int64_t hi = static_cast<std::int64_t>(rx_f_.size()) -
                                static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
        if (hi <= 0) return false;
        const std::int64_t lo = std::max<std::int64_t>(0, hi - 5600);
        const int pdir = peer_dir();
        // Continuing mode sends at most DISC_TRIES = 3 epochs (51..53; Q25).
        const std::array<std::uint32_t, 3> keys = {
            wire::tier1_key(session_key_, pdir, 51),
            wire::tier1_key(session_key_, pdir, 52),
            wire::tier1_key(session_key_, pdir, 53),
        };
        const std::array<double, 1> f1 = {peer_cfo_};
        const auto mk = t1_paced(T1Site::disc_only, lo, hi, f1, keys, restart);
        if (!mk.has_value()) return false;
        const auto d = wire::unpack_tier1_reply(mk->rx.msg);
        if (d.rtype != "DISC") return false;
        const int ep = static_cast<int>(mk->key_index) + 1;
        const auto ack_key = wire::tier1_key(session_key_, my_dir(), 60 + ep);
        pending_close_reason_ = simultaneous ? disc_reason_str(disc_reason_) : "PEER";
        clear_rx();
        schedule_tx_tier1(wire::pack_disc_ack(ep, d.reason), ack_key, agreed_cap_, TURN_S, Phase::CLOSED);
        return true;
    }

    bool try_rx_idle_tier1(bool restart = true) {
        // Single-pass tier1 scan over [lo, hi) for DISC + KEEPALIVE / KEEPALIVE_ACK (avoids running
        // the cpm::bins / tone_llr front-end twice per CONNECTED_IDLE scan tick, Q20).
        const std::int64_t hi = static_cast<std::int64_t>(rx_f_.size()) -
                                static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
        if (hi <= 0) return false;
        const std::int64_t lo = std::max<std::int64_t>(0, hi - 5600);
        const int pdir = peer_dir();
        std::array<std::uint32_t, 11> keys{};
        std::size_t n_keys = 3;
        for (int i = 0; i < 3; ++i) {
            keys[static_cast<std::size_t>(i)] = wire::tier1_key(session_key_, pdir, 51 + i);
        }
        const int ka_ep = keepalive_epoch_ & 0x7F;
        if (!is_caller_) {
            // Caller only sends KEEPALIVE after KEEPALIVE_LO_S (15 s) of silence; skip the 8 KEEPALIVE
            // keys during active transfers when the peer was heard recently (Q20).
            if (now_ - last_heard_ >= 12.0) {
                for (int i = 0; i < 8; ++i) {
                    keys[static_cast<std::size_t>(3 + i)] = wire::tier1_key(session_key_, 0, 30 + i);
                }
                n_keys = 11;
            }
        } else if (keepalive_pending_) {
            keys[3] = wire::tier1_key(session_key_, 1, 40 + (ka_ep & 7));
            n_keys = 4;
        }
        const std::array<double, 1> f1 = {peer_cfo_};
        const auto mk = t1_paced(T1Site::idle_t1, lo, hi, f1, std::span<const std::uint32_t>(keys.data(), n_keys), restart);
        if (!mk.has_value()) return false;
        const auto d = wire::unpack_tier1_reply(mk->rx.msg);
        if (mk->key_index < 3) {
            if (d.rtype != "DISC") return false;
            const int ep = static_cast<int>(mk->key_index) + 1;
            const auto ack_key = wire::tier1_key(session_key_, my_dir(), 60 + ep);
            pending_close_reason_ = "PEER";
            clear_rx();
            schedule_tx_tier1(wire::pack_disc_ack(ep, d.reason), ack_key, agreed_cap_, TURN_S, Phase::CLOSED);
            return true;
        }
        if (!is_caller_) {
            if (d.rtype != "KEEPALIVE") return false;
            last_heard_ = now_;
            last_air_end_ = now_;
            clear_rx();
            if (tx_written_ > tx_ack_bytes_) {
                send_continuing_data(TURN_S);
            } else {
                const auto ack_key = wire::tier1_key(session_key_, 1, 40 + (d.epoch & 7));
                schedule_tx_tier1(wire::pack_keepalive_ack(d.epoch), ack_key, agreed_cap_, TURN_S, Phase::CONNECTED_IDLE);
            }
            return true;
        }
        if (d.rtype == "KEEPALIVE_ACK" && d.epoch == ka_ep) {
            last_heard_ = now_;
            last_air_end_ = now_;
            keepalive_pending_ = false;
            schedule_next_keepalive();
            clear_rx();
            return true;
        }
        return false;
    }

    std::optional<connect::ReceiveResult> search_connect_tracked(
        const char* grid_name, std::span<const double> cfo_grid_hz = {}) {
        EScope es(EngineProf::conn);
        const auto& g = *cpm::grid(grid_name);
        auto& cs = cpm_[grid_name];
        cs.track->feed(rx_f_, rx_origin_);
        const int n_data = (std::string_view(grid_name) == "c8r50") ? 80 : 90;
        const std::int64_t total_samps = static_cast<std::int64_t>(connect::N_SYNC + n_data) * g.T;
        const std::int64_t rx_end_abs = rx_origin_ + static_cast<std::int64_t>(rx_f_.size());
        const std::int64_t hi_abs = rx_end_abs - total_samps + 1;
        (void)cfo_grid_hz;  // the port's search covers its whole +-25 Hz grid
        // Paced on the port: a scan finished since the last call gives its result now; a call with no scan running
        // starts one (its search), whose fine stage then runs a part a tick from step() (step_conn_scans).
        if (cs.conn_result) return std::exchange(cs.conn_result, std::nullopt);
        if (cs.conn_scan) return std::nullopt;
        if (hi_abs <= cs.conn_scanned) return std::nullopt;
        const std::int64_t lo_abs = std::max(rx_origin_, cs.conn_scanned - static_cast<std::int64_t>(g.T));
        cs.conn_scanned = hi_abs;
        cs.conn_scan.emplace(tracker_params(grid_name), *cs.track, rx_f_, rx_origin_, lo_abs, hi_abs);
        if (cs.conn_scan->done()) finish_conn_scan(cs, grid_name);
        return std::nullopt;
    }

    // A CONNECT scan's end: its polar decode and measure (connect_decode_f), kept for the next search call.
    void finish_conn_scan(CpmState& cs, const char* gname) {
        cs.conn_result = connect_decode_f(cs.conn_scan->result(), rx_f_, rx_origin_, gname);
        cs.conn_scan.reset();
    }

    // A stage of every CPM search or late lock in progress, each tick; a finished one sets or clears the grid's lock
    // as the search's or late lock's call did.
    void step_cpm_finds() {
        EScope es(EngineProf::cpm_find);
        step_cpm_finds_impl();
    }
    void step_cpm_finds_impl() {
        for (auto& [gname, cs] : cpm_) {
            if (!cs.find || !cs.find->step(rx_f_)) continue;
            const auto res = cs.find->result();
            cs.find.reset();
            if (std::getenv("ENGINEF_DEBUG") && (res || cs.find_late))
                std::fprintf(stderr, "[enginef %s %.1f s] %s %s: %s\n", call_.c_str(), now_, gname.c_str(),
                             cs.find_late ? "late lock" : "search", res ? (res->wait ? "waiting candidate" : "locked") : "dropped");
            if (cs.find_late) {
                if (res) {
                    cs.lock = res;
                    cs.abs_start = res->start + rx_origin_;
                    cs.abs_end = res->end + rx_origin_;
                } else {
                    cs.lock.reset();
                }
            } else if (res) {
                cs.lock = res;
                cs.abs_start = res->start + rx_origin_;
                cs.abs_end = res->end + rx_origin_;
                cs.abs_hdr_end = res->header_end + rx_origin_;
            }
        }
    }

    // A part of every CONNECT scan in progress, each tick.
    void step_conn_scans() {
        EScope es(EngineProf::conn);
        step_conn_scans_impl();
    }
    void step_conn_scans_impl() {
        for (auto& [gname, cs] : cpm_) {
            if (!cs.conn_scan) continue;
            if (cs.conn_scan->step(rx_f_)) finish_conn_scan(cs, gname.c_str());
        }
    }

    // The buffer was cut under them: scans in progress go (their positions no longer hold), decoded results stay.
    void drop_rx_jobs() {
        for (auto& [gname, cs] : cpm_) cs.conn_scan.reset(), cs.find.reset();
        t1_jobs_.clear();
    }

    // The receive buffer from stream position abs to its end (a lock's view; empty if abs was trimmed away).
    std::span<const float> rx_view(std::int64_t abs) const {
        const std::int64_t rel = abs - rx_origin_;
        if (rel < 0 || rel > static_cast<std::int64_t>(rx_f_.size())) return {};
        return std::span<const float>(rx_f_.data() + rel, rx_f_.size() - static_cast<std::size_t>(rel));
    }

    // Paced tier-1: each call site (T1Site) has at most one search in flight over rx_f_, a few units a tick
    // (step_t1_jobs). A call returns a finished search's result (if its keys match and it's under T1_KEEP_S old)
    // and starts the next search with the call's window; a search that finds nothing is dropped when it finishes.
    // So a reply is heard a few ticks later than native's whole search would hear it, and never twice.
    enum class T1Site { conn_ack, idle_disc, disc_only, idle_t1, rx_t1, rx_t1_linked };
    struct T1Job {
        std::vector<std::uint32_t> keys;
        std::vector<double> cfos;  // tried in turn, as native's loop over them
        std::size_t ci = 0;
        std::int64_t lo = 0, hi = 0, origin = 0;
        std::optional<t1f::Scan> scan;
        bool done = false;
        std::optional<tier1::MultiKeyResult> res;
        double done_t = 0.0;
    };
    std::map<T1Site, T1Job> t1_jobs_;
    bool t1_pending_ = false;
    bool t1_running(T1Site site) const {
        const auto it = t1_jobs_.find(site);
        return it != t1_jobs_.end();  // running, or finished and not yet asked for
    }      // the last t1_paced call this step left a search running
    std::int64_t t1_done_hi_ = 0;  // the hi of the search the last t1_paced call answered from

    // Runs up to `units` units of a job; true once it's done.
    bool run_t1_job(T1Job& j, int units) {
        EScope es(EngineProf::tier1);
        while (units > 0 && !j.done) {
            const int before = units;
            if (j.scan->step(rx_f_, 1)) {
                if (const auto r = j.scan->result()) {
                    j.res = to_multi(*r), j.done = true;
                } else if (++j.ci < j.cfos.size()) {
                    j.scan.emplace(t1_grid(), j.lo, j.hi, j.cfos[j.ci], j.keys, tier1::THRESH_1E6);
                } else {
                    j.done = true;
                }
                if (j.done) j.done_t = now_;
            }
            units = before - 1;
        }
        return j.done;
    }

    void step_t1_jobs() {
        for (auto it = t1_jobs_.begin(); it != t1_jobs_.end();) {
            auto& j = it->second;
            if (j.origin != rx_origin_ && !(j.done && !j.res)) {  // the buffer moved under it (trims wait; a guard)
                it = t1_jobs_.erase(it);
                continue;
            }
            if (!j.done) run_t1_job(j, T1_UNITS);
            if (j.done && now_ - j.done_t > T1_KEEP_S) {
                it = t1_jobs_.erase(it);
                continue;
            }
            ++it;
        }
    }

    // native's t1_multi over [lo, hi] for each CFO in turn, paced: a finished search's result for these keys, or
    // nothing while one runs.
    // While a search runs the call returns nothing and sets t1_pending_ (reset each step): a site that would act on
    // a miss (a timeout, the next CFO) waits a tick instead. A finished search is the call's answer, hit or miss
    // (t1_done_hi_ is the hi it searched to); `restart` then starts the next one at once (the cadence scans).
    std::optional<tier1::MultiKeyResult> t1_paced(T1Site site, std::int64_t lo, std::int64_t hi, std::span<const double> cfos,
                                                  std::span<const std::uint32_t> keys, bool restart) {
        if (keys.empty() || cfos.empty()) return std::nullopt;
        if (auto it = t1_jobs_.find(site); it != t1_jobs_.end()) {
            auto& j = it->second;
            if (!j.done) {
                t1_pending_ = true;
                return std::nullopt;
            }
            const bool same = std::equal(j.keys.begin(), j.keys.end(), keys.begin(), keys.end());
            const bool fresh = now_ - j.done_t <= T1_KEEP_S;
            auto res = j.res;
            const std::int64_t done_hi = j.hi;
            t1_jobs_.erase(it);
            if (same && fresh) {
                t1_done_hi_ = done_hi;
                if (restart) start_t1_job(site, lo, hi, cfos, keys);
                return res;
            }
        }
        t1_done_hi_ = hi;
        return start_t1_job(site, lo, hi, cfos, keys);
    }
    std::optional<tier1::MultiKeyResult> start_t1_job(T1Site site, std::int64_t lo, std::int64_t hi, std::span<const double> cfos,
                                                      std::span<const std::uint32_t> keys) {
        T1Job j;
        j.keys.assign(keys.begin(), keys.end());
        j.cfos.assign(cfos.begin(), cfos.end());
        j.lo = lo, j.hi = hi, j.origin = rx_origin_;
        j.scan.emplace(t1_grid(), lo, hi, j.cfos[0], j.keys, tier1::THRESH_1E6);
        if (run_t1_job(j, T1_UNITS)) return j.res;  // a small search done at once
        t1_jobs_.emplace(site, std::move(j));
        t1_pending_ = true;
        return std::nullopt;
    }

    // A port job holds positions in rx_f_: no trim until it's done.
    bool rx_jobs_active() const {
        for (const auto& [gname, cs] : cpm_)
            if (cs.conn_scan || cs.find || cs.stream) return true;
        for (const auto& [site, j] : t1_jobs_)
            if (!j.done || j.res) return true;  // a miss holds no positions
        return false;
    }

    void try_rx_connect_idle_nak(const char* only_grid = nullptr) {
        for (const char* gname : {"c8r50", "c16r25"}) {
            if (only_grid && std::string_view(gname) != only_grid) continue;
            const auto res = search_connect_tracked(gname);
            if (!res.has_value()) continue;
            const auto cf = wire::ConnectFrame::unpack(res->payload);
            if (!matches_my_call(cf.callee_u32, cf.callee_is_hash())) continue;
            const int nak_reason = (cf.version != wire::WIRE_VERSION) ? wire::NAK_VERSION : wire::NAK_NOT_LISTENING;
            const auto key = wire::tier1_key(cf.session_key(), 1, 1);
            clear_rx();
            schedule_tx_tier1(wire::pack_connect_nak(nak_reason, cf.nonce), key, std::min<int>(cf.cap, cap_), TURN_S, Phase::IDLE);
            return;
        }
    }

    bool try_rx_connect_connected() {
        for (const char* gname : {"c8r50", "c16r25"}) {
            const auto res = search_connect_tracked(gname);
            if (!res.has_value()) continue;
            const auto cf = wire::ConnectFrame::unpack(res->payload);
            if (!matches_my_call(cf.callee_u32, cf.callee_is_hash())) continue;
            const bool same_peer = wire::call_matches(cf.caller_u32, cf.caller_is_hash(), peer_);
            if (!is_caller_ && same_peer && cf.nonce == nonce_) {
                // Lost CONNECT_ACK: resend
                const auto t1_key = wire::tier1_key(session_key_, 1, 0);
                const auto w = wire::pack_connect_ack(mode6_of_rung(rung_), agreed_cap_, 1);
                clear_rx();
                schedule_tx_tier1(w, t1_key, agreed_cap_, TURN_S, Phase::CONNECTED_IDLE);
                return true;
            }
            if (!is_caller_ && same_peer && cf.nonce != nonce_ && cf.version == wire::WIRE_VERSION) {
                // Peer redialed: emit PEER_RECONNECTED and accept the new session
                events_.push_back("DISCONNECTED PEER_RECONNECTED");
                accept_incoming_connect(cf, gname, *res);
                return true;
            }
            // Third party calling while busy: reply CONNECT_NAK(BUSY) without disturbing active session
            const auto nak_key = wire::tier1_key(cf.session_key(), 1, 1);
            clear_rx();
            schedule_tx_tier1(wire::pack_connect_nak(wire::NAK_BUSY, cf.nonce), nak_key,
                              std::min<int>(cf.cap, cap_), TURN_S, Phase::CONNECTED_IDLE);
            return true;
        }
        return false;
    }

    void accept_incoming_connect(const wire::ConnectFrame& cf, std::string_view grid_name,
                                 const connect::ReceiveResult& res) {
        reset_session_state();
        is_caller_ = false;
        idx_ = 1;
        nonce_ = cf.nonce;
        session_key_ = cf.session_key();
        peer_cfo_ = res.cfo;
        agreed_cap_ = std::min<int>(cf.cap, cap_);
        if (auto cs = cf.caller_str()) peer_ = *cs;
        else {
            char buf[16];
            std::snprintf(buf, sizeof buf, "#%08X", static_cast<unsigned>(cf.caller_u32));
            peer_ = buf;
        }
        rung_ = pick_initial_rung(grid_name, res.snr_est, res.spread_est, agreed_cap_, pep_, multi_burst_);
        init_spread_est_ = res.spread_est;
        if (res.spread_est >= 1.0) {
            scfde_fade_ewma_ = 2.5;
            scfde_fade_inited_ = true;
        }
        connected_ = true;
        last_heard_ = now_;
        last_data_t_ = now_;
        last_rx_activity_t_ = now_;
        session_snr_ = res.snr_est;
        emit_burst_log(std::string("connect-") + std::string(grid_name), 1, false, res.snr_est, 1, 0);
        events_.push_back("CONNECTED " + peer_);

        const auto t1_key = wire::tier1_key(session_key_, 1, 0);
        const auto w = wire::pack_connect_ack(mode6_of_rung(rung_), agreed_cap_, 1);
        const bool use_fast_ack = (grid_name == "c8r50" && agreed_cap_ >= 2 &&
                                   res.snr_est >= 7.0 && res.spread_est <= 0.5 && std::abs(res.cfo) <= 10.0);
        clear_rx();
        if (use_fast_ack) {
            schedule_tx_scfde_connect_ack(w, TURN_S, Phase::CONNECTED_IDLE);
        } else {
            schedule_tx_tier1(w, t1_key, agreed_cap_, TURN_S, Phase::CONNECTED_IDLE);
        }
    }

    void reset_cpm_tracks() {
        for (const char* gname : {"c32r62", "c8r50", "c16r25"}) {
            auto& cs = cpm_[gname];
            if (!cs.track) {
                cs.track = std::make_unique<c1f::Tracker>(tracker_params(gname));
            } else {
                cs.track->reset();
            }
            cs.conn_scan.reset();
            cs.conn_result.reset();
            cs.find.reset();
            cs.find_late = false;
            cs.lock.reset();
            cs.stream.reset();
            cs.stream_fed = 0;
            cs.abs_start = 0;
            cs.abs_end = 0;
            cs.abs_hdr_end = 0;
            cs.scanned = rx_origin_;
            cs.conn_scanned = rx_origin_;
        }
    }

    bool has_confirmed_cpm_lock() const {
        if (pending_cpm_dec_.has_value()) return true;
        for (const auto& [k, v] : cpm_) {
            if (v.lock.has_value() && !v.lock->wait) return true;
        }
        return false;
    }

    // True when an SC-FDE trigger, confirmed CPM lock, or pending CPM front lock (awaiting header) is active.
    bool rx_preamble_active() const {
        if (!scfde_pending_.empty() || !pending_scfde_decs_.empty() || pending_cpm_dec_.has_value()) return true;
        for (const auto& [k, v] : cpm_) {
            if (v.lock.has_value()) return true;
        }
        return false;
    }

    // Fast (~50 ms) in-band energy rise (+6 dB above recent noise floor) to prevent keying over an arriving burst
    // during SC-FDE/CPM's 1.7-3.0 s preamble/CFAR lock latency (Q17 #5).
    bool rx_energy_busy() const {
        if (!rx_pwr_inited_) return false;
        if (rx_floor_pwr_ < 1e-10) return rx_fast_pwr_ > 1e-8;
        return rx_fast_pwr_ > 4.0 * rx_floor_pwr_;
    }

    void clear_rx() {
        rx_f_.clear();
        drop_rx_jobs();
        rx_origin_ = rx_total_samps_;
        data_ack_miss_.reset();
        resync_due_ = false;
        conn_ack_cfo_idx_ = 0;
        // Keep scfde_det_ allocated and mark dirty for reset() on next use: destroying and
        // recreating its 2 MB PSRAM z_mf_ring on every turnaround caused bad_alloc panics + 380 ms stalls.
        scfde_det_dirty_ = true;
        scfde_pending_.clear();
        scfde_wait_end_.clear();
        pending_scfde_decs_.clear();
        scfde_active_end_ = 0;
        pending_cpm_dec_.reset();
        rx_fast_pwr_ = 0.0;
        rx_floor_pwr_ = 0.0;
        rx_pwr_inited_ = false;
        tier1_cache_.clear_bins();
        reset_cpm_tracks();
    }

    enum class TxBuildKind { NONE, DATA, CONNECT, TIER1, SCFDE_CONN_ACK, BCAST };

    void schedule_tx_deferred(TxBuildKind kind, double delay_s, Phase next_phase,
                              std::optional<std::string> submode = std::nullopt) {
        pending_build_kind_ = kind;
        pending_tx_time_ = now_ + delay_s;
        pending_tx_next_ = next_phase;
        pending_tx_submode_ = std::move(submode);
        has_pending_build_ = true;
        has_pending_tx_ = true;
        phase_ = Phase::TX_PENDING;
    }

    void schedule_tx_tier1(int msg, std::uint32_t key, int cap, double delay_s, Phase next_phase) {
        pending_t1_msg_ = msg;
        pending_t1_key_ = key;
        pending_tx_cap_ = cap;
        schedule_tx_deferred(TxBuildKind::TIER1, delay_s, next_phase, std::nullopt);
    }

    void schedule_tx_scfde_connect_ack(int word12, double delay_s, Phase next_phase) {
        pending_t1_msg_ = word12;
        pending_data_crc_mask_ = (session_key_ ^ 0xA5A5U) & 0xFFFFU;
        schedule_tx_deferred(TxBuildKind::SCFDE_CONN_ACK, delay_s, next_phase, std::nullopt);
    }

    void materialize_pending_tx() {
        EScope es(EngineProf::tx_build);
        materialize_pending_tx_impl();
    }
    void materialize_pending_tx_impl() {
        pending_tx_grid_ = nullptr;
        pending_tx_scfde_ = nullptr;
        if (pending_build_kind_ == TxBuildKind::TIER1) {
            const auto* g = cpm::grid(tier1::GRID_NAME);
            const auto& tb = tier1_cache_.trellis(pending_t1_key_);
            const auto seq = tb.encode_tones(pending_t1_msg_);
            pending_tx_src_ = tones_raw_f(*g, std::span<const int>(seq.data(), seq.size()), pending_tx_cap_);
            pending_tx_grid_ = g;
        } else if (pending_build_kind_ == TxBuildKind::SCFDE_CONN_ACK) {
            const auto* sp = scfde::spec("sc2000-qpsk-r1/3");
            std::vector<std::vector<std::uint8_t>> chunks(1, std::vector<std::uint8_t>(static_cast<std::size_t>(scfde::payload_bytes(*sp)), 0));
            chunks[0][0] = static_cast<std::uint8_t>(pending_t1_msg_ & 0xFF);
            chunks[0][1] = static_cast<std::uint8_t>((pending_t1_msg_ >> 8) & 0xFF);
            pending_tx_src_ = scfde_raw_f(*sp, chunks, pending_data_crc_mask_);
            pending_tx_scfde_ = sp;
        } else if (pending_build_kind_ == TxBuildKind::CONNECT) {
            pending_tx_src_ = connect_raw_f(pending_conn_raw_, pending_conn_grid_, pending_tx_cap_);
            pending_tx_grid_ = cpm::grid(pending_conn_grid_);
        } else if (pending_build_kind_ == TxBuildKind::DATA) {
            auto enc = encode_data_burst(pending_data_rung_, payload_, tx_base_off_, tx_written_,
                                         pending_data_crc_mask_, pending_tx_cap_, multi_burst_, continuing_,
                                         pending_tx_off_, pending_peer_ack_, pending_my_rx_mask_,
                                         pending_peer_rx_mask_, pending_peer_ack_rung_, tx_cw_cache_);
            pending_tx_grid_ = enc.stream_grid;
            pending_tx_scfde_ = enc.stream_scfde;
            pending_tx_src_ = std::move(enc.src);  // every data burst streams (a grid or an SC-FDE spec)
        } else if (pending_build_kind_ == TxBuildKind::BCAST) {
            auto enc = encode_bcast_burst(pending_bcast_job_.rung, pending_bcast_job_.key,
                                          pending_bcast_job_.sender, pending_bcast_job_.frames, pending_tx_cap_,
                                          pending_bcast_job_.frag_id, pending_bcast_job_.frag_idx,
                                          pending_bcast_job_.frag_count);
            pending_tx_grid_ = enc.stream_grid;
            pending_tx_scfde_ = enc.stream_scfde;
            pending_tx_src_ = std::move(enc.src);
        }
        pending_build_kind_ = TxBuildKind::NONE;
    }

    bool try_tx_bcast() {
        if (bcast_tx_queue_.empty() || has_pending_tx_ || has_pending_build_) return false;
        // Gate broadcast TX on confirmed locks (channel_busy()) + energy sense (rx_energy_busy()), NOT
        // unconfirmed cpm lock->wait noise crossings, which otherwise hold broadcast TX for 25-116 s on noise (Q29).
        const bool busy_rx = channel_busy() || rx_energy_busy();
        if (!busy_rx) {
            bcast_busy_since_ = -1.0;
        } else {
            bcast_was_busy_ = true;
            if (bcast_busy_since_ < 0.0) bcast_busy_since_ = now_;
        }
        const bool clear = !busy_rx || (bcast_busy_since_ >= 0.0 && now_ - bcast_busy_since_ >= BUSY_LIMIT_S);
        if (!clear || now_ < bcast_next_slot_t_) return false;
        const auto& front = bcast_tx_queue_.front();
        const bool frag_cont = (front.frag_id != 0U && front.frag_idx > 0U);
        const bool is_continuation = frag_cont ||
                                     ((last_bcast_tx_end_t_ >= 0.0) &&
                                      (now_ - last_bcast_tx_end_t_ <= BCAST_CONT_WINDOW_S) &&
                                      (bcast_cont_count_ < BCAST_CONT_MAX));
        // On a quiet/idle channel (no recent RX burst and didn't contend with BUSY), key immediately rather than
        // waiting 3-5 s on p-persistence; run p-persistence after RX deferral or BUSY contention (Q29).
        const double defer_s = std::max(1.5, bcast_slot_s_ + TURN_S + 0.5) + tx_latency();
        const bool quiet_idle = !bcast_was_busy_ &&
                                (last_bcast_rx_end_t_ < 0.0 || (now_ - last_bcast_rx_end_t_) > defer_s + 2.0);
        const double p_tx = static_cast<double>(bcast_persist_ + 1) / 256.0;
        if (!is_continuation && !quiet_idle && bcast_persist_ < 255 && draw_real(0.0, 1.0) >= p_tx) {
            bcast_next_slot_t_ = now_ + bcast_slot_s_;
            return false;
        }
        bcast_cont_count_ = is_continuation ? (bcast_cont_count_ + 1) : 0;
        bcast_busy_since_ = -1.0;
        bcast_was_busy_ = false;
        pending_bcast_job_ = std::move(bcast_tx_queue_.front());
        bcast_tx_queue_.pop_front();
        active_bcast_tx_id_ = pending_bcast_job_.id;
        active_bcast_emit_sent_ = pending_bcast_job_.emit_sent;
        pending_tx_cap_ = cap_;
        const Phase ret_phase = phase_;
        clear_rx();
        schedule_tx_deferred(TxBuildKind::BCAST, 0.0, ret_phase,
                             std::string(LADDER[static_cast<std::size_t>(pending_bcast_job_.rung)].name));
        return true;
    }

    struct BcastReasmKey {
        int group_key = 0;
        std::string sender;
        bool operator<(const BcastReasmKey& o) const {
            if (group_key != o.group_key) return group_key < o.group_key;
            return sender < o.sender;
        }
    };
    struct BcastReasmBuf {
        std::uint8_t frag_id = 0;
        int frag_count = 0;
        std::vector<std::optional<arq::Bytes>> parts;
        bool damaged = false;
        double last_rx_t = 0.0;
        std::string submode;
        int n_cw = 0;
        std::optional<double> snr;
    };

    void flush_bcast_reasm_lost(const BcastReasmKey& rk, const BcastReasmBuf& buf) {
        if (bcast_groups_.count(rk.group_key) == 0) return;
        solo_host::HeardBurst hb;
        hb.key = rk.group_key;
        if (!rk.sender.empty()) hb.call = rk.sender;
        hb.lost = 1;
        hb.submode = buf.submode;
        hb.n_cw = buf.n_cw;
        hb.snr = buf.snr;
        bcast_heard_.push_back(std::move(hb));
    }

    void sweep_bcast_reasm() {
        for (auto it = bcast_reasm_.begin(); it != bcast_reasm_.end(); ) {
            if (now_ - it->second.last_rx_t >= BCAST_REASM_TIMEOUT_S) {
                flush_bcast_reasm_lost(it->first, it->second);
                it = bcast_reasm_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void handle_rx_bcast_chunks(const std::vector<std::vector<std::uint8_t>>& payloads,
                                const std::vector<bool>& crc_ok,
                                std::string_view submode,
                                std::optional<double> snr_db,
                                std::span<const std::uint8_t> external_hdr = {}) {
        // Yield the channel after hearing a broadcast burst (one slot + turnaround + margin + tx_latency)
        // so a back-to-back sender keeps the channel before our p-persistence starts (Q27).
        last_bcast_tx_end_t_ = -1.0;
        bcast_cont_count_ = 0;
        last_bcast_rx_end_t_ = now_;
        const double defer_s = std::max(1.5, bcast_slot_s_ + TURN_S + 0.5) + tx_latency();
        bcast_next_slot_t_ = std::max(bcast_next_slot_t_, now_ + defer_s);
        const int n_cw = static_cast<int>(crc_ok.size());
        int n_ok = 0;
        for (bool ok : crc_ok) if (ok) ++n_ok;
        const bool has_ext = !external_hdr.empty();
        const bool has_h0 = has_ext ? !external_hdr.empty() : (!crc_ok.empty() && crc_ok[0] && !payloads[0].empty());
        const std::uint8_t magic = has_h0 ? (has_ext ? external_hdr[0] : payloads[0][0]) : 0U;
        const bool is_frag = (magic == BCAST_FRAG_MAGIC);
        const std::size_t min_hdr = is_frag ? 8U : 7U;
        const bool hdr_ok = has_h0 && (magic == BCAST_MAGIC || is_frag) &&
                            ((has_ext ? external_hdr.size() : payloads[0].size()) >= min_hdr);
        if (!hdr_ok) {
            solo_host::HeardBurst hb;
            hb.submode = std::string(submode);
            hb.n_cw = n_cw;
            hb.snr = snr_db;
            bcast_heard_.push_back(std::move(hb));
            emit_burst_log(submode, n_cw, n_ok == 0, snr_db, n_ok, n_cw - n_ok);
            return;
        }
        const std::span<const std::uint8_t> h = has_ext ? external_hdr : std::span<const std::uint8_t>(payloads[0]);
        const int group_key = static_cast<int>(
            static_cast<std::uint32_t>(h[1]) |
            (static_cast<std::uint32_t>(h[2]) << 8) |
            (static_cast<std::uint32_t>(h[3]) << 16) |
            (static_cast<std::uint32_t>(h[4]) << 24));
        std::vector<std::uint8_t> stream;
        for (std::size_t cw = 0; cw < payloads.size() && crc_ok[cw]; ++cw) {
            stream.insert(stream.end(), payloads[cw].begin(), payloads[cw].end());
        }

        if (is_frag) {
            const std::uint8_t frag_id = h[5];
            const int frag_idx = static_cast<int>((h[6] >> 4) & 0x0FU);
            const int frag_count = static_cast<int>(h[6] & 0x0FU);
            const std::size_t call_len = static_cast<std::size_t>(h[7]);
            if (frag_id == 0U || frag_count < 2 || frag_count > 15 || frag_idx >= frag_count ||
                call_len > 16U || 8U + call_len > h.size()) {
                solo_host::HeardBurst hb;
                hb.submode = std::string(submode);
                hb.n_cw = n_cw;
                hb.snr = snr_db;
                bcast_heard_.push_back(std::move(hb));
                emit_burst_log(submode, n_cw, true, std::nullopt, 0, n_cw);
                return;
            }
            std::string sender(reinterpret_cast<const char*>(h.data() + 8), call_len);
            std::size_t pos = has_ext ? 0U : (8U + call_len);
            bool chunk_ok = false;
            arq::Bytes chunk;
            if (pos < stream.size()) {
                std::size_t flen = stream[pos++];
                bool len_ok = true;
                if ((flen & 0x80U) != 0U) {
                    if (pos >= stream.size()) len_ok = false;
                    else flen = (flen & 0x7FU) | (static_cast<std::size_t>(stream[pos++] & 0x7FU) << 7);
                }
                if (len_ok && pos + flen <= stream.size()) {
                    chunk.assign(stream.begin() + static_cast<std::ptrdiff_t>(pos),
                                 stream.begin() + static_cast<std::ptrdiff_t>(pos + flen));
                    chunk_ok = true;
                }
            }
            emit_burst_log(submode, n_cw, false, snr_db, n_ok, n_cw - n_ok);
            if (bcast_groups_.count(group_key) == 0) return;
            const BcastReasmKey rk{group_key, sender};
            auto it = bcast_reasm_.find(rk);
            if (it != bcast_reasm_.end() && (it->second.frag_id != frag_id || it->second.frag_count != frag_count)) {
                flush_bcast_reasm_lost(it->first, it->second);
                bcast_reasm_.erase(it);
                it = bcast_reasm_.end();
            }
            if (it == bcast_reasm_.end()) {
                BcastReasmBuf nb;
                nb.frag_id = frag_id;
                nb.frag_count = frag_count;
                nb.parts.resize(static_cast<std::size_t>(frag_count));
                it = bcast_reasm_.emplace(rk, std::move(nb)).first;
            }
            auto& buf = it->second;
            buf.last_rx_t = now_;
            buf.submode = std::string(submode);
            buf.n_cw = n_cw;
            buf.snr = snr_db;
            if (chunk_ok) buf.parts[static_cast<std::size_t>(frag_idx)] = std::move(chunk);
            else buf.damaged = true;

            bool complete = !buf.damaged;
            for (const auto& p : buf.parts) if (!p.has_value()) { complete = false; break; }
            if (complete) {
                arq::Bytes full;
                for (const auto& p : buf.parts) full.insert(full.end(), p->begin(), p->end());
                solo_host::HeardBurst hb;
                hb.key = group_key;
                if (!sender.empty()) hb.call = std::move(sender);
                hb.frames.push_back(std::move(full));
                hb.lost = 0;
                hb.submode = std::string(submode);
                hb.n_cw = n_cw;
                hb.snr = snr_db;
                bcast_heard_.push_back(std::move(hb));
                bcast_reasm_.erase(it);
            } else if (frag_idx + 1 == frag_count) {
                flush_bcast_reasm_lost(it->first, buf);
                bcast_reasm_.erase(it);
            }
            return;
        }

        const int n_frames = static_cast<int>(h[5]);
        const std::size_t call_len = static_cast<std::size_t>(h[6]);
        if (call_len > 16U || 7U + call_len > h.size()) {
            solo_host::HeardBurst hb;
            hb.submode = std::string(submode);
            hb.n_cw = n_cw;
            hb.snr = snr_db;
            bcast_heard_.push_back(std::move(hb));
            emit_burst_log(submode, n_cw, true, std::nullopt, 0, n_cw);
            return;
        }
        std::string sender(reinterpret_cast<const char*>(h.data() + 7), call_len);
        if (auto rit = bcast_reasm_.find(BcastReasmKey{group_key, sender}); rit != bcast_reasm_.end()) {
            flush_bcast_reasm_lost(rit->first, rit->second);
            bcast_reasm_.erase(rit);
        }
        std::vector<arq::Bytes> frames;
        std::size_t pos = has_ext ? 0U : (7U + call_len);
        for (int i = 0; i < n_frames && pos < stream.size(); ++i) {
            std::size_t flen = stream[pos++];
            if ((flen & 0x80U) != 0U) {
                if (pos >= stream.size()) break;
                flen = (flen & 0x7FU) | (static_cast<std::size_t>(stream[pos++] & 0x7FU) << 7);
            }
            if (pos + flen > stream.size()) break;
            frames.emplace_back(stream.begin() + static_cast<std::ptrdiff_t>(pos),
                                stream.begin() + static_cast<std::ptrdiff_t>(pos + flen));
            pos += flen;
        }
        emit_burst_log(submode, n_cw, false, snr_db, n_ok, n_cw - n_ok);
        if (bcast_groups_.count(group_key) > 0) {
            solo_host::HeardBurst hb;
            hb.key = group_key;
            if (!sender.empty()) hb.call = std::move(sender);
            hb.frames = std::move(frames);
            hb.lost = std::max(0, n_frames - static_cast<int>(hb.frames.size()));
            hb.submode = std::string(submode);
            hb.n_cw = n_cw;
            hb.snr = snr_db;
            bcast_heard_.push_back(std::move(hb));
        }
    }

    void finish_bcast_scfde(const scfde::ReceiveResult& res) {
        if (res.spec == nullptr || res.n_cw < 1) return;
        int n_ok = 0;
        for (bool ok : res.crc_ok) if (ok) ++n_ok;
        // Suppress noise-triggered BCAST * MISSED false alarms when no CW passed BCAST_CRC_MASK
        // unless both CFAR z^2 and BPSK header correlation clearly indicate a real SC-FDE burst (Q24 #4).
        if (n_ok == 0 && (res.z_sq < 100.0 || res.header_corr < 0.55)) return;
        const std::optional<double> snr = (res.mer_db > -50.0) ? std::optional<double>(res.mer_db) : std::nullopt;
        handle_rx_bcast_chunks(res.payloads, res.crc_ok, res.spec->name, snr);
    }

    void try_rx_bcast_scfde() {
        if (!scfde_det_ || scfde_pending_.empty()) return;
        std::vector<scfde::Trigger> keep_trigs;
        std::vector<std::int64_t> keep_ends;
        bool stepped = false;
        for (std::size_t i = 0; i < scfde_pending_.size(); ++i) {
            const auto& trig = scfde_pending_[i];
            if (stepped || scfde_det_->mf_samples() < scfde_wait_end_[i]) {
                if (scfde_active_end_ > 0 && trig.start < scfde_active_end_ && scfde_wait_end_[i] <= scfde_det_->burst_end_sample(trig, 1)) continue;
                keep_trigs.push_back(trig);
                keep_ends.push_back(scfde_wait_end_[i]);
                continue;
            }
            stepped = true;
            auto job = scfde_det_->start_decode(trig, BCAST_CRC_MASK);
            if (job.done) {
                finish_bcast_scfde(job.res);
            } else {
                if (!job.res.crc_ok.empty() && job.res.crc_ok[0]) {
                    const std::int64_t need = scfde_det_->burst_end_sample(trig, job.res.n_cw);
                    const std::int64_t suppress_end = std::max<std::int64_t>(0, need - 1200);
                    scfde_active_end_ = std::max(scfde_active_end_, suppress_end);
                }
                pending_scfde_decs_.push_back(PendingScfdeDecode{std::move(job), true});
            }
        }
        scfde_pending_ = std::move(keep_trigs);
        scfde_wait_end_ = std::move(keep_ends);
    }

    void try_rx_bcast_cpm() {
        std::vector<const char*> grids;
        if (cap_ == 0) grids = {"c8r50", "c16r25"};
        else grids = {"c32r62", "c8r50", "c16r25"};
        const std::size_t turn_gi = static_cast<std::size_t>(bcast_cpm_tick_++) % grids.size();
        for (std::size_t gi = 0; gi < grids.size(); ++gi) {
            const char* gname = grids[gi];
            const auto& g = *cpm::grid(gname);
            auto& cs = cpm_[gname];
            const bool is_turn = (gi == turn_gi);
            if (is_turn || cs.lock.has_value()) {
                EScope es(EngineProf::track);
                cs.track->feed(rx_f_, rx_origin_);
            }
            if (is_turn && !cs.lock.has_value()) {
                const std::int64_t hdr1 = cpm::hdr_span(g, 1);
                // Clamp scan cursor to rx_origin_ and allow 3.0 s per 2.25 s 3-grid cycle (>1.33x real time)
                // so cs.scanned can never fall behind the 30 s rx_buf_ ring and go permanently deaf (Q24 #2, Q25).
                cs.scanned = std::max(cs.scanned, rx_origin_);
                const std::int64_t hi_abs_full = rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) - hdr1;
                const std::int64_t hi_abs = std::min(hi_abs_full, cs.scanned + 24000);
                if (hi_abs > cs.scanned) {
                    const std::int64_t lo_rel = cs.scanned - rx_origin_;
                    const std::int64_t hi_rel = hi_abs - rx_origin_;
                    // paced on the port: a FindF stepped a stage a tick from step() (step_cpm_finds)
                    if (!cs.find) {
                        cs.find.emplace(g, *cs.track, rx_origin_, lo_rel, hi_rel, true);
                        cs.find->set_fine_points(CPM_FINE_POINTS);
                        cs.find->set_read_budget(CPM_READ_ROWS, CPM_READ_CANDS);
                        cs.find_late = false;
                        cs.scanned = hi_abs;
                    }
                }
            }
            if (cs.lock.has_value() && cs.lock->wait) {
                if (rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) >= cs.abs_hdr_end) {
                    cpm::Lock cand_rel = *cs.lock;
                    cand_rel.start = cs.abs_start - rx_origin_;
                    cand_rel.header_end = cs.abs_hdr_end - rx_origin_;
                    if (cand_rel.start < 0) {
                        cs.lock.reset();
                    } else if (!cs.find) {  // the late lock, paced as the search
                        cs.find.emplace(g, cand_rel);
                        cs.find->set_read_budget(CPM_READ_ROWS, CPM_READ_CANDS);
                        cs.find_late = true;
                    }
                }
            }
            if (!pending_cpm_dec_.has_value() && cs.lock.has_value() && !cs.lock->wait &&
                rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) >= cs.abs_end) {
                cpm::Lock lk_rel = *cs.lock;
                lk_rel.start = cs.abs_start - rx_origin_;
                lk_rel.end = cs.abs_end - rx_origin_;
                const std::int64_t finished_end = cs.abs_end;
                auto st_ptr = std::move(cs.stream);
                cs.lock.reset();
                cs.scanned = std::max(cs.scanned, finished_end - static_cast<std::int64_t>(g.T));
                if (!st_ptr && lk_rel.start < 0) continue;
                auto r = st_ptr ? st_ptr->finish(rx_view(st_ptr->abs_base)) : receive_now(g, rx_f_, lk_rel);
                if (std::getenv("ENGINEF_DEBUG"))
                    std::fprintf(stderr, "[enginef %s %.1f s] finish: n_cw %d ctl %d stream %d\n", call_.c_str(), now_, r.n_cw,
                                 r.n_ctl_slots, st_ptr ? 1 : 0);
                const int n_data = r.n_cw - r.n_ctl_slots;
                if (n_data <= 0) continue;
                PendingCpmDecode dec_job;
                dec_job.r = std::move(r);
                dec_job.n_data = n_data;
                dec_job.payloads.resize(static_cast<std::size_t>(n_data));
                dec_job.crc_ok.assign(static_cast<std::size_t>(n_data), false);
                dec_job.finished_at = now_;
                dec_job.next_at = now_ + 0.01;
                dec_job.for_bcast = true;
                pending_cpm_dec_ = std::move(dec_job);
                return;
            }
        }
    }

    int next_rung(int r) const {
        int nxt = r + 1;
        while (nxt < static_cast<int>(LADDER.size())) {
            const auto& entry = LADDER[static_cast<std::size_t>(nxt)];
            const bool cap_ok = entry.min_cap <= agreed_cap_;
            const bool bulk_ok = multi_burst_ || !entry.bulk_only;
            const bool wb_skip = (agreed_cap_ >= 2) && is_sc500_rung(nxt);
            const bool nb_skip = (!multi_burst_) && (agreed_cap_ == 0) && (std::string_view(entry.name) == "sc500-qpsk-r1/3");
            if (cap_ok && bulk_ok && !wb_skip && !nb_skip) return nxt;
            ++nxt;
        }
        return r;
    }

    int prev_rung(int r) const {
        int prv = r - 1;
        while (prv >= 0) {
            const auto& entry = LADDER[static_cast<std::size_t>(prv)];
            const bool cap_ok = entry.min_cap <= agreed_cap_;
            const bool bulk_ok = multi_burst_ || !entry.bulk_only;
            const bool wb_skip = (agreed_cap_ >= 2) && is_sc500_rung(prv);
            const bool nb_skip = (!multi_burst_) && (agreed_cap_ == 0) && (std::string_view(entry.name) == "sc500-qpsk-r1/3");
            if (cap_ok && bulk_ok && !wb_skip && !nb_skip) return prv;
            --prv;
        }
        return r;
    }

    void step_down_rung() {
        clean_streak_ = 0;
        const int nxt = next_rung(rung_);
        if (stepup_from_ >= 0 && rung_ == stepup_to_) {
            ++stepup_fails_[static_cast<std::size_t>(stepup_from_)];
            stepup_from_ = -1;
        }
        if (multi_burst_ && scfde_ever_ok_ && is_scfde_rung(rung_) && !is_scfde_rung(nxt) && scfde_floor_retries_ < 2) {
            ++scfde_floor_retries_;
            return;
        }
        if (nxt != rung_) peer_rx_mask_ = 0;
        rung_ = nxt;
    }

    std::uint16_t compute_my_rx_mask(int rung) const {
        if (!multi_burst_ || rx_ooo_.empty()) return 0;
        if (!continuing_ && got_.size() >= payload_.size()) return 0;
        const int net_pb = std::max(1, rung_cw_payload_bytes(rung) - rung_multi_hdr_bytes(rung, continuing_));
        const std::uint64_t base = continuing_ ? rx_delivered_ : static_cast<std::uint64_t>(got_.size());
        std::uint16_t mask = 0;
        for (int k = 1; k <= 16; ++k) {
            const std::uint64_t lo = base + static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(net_pb);
            if (!continuing_ && lo >= payload_.size()) break;
            const std::uint64_t hi = continuing_
                ? (lo + static_cast<std::uint64_t>(net_pb))
                : std::min<std::uint64_t>(payload_.size(), lo + static_cast<std::uint64_t>(net_pb));
            std::uint64_t cur = lo;
            auto it = rx_ooo_.upper_bound(lo);
            if (it != rx_ooo_.begin()) --it;
            while (it != rx_ooo_.end() && it->first <= cur && cur < hi) {
                if (it->first + it->second.size() > cur) cur = it->first + it->second.size();
                ++it;
            }
            if (cur >= hi) mask |= static_cast<std::uint16_t>(1U << (k - 1));
        }
        return mask;
    }

    void advance_tx_ack(std::uint64_t new_ack) {
        if (new_ack <= tx_ack_bytes_) return;
        tx_ack_bytes_ = new_ack;
        if (continuing_) {
            const std::uint64_t drop = tx_ack_bytes_ - tx_base_off_;
            if (drop > 0) {
                if (drop >= payload_.size()) payload_.clear();
                else payload_.erase(payload_.begin(), payload_.begin() + static_cast<std::ptrdiff_t>(drop));
                tx_base_off_ = tx_ack_bytes_;
            }
            last_data_t_ = now_;
            no_progress_bursts_ = 0;
        }
        std::erase_if(tx_sent_ends_, [&](std::uint64_t off) { return off <= tx_ack_bytes_; });
        for (auto it = tx_cw_cache_.begin(); it != tx_cw_cache_.end(); ) {
            if (it->first.second < tx_ack_bytes_) it = tx_cw_cache_.erase(it);
            else ++it;
        }
    }

    bool try_handle_data_ack() {
        const ReplyWindow window = reply_window();
        std::optional<tier1::ReceiveResult> res;
        if (!(data_ack_miss_ && *data_ack_miss_ == window)) {
            res = try_rx_tier1_linked(continuing_ ? peer_dir() : 0, 20, 0);
            // a miss marks the window searched only if the search covered it (its hi, the window's)
            data_ack_miss_ = (res.has_value() || t1_pending_ || t1_done_hi_ != window.hi) ? std::nullopt
                                                                                           : std::optional<ReplyWindow>(window);
        }
        if (!res.has_value()) return false;
        const auto d = wire::unpack_tier1_reply(res->msg);
        if (d.rtype != "DATA_ACK") return false;
        if (continuing_) {
            // Pick the smallest transmitted boundary whose (off >> 4) & 0xF matches cum_low so 4-bit
            // wrap aliasing can never skip past an earlier unacknowledged boundary (Q23).
            std::uint64_t target = 0;
            for (std::uint64_t cand : tx_sent_ends_) {
                const std::uint64_t c = std::min(tx_written_, cand);
                if (c > tx_ack_bytes_ && static_cast<int>((c >> 4) & 0xFU) == d.cum_low &&
                    (target == 0 || c < target)) {
                    target = c;
                }
            }
            if (target == 0 && tx_written_ > tx_ack_bytes_ &&
                static_cast<int>((tx_written_ >> 4) & 0xFU) == d.cum_low) {
                target = tx_written_;
            }
            if (target == 0) return false;
            last_heard_ = now_;
            last_air_end_ = now_;
            advance_tx_ack(target);
            wake_tries_ = 0;
            clear_rx();
            if (tx_written_ > tx_ack_bytes_) {
                send_continuing_data();
            } else if (want_disc_) {
                initiate_disc(want_disc_reason_);
            } else {
                phase_ = Phase::CONNECTED_IDLE;
                last_scan_t_ = now_;
                on_enter_connected_idle();
            }
            return true;
        }
        sent_acked_ = true;
        const std::int64_t tail = res->start + static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T;
        if (tail > 0 && static_cast<std::size_t>(tail) < rx_f_.size()) {
            rx_f_.erase(rx_f_.begin(), rx_f_.begin() + static_cast<std::ptrdiff_t>(tail));
            drop_rx_jobs();
            rx_origin_ += tail;
        } else {
                rx_f_.clear();
            rx_origin_ = rx_total_samps_;
        }
        phase_ = Phase::WAIT_DISC;
        last_scan_t_ = now_;
        last_idle_t1_scan_t_ = now_;
        return true;
    }

    void on_rx_data_complete(bool was_wait_peer_data, double turn_s = TURN_S) {
        if (continuing_) {
            last_heard_ = now_;
            last_air_end_ = now_;
            wake_tries_ = 0;
            // If we have outbound data, OOO gaps, or the peer's burst was only partially decoded,
            // reply with an explicit 16-bit peer_ack + my_rx_mask burst rather than a 4-bit tier1 DATA_ACK.
            const bool have_tx = (tx_written_ > tx_ack_bytes_) || !rx_ooo_.empty() || last_rx_partial_;
            if (have_tx) {
                clear_rx();
                send_continuing_data(turn_s);
                return;
            }
            if (want_disc_) {
                initiate_disc(want_disc_reason_);
                return;
            }
            if (!last_rx_had_data_) {
                // Peer sent a 0-byte pure ACK burst and we have nothing to send: settle to CONNECTED_IDLE.
                clear_rx();
                phase_ = Phase::CONNECTED_IDLE;
                last_scan_t_ = now_;
                on_enter_connected_idle();
                return;
            }
            // Peer sent data, we have nothing to send and no OOO gaps: ACK and enter CONNECTED_IDLE.
            // All SC-FDE rungs use a 1-CW 0-byte explicit SC-FDE ACK carrying exact 16-bit peer_ack,
            // avoiding 4-bit tier-1 256-byte wrap aliasing on multi-CW bursts (Q23).
            clear_rx();
            if (is_sc2000_rung(rung_)) {
                const int saved = rung_;
                rung_ = std::max(rung_, 5);  // sc2000-qpsk-r1/3 for rungs 0..5, r1/5 for rung 6
                send_data(Phase::CONNECTED_IDLE, turn_s);
                rung_ = saved;
            } else if (is_sc500_rung(rung_)) {
                const int saved = rung_;
                rung_ = std::max(rung_, 10);  // sc500-qpsk-r1/3 for rungs 7..10, r1/5 for rung 11
                send_data(Phase::CONNECTED_IDLE, turn_s);
                rung_ = saved;
            } else {
                const auto t1_key = wire::tier1_key(session_key_, my_dir(), 20);
                const auto w = wire::pack_data_ack(static_cast<int>((rx_delivered_ >> 4) & 0xFU), mode6_of_rung(rung_));
                schedule_tx_tier1(w, t1_key, agreed_cap_, turn_s, Phase::CONNECTED_IDLE);
            }
            return;
        }

        if (!multi_burst_) {
            if (was_wait_peer_data || sent_acked_) {
                sent_acked_ = true;
                const auto t1_key = wire::tier1_key(session_key_, 0, 20);
                const auto w = wire::pack_data_ack(1, mode6_of_rung(rung_));
                clear_rx();
                schedule_tx_tier1(w, t1_key, agreed_cap_, turn_s, Phase::WAIT_DISC);
            } else {
                clear_rx();
                send_data(Phase::WAIT_DATA_ACK, turn_s);
            }
            return;
        }
        if (got_.size() >= payload_.size() && tx_ack_bytes_ >= payload_.size()) {
            sent_acked_ = true;
            clear_rx();
            if (!last_rx_had_data_) {
                phase_ = Phase::WAIT_DISC;
                last_scan_t_ = now_;
                last_idle_t1_scan_t_ = now_;
            } else if (is_sc2000_rung(rung_) && rung_ <= 4) {
                rung_ = 5;
                send_data(Phase::WAIT_DISC, turn_s);
            } else {
                const auto t1_key = wire::tier1_key(session_key_, 0, 20);
                const auto w = wire::pack_data_ack(1, mode6_of_rung(rung_));
                schedule_tx_tier1(w, t1_key, agreed_cap_, turn_s, Phase::WAIT_DISC);
            }
            return;
        }
        const auto offs = select_tx_offsets(rung_, payload_.size(), tx_ack_bytes_, peer_rx_mask_, peer_ack_rung_);
        const int net_pb = std::max(1, rung_cw_payload_bytes(rung_) - rung_multi_hdr_bytes(rung_));
        const std::uint64_t last_off = offs.empty() ? payload_.size() : offs.back();
        bool any_left_after = false;
        if (last_off < payload_.size()) {
            const std::uint16_t mask = (peer_ack_rung_ == rung_) ? peer_rx_mask_ : 0U;
            for (int k = 0; ; ++k) {
                const std::uint64_t off = tx_ack_bytes_ + static_cast<std::uint64_t>(k * net_pb);
                if (off >= payload_.size()) break;
                if (off <= last_off) continue;
                if (k >= 1 && k <= 16 && ((mask >> (k - 1)) & 1U) != 0U) continue;
                any_left_after = true;
                break;
            }
        }
        const bool peer_will_finish = (got_.size() >= payload_.size()) && !any_left_after;
        clear_rx();
        send_data(peer_will_finish ? Phase::WAIT_DATA_ACK : Phase::WAIT_PEER_DATA, turn_s);
    }

    void send_connect() {
        ++conn_attempt_;
        pending_conn_grid_ = (conn_attempt_ == 1) ? "c8r50" : "c16r25";
        const auto cf = wire::ConnectFrame::build(call_, callee_, nonce_, cap_, 4,
                                                     wire::CTYPE_CONNECT, chat_, false);
        session_key_ = cf.session_key();
        pending_conn_raw_ = cf.pack();
        pending_tx_cap_ = cap_;
        schedule_tx_deferred(TxBuildKind::CONNECT, 0.0, Phase::WAIT_CONN_ACK);
    }

    void send_disc() {
        ++disc_attempt_;
        if (continuing_) {
            if (disc_attempt_ > DISC_TRIES || (disc_attempt_ > 1 && now_ - disc_started_at_ >= DISC_BUDGET_S)) {
                close_with_reason(std::string(disc_reason_str(disc_reason_)) + " unconfirmed");
                return;
            }
            const auto key = wire::tier1_key(session_key_, my_dir(), 50 + disc_attempt_);
            schedule_tx_tier1(wire::pack_disc(disc_attempt_, disc_reason_), key, agreed_cap_, TURN_S, Phase::WAIT_DISC_ACK);
            return;
        }
        if (disc_attempt_ > 4) {
            phase_ = Phase::CLOSED;
            closed_ = true;
            return;
        }
        const auto key = wire::tier1_key(session_key_, 0, 50 + disc_attempt_);
        schedule_tx_tier1(wire::pack_disc(disc_attempt_), key, agreed_cap_, TURN_S, Phase::WAIT_DISC_ACK);
    }

    void send_data(Phase next_phase, double turn_s = TURN_S) {
        pending_data_rung_ = rung_;
        pending_data_crc_mask_ = session_key_ & 0xFFFFU;
        pending_tx_cap_ = agreed_cap_;
        pending_tx_off_ = tx_ack_bytes_;
        pending_peer_ack_ = continuing_ ? rx_delivered_ : static_cast<std::uint64_t>(got_.size());
        pending_my_rx_mask_ = compute_my_rx_mask(rung_);
        pending_peer_rx_mask_ = peer_rx_mask_;
        pending_peer_ack_rung_ = peer_ack_rung_;
        schedule_tx_deferred(TxBuildKind::DATA, turn_s, next_phase,
                             std::string(LADDER[static_cast<std::size_t>(rung_)].name));
    }

    bool try_rx_connect(std::optional<double> near_cfo = std::nullopt, const char* only_grid = nullptr) {
        for (const char* gname : {"c8r50", "c16r25"}) {
            if (only_grid && std::string_view(gname) != only_grid) continue;
            std::vector<double> cfos;
            if (near_cfo.has_value()) {
                const double step = cpm::grid(gname)->rate / 4.0;
                for (int k = -RESYNC_CFO_STEPS; k <= RESYNC_CFO_STEPS; ++k) cfos.push_back(*near_cfo + k * step);
            }
            const auto res = search_connect_tracked(gname, cfos);
            if (!res.has_value()) continue;
            const auto cf = wire::ConnectFrame::unpack(res->payload);
            if (continuing_) {
                if (!matches_my_call(cf.callee_u32, cf.callee_is_hash())) continue;
                if (cf.version != wire::WIRE_VERSION) {
                    const auto key = wire::tier1_key(cf.session_key(), 1, 1);
                    clear_rx();
                    schedule_tx_tier1(wire::pack_connect_nak(wire::NAK_VERSION, cf.nonce), key,
                                      std::min<int>(cf.cap, cap_), TURN_S, Phase::LISTEN);
                    return true;
                }
                accept_incoming_connect(cf, gname, *res);
                return true;
            }
            if (!wire::call_matches(cf.callee_u32, cf.callee_is_hash(), call_)) continue;
            session_key_ = cf.session_key();
            peer_cfo_ = res->cfo;
            agreed_cap_ = std::min<int>(cf.cap, cap_);
            rung_ = pick_initial_rung(gname, res->snr_est, res->spread_est, agreed_cap_, pep_, multi_burst_);
            init_spread_est_ = res->spread_est;
            if (res->spread_est >= 1.0) {
                scfde_fade_ewma_ = 2.5;
                scfde_fade_inited_ = true;
            }
            connected_ = true;
            const auto t1_key = wire::tier1_key(session_key_, 1, 0);
            const auto w = wire::pack_connect_ack(mode6_of_rung(rung_), agreed_cap_, 1);
            const bool use_fast_ack = (std::string_view(gname) == "c8r50" && agreed_cap_ >= 2 &&
                                       res->snr_est >= 7.0 && res->spread_est <= 0.5 && std::abs(res->cfo) <= 10.0);
            clear_rx();
            if (use_fast_ack) {
                schedule_tx_scfde_connect_ack(w, TURN_S, Phase::WAIT_DATA);
            } else {
                schedule_tx_tier1(w, t1_key, agreed_cap_, TURN_S, Phase::WAIT_DATA);
            }
            return true;
        }
        return false;
    }

    std::optional<tier1::ReceiveResult> try_rx_tier1(int direction, int epoch, std::span<const double> cfo_list) {
        const std::array<std::uint32_t, 1> keys = {wire::tier1_key(session_key_, direction, epoch)};
        const std::int64_t hi_max = static_cast<std::int64_t>(rx_f_.size()) - static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
        if (hi_max <= 0) return std::nullopt;
        const std::int64_t hi = std::min<std::int64_t>(hi_max, reply_window_hi());
        const auto mk = t1_paced(T1Site::rx_t1, 0, hi, cfo_list, keys, false);
        return mk.has_value() ? std::optional<tier1::ReceiveResult>(mk->rx) : std::nullopt;
    }

    std::optional<tier1::ReceiveResult> try_rx_tier1_linked(int direction, int epoch, std::int64_t lo_floor) {
        const std::array<std::uint32_t, 1> keys = {wire::tier1_key(session_key_, direction, epoch)};
        const std::int64_t hi_max = static_cast<std::int64_t>(rx_f_.size()) - static_cast<std::int64_t>(tier1::L) * cpm::grid("c16r25")->T - 1;
        if (hi_max <= 0) return std::nullopt;
        const std::int64_t hi = std::min<std::int64_t>(hi_max, reply_window_hi());
        const std::array<double, 1> f1 = {peer_cfo_};
        const auto mk = t1_paced(T1Site::rx_t1_linked, lo_floor, hi, f1, keys, false);
        return mk.has_value() ? std::optional<tier1::ReceiveResult>(mk->rx) : std::nullopt;
    }

    struct ReplyWindow {
        std::int64_t origin = 0, hi = 0, extent = 0;
        double cfo = 0.0;
        bool operator==(const ReplyWindow&) const = default;
    };
    ReplyWindow reply_window() const {
        const std::int64_t T = cpm::grid("c16r25")->T;
        const std::int64_t n = static_cast<std::int64_t>(rx_f_.size());
        const std::int64_t hi = std::min<std::int64_t>(n - static_cast<std::int64_t>(tier1::L) * T - 1, reply_window_hi());
        return {rx_origin_, hi, std::min<std::int64_t>(n, hi + (static_cast<std::int64_t>(tier1::L) + 1) * T), peer_cfo_};
    }

    bool scfde_due() const {
        if (!scfde_det_) return false;
        for (std::int64_t end : scfde_wait_end_) {
            if (scfde_det_->mf_samples() >= end) return true;
        }
        return false;
    }

    bool try_rx_scfde_connect_ack() {
        if (!scfde_det_ || scfde_pending_.empty()) return false;
        const std::uint32_t mask = (session_key_ ^ 0xA5A5U) & 0xFFFFU;
        std::vector<scfde::Trigger> keep_trigs;
        std::vector<std::int64_t> keep_ends;
        for (std::size_t i = 0; i < scfde_pending_.size(); ++i) {
            const auto& trig = scfde_pending_[i];
            if (scfde_det_->mf_samples() < scfde_wait_end_[i]) {
                keep_trigs.push_back(trig);
                keep_ends.push_back(scfde_wait_end_[i]);
                continue;
            }
            const auto res = scfde_receive(*scfde_det_, trig, mask);
            if (!res.crc_ok.empty() && res.crc_ok[0] && res.payloads[0].size() >= 2) {
                const int word12 = static_cast<int>(res.payloads[0][0]) | (static_cast<int>(res.payloads[0][1]) << 8);
                if (word12 >= 0 && word12 < 4096) {
                    const auto d = wire::unpack_tier1_reply(word12);
                    if (d.rtype == "CONNECT_ACK") {
                        connected_ = true;
                        agreed_cap_ = d.cap_agreed;
                        peer_cfo_ = res.cfo;
                        rung_ = rung_from_mode6(d.mode6);
                        if (continuing_ && res.mer_db > -50.0) session_snr_ = res.mer_db;
                        emit_burst_log(res.spec ? res.spec->name : "sc2000-qpsk-r1/3", 1, false,
                                       res.mer_db > -50.0 ? std::optional<double>(res.mer_db) : std::nullopt, 1, 0);
                        return true;
                    }
                }
            }
        }
        scfde_pending_ = std::move(keep_trigs);
        scfde_wait_end_ = std::move(keep_ends);
        return false;
    }

    bool try_rx_data() {
        if (try_rx_scfde()) return true;
        if (multi_burst_ && (!scfde_pending_.empty() || !pending_scfde_decs_.empty())) return false;
        return try_rx_cpm();
    }

    void try_chase_combine_scfde(scfde::ReceiveResult& res) {
        if (!multi_burst_ || res.spec == nullptr || res.cw_llrs.size() != res.crc_ok.size()) return;
        const auto* sub = config::submode(res.spec->submode_name);
        if (!sub) return;
        const auto& cspec = codes::spec(*sub);
        const std::size_t nbits = static_cast<std::size_t>(cspec.coded_bits);
        const std::uint32_t crc_mask = session_key_ & 0xFFFFU;
        auto& bank = scfde_soft_bank_[std::string(res.spec->name)];

        for (std::size_t cw = 0; cw < res.crc_ok.size(); ++cw) {
            if (res.crc_ok[cw] || res.cw_llrs[cw].size() != nbits) continue;
            std::vector<double> llr_d(nbits);
            for (std::size_t k = 0; k < nbits; ++k) llr_d[k] = static_cast<double>(res.cw_llrs[cw][k]);
            const auto plain_d = codes::plain(cspec, llr_d, static_cast<int>(cw), 0);
            std::vector<float> plain_f(nbits);
            double sq = 0.0;
            for (std::size_t k = 0; k < nbits; ++k) {
                plain_f[k] = static_cast<float>(plain_d[k]);
                sq += plain_d[k] * plain_d[k];
            }
            const float norm_new = static_cast<float>(std::sqrt(std::max(sq, 1e-12)));

            float best_cos = 0.0f;
            std::size_t best_bi = bank.size();
            for (std::size_t bi = 0; bi < bank.size(); ++bi) {
                double dot = 0.0;
                for (std::size_t k = 0; k < nbits; ++k) dot += static_cast<double>(bank[bi].llr[k]) * static_cast<double>(plain_f[k]);
                const float cos_sim = static_cast<float>(dot / (static_cast<double>(bank[bi].norm) * static_cast<double>(norm_new)));
                if (cos_sim > best_cos) { best_cos = cos_sim; best_bi = bi; }
            }

            bool decoded = false;
            if (best_bi < bank.size() && best_cos > 0.10f) {
                Mat<float> comb(1, nbits);
                for (std::size_t k = 0; k < nbits; ++k) comb[0][k] = bank[best_bi].llr[k] + plain_f[k];
                const std::array<std::uint32_t, 1> masks = {crc_mask};
                const std::array<int, 1> indices = {codes::PLAIN};
                const auto dec = codes::decode_many(cspec, comb, masks, indices)[0];
                if (dec.ok) {
                    res.crc_ok[cw] = true;
                    res.payloads[cw] = dec.data;
                    bank.erase(bank.begin() + static_cast<std::ptrdiff_t>(best_bi));
                    decoded = true;
                }
            }
            if (!decoded) {
                if (best_bi < bank.size() && best_cos > 0.12f) {
                    auto& e = bank[best_bi];
                    double sq2 = 0.0;
                    for (std::size_t k = 0; k < nbits; ++k) {
                        e.llr[k] += plain_f[k];
                        sq2 += static_cast<double>(e.llr[k]) * static_cast<double>(e.llr[k]);
                    }
                    e.norm = static_cast<float>(std::sqrt(std::max(sq2, 1e-12)));
                } else {
                    bank.push_back(SoftEntry{std::move(plain_f), norm_new});
                    if (bank.size() > 12) bank.erase(bank.begin());
                }
            }
        }
    }

    bool finish_session_scfde(scfde::ReceiveResult& res) {
        try_chase_combine_scfde(res);
        if (accept_rx_chunks(res.payloads, res.crc_ok, res.cfo, res.spec ? res.spec->name : std::string_view{}, res.mer_db, res.fade_db)) {
            return true;
        }
        // If a third-party SC-FDE broadcast burst arrives during a session, re-decode its already-demapped
        // LLRs under BCAST_CRC_MASK without re-equalizing or disturbing the active session.
        if (continuing_ && !bcast_groups_.empty() && res.spec != nullptr) {
            const auto bres = scfde::redecode_llrs(res, BCAST_CRC_MASK);
            if (!bres.crc_ok.empty() && bres.crc_ok[0] &&
                bres.payloads[0].size() >= 7U &&
                (bres.payloads[0][0] == BCAST_MAGIC || bres.payloads[0][0] == BCAST_FRAG_MAGIC)) {
                const std::optional<double> snr =
                    (bres.mer_db > -50.0) ? std::optional<double>(bres.mer_db) : std::nullopt;
                handle_rx_bcast_chunks(bres.payloads, bres.crc_ok, bres.spec->name, snr);
                return false;
            }
        }
        if (res.spec != nullptr) {
            emit_burst_log(res.spec->name, static_cast<int>(res.crc_ok.size()), true, std::nullopt, 0,
                           static_cast<int>(res.crc_ok.size()));
        }
        return false;
    }

    bool step_pending_scfde_decode() {
        EScope es(EngineProf::scfde_decode);
        return step_pending_scfde_decode_impl();
    }
    bool step_pending_scfde_decode_impl() {
        if (!scfde_det_ || pending_scfde_decs_.empty()) return false;
        for (std::size_t i = 0; i < pending_scfde_decs_.size(); ++i) {
            if (!scfde_det_->step_decode(pending_scfde_decs_[i].job)) continue;
            if (!pending_scfde_decs_[i].job.done) return false;  // 1 CW budget spent this tick
            auto done = std::move(pending_scfde_decs_[i]);
            pending_scfde_decs_.erase(pending_scfde_decs_.begin() + static_cast<std::ptrdiff_t>(i));
            if (done.for_bcast) {
                finish_bcast_scfde(done.job.res);
                return false;
            }
            if (finish_session_scfde(done.job.res)) {
                on_rx_data_complete(phase_ == Phase::WAIT_PEER_DATA);
                return true;
            }
            return false;
        }
        return false;
    }

    bool try_rx_scfde() {
        if (scfde_det_ && !scfde_pending_.empty()) {
            std::vector<scfde::Trigger> keep_trigs;
            std::vector<std::int64_t> keep_ends;
            bool stepped = false;
            bool accepted = false;
            for (std::size_t i = 0; i < scfde_pending_.size(); ++i) {
                const auto& trig = scfde_pending_[i];
                if (stepped || scfde_det_->mf_samples() < scfde_wait_end_[i]) {
                    keep_trigs.push_back(trig);
                    keep_ends.push_back(scfde_wait_end_[i]);
                    continue;
                }
                stepped = true;
                auto job = scfde_det_->start_decode(trig, session_key_ & 0xFFFFU);
                if (job.done) {
                    if (finish_session_scfde(job.res)) {
                        accepted = true;
                        break;
                    }
                } else {
                    if (!job.res.crc_ok.empty() && job.res.crc_ok[0]) {
                        const std::int64_t need = scfde_det_->burst_end_sample(trig, job.res.n_cw);
                        const std::int64_t suppress_end = std::max<std::int64_t>(0, need - 1200);
                        scfde_active_end_ = std::max(scfde_active_end_, suppress_end);
                    }
                    pending_scfde_decs_.push_back(PendingScfdeDecode{std::move(job), false});
                }
            }
            if (accepted) return true;
            if (scfde_active_end_ > 0 && !keep_trigs.empty()) {
                std::vector<scfde::Trigger> filt_trigs;
                std::vector<std::int64_t> filt_ends;
                for (std::size_t i = 0; i < keep_trigs.size(); ++i) {
                    if (keep_trigs[i].start < scfde_active_end_ && keep_ends[i] <= scfde_det_->burst_end_sample(keep_trigs[i], 1)) continue;
                    filt_trigs.push_back(keep_trigs[i]);
                    filt_ends.push_back(keep_ends[i]);
                }
                keep_trigs = std::move(filt_trigs);
                keep_ends = std::move(filt_ends);
            }
            scfde_pending_ = std::move(keep_trigs);
            scfde_wait_end_ = std::move(keep_ends);
        }
        return false;
    }

    bool accept_rx_chunks(const std::vector<std::vector<std::uint8_t>>& payloads,
                          const std::vector<bool>& crc_ok,
                          double cfo,
                          std::string_view spec_name,
                          double mer_db = -99.0,
                          double fade_db = -1.0,
                          std::optional<std::pair<std::uint16_t, std::uint16_t>> ctl_ack = std::nullopt) {
        if (crc_ok.empty() || payloads.size() != crc_ok.size()) return false;
        std::size_t n_ok = 0;
        for (bool ok : crc_ok) if (ok) ++n_ok;
        if (!multi_burst_) {
            if (n_ok != crc_ok.size()) return false;
            got_.clear();
            for (const auto& p : payloads) got_.insert(got_.end(), p.begin(), p.end());
            if (got_.size() > payload_.size()) got_.resize(payload_.size());
            last_rx_had_data_ = true;
            peer_cfo_ = cfo;
            if (!spec_name.empty()) {
                const int idx = rung_from_name(spec_name);
                if (idx >= 0) rung_ = idx;
            }
            return true;
        }
        if (n_ok == 0) return false;
        const int rx_rung = !spec_name.empty() ? rung_from_name(spec_name) : rung_;
        const int hdr_b = rung_multi_hdr_bytes((rx_rung >= 0) ? rx_rung : rung_, continuing_);
        std::uint64_t best_peer_ack = tx_ack_bytes_;
        std::uint16_t best_peer_mask = peer_rx_mask_;
        int best_peer_rung = peer_ack_rung_;
        auto merge_ack = [&](std::uint16_t wire_ack, std::uint16_t peer_mask) {
            std::uint64_t peer_ack = continuing_ ? unwrap_u16(wire_ack, tx_ack_bytes_) : static_cast<std::uint64_t>(wire_ack);
            peer_ack = std::min(tx_written_, peer_ack);
            if (peer_ack > best_peer_ack) {
                best_peer_ack = peer_ack;
                best_peer_mask = peer_mask;
                best_peer_rung = (rx_rung >= 0) ? rx_rung : rung_;
            } else if (peer_ack == best_peer_ack && (rx_rung < 0 || rx_rung == best_peer_rung || best_peer_rung < 0)) {
                best_peer_mask |= peer_mask;
                if (rx_rung >= 0) best_peer_rung = rx_rung;
            }
        };
        if (ctl_ack.has_value()) merge_ack(ctl_ack->first, ctl_ack->second);

        bool any_data_cw = false;
        for (std::size_t i = 0; i < payloads.size(); ++i) {
            if (!crc_ok[i] || payloads[i].size() < static_cast<std::size_t>(hdr_b)) continue;
            const std::uint16_t wire_tx_off = static_cast<std::uint16_t>(payloads[i][0] | (payloads[i][1] << 8));
            const std::uint16_t wire_peer_ack = static_cast<std::uint16_t>(payloads[i][2] | (payloads[i][3] << 8));
            const bool is_sc = LADDER[static_cast<std::size_t>((rx_rung >= 0) ? rx_rung : rung_)].is_scfde;
            const std::uint16_t peer_mask = is_sc
                ? static_cast<std::uint16_t>(payloads[i][4] | (payloads[i][5] << 8))
                : static_cast<std::uint16_t>(0);
            merge_ack(wire_peer_ack, peer_mask);

            if (continuing_) {
                const std::size_t data_len = static_cast<std::size_t>(payloads[i][static_cast<std::size_t>(hdr_b - 2)]) |
                                             (static_cast<std::size_t>(payloads[i][static_cast<std::size_t>(hdr_b - 1)]) << 8);
                const std::size_t avail = payloads[i].size() - static_cast<std::size_t>(hdr_b);
                const std::size_t keep = std::min(data_len, avail);
                if (keep > 0) {
                    any_data_cw = true;
                    const std::uint64_t tx_off = unwrap_u16(wire_tx_off, rx_delivered_);
                    if (tx_off <= rx_delivered_ + 32768ULL && tx_off + keep > rx_delivered_) {
                        const std::size_t clip = (tx_off < rx_delivered_) ? static_cast<std::size_t>(rx_delivered_ - tx_off) : 0U;
                        const std::uint64_t seg_off = tx_off + clip;
                        std::vector<std::uint8_t> seg(
                            payloads[i].begin() + static_cast<std::ptrdiff_t>(hdr_b + clip),
                            payloads[i].begin() + static_cast<std::ptrdiff_t>(hdr_b + keep));
                        auto it = rx_ooo_.find(seg_off);
                        if (it == rx_ooo_.end() || seg.size() > it->second.size()) rx_ooo_[seg_off] = std::move(seg);
                    }
                }
            } else {
                const std::size_t tx_off = wire_tx_off;
                if (tx_off < payload_.size()) {
                    const std::size_t avail = payloads[i].size() - static_cast<std::size_t>(hdr_b);
                    const std::size_t keep = std::min(avail, payload_.size() - tx_off);
                    if (keep > 0) {
                        any_data_cw = true;
                        std::vector<std::uint8_t> seg(payloads[i].begin() + hdr_b, payloads[i].begin() + static_cast<std::ptrdiff_t>(hdr_b + keep));
                        auto it = rx_ooo_.find(tx_off);
                        if (it == rx_ooo_.end() || seg.size() > it->second.size()) rx_ooo_[tx_off] = std::move(seg);
                    }
                }
            }
        }
        last_rx_had_data_ = any_data_cw;
        last_rx_partial_ = (n_ok < crc_ok.size());
        const std::uint64_t prev_tx_ack = tx_ack_bytes_;
        advance_tx_ack(best_peer_ack);
        peer_rx_mask_ = best_peer_mask;
        peer_ack_rung_ = best_peer_rung;

        if (continuing_) {
            const std::uint64_t before = rx_delivered_;
            while (true) {
                auto it = rx_ooo_.lower_bound(rx_delivered_);
                if (it != rx_ooo_.begin()) {
                    auto prev = std::prev(it);
                    if (prev->first <= rx_delivered_ && prev->first + prev->second.size() > rx_delivered_) {
                        const std::size_t skip = static_cast<std::size_t>(rx_delivered_ - prev->first);
                        rx_out_.insert(rx_out_.end(), prev->second.begin() + static_cast<std::ptrdiff_t>(skip), prev->second.end());
                        rx_delivered_ += prev->second.size() - skip;
                        rx_ooo_.erase(prev);
                        continue;
                    }
                }
                if (it != rx_ooo_.end() && it->first == rx_delivered_) {
                    rx_out_.insert(rx_out_.end(), it->second.begin(), it->second.end());
                    rx_delivered_ += it->second.size();
                    rx_ooo_.erase(it);
                    continue;
                }
                break;
            }
            if (rx_delivered_ > before || any_data_cw) {
                last_data_t_ = now_;
                no_progress_bursts_ = 0;
            }
        } else {
            while (got_.size() < payload_.size()) {
                auto it = rx_ooo_.lower_bound(got_.size());
                if (it != rx_ooo_.begin()) {
                    auto prev = std::prev(it);
                    if (prev->first <= got_.size() && prev->first + prev->second.size() > got_.size()) {
                        const std::size_t skip = static_cast<std::size_t>(got_.size() - prev->first);
                        got_.insert(got_.end(), prev->second.begin() + static_cast<std::ptrdiff_t>(skip), prev->second.end());
                        rx_ooo_.erase(prev);
                        continue;
                    }
                }
                if (it != rx_ooo_.end() && it->first == got_.size()) {
                    got_.insert(got_.end(), it->second.begin(), it->second.end());
                    rx_ooo_.erase(it);
                    continue;
                }
                break;
            }
            if (got_.size() > payload_.size()) got_.resize(payload_.size());
        }

        peer_cfo_ = cfo;
        // In continuing mode, a 0-byte pure ACK burst (sent at sc2000-qpsk-r1/3 for robustness)
        // must not knock the data sender back down from higher rungs like sc2000-64l-r3/4.
        if (rx_rung >= 0 && (!continuing_ || any_data_cw)) rung_ = rx_rung;
        if (is_scfde_rung(rung_)) {
            scfde_ever_ok_ = true;
            scfde_floor_retries_ = 0;
        }
        if (mer_db > -50.0) {
            scfde_mer_ewma_ = scfde_mer_inited_ ? (0.65 * scfde_mer_ewma_ + 0.35 * mer_db) : mer_db;
            scfde_mer_inited_ = true;
            if (fade_db >= 0.0) {
                scfde_fade_ewma_ = scfde_fade_inited_ ? (0.65 * scfde_fade_ewma_ + 0.35 * fade_db) : fade_db;
                scfde_fade_inited_ = true;
            }
        }
        if (stepup_from_ >= 0) {
            if ((!continuing_ || any_data_cw) && rx_rung > stepup_to_) {
                // Peer stepped us back down after a step-up: record failure and back off.
                ++stepup_fails_[static_cast<std::size_t>(stepup_from_)];
                stepup_from_ = -1;
            } else if ((!continuing_ || any_data_cw) && rung_ == stepup_to_ && n_ok * 2 >= crc_ok.size()) {
                stepup_from_ = -1;
            } else if (continuing_ && !any_data_cw && best_peer_ack > prev_tx_ack && rung_ == stepup_to_) {
                stepup_from_ = -1;
            }
        }
        if (rung_ != streak_rung_ || n_ok != crc_ok.size()) clean_streak_ = 0;
        streak_rung_ = rung_;
        const auto meas = cpm_meas_;
        cpm_meas_.reset();
        if (meas.has_value()) last_cpm_spread_ = meas->second;

        // Update session SNR and burst log hooks
        std::optional<double> snr_for_log;
        if (is_scfde_rung(rung_) && mer_db > -50.0) {
            snr_for_log = mer_db;
            session_snr_ = mer_db;
        } else if (meas.has_value()) {
            snr_for_log = meas->first;
            session_snr_ = meas->first;
        }
        emit_burst_log(!spec_name.empty() ? spec_name : LADDER[static_cast<std::size_t>(rung_)].name,
                       static_cast<int>(crc_ok.size()), false, snr_for_log,
                       static_cast<int>(n_ok), static_cast<int>(crc_ok.size() - n_ok));

        if (n_ok * 2 < crc_ok.size()) {
            step_down_rung();
        } else if (n_ok == crc_ok.size() && is_scfde_rung(rung_) && mer_db > -50.0 && (!continuing_ || any_data_cw)) {
            const int prv = prev_rung(rung_);
            double req_mer = 999.0;
            if (prv == 5) req_mer = 1.5;
            else if (prv == 4) req_mer = 4.0;
            else if (prv == 3) req_mer = 6.5;
            else if (prv == 2) req_mer = 10.5;
            else if (prv == 1) req_mer = 13.5;
            else if (prv == 0) req_mer = 18.0;
            else if (prv == 10) req_mer = 1.5;
            else if (prv == 9) req_mer = 4.0;
            else if (prv == 8) req_mer = 7.5;
            else if (prv == 7) req_mer = 11.5;
            // Fading-aware SC-FDE step-up (Q31): penalize deep intra-burst fades (mer_db - q20_db),
            // require clean bursts, and back off exponentially after failed step-ups.
            const double fade_est = scfde_fade_inited_ ? scfde_fade_ewma_ : 0.0;
            const bool scfde_fading = (fade_est >= 1.8) || (init_spread_est_ >= 1.0);
            const double fade_penalty = std::clamp(1.8 * (fade_est - 1.2), 0.0, 5.5);
            const double eff_mer = (scfde_fading && scfde_mer_inited_ ? std::min(mer_db, scfde_mer_ewma_) : mer_db) - fade_penalty;
            const int base_need = scfde_fading ? 2 : 1;
            const int need = base_need << std::min(stepup_fails_[static_cast<std::size_t>(rung_)], CPM_STEP_UP_BACKOFF_MAX);
            if (prv != rung_ && eff_mer >= req_mer) {
                if (++clean_streak_ >= need) {
                    stepup_from_ = rung_;
                    stepup_to_ = prv;
                    rung_ = prv;
                    peer_rx_mask_ = 0;
                    clean_streak_ = 0;
                    streak_rung_ = rung_;
                }
            } else {
                clean_streak_ = 0;
            }
        } else if (n_ok == crc_ok.size() && !is_scfde_rung(rung_) && meas.has_value()) {
            const int prv = prev_rung(rung_);
            const double need_snr = cpm_step_up_min_snr(LADDER[static_cast<std::size_t>(rung_)].name,
                                                        LADDER[static_cast<std::size_t>(prv)].name, meas->second);
            const int need = CPM_STEP_UP_STREAK << std::min(stepup_fails_[static_cast<std::size_t>(rung_)], CPM_STEP_UP_BACKOFF_MAX);
            if (prv != rung_ && meas->first >= need_snr) {
                if (++clean_streak_ >= need) {
                    stepup_from_ = rung_;
                    stepup_to_ = prv;
                    rung_ = prv;
                    peer_rx_mask_ = 0;
                    clean_streak_ = 0;
                    streak_rung_ = rung_;
                }
            } else {
                clean_streak_ = 0;
            }
        }
        return true;
    }

    bool try_rx_cpm() {
        const double buf_s = static_cast<double>(rx_f_.size()) / FS;
        std::vector<const char*> grids;
        const std::string_view rname = LADDER[static_cast<std::size_t>(rung_)].name;
        if (rname.starts_with("fsk32r62") && agreed_cap_ >= 2) grids = {"c32r62", "c8r50", "c16r25"};
        else if (rname.starts_with("fsk8r50")) grids = {"c8r50", "c16r25"};
        else if (rname.starts_with("fsk16r25")) grids = {"c16r25"};
        else if (agreed_cap_ == 0) grids = {"c8r50", "c16r25"};
        else grids = {"c32r62", "c8r50", "c16r25"};
        if (multi_burst_ && !is_scfde_rung(rung_)) {
            const int up = prev_rung(rung_);
            const std::string_view upn = LADDER[static_cast<std::size_t>(up)].name;
            if (up != rung_ && !is_scfde_rung(up) && cpm_step_up_possible(rname, upn)) {
                const char* ug = cpm_grid_name(upn);
                if (std::find_if(grids.begin(), grids.end(), [&](const char* x) { return std::string_view(x) == ug; }) == grids.end())
                    grids.push_back(ug);
            }
        }

        const std::size_t turn_gi = static_cast<std::size_t>(scan_tick_) % grids.size();
        const double cpm_delay_s = multi_burst_ ? 9.5 : 5.5;
        const bool bcast_cpm_now = continuing_ && !bcast_groups_.empty() && (phase_ == Phase::CONNECTED_IDLE);
        const bool allow_search = (!is_scfde_rung(rung_) || buf_s >= cpm_delay_s || bcast_cpm_now);

        for (std::size_t gi = 0; gi < grids.size(); ++gi) {
            const char* gname = grids[gi];
            const auto& g = *cpm::grid(gname);
            auto& cs = cpm_[gname];
            const bool is_turn = (gi == turn_gi);
            if (is_turn || cs.lock.has_value()) {
                EScope es(EngineProf::track);
                cs.track->feed(rx_f_, rx_origin_);
            }
            if (!allow_search) continue;

            if (is_turn && !cs.lock.has_value()) {
                const std::int64_t hdr1 = cpm::hdr_span(g, 1);
                cs.scanned = std::max(cs.scanned, rx_origin_);
                const std::int64_t hi_abs_full = rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) - hdr1;
                const std::int64_t hi_abs = multi_burst_ ? std::min(hi_abs_full, cs.scanned + 16000) : hi_abs_full;
                if (hi_abs > cs.scanned) {
                    const std::int64_t lo_rel = cs.scanned - rx_origin_;
                    const std::int64_t hi_rel = hi_abs - rx_origin_;
                    // paced on the port: a FindF stepped a stage a tick from step() (step_cpm_finds)
                    if (!cs.find) {
                        cs.find.emplace(g, *cs.track, rx_origin_, lo_rel, hi_rel, true);
                        cs.find->set_fine_points(CPM_FINE_POINTS);
                        cs.find->set_read_budget(CPM_READ_ROWS, CPM_READ_CANDS);
                        cs.find_late = false;
                        cs.scanned = hi_abs;
                    }
                }
            }
            if (cs.lock.has_value() && cs.lock->wait) {
                if (rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) >= cs.abs_hdr_end) {
                    cpm::Lock cand_rel = *cs.lock;
                    cand_rel.start = cs.abs_start - rx_origin_;
                    cand_rel.header_end = cs.abs_hdr_end - rx_origin_;
                    if (cand_rel.start < 0) {
                        cs.lock.reset();
                    } else if (!cs.find) {  // the late lock, paced as the search
                        cs.find.emplace(g, cand_rel);
                        cs.find->set_read_budget(CPM_READ_ROWS, CPM_READ_CANDS);
                        cs.find_late = true;
                    }
                }
            }
            if (!pending_cpm_dec_.has_value() && cs.lock.has_value() && !cs.lock->wait &&
                rx_origin_ + static_cast<std::int64_t>(rx_f_.size()) >= cs.abs_end) {
                cpm::Lock lk_rel = *cs.lock;
                lk_rel.start = cs.abs_start - rx_origin_;
                lk_rel.end = cs.abs_end - rx_origin_;
                const std::int64_t finished_end = cs.abs_end;
                auto st_ptr = std::move(cs.stream);
                cs.lock.reset();
                cs.scanned = std::max(cs.scanned, finished_end - static_cast<std::int64_t>(g.T));
                if (!st_ptr && lk_rel.start < 0) continue;

                auto r = st_ptr ? st_ptr->finish(rx_view(st_ptr->abs_base)) : receive_now(g, rx_f_, lk_rel);
                if (std::getenv("ENGINEF_DEBUG"))
                    std::fprintf(stderr, "[enginef %s %.1f s] finish: n_cw %d ctl %d stream %d\n", call_.c_str(), now_, r.n_cw,
                                 r.n_ctl_slots, st_ptr ? 1 : 0);
                const int n_data = r.n_cw - r.n_ctl_slots;
                if (n_data <= 0) continue;
                PendingCpmDecode dec_job;
                dec_job.r = std::move(r);
                dec_job.n_data = n_data;
                dec_job.payloads.resize(static_cast<std::size_t>(n_data));
                dec_job.crc_ok.assign(static_cast<std::size_t>(n_data), false);
                dec_job.finished_at = now_;
                dec_job.next_at = now_ + 0.01;
                pending_cpm_dec_ = std::move(dec_job);
                return false;
            }
        }
        return false;
    }

    bool step_pending_cpm_decode() {
        EScope es(EngineProf::cpm_decode);
        return step_pending_cpm_decode_impl();
    }
    bool step_pending_cpm_decode_impl() {
        if (!pending_cpm_dec_.has_value() || now_ < pending_cpm_dec_->next_at) return false;
        auto& d = *pending_cpm_dec_;
        // Check CPM control CW bit 7 on the first tick so third-party CPM broadcasts arriving
        // during an active session are routed to the broadcast path without disturbing the session.
        if (d.next_cw == 0 && !d.for_bcast && continuing_ && !bcast_groups_.empty() && !d.r.soft.empty()) {
            const auto& g = cpm::grid_of(*d.r.spec);
            const auto& c_ctl = codes::spec(cpm::ctl(g));
            const auto& csv = d.r.soft[0];
            Mat<float> cmf(1, csv.size());
            for (std::size_t k = 0; k < csv.size(); ++k) cmf[0][k] = static_cast<float>(csv[k]);
            const std::array<int, 1> cidx = {0};
            const auto cdec = codes::decode_many(c_ctl, cmf, {}, cidx)[0];
            if (cdec.ok && !cdec.data.empty() && (cdec.data[0] & 0x80U) != 0U) {
                d.for_bcast = true;
            }
        }
        // the data CW's GF(M) LDPC decode on the port, paced: GF_EDGES edges a tick (native decoded it whole)
        const int j = d.next_cw;
        const auto& c_dat = codes::spec(*d.r.spec);
        if (!d.gf) {
            const auto& sv = d.r.soft[static_cast<std::size_t>(d.r.n_ctl_slots + j)];
            d.gf = std::make_unique<GfPaced>(gf_graph(c_dat));
            d.gf->start(sv, d.for_bcast ? BCAST_CRC_MASK : 0U, j + 1);
        }
        if (!d.gf->step(GF_EDGES)) return false;
        ++d.next_cw;
        const bool dec_ok = d.gf->ok();
        d.crc_ok[static_cast<std::size_t>(j)] = dec_ok;
        if (dec_ok) d.payloads[static_cast<std::size_t>(j)] = d.gf->payload();
        d.gf.reset();
        struct { bool ok; } dec{dec_ok};
        if (d.next_cw < d.n_data) {
            d.next_at = now_ + (dec.ok ? 0.01 : 0.35);
            return false;
        }
        const double turn_s = std::max(0.0, TURN_S - (now_ - d.finished_at));
        auto done = std::move(*pending_cpm_dec_);
        pending_cpm_dec_.reset();
        if (done.for_bcast) {
            const auto& g = cpm::grid_of(*done.r.spec);
            const auto meas = measure_f(g, done.r.E, static_cast<int>(done.r.E.rows));
            std::vector<std::uint8_t> ctl_hdr;
            if (!done.r.soft.empty()) {
                const auto& c_ctl = codes::spec(cpm::ctl(g));
                const auto& csv = done.r.soft[0];
                Mat<float> cmf(1, csv.size());
                for (std::size_t k = 0; k < csv.size(); ++k) cmf[0][k] = static_cast<float>(csv[k]);
                const std::array<int, 1> cidx = {0};
                const auto cdec = codes::decode_many(c_ctl, cmf, {}, cidx)[0];
                if (cdec.ok && !cdec.data.empty()) {
                    if ((cdec.data[0] & 0x80U) == 0U) {
                        return false;  // session burst from another pair, not broadcast
                    }
                    if (cdec.data.size() > 1U) {
                        ctl_hdr.assign(cdec.data.begin() + 1, cdec.data.end());
                    }
                }
            }
            handle_rx_bcast_chunks(done.payloads, done.crc_ok, done.r.spec->name, meas.snr_est, ctl_hdr);
            return false;
        }
        std::optional<std::pair<std::uint16_t, std::uint16_t>> ctl_ack;
        if (multi_burst_) {
            const auto& g = cpm::grid_of(*done.r.spec);
            const auto meas = measure_f(g, done.r.E, static_cast<int>(done.r.E.rows));
            cpm_meas_ = std::pair<double, double>{meas.snr_est, meas.spread_est};
            if (!done.r.soft.empty()) {
                const auto& c_ctl = codes::spec(cpm::ctl(g));
                const auto& csv = done.r.soft[0];
                Mat<float> cmf(1, csv.size());
                for (std::size_t k = 0; k < csv.size(); ++k) cmf[0][k] = static_cast<float>(csv[k]);
                const std::array<int, 1> cidx = {0};
                const auto cdec = codes::decode_many(c_ctl, cmf, {}, cidx)[0];
                if (cdec.ok && cdec.data.size() >= 5) {
                    const std::uint16_t pack = static_cast<std::uint16_t>(cdec.data[1] | (cdec.data[2] << 8));
                    const std::uint16_t pmask = static_cast<std::uint16_t>(cdec.data[3] | (cdec.data[4] << 8));
                    ctl_ack = std::pair<std::uint16_t, std::uint16_t>{pack, pmask};
                }
            }
        }
        if (accept_rx_chunks(done.payloads, done.crc_ok, done.r.cfo, done.r.spec->name, -99.0, -1.0, ctl_ack)) {
            on_rx_data_complete(phase_ == Phase::WAIT_PEER_DATA, turn_s);
            return true;
        }
        emit_burst_log(done.r.spec->name, done.n_data, true, std::nullopt, 0, done.n_data);
        return false;
    }

    int idx_;
    bool continuing_ = false;
    bool is_caller_ = true;
    std::string call_;
    std::vector<std::string> aliases_;
    std::string peer_;
    std::string callee_;
    std::vector<std::uint8_t> payload_;
    bool multi_burst_ = false;
    int cap_;
    int agreed_cap_;
    bool pep_;
    std::mt19937_64 rng_;

    double now_ = 0.0;
    Phase phase_ = Phase::IDLE;
    bool connected_ = false;
    std::vector<std::uint8_t> got_;
    arq::Bytes rx_out_;
    std::vector<std::string> events_;
    struct SoftEntry {
        std::vector<float> llr;
        float norm = 1.0f;
    };
    std::map<std::uint64_t, std::vector<std::uint8_t>> rx_ooo_;
    std::uint64_t tx_base_off_ = 0;
    std::uint64_t tx_written_ = 0;
    std::uint64_t tx_ack_bytes_ = 0;
    std::vector<std::uint64_t> tx_sent_ends_;
    std::uint64_t rx_delivered_ = 0;
    bool last_rx_had_data_ = false;
    bool last_rx_partial_ = false;
    std::uint16_t peer_rx_mask_ = 0;
    int peer_ack_rung_ = -1;
    std::map<std::pair<int, std::uint64_t>, std::vector<std::uint8_t>> tx_cw_cache_;
    std::map<std::string, std::vector<SoftEntry>> scfde_soft_bank_;
    bool scfde_ever_ok_ = false;
    int scfde_floor_retries_ = 0;
    double init_spread_est_ = 0.0;
    double scfde_mer_ewma_ = 0.0;
    bool scfde_mer_inited_ = false;
    double scfde_fade_ewma_ = 0.0;
    bool scfde_fade_inited_ = false;
    int clean_streak_ = 0;
    int streak_rung_ = -1;
    std::optional<std::pair<double, double>> cpm_meas_;
    double last_cpm_spread_ = 0.0;
    int stepup_from_ = -1, stepup_to_ = -1;
    std::array<int, LADDER.size()> stepup_fails_{};
    bool sent_acked_ = false;
    bool closed_ = false;

    // Continuing-session state
    bool chat_ = false;
    double idle_close_s_ = IDLE_CLOSE_DEFAULT_S;
    int max_connect_tries_ = DEFAULT_CONNECT_TRIES;
    double last_heard_ = 0.0;
    double last_data_t_ = 0.0;
    double last_rx_activity_t_ = 0.0;
    double last_air_end_ = 0.0;
    double busy_wait_since_ = -1.0;
    double rx_fast_pwr_ = 0.0;
    double rx_floor_pwr_ = 0.0;
    bool rx_pwr_inited_ = false;
    double tx_queued_at_ = 0.0;
    double wake_ready_at_ = 0.0;
    int wake_tries_ = 0;
    int no_progress_bursts_ = 0;
    bool want_disc_ = false;
    int want_disc_reason_ = wire::DISC_CLIENT;
    int disc_reason_ = wire::DISC_CLIENT;
    double disc_started_at_ = 0.0;
    std::string pending_close_reason_;
    int keepalive_epoch_ = 0;
    bool keepalive_pending_ = false;
    double next_keepalive_at_ = 0.0;
    double keepalive_deadline_ = 0.0;
    double last_idle_t1_scan_t_ = 0.0;
    double last_idle_conn_scan_t_ = 0.0;
    std::optional<double> session_snr_;

    // Transmitter / Station integration
    bool stream_tx_ = false;
    double ptt_delay_s_ = 0.0;
    double last_stream_chunk_t_ = -1.0;
    std::atomic<double> tx_latency_s_{0.0};
    std::atomic<bool> channel_busy_now_{false};
    std::vector<SoloEngineF::TxChunk> tx_chunks_;
    bool tx_abort_pending_ = false;
    std::optional<std::string> pending_tx_submode_;
    std::optional<std::string> active_tx_submode_;
    std::function<void(const arq::BurstHeard&)> on_burst_;
    std::function<void(int, int)> on_decoded_;

    std::uint16_t nonce_ = 1;
    std::uint32_t session_key_ = 0;
    double peer_cfo_ = 0.0;
    int rung_ = 4;
    int conn_attempt_ = 0;
    int disc_attempt_ = 0;

    std::vector<double> tx_buf_;
    std::size_t tx_pos_ = 0;
    TxSrc tx_src_;  // the transmission being sent, conditioned a chunk at a time
    std::size_t tx_raw_size() const { return tx_src_ ? tx_src_->size() : 0; }
    std::size_t tx_raw_pos_ = 0;
    const cpm::Grid* tx_stream_grid_ = nullptr;
    const scfde::Spec* tx_stream_scfde_ = nullptr;
    int tx_stream_cap_ = 2;
    bool has_pending_tx_ = false;
    bool has_pending_build_ = false;
    TxBuildKind pending_build_kind_ = TxBuildKind::NONE;
    int pending_t1_msg_ = 0;
    std::uint32_t pending_t1_key_ = 0;
    std::array<std::uint8_t, 12> pending_conn_raw_{};
    const char* pending_conn_grid_ = "c8r50";
    int pending_data_rung_ = 4;
    std::uint32_t pending_data_crc_mask_ = 0;
    std::uint64_t pending_tx_off_ = 0;
    std::uint64_t pending_peer_ack_ = 0;
    std::uint16_t pending_my_rx_mask_ = 0;
    std::uint16_t pending_peer_rx_mask_ = 0;
    int pending_peer_ack_rung_ = -1;
    double pending_tx_time_ = 0.0;
    TxSrc pending_tx_src_;
    const cpm::Grid* pending_tx_grid_ = nullptr;
    const scfde::Spec* pending_tx_scfde_ = nullptr;
    int pending_tx_cap_ = 2;
    Phase pending_tx_next_ = Phase::IDLE;
    Phase next_phase_after_tx_ = Phase::IDLE;

    std::int64_t rx_origin_ = 0;
    // The receive buffer (30 s, float; native's rx_buf_ was double): every receive path reads it.
    std::vector<float> rx_f_;
    std::int64_t rx_total_samps_ = 0;
    std::map<std::string, CpmState> cpm_;
    int max_cap_ = 2;  // the widest session this station makes (0: 500 Hz, 1: 1 kHz, 2: 2.3 kHz)
    struct PendingCpmDecode {
        ReceivedF r;
        int n_data = 0;
        int next_cw = 0;
        std::vector<std::vector<std::uint8_t>> payloads;
        std::vector<bool> crc_ok;
        double finished_at = 0.0;
        double next_at = 0.0;
        bool for_bcast = false;
        std::unique_ptr<GfPaced> gf;  // the data CW being decoded (the port's paced GF(M) LDPC)
    };
    std::optional<PendingCpmDecode> pending_cpm_dec_;

    // Broadcast backend state (Phase 5, seam Q14)
    struct BcastGroup {
        int refcount = 0;
        std::optional<std::string> from_call;
    };
    struct BcastTxJob {
        std::int64_t id = 0;
        int key = 0;
        int rung = 15;
        std::string sender;
        std::vector<arq::Bytes> frames;
        bool emit_sent = true;
        std::uint8_t frag_id = 0;
        std::uint8_t frag_idx = 0;
        std::uint8_t frag_count = 0;
    };

    std::map<int, BcastGroup> bcast_groups_;
    std::deque<BcastTxJob> bcast_tx_queue_;
    BcastTxJob pending_bcast_job_;
    std::int64_t bcast_next_id_ = 0;
    std::int64_t active_bcast_tx_id_ = 0;
    bool active_bcast_emit_sent_ = false;
    std::uint8_t bcast_frag_seq_ = 0;
    std::map<BcastReasmKey, BcastReasmBuf> bcast_reasm_;
    std::vector<std::int64_t> bcast_sent_;
    std::vector<solo_host::HeardBurst> bcast_heard_;
    int bcast_persist_ = 63;
    double bcast_slot_s_ = 1.0;
    double bcast_next_slot_t_ = 0.0;
    double bcast_busy_since_ = -1.0;
    bool bcast_was_busy_ = false;
    double last_bcast_tx_end_t_ = -1.0;
    double last_bcast_rx_end_t_ = -1.0;
    int bcast_cont_count_ = 0;
    double last_bcast_cpm_scan_t_ = 0.0;
    int bcast_cpm_tick_ = 0;

    double last_scan_t_ = 0.0;
    double ack_check_at_ = 0.0;
    double wait_until_ = 0.0;
    int scan_tick_ = 0;
    int conn_ack_cfo_idx_ = 0;
    std::optional<ReplyWindow> data_ack_miss_;
    bool resync_due_ = false;
    std::unique_ptr<sff::StreamDetectorF> scfde_det_;  // the port's float detector (proto/scfdef)
    std::string scfde_band_;
    bool scfde_det_dirty_ = false;
    struct PendingScfdeDecode {
        sff::Job job;
        bool for_bcast = false;
    };
    std::vector<scfde::Trigger> scfde_pending_;
    std::vector<std::int64_t> scfde_wait_end_;
    std::vector<PendingScfdeDecode> pending_scfde_decs_;
    std::int64_t scfde_active_end_ = 0;
    tier1::Cache tier1_cache_;
};

}  // namespace

struct SoloEngineF::Impl {
    SoloStation st;
    template <typename... Args>
    explicit Impl(Args&&... args) : st(std::forward<Args>(args)...) {}
};

SoloEngineF::SoloEngineF(int idx, std::string call, std::vector<std::uint8_t> payload, int cap, std::uint64_t seed, bool pep)
    : impl_(std::make_unique<Impl>(idx, std::move(call), std::move(payload), cap, seed, pep)) {}
SoloEngineF::SoloEngineF(std::string call, int cap, std::uint64_t seed, bool pep)
    : impl_(std::make_unique<Impl>(std::move(call), cap, seed, pep)) {}
SoloEngineF::~SoloEngineF() = default;
SoloEngineF::SoloEngineF(SoloEngineF&&) noexcept = default;
SoloEngineF& SoloEngineF::operator=(SoloEngineF&&) noexcept = default;

bool SoloEngineF::connected() const { return impl_->st.connected(); }
const std::vector<std::uint8_t>& SoloEngineF::got() const { return impl_->st.got(); }
bool SoloEngineF::sent_acked() const { return impl_->st.sent_acked(); }
bool SoloEngineF::closed() const { return impl_->st.closed(); }
void SoloEngineF::start_connect(std::string callee, int cap) { impl_->st.start_connect(std::move(callee), cap); }
void SoloEngineF::start_disconnect() { impl_->st.start_disconnect(); }
std::array<double, SoloEngineF::BLOCK> SoloEngineF::step(std::span<const double> rx_8k) {
    std::fill(std::begin(eprof().step), std::end(eprof().step), 0);
    return impl_->st.step(rx_8k);
}

bool SoloEngineF::ptt() const { return impl_->st.ptt(); }
void SoloEngineF::set_stream_tx(bool on) { impl_->st.set_stream_tx(on); }
std::vector<SoloEngineF::TxChunk> SoloEngineF::take_tx_chunks() { return impl_->st.take_tx_chunks(); }
bool SoloEngineF::take_tx_abort() { return impl_->st.take_tx_abort(); }
void SoloEngineF::set_ptt_delay(double s) { impl_->st.set_ptt_delay(s); }
void SoloEngineF::set_tx_latency(double s) { impl_->st.set_tx_latency(s); }
void SoloEngineF::set_on_burst(std::function<void(const arq::BurstHeard&)> cb) { impl_->st.set_on_burst(std::move(cb)); }
void SoloEngineF::set_on_decoded(std::function<void(int, int)> cb) { impl_->st.set_on_decoded(std::move(cb)); }

double SoloEngineF::now() const { return impl_->st.now(); }
arq::SessionState SoloEngineF::state() const { return impl_->st.state(); }
const std::string& SoloEngineF::call() const { return impl_->st.call(); }
const std::vector<std::string>& SoloEngineF::aliases() const { return impl_->st.aliases(); }
const std::string& SoloEngineF::peer() const { return impl_->st.peer(); }
int SoloEngineF::session_cap() const { return impl_->st.session_cap(); }
bool SoloEngineF::is_caller() const { return impl_->st.is_caller(); }
bool SoloEngineF::chat() const { return impl_->st.chat(); }
double SoloEngineF::idle_close_s() const { return impl_->st.idle_close_s(); }
std::optional<double> SoloEngineF::session_snr() const { return impl_->st.session_snr(); }
bool SoloEngineF::channel_busy() const { return impl_->st.channel_busy(); }
const std::string* SoloEngineF::tx_submode() const { return impl_->st.tx_submode(); }
std::int64_t SoloEngineF::buffered_bytes() const { return impl_->st.buffered_bytes(); }
std::int64_t SoloEngineF::tx_bytes() const { return impl_->st.tx_bytes(); }
std::int64_t SoloEngineF::rx_bytes() const { return impl_->st.rx_bytes(); }

void SoloEngineF::set_call(const std::string& call, const std::vector<std::string>& aliases) { impl_->st.set_call(call, aliases); }
void SoloEngineF::listen(bool on) { impl_->st.listen(on); }
void SoloEngineF::connect(const std::string& peer, int cap, std::optional<int> tries) { impl_->st.connect(peer, cap, tries); }
void SoloEngineF::disconnect() { impl_->st.disconnect(); }
void SoloEngineF::abort() { impl_->st.abort(); }
void SoloEngineF::set_chat(bool on) { impl_->st.set_chat(on); }
void SoloEngineF::set_idle_close(std::optional<double> s) { impl_->st.set_idle_close(s); }
void SoloEngineF::write(arq::ByteView data) { impl_->st.write(data); }
std::optional<solo_host::CleanTxResult> SoloEngineF::clean_tx(std::optional<std::int64_t> upto) { return impl_->st.clean_tx(upto); }
arq::Bytes SoloEngineF::read() { return impl_->st.read(); }
std::vector<std::string> SoloEngineF::take_events() { return impl_->st.take_events(); }

int SoloEngineF::open_group(const std::string& group, const std::optional<std::string>& from_call) { return impl_->st.open_group(group, from_call); }
void SoloEngineF::close_group(int key) { impl_->st.close_group(key); }
std::size_t SoloEngineF::burst_capacity(const std::string& mode) const { return impl_->st.burst_capacity(mode); }
std::int64_t SoloEngineF::submit(int key, const std::string& mode, std::vector<arq::Bytes> frames, bool dup) { return impl_->st.submit(key, mode, std::move(frames), dup); }
std::vector<std::int64_t> SoloEngineF::take_sent() { return impl_->st.take_sent(); }
std::vector<solo_host::HeardBurst> SoloEngineF::take_heard() { return impl_->st.take_heard(); }
void SoloEngineF::set_access(int persist, double slot_s) { impl_->st.set_access(persist, slot_s); }
void SoloEngineF::set_max_cap(int cap) { impl_->st.set_max_cap(cap); }

}  // namespace sff
