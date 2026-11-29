// Solo's VARA / Data2G host protocol adapter.
#include "solo_host/solo_host.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "arq/link.hpp"
#include "arq/modes.hpp"
#include "codes/codes.hpp"
#include "cpm/cpm.hpp"
#include "scfde/scfde.hpp"

namespace solo::solo_host {

namespace {
constexpr const char* BCAST_LOG = "data2g.host";  // the station's log, as host::Host's
}  // namespace

namespace {

using arq::SessionState;

std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> split(std::string_view s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        std::size_t j = i;
        while (j < s.size() && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
        if (j > i) out.emplace_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

double parse_double(const std::string& s) {
    std::istringstream in(s);
    in.imbue(std::locale::classic());
    double v = NAN;
    if (!(in >> v) || in.peek() != std::char_traits<char>::eof()) return NAN;
    return v;
}

std::string bw_name(int cap) {
    if (cap <= 0) return "500";
    if (cap == 1) return "1200";
    return "2300";
}

struct SoloModeMeta {
    const char* name;
    bool is_scfde;
    int max_cw;      // SC-FDE: max CWs; CPM: max data CWs (ctl + max_cw total)
    int min_cap;
    double width_hz;
    // Initial SNR thresholds (dB in 2500 Hz) for {awgn, mpg, mpp, mpd}; >=99 means "-" (unusable).
    std::array<double, 4> thresh;
};

// Ordered narrowest-first (then alphabetically) so MODES output matches host::mode_lines conventions.
constexpr std::array<SoloModeMeta, 18> SOLO_MODES = {{
    // 400 Hz CPM (c8r50 / c16r25)
    {"fsk16r25-r1/3",     false, 2, 0,  400.0, {-17.0, -15.5, -14.0, -11.5}},
    {"fsk16r25-r1/2",     false, 2, 0,  400.0, {-13.5, -11.5,  -9.5,  -7.0}},
    {"fsk8r50-r1/3",      false, 3, 0,  400.0, {-14.0, -12.5, -10.5,  -8.0}},
    {"fsk8r50-r1/2",      false, 3, 0,  400.0, {-11.0,  -9.0,  -7.0,  -4.5}},
    // 500 Hz SC-FDE (sc500)
    {"sc500-qpsk-r1/5",   true,  8, 0,  500.0, { -5.0,  -2.5,  -0.5,   3.0}},
    {"sc500-qpsk-r1/3",   true,  8, 0,  500.0, { -2.0,   0.5,   2.5,   6.0}},
    {"sc500-qpsk-r1/2",   true,  8, 0,  500.0, {  1.0,   3.5,   5.5,   9.5}},
    {"sc500-qpsk-r3/4",   true,  8, 0,  500.0, {  4.5,   7.5,  10.0,  14.0}},
    {"sc500-16qam-r1/2",  true,  8, 0,  500.0, {  8.0,  11.5,  14.0,  99.0}},
    // 2000 Hz CPM (c32r62)
    {"fsk32r62-r1/3",     false, 7, 2, 2000.0, {-11.0,  -9.5,  -7.5,  -4.5}},
    {"fsk32r62-r1/2",     false, 7, 2, 2000.0, { -8.5,  -6.5,  -4.0,  -1.0}},
    // 2000 Hz SC-FDE (sc2000)
    {"sc2000-qpsk-r1/5",  true,  8, 2, 2000.0, { -3.0,  -0.5,   1.5,   5.0}},
    {"sc2000-qpsk-r1/3",  true,  8, 2, 2000.0, {  0.5,   3.0,   5.0,   8.5}},
    {"sc2000-qpsk-r1/2",  true,  8, 2, 2000.0, {  3.5,   6.0,   8.0,  12.0}},
    {"sc2000-qpsk-r2/3",  true,  8, 2, 2000.0, {  6.0,   9.0,  11.5,  16.0}},
    {"sc2000-16qam-r1/2", true,  8, 2, 2000.0, {  9.5,  12.5,  15.0,  99.0}},
    {"sc2000-16qam-r2/3", true,  8, 2, 2000.0, { 13.0,  16.5,  19.0,  99.0}},
    {"sc2000-64l-r3/4",   true,  8, 2, 2000.0, { 17.5,  21.5,  99.0,  99.0}},
}};

constexpr std::array<std::string_view, 4> MODE_CHANNELS = {"awgn", "mpg", "mpp", "mpd"};

}  // namespace

std::optional<int> bw_cap(std::string_view cmd) {
    if (cmd == "BW500") return 0;
    if (cmd == "BW1200") return 1;
    if (cmd == "BW2300" || cmd == "BW2750") return 2;
    return std::nullopt;
}

bool ignored(std::string_view cmd) {
    return cmd == "PUBLIC" || cmd == "COMPRESSION" || cmd == "WINLINK" || cmd == "KISS" ||
           cmd == "AUTOTUNE" || cmd == "MONITOR" || cmd == "TUNE";
}

std::vector<std::string> mode_lines(int cap) {
    std::vector<const SoloModeMeta*> allowed;
    for (const auto& m : SOLO_MODES) {
        if (m.min_cap <= cap) allowed.push_back(&m);
    }
    std::sort(allowed.begin(), allowed.end(), [](const SoloModeMeta* a, const SoloModeMeta* b) {
        if (a->width_hz != b->width_hz) return a->width_hz < b->width_hz;
        return std::string_view(a->name) < std::string_view(b->name);
    });

    std::vector<std::string> out;
    out.reserve(allowed.size() * 2 + 1);
    for (const auto* m : allowed) {
        int pb = 0;
        int n = m->max_cw;
        double air1 = 0.0;
        double air_max = 0.0;
        if (m->is_scfde) {
            const auto* sp = scfde::spec(m->name);
            pb = scfde::payload_bytes(*sp);
            air1 = scfde::burst_seconds(*sp, 1);
            air_max = scfde::burst_seconds(*sp, n);
        } else {
            const auto* sp = cpm::spec(m->name);
            pb = codes::spec(*sp).payload_bytes;
            n = 1 + m->max_cw;  // ctl + data CWs, matching host::mode_lines
            air1 = cpm::burst_seconds(*sp, 1, false);
            air_max = cpm::burst_seconds(*sp, n, false);
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "MODE %s %.0f %d %d %.2f %.2f",
                      m->name, m->width_hz, pb, n, air1, air_max);
        out.emplace_back(buf);
    }

    std::string ch = "CHANNELS";
    for (const auto c : MODE_CHANNELS) (ch += ' ') += c;
    out.push_back(std::move(ch));

    for (const auto* m : allowed) {
        std::string t = "THRESHOLD ";
        t += m->name;
        for (const double db : m->thresh) {
            if (db >= 99.0) {
                t += " -";
            } else {
                char buf[32];
                std::snprintf(buf, sizeof buf, " %g", db);
                t += buf;
            }
        }
        out.push_back(std::move(t));
    }
    return out;
}

SoloHost::SoloHost(SessionBackend& b) : backend(b) {}

void SoloHost::command(std::string_view line, std::string_view /*peer*/) {
    const auto words = split(line);
    if (words.empty()) return;
    const std::string cmd = upper(words[0]);
    const std::vector<std::string> args(words.begin() + 1, words.end());
    const std::string a0 = args.empty() ? std::string() : upper(args[0]);
    bool ok = true;

    if (cmd == "MYCALL" && !args.empty()) {
        try {
            backend.set_call(args[0], {args.begin() + 1, args.end()});
        } catch (const std::invalid_argument&) {
            out_cmd.emplace_back("WRONG");
            return;
        }
        out_cmd.emplace_back("OK");
        out_cmd.push_back("REGISTERED " + backend.call());
        for (const auto& a : backend.aliases()) out_cmd.push_back("REGISTERED " + a);
        return;
    } else if (cmd == "LISTEN" && a0 == "CQ") {
        // Accepted (CQ not implemented in Phase 3, matches host::Host)
    } else if (cmd == "LISTEN" && (a0 == "ON" || a0 == "OFF")) {
        listening = (a0 == "ON");
        backend.listen(listening);
    } else if (cmd == "CONNECT" && args.size() == 2) {
        try {
            const auto aliases = backend.aliases();
            backend.set_call(args[0], aliases);
            backend.connect(args[1], cap, retries_ ? std::optional(*retries_ + 1) : std::nullopt);
        } catch (const std::runtime_error&) {
            ok = false;
        } catch (const std::invalid_argument&) {
            ok = false;
        }
    } else if (cmd == "DISCONNECT") {
        backend.disconnect();
    } else if (cmd == "ABORT") {
        finish_limbo();
        clean_dropped_ = 0;
        backend.abort();
        up_ = false;
        out_cmd.emplace_back(data2g ? "DISCONNECTED ABORT" : "DISCONNECTED");
        if (listening) backend.listen(true);
    } else if (auto c = bw_cap(cmd)) {
        cap = *c;
    } else if (cmd == "CHAT" && (a0 == "ON" || a0 == "OFF")) {
        backend.set_chat(a0 == "ON");
    } else if (cmd == "DATA2G" && (a0 == "ON" || a0 == "OFF")) {
        data2g = (a0 == "ON");
    } else if (cmd == "RETRIES" && args.empty()) {
        out_cmd.push_back("RETRIES " + std::to_string(retries_.value_or(CONNECT_TRIES - 1)));
        return;
    } else if (cmd == "RETRIES" && args.size() == 1) {
        const std::string& a = args[0];
        const auto nz = a.find_first_not_of('0');
        const std::string d = (nz == std::string::npos) ? "0" : a.substr(nz);
        ok = !a.empty() &&
             std::all_of(a.begin(), a.end(), [](unsigned char c) { return c >= '0' && c <= '9'; }) &&
             d.size() <= 2 && std::stoi(d) <= MAX_RETRIES;
        if (ok) retries_ = std::stoi(d);
    } else if (cmd == "TIMEOUT" && data2g && args.empty()) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "TIMEOUT %.1f", backend.idle_close_s());
        out_cmd.emplace_back(buf);
        return;
    } else if (cmd == "TIMEOUT" && data2g && args.size() == 1) {
        const double v = parse_double(args[0]);
        ok = (v > 0.0) && std::isfinite(v);
        if (ok) backend.set_idle_close(v);
    } else if (cmd == "TXPOWER" && data2g && args.empty()) {
        // The output level in dB, which the station applies to its transmitter (as host::Host)
        char buf[64];
        std::snprintf(buf, sizeof buf, "TXPOWER %.1f", output_volume);
        out_cmd.emplace_back(buf);
        return;
    } else if (cmd == "TXPOWER" && data2g && args.size() == 1) {
        const double v = parse_double(args[0]);
        ok = v >= VOLUME_MIN_DB && v <= VOLUME_MAX_DB;
        if (ok) output_volume = v;
    } else if (cmd == "CLEANTXBUFFER" &&
               (args.empty() || (data2g && args.size() == 1 && args[0].size() <= 18 &&
                                 std::all_of(args[0].begin(), args[0].end(), [](char c) { return c >= '0' && c <= '9'; })))) {
        if (backend.buffered_bytes() == 0) {
            out_cmd.emplace_back("CLEANTXBUFFER BUFFEREMPTY");
        } else if (backend.state() != SessionState::CONNECTED) {
            out_cmd.emplace_back("CLEANTXBUFFER FAILED ");
        } else {
            const auto upto = args.empty() ? std::nullopt : std::optional<std::int64_t>(std::stoll(args[0]));
            const auto upto_eng = upto ? std::optional<std::int64_t>(*upto - clean_dropped_) : std::nullopt;
            const auto r = (upto_eng && *upto_eng < 0) ? std::nullopt : backend.clean_tx(upto_eng);
            if (!r) {
                out_cmd.emplace_back("CLEANTXBUFFER LATE");
            } else {
                const std::int64_t hdf = r->dropped_from + clean_dropped_;
                const std::int64_t hdt = r->dropped_to + clean_dropped_;
                const std::int64_t hlf = r->kept_from + clean_dropped_;
                const std::int64_t hlt = r->kept_to + clean_dropped_;
                clean_dropped_ += (r->dropped_to - r->dropped_from);
                if (!limbo_ && hlt > hlf) {
                    limbo_ = Limbo{hlf, hlt, r->kept_from, r->kept_to};
                }
                if (!data2g) {
                    out_cmd.emplace_back("CLEANTXBUFFER OK");
                } else {
                    const std::int64_t lf = limbo_ ? limbo_->f : hlf;
                    const std::int64_t lt = limbo_ ? limbo_->t : hlt;
                    out_cmd.push_back("CLEANTXBUFFER OK " + std::to_string(hdf) + " " +
                                      std::to_string(hdt) + " " + std::to_string(lf) + " " +
                                      std::to_string(lt));
                }
            }
            buffer_.reset();
        }
        return;
    } else if (cmd == "CWID" && !data2g) {
        // Ignored in plain VARA mode, matching host::Host
    } else if (cmd == "BCAST" && bcast) {
        out_cmd.push_back(bcast->command(args, mode_names(cap)).value_or("WRONG"));
        return;
    } else if (cmd == "MODES" && args.empty()) {
        for (auto& l : mode_lines(cap)) out_cmd.push_back(std::move(l));
    } else if (ignored(cmd)) {
        // Ignored VARA compatibility commands -> OK
    } else if (cmd == "VERSION") {
        out_cmd.push_back("VERSION Solo " DATA2G_VERSION);  // Solo, not host::VERSION's "Data2G"; Ragtime reads no version text
        return;
    } else if (const auto snr = backend.session_snr(); cmd == "SN" && snr) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "SN %.1f", *snr);
        out_cmd.emplace_back(buf);
        return;
    } else {
        // Not yet: ACCEPT, BCAST (phase 5), HAND (refused), CQFRAME, PING, CWID (DATA2G ON)
        ok = false;
    }
    out_cmd.emplace_back(ok ? "OK" : "WRONG");
}

std::vector<std::string> SoloHost::mode_names(int cap) {
    std::vector<std::string> names;
    for (const auto& l : mode_lines(cap)) {
        const auto w = split(l);
        if (w.size() >= 2 && w[0] == "MODE") names.push_back(w[1]);
    }
    return names;
}

void SoloHost::kiss_frame(arq::Bytes frame, int port, std::optional<std::int64_t> ack) {
    if (bcast) bcast->frame(std::move(frame), port, ack);
}

void SoloHost::kiss_command(int cmd, arq::ByteView payload, int port) {
    if (bcast) bcast->kiss_command(cmd, payload, port, mode_names(cap));
}

void SoloHost::client_gone() {
    if (bcast) bcast->reset();
    const auto s = backend.state();
    if (s == SessionState::CONNECTED || s == SessionState::DISCONNECTING) {
        backend.disconnect();
    } else if (s == SessionState::CONNECTING) {
        backend.abort();
    }
    listening = false;
    data2g = false;
    retries_.reset();
    backend.set_idle_close(std::nullopt);
    const auto now_s = backend.state();
    if (now_s == SessionState::LISTEN || now_s == SessionState::CLOSED) {
        backend.listen(false);
    }
}

void SoloHost::finish_limbo() {
    if (!limbo_) return;
    const auto l = *limbo_;
    limbo_.reset();
    if (!data2g) return;
    const std::int64_t acked = std::clamp<std::int64_t>(backend.tx_bytes() - l.eng_f, 0, l.t - l.f);
    const std::int64_t split = l.f + acked;
    out_cmd.push_back("CLEANTXBUFFER SETTLED " + std::to_string(l.f) + " " +
                      std::to_string(split) + " " + std::to_string(l.t) + " UNKNOWN");
}

bool SoloHost::abort_session() {
    const auto s = backend.state();
    if (s != SessionState::CONNECTING && s != SessionState::CONNECTED && s != SessionState::DISCONNECTING) {
        return false;
    }
    finish_limbo();
    clean_dropped_ = 0;
    backend.abort();
    up_ = false;
    out_cmd.emplace_back(data2g ? "DISCONNECTED ABORT" : "DISCONNECTED");
    if (listening) backend.listen(true);
    return true;
}

void SoloHost::data_in(arq::ByteView data) {
    if (data2g && !up_) {
        // DATA2G ON: drop pre-CONNECTED bytes so offsets start at CONNECTED
    } else {
        backend.write(data);
    }
    // Force a BUFFER report on the next after_step(), matching host::Host
    buffer_.reset();
}

void SoloHost::after_step(bool ptt) {
    if (backend.now() - alive_ >= ALIVE_S) {
        alive_ = backend.now();
        out_cmd.emplace_back("IAMALIVE");
    }

    // Emit CLEANTXBUFFER SETTLED before any DISCONNECTED event in the same step (matching host::Host).
    if (limbo_ && backend.tx_bytes() >= limbo_->eng_t) {
        if (data2g) {
            out_cmd.push_back("CLEANTXBUFFER SETTLED " + std::to_string(limbo_->f) + " " +
                              std::to_string(limbo_->t) + " " + std::to_string(limbo_->t));
        }
        limbo_.reset();
    }

    for (const auto& ev : backend.take_events()) {
        const auto w = split(ev);
        if (ev.starts_with("CONNECTED") && w.size() >= 2) {
            const std::string& peer = w[1];
            const std::string& me = backend.call();
            const bool caller = backend.is_caller();
            clean_dropped_ = 0;
            limbo_.reset();
            out_cmd.push_back("CONNECTED " + (caller ? me : peer) + " " + (caller ? peer : me) + " " +
                              bw_name(backend.session_cap()));
            up_ = true;
        } else if (ev.starts_with("DISCONNECTED")) {
            finish_limbo();
            clean_dropped_ = 0;
            up_ = false;
            out_cmd.push_back(data2g ? ev : "DISCONNECTED");
        }
    }

    if (backend.state() == SessionState::CLOSED && listening) {
        backend.listen(true);
    }

    const auto got = backend.read();
    out_data.insert(out_data.end(), got.begin(), got.end());

    if (ptt != ptt_) {
        ptt_ = ptt;
        if (announce_ptt) out_cmd.emplace_back(ptt ? "PTT ON" : "PTT OFF");
        if (const auto* m = backend.tx_submode(); ptt && m && *m != mode_) {
            mode_ = *m;
            out_cmd.push_back("MODE " + *mode_);
        }
    }

    if (backend.channel_busy() != busy_) {
        busy_ = backend.channel_busy();
        out_cmd.emplace_back(busy_ ? "BUSY ON" : "BUSY OFF");
    }

    if (bcast) {
        bcast->after_step(session_up());
        for (auto& e : bcast->take_events()) {
            arq::log_write(BCAST_LOG, 20, e);  // HEARD, LOST, DROPPED, MISSED: what the client is told, in the log too
            out_cmd.push_back(std::move(e));
        }
        for (auto& k : bcast->take_kiss()) out_kiss.push_back(std::move(k));
        for (auto& a : bcast->take_acks()) out_acks.push_back(a);
    }

    const std::int64_t buffered = backend.buffered_bytes();
    if (buffered != buffer_ || (buffered > 0 && backend.now() - buffer_t_ >= BUFFER_REPEAT_S)) {
        buffer_ = buffered;
        buffer_t_ = backend.now();
        out_cmd.push_back("BUFFER " + std::to_string(buffered));
    }
}

bool SoloHost::session_up() const {
    const auto st = backend.state();
    return st == SessionState::CONNECTED || st == SessionState::DISCONNECTING;
}

}  // namespace solo_host
