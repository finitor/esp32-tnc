// Solo broadcast, the host side (broadcast.hpp, docs/broadcast-host-contract.md).
#include "solo_host/broadcast.hpp"

#include "arq/link.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>
#include <stdexcept>

namespace solo::solo_host {

namespace {

constexpr int KISS_P = 2, KISS_SLOTTIME = 3, KISS_SETHARDWARE = 6;  // KISS command codes
constexpr double SLOTTIME_UNIT_S = 0.010;                           // KISS SLOTTIME counts 10 ms

std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// An optional sign, then digits, nothing else (as Data2G's host reads a port number).
std::optional<int> port_number(const std::string& s) {
    if (s.empty()) return std::nullopt;
    std::size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (i == s.size() || s.size() > 6) return std::nullopt;
    for (std::size_t k = i; k < s.size(); ++k)
        if (s[k] < '0' || s[k] > '9') return std::nullopt;
    return std::stoi(s);
}

std::vector<std::string> words_of(std::string_view s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) out.push_back(std::move(cur)), cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

}  // namespace

BroadcastPorts::BroadcastPorts(BroadcastBackend& backend, std::string default_mode)
    : backend_(backend), default_mode_(std::move(default_mode)) {
    Port p0;
    p0.group = std::string(PORT0_GROUP);
    p0.mode = default_mode_;
    p0.key = backend_.open_group(p0.group, std::nullopt);
    ports_.emplace(0, std::move(p0));
}

std::optional<std::string> BroadcastPorts::command(const std::vector<std::string>& args,
                                                   const std::vector<std::string>& modes) {
    if (args.empty()) return std::nullopt;
    std::vector<std::string> kw;
    for (const auto& w : args) kw.push_back(upper(w));
    if (kw[0] == "OPEN" && args.size() >= 2) {
        std::vector<std::string> words(args.begin() + 1, args.end());
        std::optional<std::string> call;
        if (words.size() >= 3 && kw[kw.size() - 2] == "FROM") {
            call = words.back();
            words.resize(words.size() - 2);
        }
        std::string group;
        for (const auto& w : words) group += (group.empty() ? "" : " ") + w;
        for (int n = 1; n < BCAST_PORTS; ++n) {
            if (ports_.count(n)) continue;
            Port p;
            p.group = group;
            p.from_call = call;
            p.mode = default_mode_;
            try {
                p.key = backend_.open_group(group, call);
            } catch (const std::invalid_argument&) {
                return std::nullopt;
            }
            ports_.emplace(n, std::move(p));
            return "BCAST PORT " + std::to_string(n);
        }
        return std::nullopt;  // every port is open
    }
    if (kw[0] == "CLOSE" && args.size() == 2) {
        const auto n = port_number(args[1]);
        if (!n || *n <= 0 || !ports_.count(*n)) return std::nullopt;
        close(*n);
        return "OK";
    }
    if (kw[0] == "MODE" && args.size() >= 3) {  // MODE n [AUTO] [DUP] mode, each flag once
        const auto n = port_number(args[1]);
        if (!n) return std::nullopt;
        const std::set<std::string> flags(kw.begin() + 2, kw.end() - 1);
        const bool known = std::all_of(flags.begin(), flags.end(), [](const auto& f) { return f == "AUTO" || f == "DUP"; });
        if (!known || flags.size() != kw.size() - 3) return std::nullopt;
        if (!set_mode(*n, lower(args.back()), flags.count("AUTO") > 0, flags.count("DUP") > 0, modes)) return std::nullopt;
        return "OK";
    }
    return std::nullopt;
}

bool BroadcastPorts::set_mode(int n, const std::string& mode, bool shift, bool dup, const std::vector<std::string>& modes) {
    auto it = ports_.find(n);
    if (it == ports_.end()) return false;
    if (std::find(modes.begin(), modes.end(), mode) == modes.end() || backend_.burst_capacity(mode) == 0) return false;
    it->second.mode = mode;
    it->second.shift = shift;
    it->second.dup = dup;
    return true;
}

void BroadcastPorts::drop_port(int n) {
    const auto before = queue_.size();
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [n](const Queued& q) { return q.port == n; }), queue_.end());
    const auto k = before - queue_.size();
    if (k) events_.push_back("BCAST " + std::to_string(n) + " DROPPED " + std::to_string(k));
}

void BroadcastPorts::close(int n) {
    drop_port(n);
    backend_.close_group(ports_.at(n).key);
    ports_.erase(n);
}

void BroadcastPorts::frame(arq::Bytes frame, int port, std::optional<std::int64_t> ack) {
    // Reject frames larger than the backend's maximum broadcast frame for the port's mode (Ragtime requires
    // at least 255 B, protocol::MAX_BROADCAST_FRAME, across every mode MODES advertises; Q28, Q30).
    const auto it = ports_.find(port);
    if (it == ports_.end() || frame.empty() || frame.size() > backend_.burst_capacity(it->second.mode)) {
        // Why, in the log: the report itself says only DROPPED (as Data2G's host).
        arq::log_write("data2g.host", 20,
                       "BCAST frame dropped on port " + std::to_string(port) + ": " + std::to_string(frame.size()) + " B, " +
                           (it == ports_.end() ? std::string("port not open")
                                               : it->second.mode + " carries " +
                                                     std::to_string(backend_.burst_capacity(it->second.mode)) + " B"));
        events_.push_back("BCAST " + std::to_string(port) + " DROPPED 1");
        return;
    }
    queue_.push_back({port, std::move(frame), ack});
}

void BroadcastPorts::kiss_command(int cmd, arq::ByteView payload, int port, const std::vector<std::string>& modes) {
    if ((cmd == KISS_P || cmd == KISS_SLOTTIME) && !payload.empty()) {
        if (cmd == KISS_P) persist_ = payload[0];
        else slot_s_ = payload[0] * SLOTTIME_UNIT_S;
        backend_.set_access(persist_, slot_s_);
    } else if (cmd == KISS_SETHARDWARE) {
        const auto w = words_of(std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()));
        if (w.size() < 2 || upper(w[0]) != "MODE") return;
        std::set<std::string> flags;
        for (std::size_t i = 1; i + 1 < w.size(); ++i) flags.insert(upper(w[i]));
        const bool known = std::all_of(flags.begin(), flags.end(), [](const auto& f) { return f == "AUTO" || f == "DUP"; });
        if (known && flags.size() == w.size() - 2) set_mode(port, lower(w.back()), flags.count("AUTO") > 0, flags.count("DUP") > 0, modes);
    }
}

void BroadcastPorts::after_step(bool session_up) {
    for (const auto id : backend_.take_sent()) {
        arq::log_write("data2g.host", 20, "BCAST burst " + std::to_string(id) + " sent");
        const auto it = inflight_.find(id);
        if (it == inflight_.end()) continue;
        for (const auto& pa : it->second) acks_.push_back(pa);
        inflight_.erase(it);
    }

    for (auto& h : backend_.take_heard()) {
        char snr[32] = "";
        if (h.snr) std::snprintf(snr, sizeof snr, " %.1f", *h.snr);
        if (!h.key) {
            events_.push_back("BCAST * MISSED " + h.submode + " " + std::to_string(h.n_cw) + snr);
            continue;
        }
        for (const auto& [n, p] : ports_) {
            if (p.key != *h.key) continue;
            for (const auto& f : h.frames) kiss_.emplace_back(n, f);
            events_.push_back("BCAST " + std::to_string(n) + " HEARD" + (h.call ? " " + *h.call : std::string()) + snr);
            if (h.lost) events_.push_back("BCAST " + std::to_string(n) + " LOST " + std::to_string(h.lost));
        }
    }

    // One burst in flight at a time, and none during a session (the original host doesn't mix them either).
    if (session_up || !inflight_.empty()) return;
    // A frame queued before its port's mode changed to a smaller one may no longer fit any burst: dropped, as one too
    // large when it arrived, or it would hold up the queue for good.
    while (!queue_.empty() && queue_.front().frame.size() > backend_.burst_capacity(ports_.at(queue_.front().port).mode)) {
        events_.push_back("BCAST " + std::to_string(queue_.front().port) + " DROPPED 1");
        queue_.pop_front();
    }
    if (queue_.empty()) return;
    const int port = queue_.front().port;
    const Port& p = ports_.at(port);
    const std::size_t cap = backend_.burst_capacity(p.mode);
    std::vector<arq::Bytes> frames;
    std::vector<std::pair<int, std::int64_t>> acks;
    std::size_t used = 0;
    for (auto it = queue_.begin(); it != queue_.end();) {
        if (it->port != port) {
            ++it;
            continue;
        }
        if (used + it->frame.size() > cap) break;  // the rest of this port's frames keep their order for the next
        used += it->frame.size();
        if (it->ack) acks.emplace_back(port, *it->ack);
        frames.push_back(std::move(it->frame));
        it = queue_.erase(it);
    }
    if (frames.empty()) return;
    std::size_t bytes = 0;
    for (const auto& f : frames) bytes += f.size();
    const auto n_frames = frames.size();
    const auto id = backend_.submit(p.key, p.mode, std::move(frames), p.dup);
    arq::log_write("data2g.host", 20,
                   "BCAST burst " + std::to_string(id) + ": port " + std::to_string(port) + ", " +
                       std::to_string(n_frames) + " frame(s), " + std::to_string(bytes) + " B, " + p.mode);
    inflight_.emplace(id, std::move(acks));
}

void BroadcastPorts::reset() {
    for (int n = 1; n < BCAST_PORTS; ++n)
        if (ports_.count(n)) close(n);
    drop_port(0);
    ports_.at(0).mode = default_mode_;
    ports_.at(0).shift = ports_.at(0).dup = false;
}

std::vector<std::string> BroadcastPorts::take_events() { return std::exchange(events_, {}); }
std::vector<std::pair<int, arq::Bytes>> BroadcastPorts::take_kiss() { return std::exchange(kiss_, {}); }
std::vector<std::pair<int, std::int64_t>> BroadcastPorts::take_acks() { return std::exchange(acks_, {}); }

}  // namespace solo_host
