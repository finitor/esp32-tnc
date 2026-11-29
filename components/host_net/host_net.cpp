#include "host_net.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

namespace solo::esp32 {

namespace {

void set_nonblocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

void set_nodelay(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

}  // namespace

HostNet::HostNet(HostBridge& bridge, RadioState& radio, HostNetConfig cfg, AudioMonRing* audio_mon)
    : bridge_(bridge), rig_(radio), cfg_(std::move(cfg)), audio_mon_(audio_mon) {}

HostNet::~HostNet() { stop(); }

int HostNet::open_listener(std::uint16_t port, std::uint16_t& bound_out) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_nonblocking(fd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, cfg_.bind_addr.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return -1;
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(fd, 4) != 0) {
        ::close(fd);
        return -1;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_out = ntohs(addr.sin_port);
    }
    return fd;
}

bool HostNet::start() {
    stop();
    if (cfg_.cmd_port != 0 && (l_cmd_ = open_listener(cfg_.cmd_port, bound_cmd_)) < 0) { stop(); return false; }
    if (cfg_.data_port != 0 && (l_data_ = open_listener(cfg_.data_port, bound_data_)) < 0) { stop(); return false; }
    if (cfg_.kiss_port != 0 && (l_kiss_ = open_listener(cfg_.kiss_port, bound_kiss_)) < 0) { stop(); return false; }
    if (cfg_.rig_port != 0 && (l_rig_ = open_listener(cfg_.rig_port, bound_rig_)) < 0) { stop(); return false; }
    if (cfg_.audio_port != 0 && audio_mon_ != nullptr &&
        (l_audio_ = open_listener(cfg_.audio_port, bound_audio_)) < 0) { stop(); return false; }
    return true;
}

void HostNet::stop() {
    for (auto& [fd, _] : clients_) ::close(fd);
    clients_.clear();
    kiss_acks_.clear();
    if (audio_mon_) audio_mon_->enabled.store(false, std::memory_order_release);
    for (int* l : {&l_cmd_, &l_data_, &l_kiss_, &l_rig_, &l_audio_}) {
        if (*l >= 0) { ::close(*l); *l = -1; }
    }
    bound_cmd_ = bound_data_ = bound_kiss_ = bound_rig_ = bound_audio_ = 0;
}

bool HostNet::send_all(int fd, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, p + off, len - off, 0);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

void HostNet::accept_on(int lfd, Role role) {
    for (;;) {
        const int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) break;
        set_nonblocking(cfd);
        set_nodelay(cfd);
        // Single-client replace semantics for Data and Audio monitor ports.
        if (role == Role::Data || role == Role::Audio) {
            std::vector<int> old;
            for (const auto& [fd, c] : clients_)
                if (c.role == role) old.push_back(fd);
            for (int fd : old) {
                ::close(fd);
                clients_.erase(fd);
            }
        }
        Client c;
        c.fd = cfd;
        c.role = role;
        clients_.emplace(cfd, std::move(c));
        if (role == Role::Audio && audio_mon_) {
            audio_mon_->clear();
            audio_mon_->enabled.store(true, std::memory_order_release);
        }
    }
}

void HostNet::close_client(int fd) {
    auto it = clients_.find(fd);
    if (it == clients_.end()) return;
    const Role role = it->second.role;
    ::close(fd);
    clients_.erase(it);
    if (role == Role::Cmd) {
        bool any_cmd = false;
        for (const auto& [_, c] : clients_)
            if (c.role == Role::Cmd) any_cmd = true;
        if (!any_cmd) {
            ToModemMsg m;
            m.kind = ToModemMsg::Kind::ClientGone;
            bridge_.push_to_modem(std::move(m));
        }
    } else if (role == Role::Kiss) {
        for (auto ait = kiss_acks_.begin(); ait != kiss_acks_.end();) {
            if (ait->second.first == fd) ait = kiss_acks_.erase(ait);
            else ++ait;
        }
    } else if (role == Role::Audio && audio_mon_) {
        bool any_audio = false;
        for (const auto& [_, c] : clients_)
            if (c.role == Role::Audio) any_audio = true;
        if (!any_audio) audio_mon_->enabled.store(false, std::memory_order_release);
    }
}

void HostNet::read_client(int fd) {
    auto it = clients_.find(fd);
    if (it == clients_.end()) return;
    std::uint8_t buf[1024];
    for (;;) {
        // Q9 back-pressure: pause reading Data/Kiss sockets while inbound bridge is full
        // so lwIP/TCP flow-controls the host instead of dropping session bytes.
        if ((it->second.role == Role::Data || it->second.role == Role::Kiss) && bridge_.in_full()) return;
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n == 0) {
            close_client(fd);
            return;
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            close_client(fd);
            return;
        }
        auto& c = it->second;
        if (c.role == Role::Audio) {
            continue;  // audio monitor port is read-only (board -> Mac)
        }
        if (c.role == Role::Data) {
            ToModemMsg m;
            m.kind = ToModemMsg::Kind::DataIn;
            m.bytes.assign(buf, buf + n);
            bridge_.push_to_modem(std::move(m));
        } else if (c.role == Role::Cmd || c.role == Role::Rig) {
            c.line_buf.append(reinterpret_cast<const char*>(buf), static_cast<std::size_t>(n));
            for (;;) {
                const std::size_t pos = c.line_buf.find_first_of("\r\n");
                if (pos == std::string::npos) break;
                std::string line = c.line_buf.substr(0, pos);
                std::size_t skip = pos + 1;
                while (skip < c.line_buf.size() && (c.line_buf[skip] == '\r' || c.line_buf[skip] == '\n')) ++skip;
                c.line_buf.erase(0, skip);
                if (line.empty()) continue;

                if (c.role == Role::Cmd) {
                    ToModemMsg m;
                    m.kind = ToModemMsg::Kind::CmdLine;
                    m.text = std::move(line);
                    bridge_.push_to_modem(std::move(m));
                } else {
                    const RigReply rep = rig_.handle_line(line);
                    if (rep.freq_changed_hz) {
                        if (cfg_.on_freq_change) cfg_.on_freq_change(*rep.freq_changed_hz);
                        ToModemMsg dm;
                        dm.kind = ToModemMsg::Kind::DialReport;
                        dm.text = "DIAL " + std::to_string(*rep.freq_changed_hz);
                        bridge_.push_to_modem(std::move(dm));
                    }
                    if (!rep.text.empty() && !send_all(fd, rep.text.data(), rep.text.size())) {
                        close_client(fd);
                        return;
                    }
                    if (rep.close) {
                        close_client(fd);
                        return;
                    }
                }
            }
        } else if (c.role == Role::Kiss) {
            for (const auto& [cmd_byte, payload] : c.kiss.feed(std::span<const std::uint8_t>(buf, static_cast<std::size_t>(n)))) {
                const int port = (cmd_byte >> 4) & 0x0F;
                const int cmd = cmd_byte & 0x0F;
                if (solo::tnc::kiss_is_data(cmd_byte, payload.size())) {
                    ToModemMsg m;
                    m.kind = ToModemMsg::Kind::KissFrame;
                    m.port = port;
                    m.bytes = payload;
                    bridge_.push_to_modem(std::move(m));
                } else if (cmd == solo::tnc::KISS_ACKMODE && payload.size() >= 2) {
                    const std::int64_t id = next_ack_id_++;
                    kiss_acks_[id] = {fd, {payload[0], payload[1]}};
                    ToModemMsg m;
                    m.kind = ToModemMsg::Kind::KissFrame;
                    m.port = port;
                    m.ack_id = id;
                    m.bytes.assign(payload.begin() + 2, payload.end());
                    bridge_.push_to_modem(std::move(m));
                } else {
                    ToModemMsg m;
                    m.kind = ToModemMsg::Kind::KissCmd;
                    m.port = port;
                    m.kiss_cmd = cmd;
                    m.bytes = payload;
                    bridge_.push_to_modem(std::move(m));
                }
            }
        }
    }
}

void HostNet::flush_audio() {
    if (!audio_mon_ || !audio_mon_->enabled.load(std::memory_order_relaxed)) return;
    int audio_fd = -1;
    for (const auto& [fd, c] : clients_) {
        if (c.role == Role::Audio) { audio_fd = fd; break; }
    }
    if (audio_fd < 0) return;

    // Non-blocking best-effort: if the listener stalls, frames are dropped rather than blocking core 0, but only whole
    // frames. A partial send() keeps its unsent tail, sent first next time: dropping it put the stream an odd byte out
    // of step and the listener heard every following sample byte-swapped, as loud clicking (Neon, 2026-11-29).
    auto& pend = clients_.at(audio_fd).audio_pend;
    auto send_some = [&](const std::uint8_t* p, std::size_t len) -> std::size_t {
        const ssize_t n = ::send(audio_fd, p, len, 0);
        if (n >= 0) return static_cast<std::size_t>(n);
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) close_client(audio_fd), audio_fd = -1;
        return 0;
    };
    std::array<std::int16_t, AudioMonRing::FRAME_SAMPLES> frame{};
    while (audio_mon_->pop(frame)) {
        if (audio_fd < 0) return;
        if (!pend.empty()) {
            const std::size_t n = send_some(pend.data(), pend.size());
            if (audio_fd < 0) return;
            pend.erase(pend.begin(), pend.begin() + static_cast<std::ptrdiff_t>(n));
            if (!pend.empty()) continue;  // still blocked: this frame is dropped, whole
        }
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(frame.data());
        const std::size_t n = send_some(bytes, sizeof(frame));
        if (audio_fd < 0) return;
        if (n > 0 && n < sizeof(frame)) pend.assign(bytes + n, bytes + sizeof(frame));
    }
}

void HostNet::flush_outbound() {
    auto batch = bridge_.take_from_modem();
    for (const auto& m : batch) {
        std::vector<int> dead;
        if (m.kind == FromModemMsg::Kind::OutCmd) {
            const std::string wire = m.text + "\r";
            for (const auto& [fd, c] : clients_) {
                if (c.role == Role::Cmd && !send_all(fd, wire.data(), wire.size())) dead.push_back(fd);
            }
        } else if (m.kind == FromModemMsg::Kind::OutData) {
            for (const auto& [fd, c] : clients_) {
                if (c.role == Role::Data && !send_all(fd, m.bytes.data(), m.bytes.size())) dead.push_back(fd);
            }
        } else if (m.kind == FromModemMsg::Kind::OutKiss) {
            const auto wire = solo::tnc::kiss_encode(m.bytes, m.port, solo::tnc::KISS_DATA);
            for (const auto& [fd, c] : clients_) {
                if (c.role == Role::Kiss && !send_all(fd, wire.data(), wire.size())) dead.push_back(fd);
            }
        } else if (m.kind == FromModemMsg::Kind::OutAck) {
            auto ait = kiss_acks_.find(m.ack_id);
            if (ait != kiss_acks_.end()) {
                const int fd = ait->second.first;
                const auto wire = solo::tnc::kiss_encode(ait->second.second, m.port, solo::tnc::KISS_ACKMODE);
                if (!send_all(fd, wire.data(), wire.size())) dead.push_back(fd);
                kiss_acks_.erase(ait);
            }
        }
        for (int fd : dead) close_client(fd);
    }
    flush_audio();
}

void HostNet::poll_once(int timeout_ms) {
    flush_outbound();

    fd_set rfds;
    FD_ZERO(&rfds);
    int maxfd = -1;
    auto add_fd = [&](int fd) {
        if (fd >= 0) {
            FD_SET(fd, &rfds);
            if (fd > maxfd) maxfd = fd;
        }
    };
    add_fd(l_cmd_);
    add_fd(l_data_);
    add_fd(l_kiss_);
    add_fd(l_rig_);
    add_fd(l_audio_);
    const bool in_full = bridge_.in_full();
    for (const auto& [fd, c] : clients_) {
        if (in_full && (c.role == Role::Data || c.role == Role::Kiss)) continue;
        add_fd(fd);
    }

    if (maxfd < 0) return;
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int r = ::select(maxfd + 1, &rfds, nullptr, nullptr, &tv);
    if (r > 0) {
        if (l_cmd_ >= 0 && FD_ISSET(l_cmd_, &rfds)) accept_on(l_cmd_, Role::Cmd);
        if (l_data_ >= 0 && FD_ISSET(l_data_, &rfds)) accept_on(l_data_, Role::Data);
        if (l_kiss_ >= 0 && FD_ISSET(l_kiss_, &rfds)) accept_on(l_kiss_, Role::Kiss);
        if (l_rig_ >= 0 && FD_ISSET(l_rig_, &rfds)) accept_on(l_rig_, Role::Rig);
        if (l_audio_ >= 0 && FD_ISSET(l_audio_, &rfds)) accept_on(l_audio_, Role::Audio);

        std::vector<int> ready;
        for (const auto& [fd, _] : clients_)
            if (FD_ISSET(fd, &rfds)) ready.push_back(fd);
        for (int fd : ready) read_client(fd);
    }

    flush_outbound();
}

}  // namespace solo::esp32
