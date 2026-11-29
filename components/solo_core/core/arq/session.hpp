// Shared session state enum used by SoloEngine, SoloHost, Station, GUI, and Web UI.
#pragma once

namespace solo::arq {

enum class SessionState { IDLE, LISTEN, CONNECTING, CONNECTED, DISCONNECTING, CLOSED };

inline const char* state_name(SessionState s) {
    switch (s) {
        case SessionState::IDLE: return "idle";
        case SessionState::LISTEN: return "listen";
        case SessionState::CONNECTING: return "connecting";
        case SessionState::CONNECTED: return "connected";
        case SessionState::DISCONNECTING: return "disconnecting";
        case SessionState::CLOSED: return "closed";
    }
    return "idle";
}

}  // namespace solo::arq
