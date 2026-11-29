// Solo mode bandwidth/name helpers shared by SoloHost, GUI, and Web UI.
#pragma once

#include <array>
#include <span>
#include <string>
#include <string_view>

namespace solo::arq {

struct Mode {
    std::string_view name;
    double width = 0.0;
};

inline constexpr std::array<Mode, 18> SOLO_MODES = {{
    {"fsk16r25-r1/3", 400.0},
    {"fsk16r25-r1/2", 400.0},
    {"fsk8r50-r1/3", 400.0},
    {"fsk8r50-r1/2", 400.0},
    {"sc500-qpsk-r1/5", 500.0},
    {"sc500-qpsk-r1/3", 500.0},
    {"sc500-qpsk-r1/2", 500.0},
    {"sc500-qpsk-r3/4", 500.0},
    {"sc500-16qam-r1/2", 500.0},
    {"fsk32r62-r1/3", 2000.0},
    {"fsk32r62-r1/2", 2000.0},
    {"sc2000-qpsk-r1/5", 2000.0},
    {"sc2000-qpsk-r1/3", 2000.0},
    {"sc2000-qpsk-r1/2", 2000.0},
    {"sc2000-qpsk-r2/3", 2000.0},
    {"sc2000-16qam-r1/2", 2000.0},
    {"sc2000-16qam-r2/3", 2000.0},
    {"sc2000-64l-r3/4", 2000.0},
}};

inline std::span<const Mode> modes() { return SOLO_MODES; }

inline const Mode* mode(std::string_view name) {
    for (const auto& m : SOLO_MODES) {
        if (m.name == name) return &m;
    }
    return nullptr;
}

inline double width_hz(const Mode& m) { return m.width; }

inline std::string bw_name(int cap) {
    if (cap <= 0) return "500";
    if (cap == 1) return "1200";
    return "2300";
}

}  // namespace solo::arq
