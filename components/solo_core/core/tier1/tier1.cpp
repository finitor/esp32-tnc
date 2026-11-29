// Structured 12-bit Tier-1 short-reply PHY (TX encoder and metadata; float32 RX is in proto/tier1f).
#include "tier1/tier1.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "cpm/cpm.hpp"

namespace solo::tier1 {

namespace {

constexpr double RAMP_S = 0.01;

const cpm::Grid& grid() {
    const auto* g = cpm::grid(GRID_NAME);
    if (!g) throw std::runtime_error("c16r25 grid missing");
    return *g;
}

}  // namespace

TailBitingTrellis12::TailBitingTrellis12(std::uint32_t key) : key_(key) {
    std::uint64_t z = (std::uint64_t{0x7E11} << 32) | static_cast<std::uint64_t>(key);
    std::size_t idx = 0;
    for (int w = 0; w < (64 * L) / 16; ++w) {
        z += 0x9E3779B97F4A7C15ULL;
        std::uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        for (int s = 0; s < 16; ++s) {
            branches_[idx++] = static_cast<std::uint8_t>((x >> (4 * s)) & 0xFU);
        }
    }

    int off = 0;
    for (int t = 0; t < 6; ++t) {
        step_flat_offs_[static_cast<std::size_t>(t)] = off;
        off += 64 * STEP_LENS[static_cast<std::size_t>(t)];
    }
}

std::array<int, L> TailBitingTrellis12::encode_tones(int msg) const {
    if (msg < 0 || msg >= N_WORDS) {
        throw std::invalid_argument("Tier-1 message out of range 0..4095");
    }
    std::array<int, 6> dibits{};
    for (int t = 0; t < 6; ++t) {
        dibits[static_cast<std::size_t>(t)] = (msg >> (10 - 2 * t)) & 3;
    }
    int s = (dibits[4] << 2) | dibits[5];
    std::array<int, L> out{};
    int pos = 0;
    for (int t = 0; t < 6; ++t) {
        const int sl = STEP_LENS[static_cast<std::size_t>(t)];
        const int br = s * 4 + dibits[static_cast<std::size_t>(t)];
        const int base = step_flat_offs_[static_cast<std::size_t>(t)] + br * sl;
        for (int k = 0; k < sl; ++k) {
            out[static_cast<std::size_t>(pos++)] = static_cast<int>(branches_[static_cast<std::size_t>(base + k)]);
        }
        s = ((s << 2) | dibits[static_cast<std::size_t>(t)]) & 0xF;
    }
    return out;
}

double burst_seconds() {
    return static_cast<double>(L) / grid().rate + 2.0 * RAMP_S;
}

const TailBitingTrellis12& Cache::trellis(std::uint32_t key) {
    for (const auto& [k, tb] : trellises_) {
        if (k == key) return tb;
    }
    trellises_.emplace_back(key, TailBitingTrellis12(key));
    return trellises_.back().second;
}

void Cache::clear_bins() {}

void Cache::clear_all() { trellises_.clear(); }

}  // namespace solo::tier1
