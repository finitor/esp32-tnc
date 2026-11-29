#include "constellation/constellation.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace solo::constellation {

const Constellation* find(std::string_view name) {
    for (const auto& c : tables::CONSTELLATIONS)
        if (c.name == name) return &c;
    return nullptr;
}

std::vector<cd> modulate(std::span<const std::uint8_t> bits, const Constellation& c) {
    if (bits.size() % c.m) throw std::invalid_argument("bit count is not a multiple of bits per symbol");
    std::vector<cd> out(bits.size() / c.m);
    for (std::size_t s = 0; s < out.size(); ++s) {
        std::size_t idx = 0;
        for (int j = 0; j < c.m; ++j) {
            const auto b = bits[s * c.m + j];
            if (b > 1) throw std::invalid_argument("bits must be 0 or 1");
            idx = idx << 1 | b;
        }
        out[s] = c.points[idx];
    }
    return out;
}

}  // namespace solo::constellation
