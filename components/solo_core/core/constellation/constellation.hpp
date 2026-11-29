// Point sets and mapping. Point i carries i's bits, MSB first. Constellations
// are frozen tables (tables::CONSTELLATIONS), looked up by name.
#pragma once

#include <complex>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "tables/constellation.hpp"

namespace solo::constellation {

using cd = std::complex<double>;
using Constellation = tables::Constellation;

// nullptr if there is no such constellation.
const Constellation* find(std::string_view name);

// bits (0/1, m per symbol, MSB first) -> points. Throws std::invalid_argument
// if the length is not a multiple of m or a bit is not 0/1.
std::vector<cd> modulate(std::span<const std::uint8_t> bits, const Constellation& c);

}  // namespace solo::constellation
