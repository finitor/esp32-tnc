// Lookups on config tables (generated/config.hpp).
#pragma once

#include <cstddef>
#include <string_view>

#include "generated/config.hpp"

namespace solo::config {

const Submode* submode(std::string_view name);  // nullptr if none
std::size_t row(const Submode& spec);           // its index in SUBMODES; throws unless an element
inline int preamble_samples(const Band& b) { return PREAMBLE_CP + b.preamble_repeats * M; }

}  // namespace solo::config
