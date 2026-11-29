// Shared burst notification structs used by SoloEngine, Station, and GUI/Web UI.
#pragma once

#include <optional>
#include <string>

#include "arq/frames.hpp"
#include "arq/session.hpp"
#include "util/mat.hpp"

namespace solo::arq {

struct BurstHeard {
    double t = 0.0;
    std::string submode;
    int n_cw = 0;
    bool lost = false;
    std::optional<double> snr_db;
};

struct BurstPreview {
    std::string submode;
    Mat<double> shares;
    bool dropped = false;
};

}  // namespace solo::arq
