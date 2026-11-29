// Constant-envelope M-FSK (CPM) grid/spec metadata, framing layout, and lock types.
// Float32 RX/search/TX implementations live in proto/cpmf, proto/cpmfind, proto/txgen, proto/txcond.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "tables/cpm.hpp"

namespace solo::cpm {

using Grid = tables::CpmGrid;
using Spec = tables::CpmSpec;

const Grid* grid(std::string_view name);
const Spec* spec(std::string_view name);
const Grid& grid_of(const Spec& s);
const Spec& ctl(const Grid& g);

int header_value(int index, int n_data, bool dup);
std::span<const std::uint8_t> header_symbols(const Grid& g, int value);

struct Layout {
    int n = 0;
    std::vector<int> sync_rows, sync_tones;
    std::vector<std::vector<int>> hdr_rows;
    std::vector<int> data_rows;
    int front = 0;
};

int stream_symbols(const Grid& g, int n_data, bool dup);
Layout layout(const Grid& g, int n_sym);
double burst_seconds(const Spec& s, int n_cw, bool dup = false);

std::vector<int> to_tones(const Grid& g, std::span<const std::uint8_t> bits);
const tables::CpmTxFilter& tx_filter(const Grid& g, int cap);
std::vector<double> overshoot(const tables::CpmTxFilter& f);

struct Detection {
    double score;
    std::int64_t start;
    double cfo;
};

struct Header {
    const Spec* spec;
    int n_data;
    bool dup;
    double score, runner_up;
    double front;
};

struct Lock {
    const Spec* spec;
    int n_data;
    bool dup;
    std::int64_t start;
    double cfo, score, header_score, header_margin;
    std::int64_t end, header_end;
    bool wait = false;
    int copies = 0;
};

std::int64_t hdr_span(const Grid& g, int copies);

inline constexpr double FLOOR_SIGMAS = 6.0;
inline constexpr int COH_W = 8;
inline constexpr int COH_HDR_W = 4;
inline constexpr double COH_PREGATE[] = {12.0, 10.0};

std::optional<std::array<double, 4>> coh_lock(const Grid& g);
std::vector<std::vector<int>> slot_rows(const Grid& g, int n_data, bool dup);

}  // namespace solo::cpm
