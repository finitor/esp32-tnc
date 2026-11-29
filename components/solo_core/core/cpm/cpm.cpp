// Constant-envelope M-FSK (CPM) grid/spec metadata and burst layout.
// Float32 RX/search/TX implementations live in proto/cpmf, proto/cpmfind, proto/txgen, proto/txcond.
#include "cpm/cpm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "config/config.hpp"

namespace solo::cpm {

namespace {

constexpr double FS = config::FS;

int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }

std::vector<int> gray(int m) {
    std::vector<int> g(m);
    for (int i = 0; i < m; ++i) g[i] = i ^ (i >> 1);
    return g;
}

struct WordRows {
    std::vector<std::vector<std::vector<int>>> rows;
    std::vector<int> span;
    std::vector<int> mid;
};

const WordRows& word_rows(const Grid& g) {
    static const auto cache = [] {
        std::vector<std::pair<std::string_view, WordRows>> out;
        for (const auto& gg : tables::CPM_GRIDS) {
            WordRows w{std::vector<std::vector<std::vector<int>>>(tables::CPM.hdr_copies),
                       std::vector<int>(tables::CPM.hdr_copies, 0), {}};
            for (const auto& s : tables::CPM_SPECS) {
                if (s.grid != gg.name) continue;
                for (bool d : {false, true})
                    for (int n = 0; n <= tables::CPM.max_data; ++n) {
                        const Layout L = layout(gg, stream_symbols(gg, n, d));
                        w.mid.push_back(L.sync_rows[L.front]);
                        std::vector<int> r;
                        for (int c = 0; c < tables::CPM.hdr_copies; ++c) {
                            r.insert(r.end(), L.hdr_rows[c].begin(), L.hdr_rows[c].end());
                            w.span[c] = std::max(w.span[c], r.back() + 1);
                            w.rows[c].push_back(r);
                        }
                    }
            }
            out.emplace_back(gg.name, std::move(w));
        }
        return out;
    }();
    for (const auto& [name, w] : cache)
        if (name == g.name) return w;
    throw std::out_of_range("no CPM grid " + std::string(g.name));
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "1") == 0;
}

}  // namespace

const Grid* grid(std::string_view name) {
    for (const auto& g : tables::CPM_GRIDS)
        if (g.name == name) return &g;
    return nullptr;
}

const Spec* spec(std::string_view name) {
    for (auto table : {tables::CPM_SPECS, tables::CPM_CTL})
        for (const auto& s : table)
            if (s.name == name) return &s;
    return nullptr;
}

const Grid& grid_of(const Spec& s) { return *grid(s.grid); }

const Spec& ctl(const Grid& g) { return tables::CPM_CTL[&g - tables::CPM_GRIDS.data()]; }

int header_value(int index, int n_data, bool dup) {
    const int v = ((index + 2 * dup) << 6) | n_data;
    if (index < 0 || n_data < 0 || n_data >= 64 || v >= 1024) throw std::invalid_argument("cpm header out of range");
    return v;
}

std::span<const std::uint8_t> header_symbols(const Grid& g, int value) {
    return g.header_tones.subspan(static_cast<std::size_t>(value) * g.hdr_len, g.hdr_len);
}

int stream_symbols(const Grid& g, int n_data, bool dup) {
    return (1 + dup) * ctl(g).n_sym + n_data * tables::CPM.data_n / g.bits;
}

Layout layout(const Grid& g, int n_sym) {
    const int H = g.hdr_len, D = std::max(1, py_round(tables::CPM.spacing_s * g.rate));
    Layout L;
    int r = 0, i = 0;
    auto block = [&](std::span<const std::uint8_t> b) {
        for (auto t : b) {
            L.sync_rows.push_back(r++);
            L.sync_tones.push_back(t);
        }
    };
    auto header = [&] {
        L.hdr_rows.emplace_back(H);
        for (int k = 0; k < H; ++k) L.hdr_rows.back()[k] = r++;
    };
    for (int s = 0; s < std::max(n_sym, 1); s += D, ++i) {
        if (i < tables::CPM.hdr_copies) {
            block(i == 0 ? g.preamble : g.mid_block);
            header();
        }
        for (int d = std::min(D, n_sym - s); d > 0; --d) L.data_rows.push_back(r++);
    }
    while (static_cast<int>(L.hdr_rows.size()) < tables::CPM.hdr_copies) {
        block(g.mid_block);
        header();
    }
    L.n = r;
    L.front = static_cast<int>(g.preamble.size());
    return L;
}

double burst_seconds(const Spec& s, int n_cw, bool dup) {
    const Grid& g = grid_of(s);
    const int n_data = std::max(0, n_cw - 1 - static_cast<int>(dup));
    return static_cast<double>(layout(g, stream_symbols(g, n_data, dup)).n * g.T) / FS + 2 * tables::CPM.ramp_s;
}

std::vector<int> to_tones(const Grid& g, std::span<const std::uint8_t> bits) {
    if (bits.size() % g.bits) throw std::invalid_argument("bits not a whole number of symbols");
    const auto gr = gray(g.m);
    std::vector<int> out(bits.size() / g.bits);
    for (std::size_t i = 0; i < out.size(); ++i) {
        int idx = 0;
        for (int b = 0; b < g.bits; ++b) idx = (idx << 1) | (bits[i * g.bits + b] & 1);
        out[i] = gr[idx];
    }
    return out;
}

const tables::CpmTxFilter& tx_filter(const Grid& g, int cap) {
    if (cap < 0 || cap > 2) throw std::out_of_range("no bandwidth cap " + std::to_string(cap));
    return g.tx[cap];
}

std::vector<double> overshoot(const tables::CpmTxFilter& f) {
    std::vector<double> o(config::CLIP_OVERSHOOT.begin(), config::CLIP_OVERSHOOT.end());
    o.resize(static_cast<std::size_t>(f.passes), config::CLIP_OVERSHOOT.back());
    return o;
}

std::int64_t hdr_span(const Grid& g, int copies) {
    return static_cast<std::int64_t>(word_rows(g).span.at(copies - 1)) * g.T;
}

std::optional<std::array<double, 4>> coh_lock(const Grid& g) {
    static const bool on = env_on("DATA2G_CPM_COH_LOCK");
    if (!on) return std::nullopt;
    const double m1 = tables::CPM.hdr_margin1, m2 = tables::CPM.hdr_margin2;
    if (g.name == "c16r25") return std::array{34.0, 38.0, m1, m2};
    if (g.name == "c8r50") return std::array{36.0, 40.0, 14.0, m2};
    if (g.name == "c32r62") return std::array{36.0, 42.0, m1, m2};
    return std::nullopt;
}

std::vector<std::vector<int>> slot_rows(const Grid& g, int n_data, bool dup) {
    const Layout L = layout(g, stream_symbols(g, n_data, dup));
    std::vector<std::vector<int>> out;
    std::size_t i = 0;
    for (int k = 0; k < 1 + dup + n_data; ++k) {
        const std::size_t n = k < 1 + dup ? ctl(g).n_sym : tables::CPM.data_n / g.bits;
        out.emplace_back(L.data_rows.begin() + i, L.data_rows.begin() + i + n);
        i += n;
    }
    return out;
}

}  // namespace solo::cpm
