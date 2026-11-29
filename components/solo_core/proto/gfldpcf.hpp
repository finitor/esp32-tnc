// Paced float32 decode of the CPM data codes, nonbinary LDPC over GF(2^p), for embedded targets (ESP32-S3 study,
// not product code): codes::decode_many for one GF(M) codeword, as gfldpc::Decoder decodes it (flooding FFT-BP on
// probabilities, the checks in the Walsh-Hadamard domain, codes::GF_ITERS iterations, the syndrome stop), split so a
// caller can run a budget of edges per tick. Transcribed from native/core/gfldpc/gfldpc.cpp and
// native/core/codes/codes.cpp (decode_gf, deinterleave_llr, payloads) at b1a25ab.
//
// Different arithmetic: native's check nodes work in double (the transforms and their products); here everything is
// float (on the S3 double costs 9-13x). So not bit-exact: decisions are compared with native's on the same soft
// values (mac/bench_cpm).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "codes/codes.hpp"
#include "ext_alloc.hpp"

namespace sff {

// One GF(M) spec's code, as the decoder needs it; immutable.
struct GfGraph {
    explicit GfGraph(const solo::codes::Spec& s);
    const solo::codes::Spec* spec;
    int p, q, n, m, dmax, k_sym;
    ext_vector<int> var;               // (m * dmax) slot -> symbol, -1 padding
    ext_vector<std::uint8_t> h;        // its coefficients
    std::vector<std::uint8_t> mul, inv;  // GF(2^p) tables
    ext_vector<int> col_ptr, col_edges;  // symbol -> its edges
    std::vector<int> info;             // information symbols' positions
    ext_vector<int> perm;              // soft-value interleaver (codes' soft_perm)
};

class GfPaced {
public:
    explicit GfPaced(const GfGraph& g);
    // soft: the codeword's n * q symbol log-likelihoods in interleaved order (decode_many's input row).
    void start(std::span<const float> soft, std::uint32_t crc_mask, int index);
    // Runs about max_edges edges' work (an iteration is every symbol's edges, then every check's); true once done.
    bool step(long max_edges);
    bool done() const { return done_; }
    bool ok() const { return ok_; }
    const std::vector<std::uint8_t>& payload() const { return payload_; }
    int iterations() const { return it_; }
    const GfGraph& graph() const { return g_; }

private:
    void symbols_pass_one(int v);
    void check_one(int r);
    bool syndrome_ok() const;
    void finish();
    const GfGraph& g_;
    ext_vector<float> ch_, c2v_, v2c_;
    std::vector<float> fwd_, tmp_, W_, cf_, ct_;
    std::vector<std::uint8_t> hard_, payload_;
    std::uint32_t mask_ = 0;
    int index_ = 0, it_ = 0, iters_ = 0;
    int phase_ = 0, pos_ = 0;  // 0: symbols pass at symbol pos_; 1: checks at row pos_
    bool done_ = true, ok_ = false, converged_ = false;
};

}  // namespace sff
