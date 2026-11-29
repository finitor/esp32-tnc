// Paced LDPC decode for embedded targets (ESP32-S3 study, not product code): codes::decode_many for one binary
// LDPC codeword, as ldpc::Decoder decodes it (row-layered sum-product, the single-precision phi that is the
// decoders' default, numpy's pairwise check sums for a batch of one, the syndrome stop after each iteration,
// codes::ldpc_iters() iterations), split so a caller can run a few layers per tick. Transcribed from
// native/core/ldpc/ldpc.cpp and native/core/codes/codes.cpp at b1a25ab; the same float operations in the same
// order, so its decisions and payloads equal decode_many's bit for bit (mac/bench_ldpcf.cpp checks).
//
// Why: on the S3 one decode_many call takes 0.9 s (sc500 QPSK r1/2) to 4 s (sc2000), far past a 10 ms tick.
//
// Phi::table swaps the phi polynomial for a table: a cheaper sum-product, not bit-exact (the study's next step after
// pacing, 2026-11-28; bench_ldpcf compares decode rates). Same decoder otherwise.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "codes/codes.hpp"
#include "ext_alloc.hpp"

namespace sff {

// The decoder's graph for one LDPC spec; immutable, shared by the codewords decoded with it.
struct LdpcGraph {
    explicit LdpcGraph(const solo::codes::Spec& s);
    const solo::codes::Spec* spec;
    int k, n_cols, filler_end, n_checks, dmax, layers, z;
    ext_vector<int> sent, var, chk_ptr, var_ptr, var_edges, perm;  // PSRAM on the S3 (ext_alloc.hpp)
};

// phi(x) = -log(tanh(x / 2)), x clipped to [1e-7, 30] as native:
//   fast  native's single-precision polynomial (phi_all_fast), bit-exact with codes::decode_many;
//   table linear interpolation in a table indexed by the float's exponent and its top PHI_TABLE_BITS mantissa bits
//         (2^PHI_TABLE_BITS steps per octave over [2^-24, 2^5)), from phi in double.
enum class Phi { fast, table };
inline constexpr int PHI_TABLE_BITS = 5;  // 32 steps an octave: 929 entries (3.7 KB); bench_ldpcf gives its error
void phi_table(float* v, std::size_t n);  // in place, as Phi::table

class LdpcPaced {
public:
    explicit LdpcPaced(const LdpcGraph& g, Phi phi = Phi::fast);
    // soft: the codeword's coded_bits LLRs in interleaved order (decode_many's input row); crc_mask and index as
    // decode_many's masks and index.
    void start(std::span<const float> soft, std::uint32_t crc_mask, int index, int iters = 0);  // 0: ldpc_iters()
    // Runs up to max_layers layers (an iteration is graph.layers of them, plus its syndrome check); true once done.
    bool step(int max_layers);
    bool done() const { return done_; }
    bool ok() const { return ok_; }  // converged and the CRC matched
    const std::vector<std::uint8_t>& payload() const { return payload_; }
    int iterations() const { return it_; }
    long layers_run() const { return layers_run_; }  // layers run since construction
    const LdpcGraph& graph() const { return g_; }
    Phi phi() const { return phi_kind_; }
    // The a-posteriori LLR of sent bit j (code order), as Decoder::decode's posterior.
    float posterior(std::size_t j) const { return tot_[static_cast<std::size_t>(g_.sent[j])]; }

private:
    void finish();
    const LdpcGraph& g_;
    void (*phi_)(float*, std::size_t);
    Phi phi_kind_;
    ext_vector<float> ch_, tot_, c2v_, m_, mag_, ph_;  // PSRAM on the S3 (ext_alloc.hpp)
    ext_vector<std::uint8_t> neg_, hard_;
    ext_vector<float> deint_;  // start()'s deinterleave buffer, kept
    std::uint32_t mask_ = 0;
    int index_ = 0, iters_ = 0, it_ = 0, layer_ = 0;
    long layers_run_ = 0;
    bool done_ = true, ok_ = false, converged_ = false;
    std::vector<std::uint8_t> payload_;
};

}  // namespace sff
