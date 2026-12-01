// Decoupled real-time 10 ms audio tick <-> lagging modem engine task wiring.
//
// Why split: on ESP32-S3, SoloEngineF::step() can take ~400 ms on heavy ticks
// (TX conditioning, tracker/search, or LDPC decode), whereas link8k expects a
// steady 100 Hz (10 ms / 80-sample) stream to avoid jitter-buffer underruns.
//
//   - audio_tick_10ms(): runs strictly every 10 ms (high-priority timer/task).
//     Moves 80-sample int16 frames between link8k and two lock-free SPSC rings
//     (AudioRings: 1.28 s RX ring, 1.28 s TX ring with per-frame PTT flag).
//     Drives RadioState.ptt_modem and the WS2812 status LED directly from the
//     TX ring's PTT state (never from sample amplitude).
//   - engine_step_available(): runs on Core 1 engine task as fast as it can.
//     Drains RX ring while in RX/IDLE, runs ahead up to max_tx_blocks while
//     engine.ptt() is true so 400 ms TX-conditioning stalls never underrun
//     link8k, and pauses at burst end while the TX ring finishes airing so
//     reply timing stays locked to wall time with 0 ms added reply latency.
//
// Works identically with solo::SoloEngine (desktop tests), sff::SoloEngineF
// (ESP32-S3), or a fake lagging engine in unit tests.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "audio_mon.hpp"
#include "host_bridge.hpp"
#include "link8k.h"
#include "rigctld_lite.hpp"
#include "solo_host/solo_host.hpp"
#include "status_led.h"

namespace solo::esp32 {

// Lock-free SPSC ring of 10 ms (80-sample) blocks. Capacity must be a power of 2.
template <typename T, std::size_t CapacityPow2>
class SpscRing {
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0 && CapacityPow2 >= 2, "power of 2 capacity");

public:
    static constexpr std::size_t CAPACITY = CapacityPow2;

    bool push(const T& item) {
        const std::uint32_t h = head_.load(std::memory_order_relaxed);
        const std::uint32_t t = tail_.load(std::memory_order_acquire);
        if (static_cast<std::size_t>(h - t) >= CAPACITY) return false;
        buf_[h & (CAPACITY - 1)] = item;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    bool pop(T& out) {
        const std::uint32_t t = tail_.load(std::memory_order_relaxed);
        const std::uint32_t h = head_.load(std::memory_order_acquire);
        if (t == h) return false;
        out = buf_[t & (CAPACITY - 1)];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    std::size_t size() const {
        const std::uint32_t h = head_.load(std::memory_order_acquire);
        const std::uint32_t t = tail_.load(std::memory_order_acquire);
        return static_cast<std::size_t>(h - t);
    }

    bool empty() const { return size() == 0; }

    void clear() {
        const std::uint32_t h = head_.load(std::memory_order_acquire);
        tail_.store(h, std::memory_order_release);
    }

private:
    std::array<T, CAPACITY> buf_{};
    std::atomic<std::uint32_t> head_{0};
    std::atomic<std::uint32_t> tail_{0};
};

struct RxBlock {
    std::array<std::int16_t, LINK8K_FRAME_SAMPLES> samples{};
};

struct TxBlock {
    std::array<std::int16_t, LINK8K_FRAME_SAMPLES> samples{};
    bool ptt = false;  // from engine.ptt(), NOT sample amplitude (PTT lead is silence)
};

// Shared ~1.28 s RX/TX SPSC rings between audio_tick_10ms() and engine_step_available().
// ~41 KB total (128 * 160 B + 128 * 162 B); place in PSRAM on ESP32-S3.
struct AudioRings {
    static constexpr std::size_t RING_BLOCKS = 128;       // 1.28 s at 10 ms/block
    static constexpr std::size_t DEFAULT_MAX_TX = 50;     // 500 ms look-ahead during active TX (absorbs 400 ms stall)
    // The longest the audio tick holds PTT with silence through an engine stall mid-TX before it unkeys: a burst with
    // 2 s of dead air in it is lost anyway, and a wedged engine must not leave the transmitter keyed.
    static constexpr std::uint32_t MAX_UNDERRUN_HOLD = 200;  // 10 ms ticks

    SpscRing<RxBlock, RING_BLOCKS> rx;
    SpscRing<TxBlock, RING_BLOCKS> tx;
    AudioMonRing mon;  // optional live 8 kHz s16le monitor tap for HostNet (:8302)
    std::size_t max_tx_blocks = DEFAULT_MAX_TX;

    // Set by engine task after each step(); read by audio_tick_10ms() to distinguish
    // an engine stall mid-TX (underrun) from a normal end-of-burst unkey.
    std::atomic<bool> engine_ptt{false};
    std::atomic<bool> listening{false};

    // Telemetry counters (safe to read from diagnostics/tests).
    std::atomic<std::uint32_t> rx_overruns{0};
    std::atomic<std::uint32_t> tx_underruns{0};
    std::atomic<std::uint32_t> rx_peak_depth{0};
    std::atomic<std::uint32_t> tx_peak_depth{0};
    std::atomic<std::uint32_t> rx_win_peak{0};  // since the stats task last reset it (main.cpp)
    std::atomic<std::uint32_t> ptt_releases{0};  // times the tick unkeyed through a stall (MAX_UNDERRUN_HOLD)
    std::uint32_t underrun_run = 0;              // the audio tick's own: consecutive underrun ticks

    static void update_peak(std::atomic<std::uint32_t>& peak, std::size_t cur) {
        std::uint32_t prev = peak.load(std::memory_order_relaxed);
        const auto c = static_cast<std::uint32_t>(cur);
        while (c > prev && !peak.compare_exchange_weak(prev, c, std::memory_order_relaxed)) {}
    }
};

// Real-time 10 ms audio tick (100 Hz). Never blocks on the engine.
inline void audio_tick_10ms(AudioRings& rings, link8k_t& link, RadioState& radio, std::uint32_t now_ms,
                            bool& active_tx, std::uint8_t led_brightness = SOLO_LED_DEFAULT_BRIGHTNESS) {
    static constexpr std::array<std::int16_t, LINK8K_FRAME_SAMPLES> ZEROS{};
    TxBlock tx_blk{};
    const bool stalled_too_long = rings.underrun_run >= AudioRings::MAX_UNDERRUN_HOLD;
    if (rings.tx.pop(tx_blk)) {
        rings.underrun_run = 0;
        active_tx = tx_blk.ptt;
        radio.ptt_modem.store(active_tx, std::memory_order_release);
        link8k_tx(&link, tx_blk.samples.data(), tx_blk.samples.size(), active_tx, now_ms);
        rings.mon.push_if_enabled(tx_blk.samples.data());
        // Half-duplex: keep link8k RX muted while keyed; do not push RX blocks into rings.rx
        // so the engine's now_ clock pauses cleanly while the final buffered TX tail airs.
        std::array<std::int16_t, LINK8K_FRAME_SAMPLES> dummy{};
        (void)link8k_rx(&link, dummy.data(), dummy.size(), /*local_keyed=*/true, now_ms);
    } else if (active_tx && rings.engine_ptt.load(std::memory_order_acquire) && !stalled_too_long) {
        // Engine is still mid-TX but stalled past the TX ring depth: count underrun and hold
        // PTT with silence rather than dropping carrier mid-burst (for up to MAX_UNDERRUN_HOLD ticks).
        rings.tx_underruns.fetch_add(1, std::memory_order_relaxed);
        if (++rings.underrun_run == AudioRings::MAX_UNDERRUN_HOLD) rings.ptt_releases.fetch_add(1, std::memory_order_relaxed);
        link8k_tx(&link, ZEROS.data(), ZEROS.size(), true, now_ms);
        rings.mon.push_if_enabled(ZEROS.data());
        std::array<std::int16_t, LINK8K_FRAME_SAMPLES> dummy{};
        (void)link8k_rx(&link, dummy.data(), dummy.size(), /*local_keyed=*/true, now_ms);
    } else {
        // Unkeyed: the burst ended, or the engine stalled mid-TX past MAX_UNDERRUN_HOLD (underrun_run stays at the
        // limit, so the tick keeps listening until the engine's next TX block arrives).
        if (!rings.engine_ptt.load(std::memory_order_acquire)) rings.underrun_run = 0;
        active_tx = false;
        radio.ptt_modem.store(false, std::memory_order_release);
        link8k_tx(&link, ZEROS.data(), ZEROS.size(), false, now_ms);
        RxBlock rx_blk{};
        (void)link8k_rx(&link, rx_blk.samples.data(), rx_blk.samples.size(), /*local_keyed=*/false, now_ms);
        rings.mon.push_if_enabled(rx_blk.samples.data());
        if (!rings.rx.push(rx_blk)) {
            rings.rx_overruns.fetch_add(1, std::memory_order_relaxed);
            AudioRings::update_peak(rings.rx_win_peak, AudioRings::RING_BLOCKS);
        } else {
            AudioRings::update_peak(rings.rx_peak_depth, rings.rx.size());
            AudioRings::update_peak(rings.rx_win_peak, rings.rx.size());
        }
    }
    solo_led_update(active_tx, rings.listening.load(std::memory_order_relaxed), led_brightness);
}

// Engine task step loop (Core 1): drains queued RX blocks and/or fills TX ring up to max_tx_blocks.
// `Engine` must provide `bool ptt() const` and `step(std::span<const double>) -> std::array<double, 80>`.
// Returns the number of 10 ms engine steps executed in this call.
template <typename Engine>
std::size_t engine_step_available(Engine& engine, solo::solo_host::SoloHost* host, HostBridge* bridge,
                                  RadioState& radio, AudioRings& rings, std::size_t max_steps = 64) {
    static constexpr std::array<double, LINK8K_FRAME_SAMPLES> ZERO_F{};
    if (host && bridge) bridge->drain_to_host(*host);

    std::size_t ran = 0;
    while (ran < max_steps) {
        const bool ptt_before = engine.ptt();
        std::array<double, LINK8K_FRAME_SAMPLES> rx_f{};

        if (ptt_before) {
            // Mid-TX: bound TX ring depth so burst look-ahead stays capped (absorbs 400 ms stalls
            // while keeping memory/tail bounded). RX is ignored by half-duplex engine while keyed.
            if (rings.tx.size() >= rings.max_tx_blocks) break;
            rx_f = ZERO_F;
        } else {
            // RX / IDLE / TX_PENDING: paced strictly by real-time 10 ms RX blocks from audio_tick_10ms.
            RxBlock rx_blk{};
            if (!rings.rx.pop(rx_blk)) break;
            for (std::size_t i = 0; i < rx_f.size(); ++i) {
                rx_f[i] = static_cast<double>(rx_blk.samples[i]) / 32768.0;
            }
        }

        const auto tx_f = engine.step(rx_f);
        ++ran;

        const bool ptt_after = engine.ptt();
        // Q8: on PTT rising edge, discard stale pre-TX RX blocks that accumulated while
        // chunk-0 TX conditioning ran so engine.now_ stays locked to wall time after TX.
        if (!ptt_before && ptt_after) {
            rings.rx.clear();
        }
        // A block belongs to a TX burst if the engine was keyed entering or leaving step():
        // captures both the silent PTT lead (ptt_before=false, ptt_after=true) and the final
        // block of the burst (ptt_before=true, ptt_after=false) without inspecting sample amplitude.
        const bool block_ptt = ptt_before || ptt_after;
        rings.engine_ptt.store(ptt_after, std::memory_order_release);

        if (block_ptt) {
            TxBlock tx_blk{};
            tx_blk.ptt = true;
            for (std::size_t i = 0; i < tx_f.size(); ++i) {
                const double scaled = std::clamp(tx_f[i] * 32767.0, -32768.0, 32767.0);
                tx_blk.samples[i] = static_cast<std::int16_t>(std::llround(scaled));
            }
            (void)rings.tx.push(tx_blk);
            AudioRings::update_peak(rings.tx_peak_depth, rings.tx.size());
        }

        if (host) {
            radio.modem_busy.store(host->session_up(), std::memory_order_release);
            rings.listening.store(host->listening || host->session_up(), std::memory_order_relaxed);
            host->after_step(block_ptt);
            if (bridge) {
                bridge->flush_from_host(*host);
                bridge->drain_to_host(*host);
            }
        }
    }
    return ran;
}

}  // namespace solo::esp32
