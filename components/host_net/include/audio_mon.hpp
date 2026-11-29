// Lock-free SPSC 8 kHz int16 PCM monitor ring for streaming live modem audio
// (TX while keyed, RX while listening) from audio_tick_10ms() to HostNet (:8302).
// Zero overhead when no listener is connected (enabled == false).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace solo::esp32 {

struct AudioMonRing {
    static constexpr std::size_t FRAME_SAMPLES = 80;   // 10 ms at 8 kHz
    static constexpr std::size_t CAPACITY = 32;        // 320 ms buffer (~5.1 KB)

    std::atomic<bool> enabled{false};
    std::atomic<std::uint32_t> dropped{0};

    // Producer (10 ms audio tick): push one 80-sample frame if a listener is attached.
    void push_if_enabled(const std::int16_t* samples) {
        if (!enabled.load(std::memory_order_relaxed)) return;
        const std::uint32_t h = head_.load(std::memory_order_relaxed);
        const std::uint32_t t = tail_.load(std::memory_order_acquire);
        if (static_cast<std::size_t>(h - t) >= CAPACITY) {
            dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto& dst = buf_[h & (CAPACITY - 1)];
        for (std::size_t i = 0; i < FRAME_SAMPLES; ++i) dst[i] = samples[i];
        head_.store(h + 1, std::memory_order_release);
    }

    // Consumer (Core 0 HostNet): pop one 80-sample frame.
    bool pop(std::array<std::int16_t, FRAME_SAMPLES>& out) {
        const std::uint32_t t = tail_.load(std::memory_order_relaxed);
        const std::uint32_t h = head_.load(std::memory_order_acquire);
        if (t == h) return false;
        out = buf_[t & (CAPACITY - 1)];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    void clear() {
        const std::uint32_t h = head_.load(std::memory_order_acquire);
        tail_.store(h, std::memory_order_release);
    }

private:
    std::array<std::array<std::int16_t, FRAME_SAMPLES>, CAPACITY> buf_{};
    std::atomic<std::uint32_t> head_{0};
    std::atomic<std::uint32_t> tail_{0};
};

}  // namespace solo::esp32
