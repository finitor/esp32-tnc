// An allocator for large, long-lived buffers that shouldn't take internal RAM on the ESP32-S3: there it asks for
// PSRAM (heap_caps_malloc, MALLOC_CAP_SPIRAM), falling back to any memory; elsewhere it is plain malloc.
// Why: ESP-IDF serves allocations under CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL (128 KB) from internal RAM first, so the
// LDPC graphs and decoder states, each buffer under that size, filled it (300 KB taken, 32 bytes left at the low
// point, 2026-11-28).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif

namespace sff {

// Live bytes each allocator holds (a census for the benches and the board's stats line).
struct AllocLive {
    // Atomic: the engine's core and the offload worker (core 0) both allocate. Relaxed: a census, not a sync point.
    std::atomic<std::size_t> ext{0}, ext_peak{0}, in{0}, in_peak{0};
    std::atomic<std::size_t> ext_missed{0}, in_missed{0};  // bytes the preferred memory couldn't take (served from any memory)
    static void add(std::atomic<std::size_t>& live, std::atomic<std::size_t>& peak, std::size_t bytes) {
        const std::size_t now = live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        std::size_t p = peak.load(std::memory_order_relaxed);
        while (now > p && !peak.compare_exchange_weak(p, now, std::memory_order_relaxed)) {}
    }
};
inline AllocLive& alloc_live() {
    static AllocLive a;
    return a;
}

// Called with the request's size when an ExtAlloc or IntAlloc allocation fails, just before it throws bad_alloc (the
// board records the heaps; std::set_new_handler doesn't see these, which bypass operator new).
inline void (*ext_oom_hook)(std::size_t bytes) = nullptr;
template <typename T>
struct ExtAlloc {
    using value_type = T;
    ExtAlloc() = default;
    template <typename U>
    ExtAlloc(const ExtAlloc<U>&) {}

    T* allocate(std::size_t n) {
        const std::size_t bytes = n * sizeof(T);
#ifdef ESP_PLATFORM
        void* p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!p) p = std::malloc(bytes), alloc_live().ext_missed += bytes;
#else
        void* p = std::malloc(bytes);
#endif
        if (!p && bytes) {
            if (ext_oom_hook) ext_oom_hook(bytes);
            throw std::bad_alloc();
        }
        auto& a = alloc_live();
        AllocLive::add(a.ext, a.ext_peak, bytes);
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t n) {  // ESP-IDF's free() takes heap_caps_malloc memory too
        alloc_live().ext -= n * sizeof(T);
        std::free(p);
    }

    template <typename U>
    bool operator==(const ExtAlloc<U>&) const { return true; }
};

template <typename T>
using ext_vector = std::vector<T, ExtAlloc<T>>;

// The opposite: a hot working buffer that must not land in PSRAM (an FFT's strided access thrashes its cache:
// s3/txcond, 2026-11-28). Internal RAM on the S3 (MALLOC_CAP_INTERNAL; any memory if that fails), malloc elsewhere.
// The internal RAM an internal-preferring buffer must leave free (bytes): the rest of the system's share.
// With static Wi-Fi TX/RX buffers + TRY_ALLOCATE_WIFI_LWIP, 32 KB leaves ample headroom while allowing
// tier1f's 10 KB kernel and cpmfind's 10 KB scratch to stay in internal SRAM (Q13).
inline constexpr std::size_t INT_FLOOR = 32 * 1024;

template <typename T>
struct IntAlloc {
    using value_type = T;
    IntAlloc() = default;
    template <typename U>
    IntAlloc(const IntAlloc<U>&) {}
    T* allocate(std::size_t n) {
        const std::size_t bytes = n * sizeof(T);
#ifdef ESP_PLATFORM
        // Internal RAM only while INT_FLOOR stays free after it: Wi-Fi, lwIP and USB need internal RAM too, and with
        // no floor the engine's buffers took all but 16 B and every ESP-NOW send failed (s3/host, 2026-11-29).
        void* p = nullptr;
        if (heap_caps_get_free_size(MALLOC_CAP_INTERNAL) >= bytes + INT_FLOOR)
            p = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!p) p = std::malloc(bytes), alloc_live().in_missed += bytes;
#else
        void* p = std::malloc(bytes);
#endif
        if (!p && bytes) {
            if (ext_oom_hook) ext_oom_hook(bytes);
            throw std::bad_alloc();
        }
        auto& a = alloc_live();
        AllocLive::add(a.in, a.in_peak, bytes);
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t n) {
        alloc_live().in -= n * sizeof(T);
        std::free(p);
    }
    template <typename U>
    bool operator==(const IntAlloc<U>&) const { return true; }
};

template <typename T>
using int_vector = std::vector<T, IntAlloc<T>>;

}  // namespace sff
