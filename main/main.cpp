// Solo as a station on the ESP32-S3: the first image of the control plane end to end.
//   core 0: host_net's USB CDC-NCM network and TCP server (command 8300, data 8301, KISS 8100, rigctld 4532), and
//           link8k's ESP-NOW audio link (Neon, ../../host_net, ../../link8k);
//   core 0: the audio tick every 10 ms (audio_tick_10ms: link8k <-> the RX/TX rings, PTT and the LED);
//   core 1: SoloHost (native/core/solo_host) over the port's engine (proto/enginef: SoloEngineF), stepped by
//           engine_step_available as audio arrives (Neon's split, host_net/include/modem_loop.hpp: a slow step
//           lags the rings instead of the air).
// The console is UART0 (the COM jack); every STATS_S it prints the heap and the modem loop's timing.
#include <atomic>
#include <exception>
#include <new>
#include <cinttypes>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "enginef.hpp"
#include "gfldpcf.hpp"
#include "scfdef.hpp"
#include "ext_alloc.hpp"
#include "txcond.hpp"
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <unistd.h>

#include "esp_app_desc.h"
#include "esp_attr.h"
#include "esp_cpu.h"
#include "esp_debug_helpers.h"
#include "esp_ota_ops.h"
#include "esp_private/panic_internal.h"
#include "esp_system.h"
#include "xtensa_context.h"
#include "esp_rom_sys.h"
#include "esp_rom_uart.h"
#include "soc/rtc_cntl_reg.h"
#include "tusb.h"
#include "soc/usb_wrap_reg.h"
#include "esp_heap_caps.h"
#include "esp_ipc_isr.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "host_bridge.hpp"
#include "host_net.hpp"
#include "link8k.h"
#include "modem_loop.hpp"
#include "rigctld_lite.hpp"
#include "solo_host/broadcast.hpp"
#include "solo_host/solo_host.hpp"
#include "status_led.h"

extern "C" esp_err_t host_net_ncm_start(uint8_t subnet_octet);
extern "C" esp_err_t link8k_espnow_start(link8k_t* l, const char* name, uint8_t channel);
extern "C" void link8k_espnow_counters(uint32_t* err_nomem, uint32_t* err_other, int* last_err, uint32_t* no_ack,
                                       uint32_t* queue_full);

namespace {

constexpr const char* TAG = "solo";
constexpr int ENGINE_CAP = 0;          // the 500 Hz station (sc500 and the CPM rungs), as the board benches
constexpr std::uint8_t ESPNOW_CHANNEL = 6;
constexpr int STATS_S = 5;
// Maintenance port, on the USB network only: the line "download" reboots into the ROM's download mode, so a board
// whose native USB jack is the network can be reflashed without its BOOT button (idf.py -p <its USB-JTAG port> flash).
constexpr std::uint16_t MAINT_PORT = 8399;
constexpr std::size_t TX_COND_SAMPLES = 4000 + 2 * 512;

solo::esp32::HostBridge g_bridge;
solo::esp32::RadioState g_radio;
link8k_t g_link;
solo::esp32::AudioRings* g_rings = nullptr;  // in PSRAM (about 41 KB)
TaskHandle_t g_h_offload = nullptr;
TaskHandle_t g_h_modem = nullptr, g_h_net = nullptr, g_h_audio = nullptr, g_h_stats = nullptr, g_h_maint = nullptr;

constexpr std::uint32_t CRASH_MAGIC = 0xC0DEF00Du;
RTC_NOINIT_ATTR std::uint32_t g_crash_magic;
RTC_NOINIT_ATTR char g_crash_msg[128];

constexpr std::uint32_t PANIC_SNAP_MAGIC = 0xDEAD5011u;
struct PanicSnap {
    std::uint32_t magic;
    int core;
    int exc;
    std::uint32_t pc, exccause, excvaddr, a0, sp;
    std::uint32_t bt_pc[12];
    int bt_n;
    char reason[80];
    char desc[80];
};
RTC_NOINIT_ATTR PanicSnap g_panic_snap;

// The last engine stall: a stats window in which the engine finished no step. The stats task samples core 1's PC and
// return address (stall_sample.S) and keeps them here, across the reboot that a stall of STALL_REBOOT_WINDOWS forces.
constexpr std::uint32_t STALL_MAGIC = 0x57A11ED5u;
constexpr int STALL_SAMPLES = 8, STALL_REBOOT_WINDOWS = 3;
struct StallSnap {
    std::uint32_t magic, uptime_s, windows;
    int state;  // eTaskState of the modem task
    std::uint32_t pc[STALL_SAMPLES], a0[STALL_SAMPLES];
};
RTC_NOINIT_ATTR StallSnap g_stall;
extern "C" void stall_sample_isr(void* arg);
EXT_RAM_BSS_ATTR char g_prev_panic_log[1024];

static void IRAM_ATTR copy_str_safe(char* dst, std::size_t cap, const char* src) {
    std::size_t i = 0;
    if (src) {
        while (i + 1 < cap && src[i]) dst[i] = src[i], ++i;
    }
    dst[i] = '\0';
}

extern "C" void __real_esp_panic_handler(panic_info_t* info);
extern "C" void IRAM_ATTR __wrap_esp_panic_handler(panic_info_t* info) {
    if (info) {
        g_panic_snap.magic = PANIC_SNAP_MAGIC;
        g_panic_snap.core = info->core;
        g_panic_snap.exc = static_cast<int>(info->exception);
        g_panic_snap.pc = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(info->addr));
        g_panic_snap.exccause = 0;
        g_panic_snap.excvaddr = 0;
        g_panic_snap.a0 = 0;
        g_panic_snap.sp = 0;
        g_panic_snap.bt_n = 0;
        copy_str_safe(g_panic_snap.reason, sizeof g_panic_snap.reason,
                      (g_panic_abort && g_panic_abort_details) ? g_panic_abort_details : info->reason);
        copy_str_safe(g_panic_snap.desc, sizeof g_panic_snap.desc, info->description);
        if (info->frame) {
            const auto* f = static_cast<const XtExcFrame*>(info->frame);
            g_panic_snap.pc = static_cast<std::uint32_t>(f->pc);
            g_panic_snap.exccause = static_cast<std::uint32_t>(f->exccause);
            g_panic_snap.excvaddr = static_cast<std::uint32_t>(f->excvaddr);
            g_panic_snap.a0 = static_cast<std::uint32_t>(f->a0);
            g_panic_snap.sp = static_cast<std::uint32_t>(f->a1);
            esp_backtrace_frame_t stk = {.pc = static_cast<uint32_t>(f->pc), .sp = static_cast<uint32_t>(f->a1),
                                         .next_pc = static_cast<uint32_t>(f->a0), .exc_frame = nullptr};
            g_panic_snap.bt_pc[g_panic_snap.bt_n++] = stk.pc;
            while (g_panic_snap.bt_n < 12 && stk.next_pc != 0) {
                if (!esp_backtrace_get_next_frame(&stk)) break;
                g_panic_snap.bt_pc[g_panic_snap.bt_n++] = stk.pc;
            }
        }
    }
    __real_esp_panic_handler(info);
}

// the engine task's timing since the last stats line (core 1 writes, the stats task reads and resets): steps, the
// longest engine_step_available call, time busy
std::atomic<std::uint32_t> g_steps{0}, g_worst_us{0}, g_late{0};
std::atomic<std::uint64_t> g_busy_us{0};

std::uint32_t now_ms() { return static_cast<std::uint32_t>(esp_timer_get_time() / 1000); }

void audio_task(void*) {
    bool active_tx = false;
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        solo::esp32::audio_tick_10ms(*g_rings, g_link, g_radio, now_ms(), active_tx);
        if (xTaskDelayUntil(&wake, pdMS_TO_TICKS(10)) == pdFALSE) g_late.fetch_add(1, std::memory_order_relaxed);
    }
}

// cycle counter for the engine's per-section profile (sff::EngineProf), as s3/engine
std::uint64_t cycles() {
    static std::uint32_t last = 0;
    static std::uint64_t high = 0;
    const std::uint32_t c = esp_cpu_get_cycle_count();
    if (c < last) high += 1ULL << 32;
    last = c;
    return high | c;
}
constexpr double CPU_HZ = 240e6;

// The slowest single engine step since the last stats line and its sections (core 1 writes under g_prof_mux).
portMUX_TYPE g_prof_mux = portMUX_INITIALIZER_UNLOCKED;
std::uint64_t g_worst_step = 0;
sff::EngineProf g_worst_prof{};
// The engine's per-section totals since boot (sff::eprof().total), copied after every step under g_prof_mux so the
// stats task can difference them per window without reading core 1's counters mid-update.
std::uint64_t g_prof_totals[sff::EngineProf::N] = {};

// The engine as engine_step_available sees it, timing each step.
// A test channel at the receiving end: white Gaussian noise added to every received block, its RMS in dB against
// unit-PEP audio (mac/bench_engine's convention: "noise 5" is +5 dB). Set from the maintenance port; off by default.
std::atomic<float> g_noise_rms{0.0f};

float gauss() {  // Box-Muller on a xorshift32
    static std::uint32_t x = 0x9E3779B9u ^ esp_random();
    static bool have = false;
    static float spare = 0.0f;
    if (have) return have = false, spare;
    auto u = [] {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        return (static_cast<float>(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
    };
    const float r = std::sqrt(-2.0f * std::log(u())), a = 6.2831853f * u();
    spare = r * std::sin(a), have = true;
    return r * std::cos(a);
}

struct ProfEngine {
    sff::SoloEngineF& e;
    bool ptt() const { return e.ptt(); }
    std::array<double, sff::SoloEngineF::BLOCK> step(std::span<const double> x) {
        const float nr = g_noise_rms.load(std::memory_order_relaxed);
        std::array<double, sff::SoloEngineF::BLOCK> xn{};
        if (nr > 0.0f) {
            for (std::size_t i = 0; i < xn.size() && i < x.size(); ++i) xn[i] = x[i] + nr * gauss();
            x = xn;
        }
        const std::uint64_t t0 = cycles();
        auto r = e.step(x);
        const std::uint64_t dt = cycles() - t0;
        taskENTER_CRITICAL(&g_prof_mux);
        if (dt > g_worst_step) g_worst_step = dt, g_worst_prof = sff::eprof();
        std::memcpy(g_prof_totals, sff::eprof().total, sizeof g_prof_totals);
        taskEXIT_CRITICAL(&g_prof_mux);
        return r;
    }
};

// The offload worker (sff::OffloadWorker): a priority-1 task on core 0, which is mostly idle, running the engine's
// decodes (to their end) and its paced searches' per-tick steps, a call each in turn, so a long decode doesn't hold up
// a search step. Every other core-0 task (the audio tick, the network, the maintenance port, the stats) preempts it.
// Only the engine's core starts or cancels jobs.
class CoreOffloadWorker final : public sff::OffloadWorker {
public:
    // app_main starts run() as its task (start_task passes no argument, so run() finds the worker through self_)
    void attach(TaskHandle_t t) { task_ = t; }
    static void run(void*);
    static CoreOffloadWorker* self_;

    std::uint32_t try_start(bool (*slice)(void*), void* ctx, std::shared_ptr<void> keep) override {
        for (std::uint32_t i = 0; i < SLOTS; ++i) {
            Slot& sl = slots_[i];
            std::uint32_t idle = 0;
            if (!sl.id.compare_exchange_strong(idle, FILLING, std::memory_order_acq_rel)) continue;
            seq_ = (seq_ % 0x0FFFFFFFu) + 1;
            const std::uint32_t id = (seq_ << 3) | i;  // the slot in the low bits: done/cancel look nowhere else
            sl.fn = slice, sl.ctx = ctx, sl.keep = std::move(keep);
            sl.cancel.store(false, std::memory_order_relaxed);
            sl.id.store(id, std::memory_order_release);
            xTaskNotifyGive(task_);
            return id;
        }
        refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    bool done(std::uint32_t id) override { return slots_[id & 7].id.load(std::memory_order_acquire) != id; }
    void cancel_wait(std::uint32_t id) override {
        Slot& sl = slots_[id & 7];
        if (sl.id.load(std::memory_order_acquire) != id) return;
        sl.cancel.store(true, std::memory_order_release);
        while (sl.id.load(std::memory_order_acquire) == id) vTaskDelay(1);
    }
    std::atomic<std::uint32_t> jobs{0}, refused{0};
    std::atomic<std::uint64_t> busy_us{0};

private:
    static constexpr std::uint32_t SLOTS = 8, FILLING = 0xFFFFFFFFu;
    struct Slot {
        std::atomic<std::uint32_t> id{0};  // the job's id; 0 free; FILLING while try_start fills it
        bool (*fn)(void*) = nullptr;
        void* ctx = nullptr;
        std::shared_ptr<void> keep;
        std::atomic<bool> cancel{false};
    };
    void loop() {
        for (;;) {
            bool any = false;
            for (Slot& sl : slots_) {
                const std::uint32_t id = sl.id.load(std::memory_order_acquire);
                if (id == 0 || id == FILLING) continue;
                any = true;
                const std::int64_t t0 = esp_timer_get_time();
                const bool fin = sl.cancel.load(std::memory_order_acquire) || sl.fn(sl.ctx);
                busy_us.fetch_add(static_cast<std::uint64_t>(esp_timer_get_time() - t0), std::memory_order_relaxed);
                if (!fin) continue;
                sl.keep.reset();  // let go of what the job held (a pooled decoder) before the slot reads as done
                jobs.fetch_add(1, std::memory_order_relaxed);
                sl.id.store(0, std::memory_order_release);
            }
            if (!any) ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        }
    }
    TaskHandle_t task_ = nullptr;
    Slot slots_[SLOTS];
    std::uint32_t seq_ = 0;  // the engine's core only (try_start)
};
CoreOffloadWorker g_offload;
CoreOffloadWorker* CoreOffloadWorker::self_ = &g_offload;
void CoreOffloadWorker::run(void*) { self_->loop(); }

void modem_task(void*) {
    sff::eprof_ticks = cycles;
    sff::now_ticks = cycles;  // the SC-FDE detector's stage profile (sff::prof), reported per window by the stats task
    auto eng = std::make_unique<sff::SoloEngineF>("N0CALL", ENGINE_CAP,
                                                  (static_cast<std::uint64_t>(esp_random()) << 32) | esp_random(), true);
    eng->set_max_cap(ENGINE_CAP);  // Ragtime asks for BW2300; this board keeps to 500 Hz
    // Account for real board turnaround (AudioRings 500 ms TX ring + link8k 50 ms jitter buffer + chunk-0
    // conditioning ~280 ms): with tlat=0, WAIT_CONN_ACK ran its final CFO=0 sweep at +3.96 s (hi_max=1.40 s)
    // before the callee's CONNECT_ACK (+1.5-1.7 s start, +4.3-4.6 s end) even finished airing (Q13).
    eng->set_tx_latency(0.5);
    solo::solo_host::SoloHost host(*eng);
    // broadcasts, as native's SoloModem (app/solo_modem.cpp): without them SoloHost dropped Ragtime's broadcast frames
    solo::solo_host::BroadcastPorts bcast(*eng, "fsk8r50-r1/3");
    host.bcast = &bcast;
    ProfEngine pe{*eng};
    for (;;) {
        try {
            const std::int64_t t0 = esp_timer_get_time();
            const std::size_t ran = solo::esp32::engine_step_available(pe, &host, &g_bridge, g_radio, *g_rings);
            if (ran == 0) {
                vTaskDelay(1);  // nothing to step: wait for the next audio block
                continue;
            }
            const auto dt = static_cast<std::uint32_t>(esp_timer_get_time() - t0);
            g_steps.fetch_add(static_cast<std::uint32_t>(ran), std::memory_order_relaxed);
            g_busy_us.fetch_add(dt, std::memory_order_relaxed);
            if (dt > g_worst_us.load(std::memory_order_relaxed)) g_worst_us.store(dt, std::memory_order_relaxed);
        } catch (const std::exception& ex) {
            std::snprintf(g_crash_msg, sizeof g_crash_msg, "exc: %s (int=%u psram=%u)", ex.what(),
                          (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                          (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
            g_crash_magic = CRASH_MAGIC;
            ESP_LOGE(TAG, "modem_task %s", g_crash_msg);
            abort();
        }
    }
}

void net_task(void*) {
    solo::esp32::HostNetConfig cfg;
    cfg.on_freq_change = [](std::uint32_t hz) { link8k_set_radio(&g_link, hz, hz); };
    solo::esp32::HostNet net(g_bridge, g_radio, cfg, &g_rings->mon);  // :8302, the live 8 kHz PCM tap (Neon)
    if (!net.start()) ESP_LOGE(TAG, "host_net: listening failed");
    else ESP_LOGI(TAG, "host_net: command %u, data %u, KISS %u, rigctld %u", net.cmd_port(), net.data_port(),
                  net.kiss_port(), net.rig_port());
    for (;;) net.poll_once(5);
}

portMUX_TYPE g_stats_mux = portMUX_INITIALIZER_UNLOCKED;
char g_last_engine_line[256] = "engine: warming up";
char g_last_prof_line[512] = "";
// The last few stats windows that added RX overruns, oldest first, and the busiest window since the counters were
// cleared ("clear" on the maintenance port).
constexpr int OVERRUN_LOG_N = 4;
EXT_RAM_BSS_ATTR char g_overrun_log[OVERRUN_LOG_N][160];  // PSRAM: internal RAM is the scarce one
int g_overrun_log_n = 0;
float g_max_busy = 0.0f;
EXT_RAM_BSS_ATTR char g_busiest_scfde[200];  // the SC-FDE stage line of the busiest window (PSRAM)
std::atomic<bool> g_clear_stats{false};

int recv_line(int fd, char* buf, std::size_t cap) {
    std::size_t i = 0;
    while (i + 1 < cap) {
        char ch = 0;
        const int n = recv(fd, &ch, 1, 0);
        if (n <= 0) break;
        if (ch == '\n') break;
        if (ch != '\r') buf[i++] = ch;
    }
    buf[i] = '\0';
    return static_cast<int>(i);
}

void handle_ota(int c, std::size_t total) {
    if (total == 0 || total > 0x400000u) {
        send(c, "ERR invalid size\n", 17, 0);
        return;
    }
    const esp_partition_t* part = esp_ota_get_next_update_partition(nullptr);
    if (!part) {
        send(c, "ERR no ota partition\n", 21, 0);
        return;
    }
    esp_ota_handle_t ota = 0;
    esp_err_t err = esp_ota_begin(part, OTA_WITH_SEQUENTIAL_WRITES, &ota);
    if (err != ESP_OK) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "ERR ota_begin %s\n", esp_err_to_name(err));
        send(c, msg, std::strlen(msg), 0);
        return;
    }
    auto* buf = static_cast<std::uint8_t*>(heap_caps_malloc(4096, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!buf) buf = static_cast<std::uint8_t*>(std::malloc(4096));
    if (!buf) {
        esp_ota_abort(ota);
        send(c, "ERR oom\n", 8, 0);
        return;
    }
    char ready[64];
    std::snprintf(ready, sizeof ready, "READY %s\n", part->label);
    send(c, ready, std::strlen(ready), 0);

    timeval tv{15, 0};
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    std::size_t got = 0;
    while (got < total) {
        const std::size_t want = (total - got) < 4096 ? (total - got) : 4096;
        const int n = recv(c, buf, want, 0);
        if (n <= 0) {
            err = ESP_FAIL;
            break;
        }
        err = esp_ota_write(ota, buf, static_cast<std::size_t>(n));
        if (err != ESP_OK) break;
        got += static_cast<std::size_t>(n);
        if ((got & 0xFFFFu) < 4096u) vTaskDelay(1);
    }
    std::free(buf);
    if (err != ESP_OK || got != total) {
        esp_ota_abort(ota);
        char msg[64];
        std::snprintf(msg, sizeof msg, "ERR write %s (%u/%u)\n", esp_err_to_name(err), (unsigned)got, (unsigned)total);
        send(c, msg, std::strlen(msg), 0);
        return;
    }
    err = esp_ota_end(ota);
    if (err != ESP_OK) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "ERR ota_end %s\n", esp_err_to_name(err));
        send(c, msg, std::strlen(msg), 0);
        return;
    }
    err = esp_ota_set_boot_partition(part);
    if (err != ESP_OK) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "ERR set_boot %s\n", esp_err_to_name(err));
        send(c, msg, std::strlen(msg), 0);
        return;
    }
    char ok[64];
    std::snprintf(ok, sizeof ok, "OK rebooting to %s\n", part->label);
    send(c, ok, std::strlen(ok), 0);
    close(c);
    ESP_LOGW(TAG, "OTA complete (%u B) -> %s, rebooting", (unsigned)total, part->label);
    vTaskDelay(pdMS_TO_TICKS(200));
    tud_disconnect();
    vTaskDelay(pdMS_TO_TICKS(150));
    esp_restart();
}

const char* reset_reason_str(esp_reset_reason_t r) {
    switch (r) {
        case ESP_RST_POWERON: return "POWERON";
        case ESP_RST_SW: return "SW";
        case ESP_RST_PANIC: return "PANIC";
        case ESP_RST_INT_WDT: return "INT_WDT";
        case ESP_RST_TASK_WDT: return "TASK_WDT";
        case ESP_RST_WDT: return "WDT";
        case ESP_RST_BROWNOUT: return "BROWNOUT";
        case ESP_RST_USB: return "USB";
        default: return "OTHER";
    }
}

void handle_stats(int c) {
    const esp_partition_t* run = esp_ota_get_running_partition();
    const esp_app_desc_t* app = esp_app_get_description();
    static char eng[256], prof[512], out[1536];
    taskENTER_CRITICAL(&g_stats_mux);
    std::strncpy(eng, g_last_engine_line, sizeof eng - 1), eng[sizeof eng - 1] = '\0';
    std::strncpy(prof, g_last_prof_line, sizeof prof - 1), prof[sizeof prof - 1] = '\0';
    taskEXIT_CRITICAL(&g_stats_mux);
    link8k_status_t ls{};
    link8k_get_status(&g_link, &ls, now_ms());
    std::uint32_t nomem = 0, other = 0, noack = 0, qfull = 0;
    int last = 0;
    link8k_espnow_counters(&nomem, &other, &last, &noack, &qfull);
    auto hwm = [](TaskHandle_t h) -> unsigned { return h ? (unsigned)uxTaskGetStackHighWaterMark(h) : 0u; };
    const char* crash = (g_crash_magic == CRASH_MAGIC) ? g_crash_msg : "none";
    const int m = std::snprintf(
        out, sizeof out,
        "app: %s %s (%s %s) partition=%s rst=%s uptime=%.1fs crash=%s\n"
        "%s\n"
        "heap: internal free %u (lowest %u), largest %u; PSRAM free %u (lowest %u), largest %u; port buffers %u KB (peak %u)\n"
        "stack_hwm: modem=%u net=%u audio=%u stats=%u maint=%u offload=%u\n"
        "link: peer %s rssi %d dBm, sent %" PRIu32 " (failed %" PRIu32 "), rx %" PRIu32 ", lost %" PRIu32
        ", underruns %" PRIu32 ", rep %" PRIu32 ", drop %" PRIu32 ", buf %" PRIu32 " ms\n"
        "link sends: no_tx_buf %" PRIu32 ", other %" PRIu32 " (last %s), no_ack %" PRIu32 ", q_full %" PRIu32 "\n"
        "%s%s",
        app->project_name, app->version, app->date, app->time, run ? run->label : "?",
        reset_reason_str(esp_reset_reason()), esp_timer_get_time() / 1e6, crash, eng,
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
        (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
        (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
        (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),
        (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM),
        (unsigned)((sff::alloc_live().ext + sff::alloc_live().in) / 1024),
        (unsigned)((sff::alloc_live().ext_peak + sff::alloc_live().in_peak) / 1024),
        hwm(g_h_modem), hwm(g_h_net), hwm(g_h_audio), hwm(g_h_stats), hwm(g_h_maint), hwm(g_h_offload),
        ls.peer ? ls.peer_name : "-", ls.has_rssi ? ls.rssi_dbm : 0, ls.sent, ls.send_failed, ls.received,
        ls.lost, ls.underruns, ls.repeated, ls.dropped, ls.buffer_ms,
        nomem, other, last ? esp_err_to_name(last) : "-", noack, qfull,
        prof[0] ? prof : "", prof[0] ? "\n" : "");
    if (m > 0) send(c, out, static_cast<std::size_t>(m < (int)sizeof out ? m : (int)sizeof out - 1), 0);
    // the busiest window and the windows that overran, since the counters were last cleared
    taskENTER_CRITICAL(&g_stats_mux);
    int k = std::snprintf(out, sizeof out, "busiest window %.0f%% (%s); overrun windows %d%s\n", g_max_busy,
                          g_busiest_scfde, g_overrun_log_n, g_overrun_log_n ? " (latest last):" : "");
    for (int i = 0; i < g_overrun_log_n && k < (int)sizeof out - 1; ++i)
        k += std::snprintf(out + k, sizeof out - k, "  %s\n", g_overrun_log[i]);
    taskEXIT_CRITICAL(&g_stats_mux);
    if (g_stall.magic == STALL_MAGIC && k < (int)sizeof out - 1) {
        k += std::snprintf(out + k, sizeof out - k, "last engine stall: uptime %lus, %lu window(s), modem task state %d; core 1 pc/a0:",
                           (unsigned long)g_stall.uptime_s, (unsigned long)g_stall.windows, g_stall.state);
        for (int i = 0; i < STALL_SAMPLES && k < (int)sizeof out - 24; ++i)
            k += std::snprintf(out + k, sizeof out - k, " %08lx/%08lx", (unsigned long)g_stall.pc[i], (unsigned long)g_stall.a0[i]);
        if (k < (int)sizeof out - 1) out[k++] = '\n', out[k] = '\0';
    }
    if (k > 0) send(c, out, static_cast<std::size_t>(k < (int)sizeof out ? k : (int)sizeof out - 1), 0);
}

void maint_task(void*) {
    const int l = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons(MAINT_PORT), a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (l < 0 || bind(l, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(l, 1) != 0) {
        ESP_LOGE(TAG, "maintenance port %u not opened", MAINT_PORT);
        vTaskDelete(nullptr);
    }
    for (;;) {
        const int c = accept(l, nullptr, nullptr);
        if (c < 0) continue;
        timeval tv{5, 0};
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        char buf[64] = {};
        const int n = recv_line(c, buf, sizeof buf);
        if (n > 0 && std::strncmp(buf, "download", 8) == 0) {
            send(c, "rebooting into download mode\n", 29, 0);
            close(c);
            ESP_LOGW(TAG, "maintenance: rebooting into download mode");
            vTaskDelay(pdMS_TO_TICKS(200));
            tud_disconnect();
            CLEAR_PERI_REG_MASK(USB_WRAP_OTG_CONF_REG, USB_WRAP_USB_PAD_ENABLE);
            vTaskDelay(pdMS_TO_TICKS(150));
            CLEAR_PERI_REG_MASK(RTC_CNTL_USB_CONF_REG, RTC_CNTL_SW_HW_USB_PHY_SEL | RTC_CNTL_SW_USB_PHY_SEL |
                                                           RTC_CNTL_USB_RESET_DISABLE | RTC_CNTL_IO_MUX_RESET_DISABLE);
            REG_WRITE(RTC_CNTL_OPTION1_REG, RTC_CNTL_FORCE_DOWNLOAD_BOOT);
            esp_rom_output_tx_wait_idle(0);
            esp_rom_software_reset_system();
        }
        if (n > 0 && std::strncmp(buf, "ota ", 4) == 0) {
            const std::size_t sz = static_cast<std::size_t>(std::strtoull(buf + 4, nullptr, 10));
            handle_ota(c, sz);
            close(c);
            continue;
        }
        if (n > 0 && std::strncmp(buf, "stats", 5) == 0) {
            handle_stats(c);
            close(c);
            continue;
        }
        if (n > 0 && std::strncmp(buf, "knob", 4) == 0) {
            // knob [<name> <value>]: the engine's run-time switches (sff::Knobs); no arguments lists them
            char name[32] = "";
            int val = 0;
            const int got = std::sscanf(buf + 4, " %31s %d", name, &val);
            auto& k = sff::knobs();
            if (got == 2 && std::strcmp(name, "rx_trim_slack") == 0) k.rx_trim_slack.store(val);
            else if (got == 2 && std::strcmp(name, "t1_incremental") == 0) k.t1_incremental.store(val);
            else if (got == 2 && std::strcmp(name, "gf_offload") == 0) k.gf_offload.store(val);
            else if (got == 2 && std::strcmp(name, "scfde_offload") == 0) k.scfde_offload.store(val);
            else if (got == 2 && std::strcmp(name, "t1_offload") == 0) k.t1_offload.store(val);
            else if (got == 2 && std::strcmp(name, "find_offload") == 0) k.find_offload.store(val);
            char reply[256];
            const int rn = std::snprintf(reply, sizeof reply,
                                         "%srx_trim_slack %d, t1_incremental %d, gf_offload %d, scfde_offload %d, t1_offload %d, find_offload %d; offload worker %lu jobs, %.1f s, %lu refused\n",
                                         (got == 2 || got <= 0) ? "" : "unknown knob; ", k.rx_trim_slack.load(),
                                         k.t1_incremental.load(), k.gf_offload.load(), k.scfde_offload.load(),
                                         k.t1_offload.load(), k.find_offload.load(),
                                         (unsigned long)g_offload.jobs.load(), g_offload.busy_us.load() / 1e6,
                                         (unsigned long)g_offload.refused.load());
            send(c, reply, static_cast<std::size_t>(rn), 0);
            close(c);
            continue;
        }
        if (n > 0 && std::strncmp(buf, "clear", 5) == 0) {
            g_clear_stats.store(true);  // the stats task zeroes the counters at its next window
            send(c, "clearing at the next stats window\n", 34, 0);
            close(c);
            continue;
        }
        if (n > 0 && std::strncmp(buf, "panic", 5) == 0) {
            send(c, g_prev_panic_log, std::strlen(g_prev_panic_log), 0);
            close(c);
            continue;
        }
        if (n > 0 && std::strncmp(buf, "noise", 5) == 0) {
            char reply[64];
            const char* arg = buf + 5;
            while (*arg == ' ') ++arg;
            if (std::strncmp(arg, "off", 3) == 0) {
                g_noise_rms.store(0.0f);
                std::snprintf(reply, sizeof reply, "noise off\n");
            } else {
                const float db = std::strtof(arg, nullptr);
                g_noise_rms.store(std::pow(10.0f, db / 20.0f));
                std::snprintf(reply, sizeof reply, "noise %.1f dB (RMS %.3f)\n", db, std::pow(10.0f, db / 20.0f));
            }
            ESP_LOGI(TAG, "maintenance: %s", reply);
            send(c, reply, std::strlen(reply), 0);
            close(c);
            continue;
        }
        static const char help[] = "commands: stats, clear, knob [<name> <value>], panic, ota <bytes>, noise <dB>|off, download\n";
        send(c, help, sizeof help - 1, 0);
        close(c);
    }
}

void stats_task(void*) {
    static char eng[256], t[512];
    static std::uint64_t prev_tot[sff::EngineProf::N] = {};
    std::uint32_t prev_over = 0;
    int stall_windows = 0;
    std::uint64_t prev_idle0 = ulTaskGetIdleRunTimeCounterForCore(0), prev_idle1 = ulTaskGetIdleRunTimeCounterForCore(1);
    std::int64_t prev_t = esp_timer_get_time();
    std::uint64_t prev_worker_us = g_offload.busy_us.load();
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(STATS_S * 1000));
        if (g_clear_stats.exchange(false)) {
            g_rings->rx_overruns.store(0), g_rings->tx_underruns.store(0);
            g_rings->rx_peak_depth.store(0), g_rings->tx_peak_depth.store(0);
            prev_over = 0;
            taskENTER_CRITICAL(&g_stats_mux);
            g_overrun_log_n = 0, g_max_busy = 0.0f, g_busiest_scfde[0] = '\0';
            taskEXIT_CRITICAL(&g_stats_mux);
        }
        const std::uint32_t n = g_steps.exchange(0), worst = g_worst_us.exchange(0), late = g_late.exchange(0);
        const std::uint64_t busy = g_busy_us.exchange(0);
        const std::uint32_t over = g_rings->rx_overruns.load(), win_peak = g_rings->rx_win_peak.exchange(0);
        const float busy_pct = static_cast<float>(busy / (STATS_S * 1e4));
        // each core's idle share of the window (FreeRTOS run-time stats, esp_timer microseconds)
        const std::int64_t t_now = esp_timer_get_time();
        const std::uint64_t idle0 = ulTaskGetIdleRunTimeCounterForCore(0), idle1 = ulTaskGetIdleRunTimeCounterForCore(1);
        const double span_us = static_cast<double>(t_now - prev_t);
        const float idle0_pct = static_cast<float>(100.0 * static_cast<double>(idle0 - prev_idle0) / span_us);
        const float idle1_pct = static_cast<float>(100.0 * static_cast<double>(idle1 - prev_idle1) / span_us);
        prev_idle0 = idle0, prev_idle1 = idle1, prev_t = t_now;
        const std::uint64_t worker_us = g_offload.busy_us.load();
        const float worker_pct = static_cast<float>(100.0 * static_cast<double>(worker_us - prev_worker_us) / span_us);
        prev_worker_us = worker_us;
        if (n == 0) {
            // the engine finished no step this window: where is core 1?
            ++stall_windows;
            StallSnap snap{};
            snap.magic = STALL_MAGIC;
            snap.uptime_s = static_cast<std::uint32_t>(t_now / 1000000);
            snap.windows = static_cast<std::uint32_t>(stall_windows);
            snap.state = static_cast<int>(eTaskGetState(g_h_modem));
            for (int i = 0; i < STALL_SAMPLES; ++i) {
                std::uint32_t pa[2] = {0, 0};
                esp_ipc_isr_call_blocking(stall_sample_isr, pa);
                snap.pc[i] = pa[0], snap.a0[i] = pa[1];
                vTaskDelay(pdMS_TO_TICKS(3));
            }
            g_stall = snap;
            ESP_LOGE(TAG, "engine stalled %d window(s): modem task state %d, core 1 pc 0x%08lx a0 0x%08lx", stall_windows,
                     snap.state, (unsigned long)snap.pc[0], (unsigned long)snap.a0[0]);
            if (stall_windows >= STALL_REBOOT_WINDOWS) {
                std::snprintf(g_crash_msg, sizeof g_crash_msg, "engine stalled %d s: state %d pc 0x%08lx a0 0x%08lx",
                              stall_windows * STATS_S, snap.state, (unsigned long)snap.pc[0], (unsigned long)snap.a0[0]);
                g_crash_magic = CRASH_MAGIC;
                abort();
            }
        } else {
            stall_windows = 0;
        }
        std::snprintf(eng, sizeof eng,
                      "engine steps %" PRIu32 ", busy %.1f%%, longest call %.1f ms; audio ticks late %" PRIu32
                      ", RX overruns %" PRIu32 ", TX underruns %" PRIu32 ", ring peaks RX %" PRIu32 " (window %" PRIu32
                      ") TX %" PRIu32 ", PTT releases %" PRIu32 "; idle core 0 %.0f%% core 1 %.0f%%, worker %.0f%%",
                      n, busy_pct, worst / 1e3, late, over, g_rings->tx_underruns.load(),
                      g_rings->rx_peak_depth.load(), win_peak, g_rings->tx_peak_depth.load(),
                      g_rings->ptt_releases.load(), idle0_pct, idle1_pct, worker_pct);
        {
            // this window's time by engine section, and a log line for a window that overran
            std::uint64_t tot[sff::EngineProf::N];
            taskENTER_CRITICAL(&g_prof_mux);
            std::memcpy(tot, g_prof_totals, sizeof tot);
            taskEXIT_CRITICAL(&g_prof_mux);
            std::uint64_t win[sff::EngineProf::N];
            for (int k = 0; k < sff::EngineProf::N; ++k) win[k] = tot[k] - prev_tot[k], prev_tot[k] = tot[k];
            // the SC-FDE decode's stages this window (sff::prof; core 1 writes it, a torn read only skews one line)
            static sff::Prof prev_sp{};
            const sff::Prof sp = sff::prof;
            auto ms = [](std::uint64_t t) { return t / CPU_HZ * 1e3; };
            char scl[200];
            std::snprintf(scl, sizeof scl,
                          "SC-FDE this window: extract %.0f, FDE %.0f, header %.0f, demap %.0f, LDPC %.0f (%llu layers), "
                          "slip %.0f, LDPC alloc/init %.0f/%.0f ms; worst call: start %.0f, equalize %.0f, LDPC %.0f ms",
                          ms(sp.extract - prev_sp.extract), ms(sp.fde - prev_sp.fde), ms(sp.header - prev_sp.header),
                          ms(sp.demap - prev_sp.demap), ms(sp.ldpc - prev_sp.ldpc),
                          (unsigned long long)(sp.ldpc_layers - prev_sp.ldpc_layers), ms(sp.slip - prev_sp.slip),
                          ms(sp.ldpc_alloc - prev_sp.ldpc_alloc), ms(sp.ldpc_init - prev_sp.ldpc_init),
                          ms(sp.worst_start.total), ms(sp.worst_step_cw.total), ms(sp.worst_step_ldpc.total));
            prev_sp = sp;
            char line[160];
            int m = 0;
            if (over > prev_over) {
                m = std::snprintf(line, sizeof line, "t=%.0fs +%" PRIu32 " overruns, busy %.0f%%, longest %.0f ms:",
                                  esp_timer_get_time() / 1e6, over - prev_over, busy_pct, worst / 1e3);
                for (int pick = 0; pick < 3 && m < (int)sizeof line - 1; ++pick) {  // the window's three largest sections
                    int best = -1;
                    for (int k = 0; k < sff::EngineProf::N; ++k)
                        if (win[k] > 0 && (best < 0 || win[k] > win[best])) best = k;
                    if (best < 0) break;
                    m += std::snprintf(line + m, sizeof line - m, " %s %.0f ms;", sff::EngineProf::name(best),
                                       win[best] / CPU_HZ * 1e3);
                    win[best] = 0;
                }
                ESP_LOGW(TAG, "RX overrun window: %s", line);
                ESP_LOGW(TAG, "%s", scl);
            }
            taskENTER_CRITICAL(&g_stats_mux);
            if (busy_pct > g_max_busy) {
                g_max_busy = busy_pct;
                std::memcpy(g_busiest_scfde, scl, sizeof g_busiest_scfde);
            }
            if (m > 0) {
                if (g_overrun_log_n == OVERRUN_LOG_N) {
                    for (int i = 1; i < OVERRUN_LOG_N; ++i) std::memcpy(g_overrun_log[i - 1], g_overrun_log[i], sizeof line);
                    --g_overrun_log_n;
                }
                std::memcpy(g_overrun_log[g_overrun_log_n++], line, sizeof line);
            }
            taskEXIT_CRITICAL(&g_stats_mux);
            prev_over = over;
        }
        ESP_LOGI(TAG, "%s; internal free %u (lowest %u), largest block %u; PSRAM free %u", eng,
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        {
            // the ESP-NOW link's counters (cumulative since boot): what a receiver loses before the engine sees it
            link8k_status_t ls{};
            link8k_get_status(&g_link, &ls, now_ms());
            ESP_LOGI(TAG, "link: peer %s rssi %d dBm, sent %" PRIu32 " (failed %" PRIu32 "), received %" PRIu32 ", lost %" PRIu32
                     ", late %" PRIu32 ", underruns %" PRIu32 ", repeated %" PRIu32 ", skipped %" PRIu32 ", overruns %" PRIu32
                     ", dropped %" PRIu32 ", buffer %" PRIu32 " ms",
                     ls.peer ? ls.peer_name : "-", ls.has_rssi ? ls.rssi_dbm : 0, ls.sent, ls.send_failed, ls.received,
                     ls.lost, ls.late, ls.underruns, ls.repeated, ls.skipped, ls.overruns, ls.dropped, ls.buffer_ms);
            std::uint32_t nomem = 0, other = 0, noack = 0, qfull = 0;
            int last = 0;
            link8k_espnow_counters(&nomem, &other, &last, &noack, &qfull);
            ESP_LOGI(TAG, "link sends: no TX buffer %" PRIu32 ", other refusals %" PRIu32 " (last %s), not acknowledged %" PRIu32
                     ", TX queue full %" PRIu32, nomem, other, last ? esp_err_to_name(last) : "-", noack, qfull);
        }
        taskENTER_CRITICAL(&g_prof_mux);
        const std::uint64_t ws = g_worst_step;
        const sff::EngineProf wp = g_worst_prof;
        g_worst_step = 0;
        taskEXIT_CRITICAL(&g_prof_mux);
        t[0] = '\0';
        if (ws > 0) {
            int m = std::snprintf(t, sizeof t, "internal-preferring buffers served from PSRAM %u B; slowest step %.1f ms:",
                                  (unsigned)sff::alloc_live().in_missed, ws / CPU_HZ * 1e3);
            std::uint64_t in = 0;
            for (int k = 0; k < sff::EngineProf::N && m < (int)sizeof t - 1; ++k) {
                in += wp.step[k];
                if (wp.step[k] * 1e3 / CPU_HZ >= 0.5)
                    m += std::snprintf(t + m, sizeof t - m, " %s %.1f;", sff::EngineProf::name(k), wp.step[k] / CPU_HZ * 1e3);
            }
            if (m < (int)sizeof t - 1) std::snprintf(t + m, sizeof t - m, " other %.1f", (ws > in ? ws - in : 0) / CPU_HZ * 1e3);
            ESP_LOGI(TAG, "%s", t);
        }
        taskENTER_CRITICAL(&g_stats_mux);
        std::strncpy(g_last_engine_line, eng, sizeof g_last_engine_line - 1);
        g_last_engine_line[sizeof g_last_engine_line - 1] = '\0';
        if (t[0]) {
            std::strncpy(g_last_prof_line, t, sizeof g_last_prof_line - 1);
            g_last_prof_line[sizeof g_last_prof_line - 1] = '\0';
        }
        taskEXIT_CRITICAL(&g_stats_mux);
    }
}

}  // namespace

// A task the station can't run without: stop with the reason rather than run silently without it.
TaskHandle_t start_task(TaskFunction_t fn, const char* name, std::uint32_t stack, UBaseType_t prio, BaseType_t core) {
    TaskHandle_t h = nullptr;
    if (xTaskCreatePinnedToCore(fn, name, stack, nullptr, prio, &h, core) != pdPASS) {
        ESP_LOGE(TAG, "task %s (%u B stack) not created: internal free %u, largest block %u", name, (unsigned)stack,
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        abort();
    }
    return h;
}

// An allocation found no memory: record the request and both heaps in the crash record (kept across the reboot the
// unhandled bad_alloc causes). operator new's handler then steps aside so the retry throws as before.
void record_out_of_memory(std::size_t bytes) {
    std::snprintf(g_crash_msg, sizeof g_crash_msg,
                  "out of memory on core %d (%u B): internal free %u largest %u; PSRAM free %u largest %u",
                  (int)esp_cpu_get_core_id(), (unsigned)bytes, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    g_crash_magic = CRASH_MAGIC;
}
void on_out_of_memory() {
    record_out_of_memory(0);  // operator new doesn't say how much it asked for
    std::set_new_handler(nullptr);
}

extern "C" void app_main() {
    std::set_new_handler(on_out_of_memory);
    sff::ext_oom_hook = record_out_of_memory;
    std::snprintf(g_prev_panic_log, sizeof g_prev_panic_log, "no panic captured\n");
    if (esp_reset_reason() == ESP_RST_POWERON) {
        g_crash_magic = 0;
        g_panic_snap.magic = 0;
        g_stall.magic = 0;
    } else if (g_panic_snap.magic == PANIC_SNAP_MAGIC) {
        int m = std::snprintf(g_prev_panic_log, sizeof g_prev_panic_log,
                              "core=%d exc=%d reason=%s desc=%s\npc=0x%08lx exccause=%lu excvaddr=0x%08lx a0=0x%08lx sp=0x%08lx\nbacktrace:",
                              g_panic_snap.core, g_panic_snap.exc, g_panic_snap.reason, g_panic_snap.desc,
                              (unsigned long)g_panic_snap.pc, (unsigned long)g_panic_snap.exccause,
                              (unsigned long)g_panic_snap.excvaddr, (unsigned long)g_panic_snap.a0,
                              (unsigned long)g_panic_snap.sp);
        for (int i = 0; i < g_panic_snap.bt_n && i < 12 && m > 0 && m < (int)sizeof g_prev_panic_log - 14; ++i) {
            m += std::snprintf(g_prev_panic_log + m, sizeof g_prev_panic_log - (std::size_t)m,
                               " 0x%08lx", (unsigned long)g_panic_snap.bt_pc[i]);
        }
        if (m > 0 && m < (int)sizeof g_prev_panic_log - 2) {
            g_prev_panic_log[m++] = '\n';
            g_prev_panic_log[m] = '\0';
        }
        g_panic_snap.magic = 0;
    }
    ESP_LOGI(TAG, "start: internal free %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    // The big internal blocks first, before USB and Wi-Fi split internal RAM up: TX conditioning's FFT work buffer
    // (64 KB; taken later it fell to PSRAM and a 0.5 s chunk took 525-600 ms to condition, longer than it airs,
    // 2026-11-28; the engine's chunks are 4000 samples with 512 of overlap each side, proto/enginef.cpp step 2), then
    // the engine task's 64 KB stack (after Wi-Fi it no longer fitted, and the task was silently missing).
    sff::tx_reserve(TX_COND_SAMPLES);
    void* rings_mem = heap_caps_malloc(sizeof(solo::esp32::AudioRings), MALLOC_CAP_SPIRAM);
    g_rings = new (rings_mem) solo::esp32::AudioRings();
    {
        // its stack in PSRAM (internal RAM is the scarce one; the worker never touches flash). 24 KB: the search
        // stages it runs keep arrays on the stack (4 KB overflowed; the modem task, which ran them before, has 28 KB)
        TaskHandle_t h = nullptr;
        if (xTaskCreatePinnedToCoreWithCaps(CoreOffloadWorker::run, "offload", 24 * 1024, nullptr, 1, &h, 0,
                                            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS)
            ESP_LOGE(TAG, "offload worker not started: decodes stay on the engine's core");
        g_offload.attach(h);
        g_h_offload = h;
        if (h) sff::set_offload_worker(&g_offload);
    }
    g_h_modem = start_task(modem_task, "modem", 28 * 1024, 20, 1);
    ESP_LOGI(TAG, "after TX reserve and the engine task: internal free %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    ESP_ERROR_CHECK(host_net_ncm_start(0));  // also the netif layer and the default event loop, which Wi-Fi needs
    ESP_LOGI(TAG, "after NCM: internal free %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    std::uint8_t mac[6] = {};
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    static char name[16];
    std::snprintf(name, sizeof name, "solo-%02x%02x", mac[4], mac[5]);
    const esp_err_t now_err = link8k_espnow_start(&g_link, name, ESPNOW_CHANNEL);
    if (now_err != ESP_OK) ESP_LOGE(TAG, "link8k: %s", esp_err_to_name(now_err));
    // link8k starts disabled: carry audio, with its default jitter buffer, between stations on the same frequency
    link8k_configure(&g_link, true, LINK8K_BUFFER_DEFAULT_MS, true);
    ESP_LOGI(TAG, "after ESP-NOW: internal free %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    if (solo_led_start(SOLO_LED_DEFAULT_GPIO) != ESP_OK) ESP_LOGW(TAG, "status LED not started");
    g_h_net = start_task(net_task, "host_net", 8 * 1024, 5, 0);
    g_h_audio = start_task(audio_task, "audio", 4 * 1024, 22, 0);
    g_h_stats = start_task(stats_task, "stats", 5 * 1024, 2, 0);
    g_h_maint = start_task(maint_task, "maint", 5 * 1024, 3, 0);
    // USB-NCM, ESP-NOW, and maintenance TCP are up: confirm this OTA slot so rollback won't revert it.
    esp_ota_mark_app_valid_cancel_rollback();
}
