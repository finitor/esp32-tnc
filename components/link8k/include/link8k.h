/*
 * link8k: 8 kHz half-duplex audio link between two Solo ESP32-S3 modems over ESP-NOW.
 *
 * Portable C11 with no ESP-IDF dependencies so it can be unit-tested on a desktop host.
 * Both ends run Solo at 8 kHz natively, so 10 ms ticks (80 int16 samples = 160 bytes)
 * travel directly in a single 250-byte ESP-NOW frame with zero resampling.
 *
 * Threading model:
 *   - Core 1 (modem 10 ms tick): link8k_tx(), link8k_rx()
 *   - Core 0 (Wi-Fi/ESP-NOW callbacks): link8k_receive(), link8k_send_failed()
 *   - Core 0 (periodic 10-50 ms timer): link8k_tick()
 *   - Any core: link8k_configure(), link8k_set_radio(), link8k_get_status()
 */
#ifndef SOLO_LINK8K_H
#define SOLO_LINK8K_H

/* The struct is shared by C (link8k.c) and C++ (modem_loop.hpp): GCC's C++ has no _Atomic, so C++ sees std::atomic,
 * which has the same size and layout for these lock-free types (GCC and Clang). */
#ifdef __cplusplus
#include <atomic>
#define LINK8K_ATOMIC(T) std::atomic<T>
#else
#include <stdatomic.h>
#define LINK8K_ATOMIC(T) _Atomic T
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINK8K_FS_HZ 8000u
#define LINK8K_FRAME_SAMPLES 80u /* 10 ms @ 8 kHz */
#define LINK8K_ADDR_LEN 6u
#define LINK8K_NAME_MAX 16u
#define LINK8K_MAX_PACKET 250u /* ESP-NOW v1 max payload */

#define LINK8K_BUFFER_MIN_MS 10u
#define LINK8K_BUFFER_MAX_MS 200u
#define LINK8K_BUFFER_DEFAULT_MS 40u /* 4 packets; Wi-Fi radio dedicated to ESP-NOW */
#define LINK8K_TAIL_MS 50u           /* 5 frames of tail after PTT drops */
#define LINK8K_HELLO_MS 250u
#define LINK8K_PEER_TIMEOUT_MS 3000u
#define LINK8K_STALL_MS 100u
#define LINK8K_STEER_MS 50u
/* Steer only when the buffer's average is this far from the target, in samples (100 ms). At +/-10 ms packet-arrival
 * jitter alone kept it steering: 211 samples dropped one at a time across a 24 s broadcast, two-thirds of an fsk16r25
 * symbol, and the receiver lost the data it had locked to (boards A and B, 2026-11-29). Two crystals' real drift is
 * about 12 samples over such a burst. */
#define LINK8K_STEER_DEADBAND 800u
#define LINK8K_CONCEAL_MAX 10u

#define LINK8K_FIFO_SAMPLES 2048u /* power of two: 256 ms @ 8 kHz = 4 KB */
#define LINK8K_FIFO_MASK (LINK8K_FIFO_SAMPLES - 1u)

#define LINK8K_PKT_HELLO 1u
#define LINK8K_PKT_AUDIO 2u

#define LINK8K_FLAG_KEYED 0x01u
#define LINK8K_FLAG_LAST  0x02u

typedef struct __attribute__((packed)) {
    uint8_t type;       /* LINK8K_PKT_HELLO */
    uint8_t flags;      /* LINK8K_FLAG_KEYED */
    uint16_t reserved;
    uint32_t rx_hz;
    uint32_t tx_hz;
    char name[LINK8K_NAME_MAX];
} link8k_hello_pkt_t;

typedef struct __attribute__((packed)) {
    uint8_t type;       /* LINK8K_PKT_AUDIO */
    uint8_t flags;      /* LINK8K_FLAG_KEYED | LINK8K_FLAG_LAST */
    uint16_t seq;       /* monotonic per-TX sequence number */
    uint32_t freq_hz;   /* sender tx_hz */
    uint32_t clock_ms;  /* sender uptime ms */
    uint8_t n_samples;  /* <= LINK8K_FRAME_SAMPLES (80) */
    uint8_t reserved;
    int16_t pcm[LINK8K_FRAME_SAMPLES];
} link8k_audio_pkt_t;

_Static_assert(sizeof(link8k_hello_pkt_t) <= LINK8K_MAX_PACKET, "hello packet must fit ESP-NOW");
_Static_assert(sizeof(link8k_audio_pkt_t) <= LINK8K_MAX_PACKET, "audio packet must fit ESP-NOW");

/* Transport send callback: dst == NULL means broadcast (FF:FF:FF:FF:FF:FF). */
typedef bool (*link8k_send_fn)(void *ctx, const uint8_t *dst, const uint8_t *data, size_t len);

typedef enum {
    LINK8K_OFF = 0,
    LINK8K_NO_PEER,
    LINK8K_IDLE,
    LINK8K_SENDING,
    LINK8K_RECEIVING,
    LINK8K_OFF_FREQUENCY,
} link8k_state_t;

typedef struct {
    link8k_state_t state;
    bool peer;
    char peer_name[LINK8K_NAME_MAX + 1];
    uint32_t peer_rx_hz, peer_tx_hz;
    bool peer_keyed;
    bool has_rssi;
    int rssi_dbm;
    uint32_t buffer_ms;
    uint32_t target_ms;
    uint32_t sent, send_failed, received, lost, late, off_frequency, underruns, skipped, overruns, dropped, repeated;
} link8k_status_t;

typedef struct {
    link8k_send_fn send;
    void *ctx;
    char name[LINK8K_NAME_MAX];

    /* Configuration & radio state (any core) */
    LINK8K_ATOMIC(bool) enabled;
    LINK8K_ATOMIC(bool) match;
    LINK8K_ATOMIC(uint32_t) target_samples;
    LINK8K_ATOMIC(uint32_t) rx_hz, tx_hz;

    /* Discovered peer (written by Core 0 recv/tick; peer_gen odd while updating) */
    LINK8K_ATOMIC(uint32_t) peer_gen;
    uint8_t peer_addr[LINK8K_ADDR_LEN];
    char peer_name[LINK8K_NAME_MAX + 1];
    LINK8K_ATOMIC(bool) have_peer;
    LINK8K_ATOMIC(uint32_t) peer_heard_ms;
    LINK8K_ATOMIC(uint32_t) peer_rx_hz, peer_tx_hz;
    LINK8K_ATOMIC(bool) peer_keyed;
    LINK8K_ATOMIC(bool) has_rssi;
    LINK8K_ATOMIC(int32_t) rssi_dbm;

    /* Lock-free SPSC RX jitter ring (Core 0 writes head, Core 1 reads tail) */
    int16_t rx_fifo[LINK8K_FIFO_SAMPLES];
    LINK8K_ATOMIC(uint32_t) rx_head;
    LINK8K_ATOMIC(uint32_t) rx_tail;
    LINK8K_ATOMIC(bool) rx_ended;
    LINK8K_ATOMIC(uint32_t) off_freq_ms;
    LINK8K_ATOMIC(bool) off_freq_seen;
    LINK8K_ATOMIC(uint32_t) rx_last_pkt_ms;

    /* Core 0 RX sequencing state */
    bool have_expected;
    bool after_end;
    uint16_t expected_seq;

    /* Core 1 RX playback / clock-steering state */
    bool primed;
    bool draining;
    int32_t level_avg_q8;
    uint32_t steer_wait; /* 8 kHz samples until next +/-1 sample steer */
    int16_t last_sample;
    LINK8K_ATOMIC(bool) st_receiving;

    /* Core 1 TX state */
    bool tx_active;
    uint32_t tx_tail_left; /* 8 kHz samples remaining in tail */
    uint16_t tx_seq;
    LINK8K_ATOMIC(bool) st_sending;

    /* Core 0 periodic hello state */
    uint32_t last_hello_ms;
    bool hello_sent;

    /* Counters */
    LINK8K_ATOMIC(uint32_t) n_sent, n_send_failed, n_received, n_lost, n_late;
    LINK8K_ATOMIC(uint32_t) n_off_frequency, n_underruns, n_skipped, n_overruns;
    LINK8K_ATOMIC(uint32_t) n_dropped, n_repeated;
} link8k_t;

void link8k_init(link8k_t *l, const char *name, link8k_send_fn send, void *ctx);
void link8k_configure(link8k_t *l, bool enabled, uint32_t buffer_ms, bool match_freq);
void link8k_set_radio(link8k_t *l, uint32_t rx_hz, uint32_t tx_hz);

/* Core 1 (10 ms tick): send up to LINK8K_FRAME_SAMPLES (80) samples at 8 kHz while keyed (+ tail). */
void link8k_tx(link8k_t *l, const int16_t *pcm, size_t n, bool keyed, uint32_t now_ms);

/* Core 1 (10 ms tick): read n samples (80) at 8 kHz. Returns true if peer audio was written;
 * fills out with zeros and returns false when idle, unprimed, or muted by local_keyed. */
bool link8k_rx(link8k_t *l, int16_t *out, size_t n, bool local_keyed, uint32_t now_ms);

/* Core 0: ingest a received ESP-NOW packet. */
void link8k_receive(link8k_t *l, const uint8_t *src_addr, const uint8_t *data, size_t len, int rssi_dbm, uint32_t now_ms);

/* Core 0: record MAC-layer send failure. */
void link8k_send_failed(link8k_t *l);

/* Core 0: periodic maintenance (HELLO announcements and peer timeout). */
void link8k_tick(link8k_t *l, uint32_t now_ms);

/* Any core: snapshot link status and counters. */
void link8k_get_status(link8k_t *l, link8k_status_t *st, uint32_t now_ms);

#ifdef __cplusplus
}
#endif

#endif /* SOLO_LINK8K_H */
