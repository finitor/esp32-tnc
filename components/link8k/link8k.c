#include "link8k.h"

#include <string.h>

static inline uint32_t fifo_count(const link8k_t *l) {
    uint32_t h = atomic_load_explicit(&l->rx_head, memory_order_acquire);
    uint32_t t = atomic_load_explicit(&l->rx_tail, memory_order_acquire);
    return h - t;
}

static uint32_t fifo_push(link8k_t *l, const int16_t *src, uint32_t n) {
    uint32_t h = atomic_load_explicit(&l->rx_head, memory_order_relaxed);
    uint32_t t = atomic_load_explicit(&l->rx_tail, memory_order_acquire);
    uint32_t avail = LINK8K_FIFO_SAMPLES - (h - t);
    uint32_t take = n <= avail ? n : avail;
    if (take < n) atomic_fetch_add_explicit(&l->n_overruns, n - take, memory_order_relaxed);
    for (uint32_t i = 0; i < take; ++i) {
        l->rx_fifo[(h + i) & LINK8K_FIFO_MASK] = src ? src[i] : 0;
    }
    atomic_store_explicit(&l->rx_head, h + take, memory_order_release);
    return take;
}

static uint32_t fifo_pop(link8k_t *l, int16_t *dst, uint32_t n) {
    uint32_t h = atomic_load_explicit(&l->rx_head, memory_order_acquire);
    uint32_t t = atomic_load_explicit(&l->rx_tail, memory_order_relaxed);
    uint32_t avail = h - t;
    uint32_t take = n <= avail ? n : avail;
    if (dst) {
        for (uint32_t i = 0; i < take; ++i) {
            dst[i] = l->rx_fifo[(t + i) & LINK8K_FIFO_MASK];
        }
    }
    atomic_store_explicit(&l->rx_tail, t + take, memory_order_release);
    return take;
}

static void fifo_clear_consumer(link8k_t *l) {
    uint32_t h = atomic_load_explicit(&l->rx_head, memory_order_acquire);
    atomic_store_explicit(&l->rx_tail, h, memory_order_release);
}

static void set_peer(link8k_t *l, const uint8_t *addr, const char *name, uint32_t rx_hz, uint32_t tx_hz,
                     bool keyed, int rssi_dbm, uint32_t now_ms) {
    uint32_t g = atomic_load_explicit(&l->peer_gen, memory_order_relaxed);
    atomic_store_explicit(&l->peer_gen, g + 1u, memory_order_release);
    memcpy(l->peer_addr, addr, LINK8K_ADDR_LEN);
    if (name) {
        memcpy(l->peer_name, name, LINK8K_NAME_MAX);
        l->peer_name[LINK8K_NAME_MAX] = '\0';
    }
    atomic_store_explicit(&l->peer_rx_hz, rx_hz, memory_order_relaxed);
    atomic_store_explicit(&l->peer_tx_hz, tx_hz, memory_order_relaxed);
    atomic_store_explicit(&l->peer_keyed, keyed, memory_order_relaxed);
    atomic_store_explicit(&l->rssi_dbm, rssi_dbm, memory_order_relaxed);
    atomic_store_explicit(&l->has_rssi, true, memory_order_relaxed);
    atomic_store_explicit(&l->peer_heard_ms, now_ms, memory_order_relaxed);
    atomic_store_explicit(&l->have_peer, true, memory_order_release);
    atomic_store_explicit(&l->peer_gen, g + 2u, memory_order_release);
}

static bool get_peer_addr(const link8k_t *l, uint8_t out[LINK8K_ADDR_LEN]) {
    for (int tries = 0; tries < 4; ++tries) {
        uint32_t g1 = atomic_load_explicit(&l->peer_gen, memory_order_acquire);
        if (g1 & 1u) continue;
        if (!atomic_load_explicit(&l->have_peer, memory_order_acquire)) return false;
        memcpy(out, l->peer_addr, LINK8K_ADDR_LEN);
        uint32_t g2 = atomic_load_explicit(&l->peer_gen, memory_order_acquire);
        if (g1 == g2) return true;
    }
    return false;
}

void link8k_init(link8k_t *l, const char *name, link8k_send_fn send, void *ctx) {
    memset(l, 0, sizeof(*l));
    l->send = send;
    l->ctx = ctx;
    if (name) {
        size_t len = strlen(name);
        if (len > LINK8K_NAME_MAX) len = LINK8K_NAME_MAX;
        memcpy(l->name, name, len);
    }
    atomic_store(&l->enabled, false);
    atomic_store(&l->match, true);
    atomic_store(&l->target_samples, (LINK8K_BUFFER_DEFAULT_MS * LINK8K_FS_HZ) / 1000u);
    atomic_store(&l->rx_hz, 7074000u);
    atomic_store(&l->tx_hz, 7074000u);
}

void link8k_configure(link8k_t *l, bool enabled, uint32_t buffer_ms, bool match_freq) {
    if (buffer_ms < LINK8K_BUFFER_MIN_MS) buffer_ms = LINK8K_BUFFER_MIN_MS;
    if (buffer_ms > LINK8K_BUFFER_MAX_MS) buffer_ms = LINK8K_BUFFER_MAX_MS;
    atomic_store(&l->target_samples, (buffer_ms * LINK8K_FS_HZ) / 1000u);
    atomic_store(&l->match, match_freq);
    bool was = atomic_exchange(&l->enabled, enabled);
    if (was && !enabled) {
        atomic_store(&l->have_peer, false);
        atomic_store(&l->st_sending, false);
        atomic_store(&l->st_receiving, false);
    }
}

void link8k_set_radio(link8k_t *l, uint32_t rx_hz, uint32_t tx_hz) {
    atomic_store_explicit(&l->rx_hz, rx_hz, memory_order_relaxed);
    atomic_store_explicit(&l->tx_hz, tx_hz, memory_order_relaxed);
}

static void send_audio_frame(link8k_t *l, const int16_t *pcm, size_t n, bool keyed, bool last, uint32_t now_ms) {
    if (!l->send) return;
    uint8_t peer[LINK8K_ADDR_LEN];
    if (!get_peer_addr(l, peer)) return;
    if (n > LINK8K_FRAME_SAMPLES) n = LINK8K_FRAME_SAMPLES;

    link8k_audio_pkt_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.type = LINK8K_PKT_AUDIO;
    pkt.flags = (keyed ? LINK8K_FLAG_KEYED : 0u) | (last ? LINK8K_FLAG_LAST : 0u);
    pkt.seq = l->tx_seq++;
    pkt.freq_hz = atomic_load_explicit(&l->tx_hz, memory_order_relaxed);
    pkt.clock_ms = now_ms;
    pkt.n_samples = (uint8_t)n;
    if (pcm && n > 0) {
        memcpy(pkt.pcm, pcm, n * sizeof(int16_t));
    }
    const size_t wire_len = offsetof(link8k_audio_pkt_t, pcm) + n * sizeof(int16_t);
    if (l->send(l->ctx, peer, (const uint8_t *)&pkt, wire_len)) {
        atomic_fetch_add_explicit(&l->n_sent, 1u, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&l->n_send_failed, 1u, memory_order_relaxed);
    }
}

void link8k_tx(link8k_t *l, const int16_t *pcm, size_t n, bool keyed, uint32_t now_ms) {
    if (!atomic_load_explicit(&l->enabled, memory_order_acquire)) {
        l->tx_active = false;
        l->tx_tail_left = 0;
        atomic_store_explicit(&l->st_sending, false, memory_order_relaxed);
        return;
    }
    const uint32_t tail_samples = (LINK8K_TAIL_MS * LINK8K_FS_HZ) / 1000u;
    if (keyed) {
        if (!l->tx_active) {
            l->tx_active = true;
            l->tx_seq = 0;
        }
        l->tx_tail_left = tail_samples;
        atomic_store_explicit(&l->st_sending, true, memory_order_relaxed);
        send_audio_frame(l, pcm, n, true, false, now_ms);
        return;
    }
    if (l->tx_active) {
        if (l->tx_tail_left > n) {
            l->tx_tail_left -= (uint32_t)n;
            send_audio_frame(l, pcm, n, false, false, now_ms);
        } else {
            send_audio_frame(l, pcm, n, false, true, now_ms);
            l->tx_active = false;
            l->tx_tail_left = 0;
            atomic_store_explicit(&l->st_sending, false, memory_order_relaxed);
        }
    }
}

bool link8k_rx(link8k_t *l, int16_t *out, size_t n, bool local_keyed, uint32_t now_ms) {
    if (!out || n == 0) return false;
    if (!atomic_load_explicit(&l->enabled, memory_order_acquire) || local_keyed) {
        /* Half-duplex mute while transmitting: discard any arriving peer audio. */
        if (local_keyed) fifo_clear_consumer(l);
        l->primed = false;
        l->draining = false;
        atomic_store_explicit(&l->st_receiving, false, memory_order_relaxed);
        memset(out, 0, n * sizeof(int16_t));
        return false;
    }

    const uint32_t target = atomic_load_explicit(&l->target_samples, memory_order_relaxed);
    uint32_t fill = fifo_count(l);
    const bool ended = atomic_load_explicit(&l->rx_ended, memory_order_acquire);

    if (!l->primed) {
        const uint32_t last_ms = atomic_load_explicit(&l->rx_last_pkt_ms, memory_order_relaxed);
        const bool stalled = (fill > 0) && ((uint32_t)(now_ms - last_ms) >= LINK8K_STALL_MS);
        if (fill < target && !ended && !stalled) {
            atomic_store_explicit(&l->st_receiving, false, memory_order_relaxed);
            memset(out, 0, n * sizeof(int16_t));
            return false;
        }
        l->primed = true;
        l->draining = ended || stalled;
        l->level_avg_q8 = (int32_t)(fill << 8);
        l->steer_wait = 0;
    }

    if (ended) l->draining = true;

    /* Gentle clock-drift steering (+/-1 sample every LINK8K_STEER_MS) when not draining. */
    int steer = 0;
    if (!l->draining) {
        l->level_avg_q8 += (((int32_t)(fill << 8)) - l->level_avg_q8) >> 4;
        const int32_t err = (l->level_avg_q8 >> 8) - (int32_t)target;
        const int32_t deadband = (int32_t)LINK8K_STEER_DEADBAND;
        if (l->steer_wait > n) {
            l->steer_wait -= (uint32_t)n;
        } else {
            l->steer_wait = 0;
            if (err > deadband && fill > n) {
                steer = +1; /* FIFO too full: drop 1 sample */
                l->steer_wait = (LINK8K_STEER_MS * LINK8K_FS_HZ) / 1000u;
                atomic_fetch_add_explicit(&l->n_dropped, 1u, memory_order_relaxed);
            } else if (err < -deadband) {
                steer = -1; /* FIFO too empty: repeat 1 sample */
                l->steer_wait = (LINK8K_STEER_MS * LINK8K_FS_HZ) / 1000u;
                atomic_fetch_add_explicit(&l->n_repeated, 1u, memory_order_relaxed);
            }
        }
    }

    size_t want = n;
    if (steer == +1) {
        int16_t dummy = 0;
        (void)fifo_pop(l, &dummy, 1u);
    } else if (steer == -1 && want > 0) {
        out[0] = l->last_sample;
        ++out;
        --want;
    }

    uint32_t got = fifo_pop(l, out, (uint32_t)want);
    if (got > 0) l->last_sample = out[got - 1];
    if (got < want) {
        memset(out + got, 0, (want - got) * sizeof(int16_t));
        if (l->draining) {
            l->primed = false;
            l->draining = false;
            atomic_store_explicit(&l->rx_ended, false, memory_order_release);
            atomic_store_explicit(&l->st_receiving, false, memory_order_relaxed);
            return got > 0;
        }
        atomic_fetch_add_explicit(&l->n_underruns, 1u, memory_order_relaxed);
    }

    if (l->draining && fifo_count(l) == 0) {
        l->primed = false;
        l->draining = false;
        atomic_store_explicit(&l->rx_ended, false, memory_order_release);
    }
    atomic_store_explicit(&l->st_receiving, l->primed, memory_order_relaxed);
    return true;
}

void link8k_receive(link8k_t *l, const uint8_t *src_addr, const uint8_t *data, size_t len, int rssi_dbm, uint32_t now_ms) {
    if (!atomic_load_explicit(&l->enabled, memory_order_acquire) || !src_addr || !data || len < 2u) return;

    const uint8_t type = data[0];
    if (type == LINK8K_PKT_HELLO) {
        if (len < sizeof(link8k_hello_pkt_t)) return;
        link8k_hello_pkt_t h;
        memcpy(&h, data, sizeof(h));
        uint8_t cur[LINK8K_ADDR_LEN];
        if (get_peer_addr(l, cur) && memcmp(cur, src_addr, LINK8K_ADDR_LEN) != 0) {
            return; /* stay locked to current peer until it times out */
        }
        set_peer(l, src_addr, h.name, h.rx_hz, h.tx_hz, (h.flags & LINK8K_FLAG_KEYED) != 0, rssi_dbm, now_ms);
        return;
    }

    if (type != LINK8K_PKT_AUDIO) return;
    const size_t hdr_len = offsetof(link8k_audio_pkt_t, pcm);
    if (len < hdr_len) return;
    link8k_audio_pkt_t pkt;
    memcpy(&pkt, data, hdr_len);
    if (pkt.n_samples == 0 || pkt.n_samples > LINK8K_FRAME_SAMPLES) return;
    if (len < hdr_len + (size_t)pkt.n_samples * sizeof(int16_t)) return;
    memcpy(pkt.pcm, data + hdr_len, (size_t)pkt.n_samples * sizeof(int16_t));

    /* Accept audio from our peer (or bind to first sender if none yet). */
    uint8_t cur[LINK8K_ADDR_LEN];
    if (get_peer_addr(l, cur)) {
        if (memcmp(cur, src_addr, LINK8K_ADDR_LEN) != 0) return;
        atomic_store_explicit(&l->peer_heard_ms, now_ms, memory_order_relaxed);
        atomic_store_explicit(&l->rssi_dbm, rssi_dbm, memory_order_relaxed);
        atomic_store_explicit(&l->has_rssi, true, memory_order_relaxed);
        atomic_store_explicit(&l->peer_tx_hz, pkt.freq_hz, memory_order_relaxed);
        atomic_store_explicit(&l->peer_keyed, (pkt.flags & LINK8K_FLAG_KEYED) != 0, memory_order_relaxed);
    } else {
        set_peer(l, src_addr, NULL, pkt.freq_hz, pkt.freq_hz, (pkt.flags & LINK8K_FLAG_KEYED) != 0, rssi_dbm, now_ms);
    }

    /* Frequency matching gate. */
    if (atomic_load_explicit(&l->match, memory_order_relaxed)) {
        const uint32_t rx_hz = atomic_load_explicit(&l->rx_hz, memory_order_relaxed);
        if (pkt.freq_hz != rx_hz) {
            atomic_fetch_add_explicit(&l->n_off_frequency, 1u, memory_order_relaxed);
            atomic_store_explicit(&l->off_freq_ms, now_ms, memory_order_relaxed);
            atomic_store_explicit(&l->off_freq_seen, true, memory_order_relaxed);
            return;
        }
    }

    atomic_fetch_add_explicit(&l->n_received, 1u, memory_order_relaxed);
    atomic_store_explicit(&l->rx_last_pkt_ms, now_ms, memory_order_relaxed);

    /* Sequence tracking & packet-loss concealment (insert zeros so symbol timing never slips). */
    if (!l->have_expected || l->after_end) {
        l->have_expected = true;
        l->after_end = false;
        l->expected_seq = pkt.seq;
        atomic_store_explicit(&l->rx_ended, false, memory_order_release);
    } else {
        const int16_t delta = (int16_t)(pkt.seq - l->expected_seq);
        if (delta < 0) {
            atomic_fetch_add_explicit(&l->n_late, 1u, memory_order_relaxed);
            return; /* duplicate or late packet */
        }
        if (delta > 0) {
            uint32_t gap = (uint32_t)delta;
            atomic_fetch_add_explicit(&l->n_lost, gap, memory_order_relaxed);
            if (gap <= LINK8K_CONCEAL_MAX) {
                for (uint32_t g = 0; g < gap; ++g) {
                    fifo_push(l, NULL, LINK8K_FRAME_SAMPLES);
                }
            }
            /* Larger gap: treat as fresh burst start without flooding the FIFO. */
        }
    }

    fifo_push(l, pkt.pcm, pkt.n_samples);
    l->expected_seq = (uint16_t)(pkt.seq + 1u);
    if (pkt.flags & LINK8K_FLAG_LAST) {
        l->after_end = true;
        atomic_store_explicit(&l->rx_ended, true, memory_order_release);
    }
}

void link8k_send_failed(link8k_t *l) {
    atomic_fetch_add_explicit(&l->n_send_failed, 1u, memory_order_relaxed);
}

void link8k_tick(link8k_t *l, uint32_t now_ms) {
    if (!atomic_load_explicit(&l->enabled, memory_order_acquire)) return;

    if (atomic_load_explicit(&l->have_peer, memory_order_acquire)) {
        const uint32_t heard = atomic_load_explicit(&l->peer_heard_ms, memory_order_relaxed);
        if ((uint32_t)(now_ms - heard) >= LINK8K_PEER_TIMEOUT_MS) {
            atomic_store_explicit(&l->have_peer, false, memory_order_release);
            l->have_expected = false;
        }
    }

    if (!l->hello_sent || (uint32_t)(now_ms - l->last_hello_ms) >= LINK8K_HELLO_MS) {
        l->hello_sent = true;
        l->last_hello_ms = now_ms;
        if (l->send) {
            link8k_hello_pkt_t h;
            memset(&h, 0, sizeof(h));
            h.type = LINK8K_PKT_HELLO;
            h.flags = atomic_load_explicit(&l->st_sending, memory_order_relaxed) ? LINK8K_FLAG_KEYED : 0u;
            h.rx_hz = atomic_load_explicit(&l->rx_hz, memory_order_relaxed);
            h.tx_hz = atomic_load_explicit(&l->tx_hz, memory_order_relaxed);
            memcpy(h.name, l->name, LINK8K_NAME_MAX);
            (void)l->send(l->ctx, NULL, (const uint8_t *)&h, sizeof(h));
        }
    }
}

void link8k_get_status(link8k_t *l, link8k_status_t *st, uint32_t now_ms) {
    memset(st, 0, sizeof(*st));
    const bool en = atomic_load_explicit(&l->enabled, memory_order_acquire);
    st->peer = atomic_load_explicit(&l->have_peer, memory_order_acquire);
    if (st->peer) {
        memcpy(st->peer_name, l->peer_name, LINK8K_NAME_MAX + 1);
        st->peer_rx_hz = atomic_load_explicit(&l->peer_rx_hz, memory_order_relaxed);
        st->peer_tx_hz = atomic_load_explicit(&l->peer_tx_hz, memory_order_relaxed);
        st->peer_keyed = atomic_load_explicit(&l->peer_keyed, memory_order_relaxed);
        st->has_rssi = atomic_load_explicit(&l->has_rssi, memory_order_relaxed);
        st->rssi_dbm = atomic_load_explicit(&l->rssi_dbm, memory_order_relaxed);
    }
    st->buffer_ms = (fifo_count(l) * 1000u) / LINK8K_FS_HZ;
    st->target_ms = (atomic_load_explicit(&l->target_samples, memory_order_relaxed) * 1000u) / LINK8K_FS_HZ;
    st->sent = atomic_load_explicit(&l->n_sent, memory_order_relaxed);
    st->send_failed = atomic_load_explicit(&l->n_send_failed, memory_order_relaxed);
    st->received = atomic_load_explicit(&l->n_received, memory_order_relaxed);
    st->lost = atomic_load_explicit(&l->n_lost, memory_order_relaxed);
    st->late = atomic_load_explicit(&l->n_late, memory_order_relaxed);
    st->off_frequency = atomic_load_explicit(&l->n_off_frequency, memory_order_relaxed);
    st->underruns = atomic_load_explicit(&l->n_underruns, memory_order_relaxed);
    st->skipped = atomic_load_explicit(&l->n_skipped, memory_order_relaxed);
    st->overruns = atomic_load_explicit(&l->n_overruns, memory_order_relaxed);
    st->dropped = atomic_load_explicit(&l->n_dropped, memory_order_relaxed);
    st->repeated = atomic_load_explicit(&l->n_repeated, memory_order_relaxed);

    if (!en) {
        st->state = LINK8K_OFF;
    } else if (!st->peer) {
        st->state = LINK8K_NO_PEER;
    } else if (atomic_load_explicit(&l->st_sending, memory_order_relaxed)) {
        st->state = LINK8K_SENDING;
    } else if (atomic_load_explicit(&l->st_receiving, memory_order_relaxed)) {
        st->state = LINK8K_RECEIVING;
    } else if (atomic_load_explicit(&l->off_freq_seen, memory_order_relaxed) &&
               (uint32_t)(now_ms - atomic_load_explicit(&l->off_freq_ms, memory_order_relaxed)) < 500u) {
        st->state = LINK8K_OFF_FREQUENCY;
    } else {
        st->state = LINK8K_IDLE;
    }
}
