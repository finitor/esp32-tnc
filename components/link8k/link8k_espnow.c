/*
 * link8k_espnow: dedicated fixed-channel ESP-NOW transport for ESP32-S3.
 *
 * The Wi-Fi radio is dedicated solely to ESP-NOW on one fixed channel (no STA join,
 * no AP, no DHCP, WIFI_PS_NONE) so audio packets never contend with router beacons
 * or channel scans. Outbound packets are queued to a lightweight Core 0 TX task so
 * Core 1's 10 ms modem tick never blocks on esp_now_send().
 */
#ifdef ESP_PLATFORM

#include <stdatomic.h>
#include <string.h>

#include "esp_err.h"
#include "esp_log.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "link8k.h"

static const char *TAG = "link8k";
static const uint8_t BROADCAST_MAC[ESP_NOW_ETH_ALEN] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

typedef struct {
    uint8_t dst[ESP_NOW_ETH_ALEN];
    uint16_t len;
    uint8_t data[LINK8K_MAX_PACKET];
} tx_item_t;

static link8k_t *s_link = NULL;
static QueueHandle_t s_tx_q = NULL;
static uint8_t s_channel = 6;

/* Where sends fail (Neon's Q12): esp_now_send() refusing locally (ESP_ERR_ESPNOW_NO_MEM: no TX buffer) apart from any
 * other local refusal, a send the peer never acknowledged (the send callback's failure), and packets dropped because
 * the TX queue was full. link8k's own send_failed counter lumps them together. */
static atomic_uint s_err_nomem, s_err_other, s_no_ack, s_queue_full;
static atomic_int s_last_err;

static uint32_t now_ms(void) {
    return (uint32_t)(esp_timer_get_time() / 1000LL);
}

static bool ensure_peer(const uint8_t *addr) {
    if (esp_now_is_peer_exist(addr)) return true;
    esp_now_peer_info_t peer;
    memset(&peer, 0, sizeof(peer));
    memcpy(peer.peer_addr, addr, ESP_NOW_ETH_ALEN);
    peer.channel = s_channel;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    esp_err_t err = esp_now_add_peer(&peer);
    return err == ESP_OK || err == ESP_ERR_ESPNOW_EXIST;
}

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
    if (!s_link || !info || len <= 0) return;
    int rssi = info->rx_ctrl ? info->rx_ctrl->rssi : 0;
    link8k_receive(s_link, info->src_addr, data, (size_t)len, rssi, now_ms());
}

static void on_sent(const esp_now_send_info_t *info, esp_now_send_status_t status) {
    (void)info;
    if (status != ESP_NOW_SEND_SUCCESS) {
        atomic_fetch_add(&s_no_ack, 1u);
        if (s_link) link8k_send_failed(s_link);
    }
}

/* Non-blocking enqueue called by Core 1 (audio) or Core 0 (hello). */
static bool espnow_enqueue(void *ctx, const uint8_t *dst, const uint8_t *data, size_t len) {
    (void)ctx;
    if (!s_tx_q || !data || len == 0 || len > LINK8K_MAX_PACKET) return false;
    tx_item_t item;
    memcpy(item.dst, dst ? dst : BROADCAST_MAC, ESP_NOW_ETH_ALEN);
    item.len = (uint16_t)len;
    memcpy(item.data, data, len);
    if (xQueueSend(s_tx_q, &item, 0) == pdTRUE) return true;
    atomic_fetch_add(&s_queue_full, 1u);
    return false;
}

static void tx_task(void *arg) {
    (void)arg;
    tx_item_t item;
    TickType_t last_tick = xTaskGetTickCount();
    for (;;) {
        if (xQueueReceive(s_tx_q, &item, pdMS_TO_TICKS(20)) == pdTRUE) {
            if (ensure_peer(item.dst)) {
                const esp_err_t err = esp_now_send(item.dst, item.data, item.len);
                if (err != ESP_OK) {
                    atomic_fetch_add(err == ESP_ERR_ESPNOW_NO_MEM ? &s_err_nomem : &s_err_other, 1u);
                    atomic_store(&s_last_err, (int)err);
                    if (s_link) link8k_send_failed(s_link);
                }
            }
        }
        TickType_t now = xTaskGetTickCount();
        if (s_link && (now - last_tick) >= pdMS_TO_TICKS(50)) {
            last_tick = now;
            link8k_tick(s_link, now_ms());
        }
    }
}

esp_err_t link8k_espnow_start(link8k_t *l, const char *name, uint8_t channel) {
    s_link = l;
    s_channel = channel ? channel : 6;
    link8k_init(l, name, espnow_enqueue, NULL);

    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    if (err != ESP_OK) return err;

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    err = esp_wifi_init(&cfg);
    if (err != ESP_OK) return err;
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(s_channel, WIFI_SECOND_CHAN_NONE));

    err = esp_now_init();
    if (err != ESP_OK) return err;
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_sent));
    ensure_peer(BROADCAST_MAC);

    s_tx_q = xQueueCreate(16, sizeof(tx_item_t));
    if (!s_tx_q) return ESP_ERR_NO_MEM;
    if (xTaskCreatePinnedToCore(tx_task, "link8k_tx", 3072, NULL, 10, NULL, 0) != pdPASS) {
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(TAG, "ESP-NOW 8 kHz link started on fixed channel %u", (unsigned)s_channel);
    return ESP_OK;
}

void link8k_espnow_counters(uint32_t *err_nomem, uint32_t *err_other, int *last_err, uint32_t *no_ack,
                            uint32_t *queue_full) {
    if (err_nomem) *err_nomem = atomic_load(&s_err_nomem);
    if (err_other) *err_other = atomic_load(&s_err_other);
    if (last_err) *last_err = atomic_load(&s_last_err);
    if (no_ack) *no_ack = atomic_load(&s_no_ack);
    if (queue_full) *queue_full = atomic_load(&s_queue_full);
}

#endif /* ESP_PLATFORM */
