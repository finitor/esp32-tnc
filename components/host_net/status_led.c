#include "status_led.h"

#ifdef ESP_PLATFORM

#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"

#define TICK_HZ 10000000 /* 0.1 us per tick for WS2812 timings */

static rmt_channel_handle_t s_chan = NULL;
static rmt_encoder_handle_t s_bytes = NULL;
static uint8_t s_last_grb[3] = {0xFF, 0xFF, 0xFF};

static void write_rgb(uint8_t r, uint8_t g, uint8_t b) {
    static uint8_t grb[3];
    if (!s_chan) return;
    if (s_last_grb[0] == g && s_last_grb[1] == r && s_last_grb[2] == b) return;
    grb[0] = s_last_grb[0] = g;
    grb[1] = s_last_grb[1] = r;
    grb[2] = s_last_grb[2] = b;
    const rmt_transmit_config_t once = {.loop_count = 0};
    if (rmt_transmit(s_chan, s_bytes, grb, sizeof(grb), &once) == ESP_OK) {
        rmt_tx_wait_all_done(s_chan, 20);
    }
}

esp_err_t solo_led_start(int gpio) {
    const rmt_tx_channel_config_t chan = {
        .gpio_num = gpio,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = TICK_HZ,
        .mem_block_symbols = 64,
        .trans_queue_depth = 1,
    };
    const rmt_bytes_encoder_config_t bytes = {
        .bit0 = {.level0 = 1, .duration0 = 3, .level1 = 0, .duration1 = 9},
        .bit1 = {.level0 = 1, .duration0 = 9, .level1 = 0, .duration1 = 3},
        .flags.msb_first = 1,
    };
    rmt_channel_handle_t handle = NULL;
    esp_err_t err = rmt_new_tx_channel(&chan, &handle);
    if (err == ESP_OK) err = rmt_new_bytes_encoder(&bytes, &s_bytes);
    if (err == ESP_OK) err = rmt_enable(handle);
    if (err != ESP_OK) return err;
    s_chan = handle;
    write_rgb(0, 0, 0);
    return ESP_OK;
}

void solo_led_update(bool ptt, bool listening, uint8_t brightness) {
    const solo_led_rgb_t c = solo_led_color(ptt, listening, brightness);
    write_rgb(c.r, c.g, c.b);
}

#endif /* ESP_PLATFORM */
