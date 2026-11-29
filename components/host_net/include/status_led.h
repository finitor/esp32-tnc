/*
 * status_led: onboard WS2812 RGB status LED for Solo ESP32-S3.
 *   PTT active (transmitting) -> Red
 *   Listening (not keyed)     -> Green
 *   Idle (neither)            -> Off
 */
#ifndef SOLO_STATUS_LED_H
#define SOLO_STATUS_LED_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SOLO_LED_DEFAULT_GPIO
#define SOLO_LED_DEFAULT_GPIO 48
#endif

#ifndef SOLO_LED_DEFAULT_BRIGHTNESS
#define SOLO_LED_DEFAULT_BRIGHTNESS 24
#endif

typedef struct {
    uint8_t r, g, b;
} solo_led_rgb_t;

/* Pure state -> RGB mapping (portable, unit-tested on host). */
static inline solo_led_rgb_t solo_led_color(bool ptt, bool listening, uint8_t brightness) {
    solo_led_rgb_t c = {0, 0, 0};
    if (ptt) {
        c.r = brightness;
    } else if (listening) {
        c.g = brightness;
    }
    return c;
}

#ifdef ESP_PLATFORM
#include "esp_err.h"
esp_err_t solo_led_start(int gpio);
void solo_led_update(bool ptt, bool listening, uint8_t brightness);
#else
static inline void solo_led_update(bool ptt, bool listening, uint8_t brightness) {
    (void)solo_led_color(ptt, listening, brightness);
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* SOLO_STATUS_LED_H */
