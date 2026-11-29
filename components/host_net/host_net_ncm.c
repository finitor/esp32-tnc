/*
 * host_net_ncm: TinyUSB CDC-NCM (Ethernet-over-USB) network bring-up for ESP32-S3.
 *
 * Exposes the board to macOS / Android as a USB Ethernet adapter at 192.168.<octet>.1/24
 * with a DHCP server handing out 192.168.<octet>.2 to the host. That lets Ragtime and
 * Hamlib talk standard TCP/IP (ports 8300/8301/8100/4532) over the USB power cable while
 * the ESP32-S3's Wi-Fi radio stays 100% dedicated to fixed-channel ESP-NOW.
 */
#ifdef ESP_PLATFORM

#include <stdlib.h>
#include <string.h>

#include "esp_err.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "lwip/ip4_addr.h"
#include "tinyusb.h"
#include "tinyusb_net.h"

static const char *TAG = "host_net_ncm";
static esp_netif_t *s_netif = NULL;

/* TinyUSB owns `buffer` only for the callback, while lwIP frees a received pbuf later through the driver's
 * driver_free_rx_buffer: so each frame is copied, and the copy freed there (as ESP-IDF's tusb_ncm example). With no
 * free function the first frame from the host (an IPv6 neighbour solicitation) jumped to address 0 (2026-11-28). */
static esp_err_t usb_recv_cb(void *buffer, uint16_t len, void *ctx) {
    (void)ctx;
    if (!s_netif) return ESP_OK;
    void *copy = malloc(len);
    if (!copy) return ESP_ERR_NO_MEM;
    memcpy(copy, buffer, len);
    /* the last argument is the L2 buffer handle lwIP hands back to netif_free_rx when it frees the frame: the copy
     * itself (NULL leaked every frame: internal RAM 122 KB -> 1.4 KB in 30 s under TCP traffic, 2026-11-28) */
    esp_netif_receive(s_netif, copy, len, copy);  // it frees the copy on its own error paths (wlanif_input)
    return ESP_OK;
}

static void netif_free_rx(void *h, void *buffer) {
    (void)h;
    free(buffer);
}

static esp_err_t netif_transmit(void *h, void *buffer, size_t len) {
    (void)h;
    if (tinyusb_net_send_sync(buffer, len, NULL, pdMS_TO_TICKS(100)) != ESP_OK) {
        return ESP_FAIL;
    }
    return ESP_OK;
}

/* The Wi-Fi-style netstack (wlanif) sends through transmit_wrap, which carries the pbuf too; the send is synchronous,
 * so it is the same as transmit. Left NULL, lwIP's first reply jumped to address 0 (2026-11-28). */
static esp_err_t netif_transmit_wrap(void *h, void *buffer, size_t len, void *netstack_buf) {
    (void)netstack_buf;
    return netif_transmit(h, buffer, len);
}

esp_err_t host_net_ncm_start(uint8_t subnet_octet) {
    ESP_ERROR_CHECK(esp_netif_init());
    esp_err_t ev = esp_event_loop_create_default();
    if (ev != ESP_OK && ev != ESP_ERR_INVALID_STATE) return ev;

    uint8_t mac[6] = {0};
    ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_STA));
    if (subnet_octet == 0) {
        /* Derive a stable private subnet per board so two boards on one Mac never collide. */
        subnet_octet = (uint8_t)(100u + (mac[5] % 150u));
    }

    const tinyusb_config_t tusb_cfg = {
        .device_descriptor = NULL,
        .string_descriptor = NULL,
        .external_phy = false,
        .configuration_descriptor = NULL,
    };
    ESP_ERROR_CHECK(tinyusb_driver_install(&tusb_cfg));

    tinyusb_net_config_t net_cfg = {
        .on_recv_callback = usb_recv_cb,
        .free_tx_buffer = NULL,
        .user_context = NULL,
    };
    memcpy(net_cfg.mac_addr, mac, 6);
    net_cfg.mac_addr[0] |= 0x02; /* locally administered unicast MAC */
    ESP_ERROR_CHECK(tinyusb_net_init(TINYUSB_USBDEV_0, &net_cfg));

    esp_netif_ip_info_t ip_info;
    memset(&ip_info, 0, sizeof(ip_info));
    IP4_ADDR(&ip_info.ip, 192, 168, subnet_octet, 1);
    IP4_ADDR(&ip_info.gw, 0, 0, 0, 0); /* no default gateway so macOS/Android keep Wi-Fi internet */
    IP4_ADDR(&ip_info.netmask, 255, 255, 255, 0);

    esp_netif_inherent_config_t base_cfg = ESP_NETIF_INHERENT_DEFAULT_WIFI_AP();
    base_cfg.if_key = "USB_NCM";
    base_cfg.if_desc = "usb_ncm";
    base_cfg.ip_info = &ip_info;
    base_cfg.flags = (esp_netif_flags_t)(ESP_NETIF_DHCP_SERVER | ESP_NETIF_FLAG_AUTOUP);

    esp_netif_driver_ifconfig_t drv_cfg = {
        .handle = (void *)1,
        .transmit = netif_transmit,
        .transmit_wrap = netif_transmit_wrap,
        .driver_free_rx_buffer = netif_free_rx,
    };
    esp_netif_config_t cfg = {
        .base = &base_cfg,
        .driver = &drv_cfg,
        .stack = ESP_NETIF_NETSTACK_DEFAULT_WIFI_AP,
    };
    s_netif = esp_netif_new(&cfg);
    if (!s_netif) return ESP_ERR_NO_MEM;
    /* net_cfg.mac_addr is the host's side (the Mac's USB Ethernet interface takes it); the board's own interface needs
     * another, or the host sees its own address on the link and ARP never resolves (2026-11-28). */
    uint8_t board_mac[6];
    memcpy(board_mac, net_cfg.mac_addr, 6);
    board_mac[5] ^= 0x01;
    ESP_ERROR_CHECK(esp_netif_set_mac(s_netif, board_mac));
    esp_netif_action_start(s_netif, NULL, 0, NULL);

    /* The DHCP server offers an address only: no router and no DNS server. Offering itself as the router made the
     * Mac route its internet traffic down the USB cable to the board (2026-11-28). */
    esp_netif_dhcps_stop(s_netif);
    uint8_t offer = 0; /* neither OFFER_ROUTER nor OFFER_DNS */
    ESP_ERROR_CHECK(esp_netif_dhcps_option(s_netif, ESP_NETIF_OP_SET, ESP_NETIF_ROUTER_SOLICITATION_ADDRESS, &offer,
                                           sizeof offer));
    ESP_ERROR_CHECK(esp_netif_dhcps_option(s_netif, ESP_NETIF_OP_SET, ESP_NETIF_DOMAIN_NAME_SERVER, &offer, sizeof offer));
    ESP_ERROR_CHECK(esp_netif_dhcps_start(s_netif));

    ESP_LOGI(TAG, "USB CDC-NCM up at 192.168.%u.1 (DHCP server enabled)", (unsigned)subnet_octet);
    return ESP_OK;
}

#endif /* ESP_PLATFORM */
