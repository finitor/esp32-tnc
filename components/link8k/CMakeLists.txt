idf_component_register(
    SRCS "link8k.c" "link8k_espnow.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_wifi esp_timer nvs_flash
)
