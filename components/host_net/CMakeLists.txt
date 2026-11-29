idf_component_register(
    SRCS "rigctld_lite.cpp" "host_net.cpp" "host_net_ncm.c" "status_led.c"
    INCLUDE_DIRS "include"
    REQUIRES solo_core esp_netif esp_event lwip esp_driver_rmt espressif__esp_tinyusb link8k
)
target_compile_options(${COMPONENT_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++20>
    "-DDATA2G_VERSION=\"0.5.3\""
)
