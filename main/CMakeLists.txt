idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES solo_core host_net link8k driver esp_timer esp_psram nvs_flash app_update
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++20>
    -fno-fast-math -ffp-contract=off
    "-DDATA2G_VERSION=\"0.5.3\""
)
target_link_options(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=esp_panic_handler")
