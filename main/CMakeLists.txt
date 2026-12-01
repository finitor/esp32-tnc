idf_component_register(
    SRCS "main.cpp" "stall_sample.S"
    INCLUDE_DIRS "."
    REQUIRES solo_core host_net link8k esp_timer app_update
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++20>
    -ffp-contract=off
)
target_link_options(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=esp_panic_handler")
