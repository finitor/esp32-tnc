# Solo core + float32 ESP32-S3 modem engine.
set(CORE "${CMAKE_CURRENT_LIST_DIR}/core")
set(PROTO "${CMAKE_CURRENT_LIST_DIR}/proto")

file(READ "${CORE}/codes/codes.cpp" codes_src)
string(REPLACE "return at(m, b, rows, 0u); }" "return at(m, b, rows, std::uint32_t{0}); }" codes_src "${codes_src}")
set(CODES_XT "${CMAKE_CURRENT_BINARY_DIR}/codes_xtensa.cpp")
file(WRITE "${CODES_XT}" "${codes_src}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CORE}/codes/codes.cpp")

idf_component_register(
    SRCS "${PROTO}/enginef.cpp" "${PROTO}/scfdef.cpp" "${PROTO}/ldpcf.cpp" "${PROTO}/cpmf.cpp"
         "${PROTO}/gfldpcf.cpp" "${PROTO}/cpmfind.cpp" "${PROTO}/connectf.cpp" "${PROTO}/tier1f.cpp"
         "${PROTO}/txgen.cpp" "${PROTO}/txcond.cpp" "${CODES_XT}"
         "${CORE}/scfde/scfde.cpp" "${CORE}/cpm/cpm.cpp" "${CORE}/connect/connect.cpp" "${CORE}/tier1/tier1.cpp"
         "${CORE}/ldpc/ldpc.cpp" "${CORE}/gfldpc/gfldpc.cpp" "${CORE}/polar/polar.cpp"
         "${CORE}/constellation/constellation.cpp" "${CORE}/dsp/dsp.cpp" "${CORE}/waveform/dsp.cpp"
         "${CORE}/config/config.cpp" "${CORE}/util/cancel.cpp" "${CORE}/util/linalg.cpp"
         "${CORE}/generated/constellation.cpp" "${CORE}/generated/cpm.cpp" "${CORE}/generated/format.cpp"
         "${CORE}/generated/ldpc.cpp" "${CORE}/generated/polar_ga.cpp"
         "${CORE}/wire/wire.cpp" "${CORE}/arq/link.cpp" "${CORE}/solo_host/solo_host.cpp"
         "${CORE}/solo_host/broadcast.cpp" "${CORE}/tnc/tnc.cpp"
    INCLUDE_DIRS "stub" "${PROTO}" "${CORE}" "third_party/pocketfft"
    REQUIRES driver esp_timer
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    -std=gnu++20 -fno-fast-math -ffp-contract=off
    -Wno-unused-variable -Wno-maybe-uninitialized -Wno-error=maybe-uninitialized
    "-DDATA2G_VERSION=\"0.5.3\""
)
