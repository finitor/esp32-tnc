# Solo core + float32 ESP32-S3 modem engine.
set(CORE "${CMAKE_CURRENT_LIST_DIR}/core")
set(PROTO "${CMAKE_CURRENT_LIST_DIR}/proto")

idf_component_register(
    SRCS "${PROTO}/enginef.cpp" "${PROTO}/scfdef.cpp" "${PROTO}/ldpcf.cpp" "${PROTO}/cpmf.cpp"
         "${PROTO}/gfldpcf.cpp" "${PROTO}/cpmfind.cpp" "${PROTO}/connectf.cpp" "${PROTO}/tier1f.cpp"
         "${PROTO}/txgen.cpp" "${PROTO}/txcond.cpp" "${CORE}/codes/codes.cpp"
         "${CORE}/scfde/scfde.cpp" "${CORE}/cpm/cpm.cpp" "${CORE}/tier1/tier1.cpp"
         "${CORE}/ldpc/ldpc.cpp" "${CORE}/gfldpc/gfldpc.cpp" "${CORE}/polar/polar.cpp"
         "${CORE}/constellation/constellation.cpp" "${CORE}/dsp/dsp.cpp"
         "${CORE}/config/config.cpp" "${CORE}/util/cancel.cpp"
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
