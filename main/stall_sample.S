// stall_sample_isr: run on the other core by esp_ipc_isr_call_blocking (main.cpp's stall capture). The IPC ISR
// handler (esp_system/.../esp_ipc_isr_handler.S) enters at the high-priority level CONFIG_ESP_SYSTEM_CHECK_INT_LEVEL_x
// and callx0s this with a2 = arg, a2..a4 free; that level's EPC still holds the interrupted PC and its EXCSAVE the
// interrupted a0 (the return address into the caller, window-call bits in its top two). Writes both to arg[0..1].
#include "sdkconfig.h"
#include <xtensa/specreg.h>

#if CONFIG_ESP_SYSTEM_CHECK_INT_LEVEL_5
#define STALL_EPC     EPC_5
#define STALL_EXCSAVE EXCSAVE_5
#else
#define STALL_EPC     EPC_4
#define STALL_EXCSAVE EXCSAVE_4
#endif

    .section .iram1, "ax"
    .global  stall_sample_isr
    .type    stall_sample_isr, @function
    .align   4
stall_sample_isr:
    rsr     a3, STALL_EPC
    s32i    a3, a2, 0
    rsr     a4, STALL_EXCSAVE
    s32i    a4, a2, 4
    ret
