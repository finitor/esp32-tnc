# esp32-tnc

An experimental, standalone HF digital TNC (Terminal Node Controller) running on a stock **ESP32-S3** development board — no host-side DSP, no external modem chip, and no custom USB drivers.

It runs **Solo**, a novel small-footprint HF modem combining Single-Carrier Frequency-Domain Equalization (**SC-FDE**) with Continuous-Phase FSK (**CPM**) and low-SNR trellis signaling. Modulation, demodulation, forward error correction, rate-adaptive ARQ sessions, KISS group broadcasts, and TCP/IP host services all run directly on the microcontroller.

<p align="center">
  <img src="docs/tncs-talking.jpg" alt="Two ESP32-S3-DevKitC-1 boards exchanging Solo HF-modem audio over ESP-NOW" width="640"><br>
  <em>Two $10 ESP32-S3 boards working a 5 cm DX path, exchanging 8 kHz Solo HF-modem audio over the air via ESP-NOW while serving a VARA/Data2G/KISS TNC over a USB-C cable</em>
</p>

## Table of Contents

- [Why Build This?](#why-build-this)
- [Hardware Target & Board Specifications](#hardware-target--board-specifications)
- [System Architecture](#system-architecture)
- [The Solo HF Modem Engine](#the-solo-hf-modem-engine)
- [Software Component Footprints](#software-component-footprints)
- [Repository Organization](#repository-organization)
- [Building & Flashing (ESP-IDF v5.5+)](#building--flashing-esp-idf-v55)
- [Connecting a Host Client](#connecting-a-host-client)
- [Listening to Live Modem Audio on macOS](#listening-to-live-modem-audio-on-macos)
- [FAQ](#faq)
- [Status & Roadmap](#status--roadmap)
- [Use of AI](#use-of-ai)
- [License & Attribution](#license--attribution)

## Why Build This?

Most modern HF digital modes run their DSP on a laptop or Raspberry Pi and treat the radio interface as a USB sound card. `esp32-tnc` puts the entire HF modem into an inexpensive (~$10) dual-core MCU so any computer, tablet, or phone can plug in over a single USB-C cable and speak standard TCP/IP TNC protocols (VARA- and Data2G-compatible command/data, KISS, and Hamlib `rigctld`).

---

## Hardware Target & Board Specifications

Target hardware is a stock **ESP32-S3-DevKitC-1 (N16R8)** module with no hardware modifications:

| Subsystem | Specification | Role in `esp32-tnc` |
|---|---|---|
| **Processor** | Dual-core Xtensa LX7 (ESP32-S3), **240 MHz**, single-precision FPU & PIE SIMD | **Core 0:** USB-NCM, lwIP TCP/IP, ESP-NOW, 10 ms audio tick, LED.<br>**Core 1:** Dedicated `SoloEngineF` + `SoloHost` DSP engine. |
| **Internal SRAM** | **512 KB** total (~342 KB usable static/dynamic D/IRAM after ROM/cache) | Hot DSP buffers (64 KB TX FFT work buffer, SC-FDE detector, 64 KB Core 1 stack) + Wi-Fi/USB DMA descriptors. |
| **External PSRAM** | **8 MB Octal SPI PSRAM** running at **80 MHz** | 30 s float32 RX ring, lock-free SPSC audio rings, LDPC/GF(M) decode buffers, and ≥1 KB general heap allocations. |
| **Flash Storage** | **16 MB Quad SPI Flash** (4 MB factory app partition) | ~2.0 MB firmware image (including ~516 KB of precomputed FEC/constellation tables in `.rodata`) + NVS. |
| **2.4 GHz Radio** | 802.11 b/g/n Wi-Fi + Bluetooth 5 LE (onboard PCB antenna) | Dedicated to fixed-channel **ESP-NOW** for board-to-board 8 kHz PCM audio streaming (`link8k`) during PoC bring-up. BLE unused. |
| **Native USB-OTG** | Full-Speed USB 1.1 OTG (`GPIO 19/20`, **"USB"** USB-C jack) | Powers the board and exposes a driverless **USB CDC-NCM** Ethernet adapter (`192.168.<mac>.1/24`, no default gateway). |
| **UART Bridge** | Onboard USB-to-UART chip (`UART0`, **"COM"** USB-C jack) | Flashing (`idf.py flash`) and diagnostic console (`115200` baud). |
| **Status LED** | Onboard WS2812 addressable RGB LED (`GPIO 48`, RMT peripheral) | **Red** = PTT (from `engine.ptt()`), **Green** = listening / connected, **Off** = idle. |

---

## System Architecture

![esp32-tnc System Architecture](docs/system-architecture.svg)

### Dual-Core Real-Time Split
Modem DSP on an MCU is inherently bursty: most 10 ms ticks finish in under 1 ms, while TX conditioning, preamble acquisition, or iterative LDPC decoding can spike to tens or hundreds of milliseconds. To keep audio streaming glitch-free:
- **Core 0** runs TinyUSB CDC-NCM, lwIP, `host_net`, `link8k`, and a strict **100 Hz (`10 ms`) audio tick** (`audio_tick_10ms`) that never blocks on the modem engine.
- **Core 1** runs `SoloHost` and `SoloEngineF` (`engine_step_available`), communicating with Core 0 exclusively through lock-free SPSC rings (`AudioRings`, ~1.28 s each) and a bounded message bridge (`HostBridge`).
- **Explicit PTT metadata:** Each 10 ms TX block carries a `ptt` flag taken directly from `engine.ptt()` (not sample amplitude), so the 50 ms silent PTT lead-in (`PAD_EDGE`) stays keyed cleanly.
- **Zero-drift half-duplex timing:** While `engine.ptt()` is active, Core 1 runs up to 500 ms ahead into the TX ring (absorbing heavy TX conditioning ticks with zero underruns) and pauses at burst end while Core 0 finishes airing the buffered tail.

### PoC Audio Transport (`link8k`) vs. Future HF Radio
For bench bring-up without soldering external audio hardware, two identical `esp32-tnc` boards exchange raw 8 kHz 16-bit PCM directly over fixed-channel **ESP-NOW** (`168 B` packets every 10 ms, 60 ms jitter buffer, half-duplex RX mute, and virtual dial-frequency filtering via `rigctld`). Because the audio transport is isolated behind `audio_tick_10ms()`, swapping `link8k` for an I2S audio codec + transceiver PTT/CAT backend later only replaces the 10 ms transport layer.

---

## The Solo HF Modem Engine

![Solo HF Modem DSP Pipeline](docs/modem-pipeline.svg)

`SoloEngineF` is a single-precision (`float32`) continuing-session HF modem operating at an **8 kHz** audio sample rate (80 samples per 10 ms block). It unifies three complementary waveform families under one rate-adaptive 18-rung ARQ and broadcast state machine:

1. **SC-FDE (`sc500`, `sc2000`):** Single-Carrier Frequency-Domain Equalization with cyclic prefix, CFAR preamble detection, MMSE frequency-domain equalization, Chase soft combining across retransmissions, and binary LDPC FEC. Delivers high spectral efficiency with low PAPR (~2.0–3.9 dB) compared to multi-carrier OFDM.
2. **CPM (`fsk8r50`, `fsk16r25`, `fsk32r62`):** Constant-envelope Continuous-Phase FSK (`8`, `16`, or `32` tones with smooth frequency glide) paired with non-binary **GF(M) LDPC** codes. Maintains near-unity PAPR (~0.3–0.7 dB) for maximum PEP efficiency on weak-signal and high-Doppler HF paths down to **-17 dB** SNR (2500 Hz reference).
3. **Tier-1 & CONNECT:** Short trellis-coded Tier-1 bursts (`c16r25` grid) carry ACKs, keepalives, and disconnects at very low SNR; Polar-coded `CONNECT` frames establish sessions, measure channel SNR/Doppler spread, and select the initial rung.

### Paced Execution for MCU Latency Bounds
To prevent multi-second freezes on a 240 MHz MCU, all heavy receive operations are paced across 10 ms ticks:
- **SC-FDE LDPC:** 6 layered belief-propagation layers per tick (with lookup-table `phi(x)` acceleration).
- **CPM GF(M) LDPC:** 3,000 Tanner-graph edges per tick.
- **CPM / CONNECT / Tier-1 search:** Incremental coarse tracker fed every 10 ms block, with fine CFO/timing search and Viterbi scans split into bounded per-tick units.
- **Streaming TX conditioning:** Raw bursts are generated and conditioned in 0.5 s chunks (`4,000` samples with `±512` overlap) with iterative peak clipping and a 201-tap bandpass filter; narrowband CPM (`c8r50`/`c16r25`) supports baseband-decimated (`D = 4`) conditioning that cuts TX conditioning cost by ~3.7× while keeping PAPR within 0.04 dB of native.

### Waveform Ladder & Channel Thresholds (10% CW Failure SNR, dB in 2500 Hz)

| Mode | Family | BW (Hz) | Cap | AWGN | ITU Good (`mpg`) | ITU Poor (`mpp`) | Disturbed (`mpd`) |
|---|---|---:|---|---:|---:|---:|---:|
| `fsk16r25-r1/3` | CPM + GF(16) LDPC | 400 | `BW500` | -17.0 | -15.5 | -14.0 | -11.5 |
| `fsk16r25-r1/2` | CPM + GF(16) LDPC | 400 | `BW500` | -13.5 | -11.5 | -9.5 | -7.0 |
| `fsk8r50-r1/3` | CPM + GF(8) LDPC | 400 | `BW500` | -14.0 | -12.5 | -10.5 | -8.0 |
| `fsk8r50-r1/2` | CPM + GF(8) LDPC | 400 | `BW500` | -11.0 | -9.0 | -7.0 | -4.5 |
| `sc500-qpsk-r1/5` | SC-FDE + LDPC | 500 | `BW500` | -5.0 | -2.5 | -0.5 | +3.0 |
| `sc500-qpsk-r1/3` | SC-FDE + LDPC | 500 | `BW500` | -2.0 | +0.5 | +2.5 | +6.0 |
| `sc500-qpsk-r1/2` | SC-FDE + LDPC | 500 | `BW500` | +1.0 | +3.5 | +5.5 | +9.5 |
| `sc500-qpsk-r3/4` | SC-FDE + LDPC | 500 | `BW500` | +4.5 | +7.5 | +10.0 | +14.0 |
| `sc500-16qam-r1/2` | SC-FDE + LDPC | 500 | `BW500` | +8.0 | +11.5 | +14.0 | — |
| `fsk32r62-r1/3` | CPM + GF(32) LDPC | 2000 | `BW2300` | -11.0 | -9.5 | -7.5 | -4.5 |
| `fsk32r62-r1/2` | CPM + GF(32) LDPC | 2000 | `BW2300` | -8.5 | -6.5 | -4.0 | -1.0 |
| `sc2000-qpsk-r1/5` | SC-FDE + LDPC | 2000 | `BW2300` | -3.0 | -0.5 | +1.5 | +5.0 |
| `sc2000-qpsk-r1/3` | SC-FDE + LDPC | 2000 | `BW2300` | +0.5 | +3.0 | +5.0 | +8.5 |
| `sc2000-qpsk-r1/2` | SC-FDE + LDPC | 2000 | `BW2300` | +3.5 | +6.0 | +8.0 | +12.0 |
| `sc2000-qpsk-r2/3` | SC-FDE + LDPC | 2000 | `BW2300` | +6.0 | +9.0 | +11.5 | +16.0 |
| `sc2000-16qam-r1/2` | SC-FDE + LDPC | 2000 | `BW2300` | +9.5 | +12.5 | +15.0 | — |
| `sc2000-16qam-r2/3` | SC-FDE + LDPC | 2000 | `BW2300` | +13.0 | +16.5 | +19.0 | — |
| `sc2000-64l-r3/4` | SC-FDE + LDPC | 2000 | `BW2300` | +17.5 | +21.5 | — | — |

---

## Software Component Footprints

Measured from the ESP-IDF v5.5.6 ESP32-S3 station image (`-O2`, `esp_idf_size --archives` on `host.map`) and live runtime telemetry on an ESP32-S3-DevKitC-1 N16R8:

### Static Flash & RAM by Component

| Component / Subsystem | Flash (`.text` + `.rodata`) | Static Internal RAM (DRAM + IRAM) | Notes |
|---|---:|---:|---|
| **`solo_core` + `main`** (`SoloEngineF`, `SoloHost`, FEC tables) | **954.6 KB** | **11.0 KB** | `426.5 KB` code + `516.0 KB` precomputed LDPC / GF(M) / polar / constellation tables in Flash `.rodata` |
| **Wi-Fi + ESP-NOW** (`net80211`, `pp`, `wpa_supplicant`, `phy`, `espnow`) | **315.1 KB** | **42.4 KB** | Fixed-channel ESP-NOW transport (no AP/STA association needed) |
| **C / C++ Runtime & Math** (`libstdc++`, `libc`, `libm`) | **297.7 KB** | **5.7 KB** | C++20 STL, exception unwinding tables, float32 math |
| **lwIP + `esp_netif`** | **93.6 KB** | **2.9 KB** | TCP/IP stack + DHCP server for USB-NCM interface |
| **TinyUSB (`esp_tinyusb` CDC-NCM)** | **35.6 KB** | **20.2 KB** | USB-OTG Ethernet-over-USB device driver + NTB DMA buffers |
| **`host_net`** (VARA/KISS/`rigctld`/monitor + NCM + LED) | **22.7 KB** | **0.02 KB** | Portable `select()` server, `RigctldLite`, `HostBridge`, WS2812 driver |
| **`link8k`** (8 kHz ESP-NOW audio + jitter buffer) | **3.4 KB** | **0.01 KB** | Framing, sequence tracking, packet-loss concealment, frequency filter |
| **RTOS, HAL, Flash, NVS, Crypto & System** | **217.5 KB** | **73.1 KB** | FreeRTOS, SPI flash/PSRAM drivers, heap allocator, mbedcrypto |
| **Total Image** | **2,078 KB (~2.0 MB)** | **171.7 KB** *(16 KB IRAM + 155.3 KB D/IRAM)* | Fits comfortably in 4 MB app partition; 45.4% static D/IRAM |

### Measured Runtime Memory & CPU (`BW500` Station Image on Board B)

| Resource | Measured on ESP32-S3 (240 MHz) | Notes |
|---|---|---|
| **Internal SRAM free** | **269 KB** at boot → **136 KB** after NCM/Wi-Fi → **~110 KB** steady (**72.8 KB** lowest) | 64 KB TX FFT buffer & 64 KB engine task stack reserved in internal SRAM before Wi-Fi/NCM init |
| **8 MB Octal PSRAM free** | **~5.1 MB** free steady-state (~2.9 MB used) | Holds 30 s RX buffer, 41 KB `AudioRings`, `link8k` buffers, and cold FEC structures |
| **Core 1 CPU load** | **13–14%** idle listening; **21–61%** during active CONNECT bursts | `0` late 10 ms audio ticks; `0` RX overruns |

---

## Repository Organization

```text
esp32-tnc/
├── CMakeLists.txt               # Top-level standalone ESP-IDF project file
├── sdkconfig.defaults           # ESP32-S3 240 MHz, 80 MHz PSRAM, trimmed Wi-Fi/lwIP, USB-NCM
├── partitions.csv               # 4 MB factory app partition for 16 MB flash
├── docs/
│   ├── system-architecture.svg  # Vector system & dual-core IPC diagram
│   └── modem-pipeline.svg       # Vector TX/RX DSP & FEC pipeline diagram
├── main/
│   ├── CMakeLists.txt           # Application component registration
│   ├── idf_component.yml        # Managed IDF components (esp_tinyusb, led_strip)
│   └── main.cpp                 # Board bring-up, Core 0 / Core 1 task wiring
├── components/
│   ├── solo_core/               # Solo C++ modem core & float32 DSP engine (SC-FDE, CPM, Tier-1, ARQ)
│   ├── host_net/                # USB CDC-NCM, VARA/KISS/rigctld/monitor TCP server, HostBridge, LED
│   └── link8k/                  # 8 kHz PCM over ESP-NOW transport + jitter buffer
└── tools/
    └── solo_monitor.c           # Zero-dependency macOS AudioToolbox speaker monitor (:8302)
```

---

## Building & Flashing (ESP-IDF v5.5+)

The repository builds standalone with ESP-IDF (no external paths or git submodules required):

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/cu.usbserial-* flash monitor
```

Each board derives a stable private subnet from its factory eFuse MAC (`192.168.<100..249>.1/24`, DHCP server with no router/DNS advertised) and prints its IP on `UART0` at boot, so two identical boards plugged into the same host never collide or hijack the host's internet route.

## Connecting a Host Client

Point any VARA- or Data2G-compatible client at the board’s USB-NCM IP:

| Port | Protocol | Purpose |
|---|---|---|
| `8300` | VARA + `DATA2G ON` | Command & status (`MYCALL`, `LISTEN`, `BW500`, `CONNECT`, `MODES`, `BCAST`, etc.) |
| `8301` | Raw TCP | ARQ session payload stream (chat & files) |
| `8100` | KISS TNC | Group broadcasts (with ACKMODE) |
| `4532` | Hamlib `rigctld` | Virtual dial frequency, mode, and read-only PTT status |
| `8302` | Raw PCM (read-only) | Live 8 kHz signed 16-bit LE mono monitor (TX + RX) |

`esp32-tnc` has been tested with [Ragtime](https://github.com/baitisj/ragtime), a revolutionary ham radio chat client that uses the TNC’s Data2G extended command set support for connections, broadcasts, and file transfers.

## Listening to Live Modem Audio on macOS

Stream live TX + RX modem audio straight to your Mac's speaker over `:8302` with the included native AudioToolbox client (zero external dependencies):

```bash
clang -O2 -Wall -Wextra tools/solo_monitor.c -framework AudioToolbox -o tools/solo_monitor
./tools/solo_monitor <board-ip>        # default port 8302, --gain 0.5
```

## FAQ

**Q. Can I ditch the soft modem I’m currently running on my Mac/PC/phone for this?**  
A. Probably not, unless you have a lot of time on your hands. The modes are capped at 500Hz in a code header to keep from saturating the wee ESP32 core which has approximately 1/900 the throughput of a MacBook M1 core.

**Q. I’ll bet it at least punches through noise and fading, right?**  
A. SC-FDE seems to have some theoretical advantages in this regard over legacy modes like OFDM, but the modem has not been systematically profiled in mixed disturbed condition simulations, or ever to the author’s knowledge connected to a HF radio. This implementation was optimized for footprint and compute tractability on ESP32-class MCUs, not for real-world radio performance.

**Q. Should I buy the exact board hardware you document here?**  
A. No! Off-brand ESP32 boards have notoriously bad quality control and you might have to go through several units before you find one that deals with its memory and processor being stretched to the limits for long periods by this modem. The author has had good experiences with Espressif and Waveshare boards but ymmv.

**Q. I have a ESP32-C3, will it work?**  
A. Almost certainly not, an ESP32-S3 with 8 MB PSRAM is probably the floor requirement.

**Q. Can I hook this straight to my radio without hardware modifications?**  
A. It depends. The cheapest ESP32 boards don’t come with USB sound card interfaces, so you would probably have to add one to USB connect to your transceiver or Digirig. However there are upmarket ESP32 boards that have very capable audio stages, so if you have one of these, it might not take much modification!

## Status & Roadmap

**Experimental / Active Bring-Up:**
- [x] Float32 `SoloEngineF` running full continuing sessions on ESP32-S3 hardware
- [x] Decoupled 10 ms real-time audio tick + lagging engine task with lock-free SPSC rings
- [x] USB CDC-NCM + VARA/Data2G/KISS/`rigctld` + `:8302` live audio monitor verified on ESP32-S3 hardware
- [x] Two-board ESP-NOW QSO bring-up with Ragtime over USB-NCM
- [ ] I2S audio codec + real HF transceiver PTT/CAT backend

## Use of AI

This project has made extensive use of coding agents, mainly Gemini Neon and Claude Opus. Nobody’s writing or maintaining modem code by hand anymore; it’s exactly the kind of problem space where LLMs excel. State machines, code sequences, signal transformation, it’s like a giant playground for a frontier model. Therefore: agent-assisted contributions from downstream are welcome! Just have your clanker open a GitHub issue and my clanker will get back to them.

## License & Attribution

`esp32-tnc` is licensed under the **Artistic License 2.0** ([`LICENSE`](LICENSE)).

- **Data2G:** The modem core in `components/solo_core/` is a modified derivative of [Data2G](https://github.com/arodland/Data2G) by Andrew Rodland (Artistic License 2.0 with the [Data2G Interface Exception v1.0](LICENSE_exception)).
- **ion-hf:** Non-binary GF(M) LDPC column degree-profile design inherited indirectly via Data2G from `ion-hf` by Jesse Forkum (N0JLF), distributed under the [Apache License 2.0](LICENSE_ion).

See [`NOTICE`](NOTICE) for full copyright notices, upstream attributions, and the Artistic License 2.0 Section 4 summary of modifications from Data2G.
