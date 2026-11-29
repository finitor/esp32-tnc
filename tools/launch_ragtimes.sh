#!/bin/sh
# Launch two independent Ragtime instances wired to the two ESP32-S3 TNCs:
#   Board A: N0AAA -> 192.168.138.1 (:8300/:8301/:8100/:4532)
#   Board B: N0BBB -> 192.168.178.1 (:8300/:8301/:8100/:4532)
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
BIN="${RAGTIME_BIN:-/Users/tvetter/work/ragtime/build-macos/app/Ragtime.app/Contents/MacOS/Ragtime}"

if [ ! -x "$BIN" ]; then
    echo "error: Ragtime binary not found at $BIN (set RAGTIME_BIN=...)" >&2
    exit 1
fi

"$BIN" --config "$DIR/ragtime-boardA.conf" >/tmp/ragtime-boardA.log 2>&1 &
PID_A=$!
sleep 1
"$BIN" --config "$DIR/ragtime-boardB.conf" >/tmp/ragtime-boardB.log 2>&1 &
PID_B=$!
echo "Launched Ragtime Board A (N0AAA @ 192.168.138.1, pid $PID_A) and Board B (N0BBB @ 192.168.178.1, pid $PID_B)"
