#!/usr/bin/env python3
"""
ota_flash.py — Flash or query ESP32-S3 Solo TNC boards over USB CDC-NCM TCP (:8399).

Usage:
  ./tools/ota_flash.py stats [A|B|both|<ip>]
  ./tools/ota_flash.py clear [A|B|both|<ip>]     (zero the overrun/underrun counters and peaks)
  ./tools/ota_flash.py knob [A|B|both|<ip>] [<name> <value>]   (the engine's run-time switches)
  ./tools/ota_flash.py flash [A|B|both|<ip>] [build/esp32-tnc.bin]
  ./tools/ota_flash.py noise [A|B|both|<ip>] <dB|off>
"""
import os
import socket
import sys
import time

BOARDS = {
    "A": "192.168.138.1",
    "B": "192.168.178.1",
}
MAINT_PORT = 8399
DEFAULT_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "esp32-tnc.bin")


def resolve_targets(arg: str):
    if arg.lower() == "both":
        return [("A", BOARDS["A"]), ("B", BOARDS["B"])]
    if arg.upper() in BOARDS:
        k = arg.upper()
        return [(k, BOARDS[k])]
    return [(arg, arg)]


def recv_line(sock: socket.socket, timeout: float = 15.0) -> str:
    sock.settimeout(timeout)
    buf = bytearray()
    while True:
        ch = sock.recv(1)
        if not ch:
            break
        if ch == b"\n":
            break
        if ch != b"\r":
            buf.extend(ch)
    return buf.decode("utf-8", errors="replace")


def cmd_stats(name: str, ip: str):
    with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
        s.settimeout(5)
        s.sendall(b"stats\n")
        chunks = []
        while True:
            d = s.recv(4096)
            if not d:
                break
            chunks.append(d)
    print(f"=== Board {name} ({ip}) ===")
    print(b"".join(chunks).decode("utf-8", errors="replace").rstrip())


def cmd_noise(name: str, ip: str, val: str):
    with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
        s.settimeout(5)
        s.sendall(f"noise {val}\n".encode())
        print(f"Board {name} ({ip}): {recv_line(s, 5.0)}")


def cmd_flash(name: str, ip: str, bin_path: str):
    data = open(bin_path, "rb").read()
    size = len(data)
    print(f"[{name} {ip}] Sending {bin_path} ({size:,} bytes)...")
    t0 = time.time()
    with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
        s.sendall(f"ota {size}\n".encode())
        resp = recv_line(s, 15.0)
        if not resp.startswith("READY"):
            raise RuntimeError(f"[{name} {ip}] Unexpected response: {resp!r}")
        print(f"[{name} {ip}] {resp}")
        s.settimeout(30.0)
        sent = 0
        chunk_sz = 4096
        while sent < size:
            n = s.send(data[sent : sent + chunk_sz])
            if n <= 0:
                raise RuntimeError(f"[{name} {ip}] Connection closed at {sent}/{size} bytes")
            sent += n
            if sent == size or (sent // (256 * 1024)) != ((sent - n) // (256 * 1024)):
                pct = 100.0 * sent / size
                print(f"[{name} {ip}]   {sent:,} / {size:,} B ({pct:.0f}%)")
        done = recv_line(s, 30.0)
        dt = time.time() - t0
        print(f"[{name} {ip}] {done} ({dt:.1f} s, {size / dt / 1024:.0f} KB/s)")
        if not done.startswith("OK"):
            raise RuntimeError(f"[{name} {ip}] OTA failed: {done!r}")

    print(f"[{name} {ip}] Waiting for reboot...")
    time.sleep(2.5)
    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            cmd_stats(name, ip)
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"[{name} {ip}] Timed out waiting for board to come back after OTA")


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip())
        sys.exit(1)
    action = sys.argv[1].lower()
    target = sys.argv[2] if len(sys.argv) >= 3 else "both"
    targets = resolve_targets(target)
    if action == "stats":
        for name, ip in targets:
            cmd_stats(name, ip)
    elif action == "clear":
        for name, ip in targets:
            with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
                s.settimeout(5)
                s.sendall(b"clear\n")
                print(f"Board {name} ({ip}): {recv_line(s, 5.0)}")
    elif action == "knob":
        arg = " ".join(sys.argv[3:5])
        for name, ip in targets:
            with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
                s.settimeout(5)
                s.sendall(f"knob {arg}\n".encode())
                print(f"Board {name} ({ip}): {recv_line(s, 5.0)}")
    elif action == "panic":
        for name, ip in targets:
            with socket.create_connection((ip, MAINT_PORT), timeout=5) as s:
                s.settimeout(5)
                s.sendall(b"panic\n")
                chunks = []
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    chunks.append(d)
            print(f"=== Board {name} ({ip}) PANIC LOG ===")
            print(b"".join(chunks).decode("utf-8", errors="replace").rstrip())
    elif action == "noise":
        if len(sys.argv) < 4:
            print("usage: ota_flash.py noise <A|B|both|ip> <dB|off>", file=sys.stderr)
            sys.exit(1)
        for name, ip in targets:
            cmd_noise(name, ip, sys.argv[3])
    elif action == "flash":
        bin_path = sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_BIN
        if not os.path.isfile(bin_path):
            print(f"error: firmware image not found: {bin_path}", file=sys.stderr)
            sys.exit(1)
        for name, ip in targets:
            cmd_flash(name, ip, bin_path)
    else:
        print(f"unknown action: {action}\n" + __doc__.strip(), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
