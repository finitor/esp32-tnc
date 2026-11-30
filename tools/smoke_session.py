#!/usr/bin/env python3
"""
smoke_session.py — Two-board ARQ session smoke test over USB CDC-NCM.

Board B (N0BBB) listens, board A (N0AAA) connects at BW500, then 64 B A->B, 64 B B->A and 512 B A->B
go over the data ports (:8301) and A disconnects; command traffic is on :8300. Exits 0 when every step passes.

Usage:
  ./tools/smoke_session.py
"""
import os
import socket
import sys
import threading
import time

A, B = "192.168.138.1", "192.168.178.1"
T0 = time.time()
ok = True


def ts():
    return f"{time.time() - T0:6.1f}s"


class Tnc:
    def __init__(self, name, ip):
        self.name, self.lines, self.data = name, [], bytearray()
        self.cmd = socket.create_connection((ip, 8300), timeout=5)
        self.dat = socket.create_connection((ip, 8301), timeout=5)
        self.lock = threading.Lock()
        threading.Thread(target=self._rd_cmd, daemon=True).start()
        threading.Thread(target=self._rd_dat, daemon=True).start()

    def _rd_cmd(self):
        buf = b""
        self.cmd.settimeout(None)
        while True:
            d = self.cmd.recv(4096)
            if not d:
                return
            buf += d
            while b"\r" in buf:
                line, buf = buf.split(b"\r", 1)
                line = line.decode(errors="replace").strip()
                if line and line not in ("IAMALIVE",) and not line.startswith("BUFFER"):
                    print(f"{ts()} {self.name} < {line}", flush=True)
                with self.lock:
                    self.lines.append(line)

    def _rd_dat(self):
        self.dat.settimeout(None)
        while True:
            d = self.dat.recv(4096)
            if not d:
                return
            with self.lock:
                self.data += d

    def send(self, line):
        print(f"{ts()} {self.name} > {line}", flush=True)
        self.cmd.sendall(line.encode() + b"\r")

    def wait_line(self, prefix, timeout):
        end = time.time() + timeout
        seen = 0
        while time.time() < end:
            with self.lock:
                for l in self.lines[seen:]:
                    if l.startswith(prefix):
                        return l
                seen = len(self.lines)
            time.sleep(0.1)
        return None

    def wait_data(self, payload, timeout):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if payload in self.data:
                    return True
            time.sleep(0.1)
        return False


def step(name, cond):
    global ok
    print(f"{ts()} {'PASS' if cond else 'FAIL'}: {name}", flush=True)
    ok = ok and bool(cond)
    return cond


a, b = Tnc("A", A), Tnc("B", B)
for t, call in ((a, "N0AAA"), (b, "N0BBB")):
    t.send(f"MYCALL {call}")
    t.send("BW500")
    t.send("VERSION")
b.send("LISTEN ON")
step("both boards answer VERSION", a.wait_line("VERSION", 5) and b.wait_line("VERSION", 5))

a.send("CONNECT N0AAA N0BBB")
ca, cb = a.wait_line("CONNECTED", 90), b.wait_line("CONNECTED", 90)
if step("connect", ca and cb):
    p1 = b"smoke A->B " + os.urandom(26).hex().encode()          # 64 B
    p2 = b"smoke B->A " + os.urandom(26).hex().encode()          # 64 B
    p3 = (b"file A->B " + os.urandom(251).hex().encode())[:512]  # 512 B
    a.dat.sendall(p1)
    step("64 B A->B", b.wait_data(p1, 120))
    b.dat.sendall(p2)
    step("64 B B->A", a.wait_data(p2, 120))
    a.dat.sendall(p3)
    step("512 B A->B", b.wait_data(p3, 180))
    a.send("DISCONNECT")
    step("disconnect", a.wait_line("DISCONNECTED", 90) and b.wait_line("DISCONNECTED", 90))
b.send("LISTEN OFF")
time.sleep(0.5)
print(f"{ts()} RESULT: {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
