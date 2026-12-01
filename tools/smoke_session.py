#!/usr/bin/env python3
"""
smoke_session.py — Two-board ARQ session smoke test over USB CDC-NCM.

One board listens, the other connects at BW500; 64 B goes each way, then a file (512 B by default) from caller
to callee over the data ports (:8301), and the caller disconnects. Command traffic is on :8300.
Exits 0 when every step of every session passes.

Usage:
  ./tools/smoke_session.py [--caller A|B|alt] [--file-bytes N] [--repeat N]

  --caller alt swaps the calling board each session (A first).
"""
import argparse
import os
import socket
import sys
import threading
import time

BOARDS = {"A": ("192.168.138.1", "N0AAA"), "B": ("192.168.178.1", "N0BBB")}
T0 = time.time()


def ts():
    return f"{time.time() - T0:6.1f}s"


class Tnc:
    def __init__(self, name):
        ip, self.call = BOARDS[name]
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
                if line and line != "IAMALIVE" and not line.startswith("BUFFER"):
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

    def mark(self):
        with self.lock:
            return len(self.lines)

    def wait_line(self, prefix, timeout, since=0):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                for l in self.lines[since:]:
                    if l.startswith(prefix):
                        return l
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


def payload(tag, n):
    return (tag.encode() + b" " + os.urandom(n).hex().encode())[:n]


def session(caller, callee, file_bytes):
    """One session, caller -> callee. Returns True when every step passed."""
    ok = True

    def step(name, cond):
        nonlocal ok
        print(f"{ts()} {'PASS' if cond else 'FAIL'}: {name}", flush=True)
        ok = ok and bool(cond)
        return cond

    callee.send("LISTEN ON")
    mc, me = caller.mark(), callee.mark()
    caller.send(f"CONNECT {caller.call} {callee.call}")
    if step(f"connect {caller.name}->{callee.name}",
            caller.wait_line("CONNECTED", 90, mc) and callee.wait_line("CONNECTED", 90, me)):
        p1 = payload(f"smoke {caller.name}->{callee.name}", 64)
        p2 = payload(f"smoke {callee.name}->{caller.name}", 64)
        p3 = payload(f"file {caller.name}->{callee.name}", file_bytes)
        caller.dat.sendall(p1)
        step(f"64 B {caller.name}->{callee.name}", callee.wait_data(p1, 120))
        callee.dat.sendall(p2)
        step(f"64 B {callee.name}->{caller.name}", caller.wait_data(p2, 120))
        caller.dat.sendall(p3)
        step(f"{file_bytes} B {caller.name}->{callee.name}", callee.wait_data(p3, 180 + file_bytes // 8))
        mc, me = caller.mark(), callee.mark()
        caller.send("DISCONNECT")
        step("disconnect", caller.wait_line("DISCONNECTED", 90, mc) and callee.wait_line("DISCONNECTED", 90, me))
    if not ok:  # leave both boards idle for the next session: a half-closed session answers CONNECT with WRONG
        caller.send("ABORT")
        callee.send("ABORT")
        time.sleep(3)
    callee.send("LISTEN OFF")
    time.sleep(0.5)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--caller", choices=["A", "B", "alt"], default="A")
    ap.add_argument("--file-bytes", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    tnc = {name: Tnc(name) for name in BOARDS}
    for t in tnc.values():
        t.send(f"MYCALL {t.call}")
        t.send("BW500")
        t.send("VERSION")
    ok = bool(tnc["A"].wait_line("VERSION", 5) and tnc["B"].wait_line("VERSION", 5))
    print(f"{ts()} {'PASS' if ok else 'FAIL'}: both boards answer VERSION", flush=True)

    results = []
    for i in range(args.repeat):
        first = args.caller if args.caller != "alt" else ("A" if i % 2 == 0 else "B")
        other = "B" if first == "A" else "A"
        print(f"{ts()} --- session {i + 1}/{args.repeat}: {first} calls {other}", flush=True)
        results.append(session(tnc[first], tnc[other], args.file_bytes))
    ok = ok and all(results)
    print(f"{ts()} RESULT: {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)} sessions passed)", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
