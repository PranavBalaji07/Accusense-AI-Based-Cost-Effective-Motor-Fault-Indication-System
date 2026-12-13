#!/usr/bin/env python3
"""
fake_node.py - emulates the AcuSense ESP32 serial output so the dashboard can be
tested without hardware.

Transports (choose one):
  --tcp PORT     default, PORT=7777. In the dashboard type  socket://127.0.0.1:7777
                 (it is already in the port dropdown). Needs nothing but Python.
  --port COMx    open a real serial port, e.g. one half of a com0com virtual
                 pair (fake_node on COM11, dashboard on COM12).
  --stdout       just print the lines (no commands possible)

Scenarios (--scenario, or send the digit while running):
  1 normal        steady vibration, temperature settles around 45 C
  2 bearing       vibration (and kurtosis/crest) rise steadily
  3 overheating   temperature rises steadily
  4 sensor        temperature sensor drops out after 20 s of running

Node commands honoured (same as the firmware): o x r b s
Fake-only commands: 1 2 3 4 = change scenario.

MANUAL VALUES (new): force the readings yourself to flip the engine between healthy
and faulty. Two ways, usable together:
  * Console: just type in the terminal where fake_node.py runs, e.g.
        vib 9        temp 70        rpm 1450      kurt 8       crest 4
        healthy      warn           faulty        hot          auto
        o  x  r  b  s    (same node commands)       show       help
    'temp nan' simulates a dead temperature sensor (-> FAULT after 3 windows).
  * Panel: start with  --gui  for sliders and buttons (needs tkinter, bundled with
    Python on Windows).
Manual values replace the simulated ones; the same WARN/CUT/FAULT rules judge them.
After a CUT or FAULT the node latches: send  r  then  o  to run again.

The safety logic (WARN/CUT/FAULT, 2/3-window confirmation, latch, baseline)
is a Python port of the firmware's rules, using the same placeholder constants.

Student prototype - not a safety-rated system.
"""

from __future__ import annotations

import argparse
import math
import random
import queue
import socket
import sys
import threading
import time
from typing import Optional

import acusense_common as ac

# Same placeholders as acusense_node_v2.ino
TEMP_WARN_C = 55.0
TEMP_CUT_C = 65.0
VIB_WARN_MM_S = 2.8
VIB_CUT_MM_S = 7.1
CUT_CONFIRM = 2
FAULT_CONFIRM = 3
BASELINE_WINDOWS = 10
BASELINE_WARN_FACTOR = 2.0
BASELINE_CUT_FACTOR = 3.5
START_GRACE_WINDOWS = 2
AMBIENT_C = 24.0

SCENARIOS = {"normal": "1", "bearing": "2", "overheating": "3", "sensor": "4"}
SCENARIO_BY_KEY = {v: k for k, v in SCENARIOS.items()}

# Manual-override keys and the (min, max) accepted for each (temp also accepts nan).
MANUAL_LIMITS = {"vib": (0.0, 100.0), "temp": (-40.0, 200.0), "rpm": (0.0, 30000.0),
                 "kurt": (0.0, 100.0), "crest": (0.0, 50.0)}
# One-word presets for the console / panel. "healthy" also clears every override.
PRESETS = {
    "healthy": {},
    "warn": {"vib": 4.0},                                  # above 2.8 mm/s warn level
    "faulty": {"vib": 9.0, "kurt": 9.0, "crest": 4.2},     # above 7.1 mm/s cut level
    "hot": {"temp": 72.0},                                 # above the 65 C cut level
}
CONSOLE_HELP = """\
fake_node manual control (type a line, press Enter):
  vib <mm/s>   temp <C|nan>   rpm <rpm>   kurt <n>   crest <n>   set one reading
  healthy      clear all manual values, back to the normal scenario
  warn         vibration 4 mm/s (WARN)       faulty  vibration 9 mm/s (CUT after 2 windows)
  hot          temperature 72 C (CUT)        auto    clear all manual values
  clear <name> clear one value               show    list current manual values
  normal | bearing | overheating | sensor    switch simulated scenario (clears manual values)
  o x r b s    node commands (motor on/off, reset latch, baseline, status)
  help         this text
After CUT/FAULT the node latches: type r, then o."""


class FakeNode:
    """Pure simulation: call step() once per window, feed commands with command()."""

    def __init__(self, scenario: str = "normal", ramp_s: float = 90.0, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.scenario = scenario
        self.ramp_s = ramp_s
        self.t_ms = 0
        self.motor = 0
        self.state = "OK"
        self.temp_c = AMBIENT_C
        self.run_s = 0.0                 # seconds the motor has been on in this scenario
        self.cut_count = 0
        self.fault_count = 0
        self.grace_left = 0
        self.vib_warn = VIB_WARN_MM_S
        self.vib_cut = VIB_CUT_MM_S
        self.baseline: Optional[float] = None
        self.learning = False
        self.learn_vals: list[float] = []
        self._learn_skip = 0
        self.pending: list[str] = []      # '#' lines queued for output
        self.manual: dict[str, float] = {}   # user-forced readings (see console())
        self.last_vib = 0.0
        self.last_temp = AMBIENT_C

    # ------------------------------------------------------------ commands
    def command(self, ch: str) -> None:
        if ch == "o":
            if self.state in ("CUT", "FAULT"):
                self.pending.append(f"# motor ON refused: state {self.state} is latched (send 'r' first)")
            else:
                self.motor = 1
                self.grace_left = START_GRACE_WINDOWS
                self.cut_count = 0
                self.pending.append("# motor ON")
        elif ch == "x":
            self.motor = 0
            if self.learning:
                self.learning = False
                self.pending.append("# baseline learning aborted: motor off command")
            self.pending.append("# motor OFF (command)")
        elif ch == "r":
            old = self.state
            self.state = "OK"
            self.cut_count = self.fault_count = 0
            self.learning = False
            self.run_s = 0.0 if self.scenario != "normal" else self.run_s
            self.pending.append(f"# reset: state {old} -> OK, motor stays OFF")
        elif ch == "b":
            if not self.motor:
                self.pending.append("# baseline refused: motor is OFF (send 'o' first)")
            elif self.state in ("CUT", "FAULT"):
                self.pending.append(f"# baseline refused: state {self.state} is latched")
            else:
                self.learning = True
                self.learn_vals = []
                self._learn_skip = 1
                self.pending.append(f"# baseline learning started: {BASELINE_WINDOWS} windows")
        elif ch == "s":
            base = "nan" if self.baseline is None else f"{self.baseline:.3f}"
            self.pending.append(f"# STATUS state={self.state} motor={self.motor} axis=X "
                                f"uptime_s={self.t_ms // 1000} (fake_node, scenario={self.scenario})")
            self.pending.append(f"# STATUS vib_warn={self.vib_warn:.3f} vib_cut={self.vib_cut:.3f} mm/s "
                                f"temp_warn={TEMP_WARN_C:.1f} temp_cut={TEMP_CUT_C:.1f} C baseline={base} mm/s")
        elif ch in SCENARIO_BY_KEY:
            self.scenario = SCENARIO_BY_KEY[ch]
            self.run_s = 0.0
            self.pending.append(f"# (fake_node) scenario -> {self.scenario}")
        elif ch.strip():
            self.pending.append(f"# unknown command 0x{ord(ch):02X}")

    # ------------------------------------------------------- manual console
    def console(self, line: str) -> str:
        """Handle one typed line (see CONSOLE_HELP). Returns text for the terminal."""
        words = line.strip().lower().split()
        if not words:
            return ""
        cmd = words[0]
        if len(words) == 1 and len(cmd) == 1 and cmd in "oxrbs1234":
            self.command(cmd)
            return f"sent '{cmd}'"
        if cmd == "help":
            return CONSOLE_HELP
        if cmd == "show":
            return self._describe()
        if cmd in ("auto", "clear") and len(words) == 1:
            self.manual.clear()
            self.pending.append("# (fake_node) manual values cleared")
            return "manual values cleared; simulation is back in control"
        if cmd == "clear" and len(words) == 2:
            if words[1] not in MANUAL_LIMITS:
                return f"unknown value '{words[1]}' (use one of: {', '.join(MANUAL_LIMITS)})"
            self.manual.pop(words[1], None)
            return f"cleared {words[1]}. " + self._describe()
        if cmd in PRESETS:
            self.manual.clear()
            self.manual.update(PRESETS[cmd])
            if cmd == "healthy":
                self.scenario = "normal"
                self.run_s = 0.0
            self.pending.append(f"# (fake_node) preset {cmd}")
            return f"preset '{cmd}'. " + self._describe()
        if cmd in SCENARIOS:
            self.manual.clear()
            self.command(SCENARIOS[cmd])
            return f"scenario '{cmd}', manual values cleared"
        if cmd in MANUAL_LIMITS:
            if len(words) != 2:
                return f"usage: {cmd} <number>"
            try:
                value = float(words[1])
            except ValueError:
                return f"'{words[1]}' is not a number"
            lo, hi = MANUAL_LIMITS[cmd]
            is_nan = math.isnan(value)
            if is_nan and cmd != "temp":
                return "only 'temp' accepts nan"
            if not is_nan and not (lo <= value <= hi):
                return f"{cmd} must be between {lo:g} and {hi:g}"
            self.manual[cmd] = value
            self.pending.append(f"# (fake_node) manual {cmd}={value:g}")
            return f"{cmd} forced to {value:g}. " + self._describe()
        return f"unknown command '{cmd}'. Type help."

    def _describe(self) -> str:
        vals = ", ".join(f"{k}={v:g}" for k, v in self.manual.items()) or "none"
        return (f"manual: {vals} | state={self.state} motor={'ON' if self.motor else 'OFF'} "
                f"scenario={self.scenario}")

    # ---------------------------------------------------------- simulation
    def _physical_values(self, dt_s: float):
        """Simulated values, then any manual overrides applied on top."""
        vib, arms, apk, crest, kurt, temp, rpm = self._sim_values(dt_s)
        m = self.manual
        if not m:
            return vib, arms, apk, crest, kurt, temp, rpm
        rng = self.rng
        if "vib" in m:
            vib = max(0.0, rng.gauss(m["vib"], 0.02 * abs(m["vib"]) + 0.005))
        if "crest" in m:
            crest = m["crest"]
        if "kurt" in m:
            kurt = m["kurt"]
        if "rpm" in m and self.motor:
            rpm = rng.gauss(m["rpm"], 2.0)
        if "temp" in m:
            if math.isnan(m["temp"]):
                temp = float("nan")                   # sensor dead; keep the thermal state
            else:
                self.temp_c = m["temp"]
                temp = m["temp"] + rng.gauss(0, 0.05)
        if "vib" in m or "crest" in m or "rpm" in m:
            f_hz = (rpm / 60.0) if rpm > 0 else 25.0
            arms = vib * 1e-3 * 2 * math.pi * f_hz / 9.80665
            apk = arms * crest
        return vib, arms, apk, crest, kurt, temp, rpm

    def _sim_values(self, dt_s: float):
        """Return (vib, acc_rms, acc_peak, crest, kurt, temp, rpm) for this window."""
        rng = self.rng
        if not self.motor:
            self.temp_c += (AMBIENT_C - self.temp_c) * (1 - math.exp(-dt_s / 150.0))   # cool down
            vib = abs(rng.gauss(0.05, 0.01))
            return vib, vib * 0.0005, vib * 0.002, 4.0, 3.0, self.temp_c, 0.0

        self.run_s += dt_s
        frac = min(1.0, self.run_s / self.ramp_s)
        vib = max(0.2, rng.gauss(1.8, 0.12))
        kurt = rng.gauss(3.0, 0.12)
        crest = rng.gauss(1.5, 0.05)
        target_temp = 45.0

        if self.scenario == "bearing":
            vib += 8.0 * frac
            kurt += 6.0 * frac
            crest += 2.5 * frac
        elif self.scenario == "overheating":
            target_temp = 45.0 + 45.0 * frac
        # first-order thermal response towards the target
        self.temp_c += (target_temp - self.temp_c) * (1 - math.exp(-dt_s / 25.0)) + rng.gauss(0, 0.05)

        temp = self.temp_c
        if self.scenario == "sensor" and self.run_s > 20.0:
            temp = float("nan")                       # DS18B20 returned -127

        rpm = rng.gauss(1450.0, 4.0)
        f_hz = rpm / 60.0
        acc_rms = vib * 1e-3 * 2 * math.pi * f_hz / 9.80665       # sine-like relation v -> a
        return vib, acc_rms, acc_rms * crest, crest, kurt, temp, rpm

    def _safety(self, vib: float, temp: float) -> None:
        temp_bad = math.isnan(temp)
        self.fault_count = self.fault_count + 1 if temp_bad else 0
        cut_vib = (self.grace_left == 0) and vib >= self.vib_cut
        if self.grace_left > 0 and self.motor:
            self.grace_left -= 1
        cut_temp = (not temp_bad) and temp >= TEMP_CUT_C
        any_cut = cut_vib or cut_temp
        any_warn = any_cut or vib >= self.vib_warn or ((not temp_bad) and temp >= TEMP_WARN_C)
        self.cut_count = self.cut_count + 1 if any_cut else 0

        if self.state in ("CUT", "FAULT"):
            return
        if self.fault_count >= FAULT_CONFIRM:
            self.state = "FAULT"
            self._motor_off("FAULT: temperature sensor failure")
        elif self.cut_count >= CUT_CONFIRM:
            self.state = "CUT"
            self._motor_off("CUT: over-temperature" if cut_temp else "CUT: excessive vibration")
        else:
            self.state = "WARN" if any_warn else "OK"

    def _motor_off(self, why: str) -> None:
        if self.motor:
            self.pending.append(f"# motor OFF ({why})")
        self.motor = 0
        self.learning = False
        self.pending.append(f"# state -> {self.state} (latched, send 'r' to reset)")

    def _baseline(self, vib: float) -> None:
        if not self.learning:
            return
        if not self.motor:
            self.learning = False
            return
        if self._learn_skip > 0:
            self._learn_skip -= 1
            return
        self.learn_vals.append(vib)
        if len(self.learn_vals) >= BASELINE_WINDOWS:
            mean = sum(self.learn_vals) / len(self.learn_vals)
            self.baseline = max(mean, 0.5)
            self.vib_warn = self.baseline * BASELINE_WARN_FACTOR
            self.vib_cut = self.baseline * BASELINE_CUT_FACTOR
            self.learning = False
            self.pending.append(f"# BASELINE done: mean={self.baseline:.3f} mm/s -> "
                                f"warn={self.vib_warn:.3f} cut={self.vib_cut:.3f} mm/s")

    def step(self, dt_s: float = 1.024) -> list[str]:
        """Advance one window; returns the lines (info lines first, then the data line)."""
        self.t_ms += int(dt_s * 1000)
        vib, arms, apk, crest, kurt, temp, rpm = self._physical_values(dt_s)
        self.last_vib, self.last_temp = vib, temp
        self._baseline(vib)
        self._safety(vib, temp)

        def f(v: float, d: int) -> str:
            return "nan" if not math.isfinite(v) else f"{v:.{d}f}"

        line = (f"{self.t_ms},{f(vib, 3)},{f(arms, 4)},{f(apk, 4)},{f(crest, 3)},{f(kurt, 3)},"
                f"{f(temp, 2)},{f(rpm, 1)},{self.state},{self.motor}")
        out = self.pending + [line]
        self.pending = []
        return out


# --------------------------------------------------------------------------
# Transports
# --------------------------------------------------------------------------
class StdoutTransport:
    def write(self, data: bytes) -> None:
        sys.stdout.write(data.decode("utf-8", errors="replace"))
        sys.stdout.flush()

    def read(self) -> bytes:
        return b""

    def close(self) -> None:
        pass


class SerialTransport:
    def __init__(self, port: str, baud: int):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0, write_timeout=1)

    def write(self, data: bytes) -> None:
        self.ser.write(data)

    def read(self) -> bytes:
        return self.ser.read(self.ser.in_waiting or 0)

    def close(self) -> None:
        self.ser.close()


class TcpTransport:
    """Accepts one client at a time; survives client disconnects."""

    def __init__(self, port: int):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(1)
        self.srv.setblocking(False)
        self.client: Optional[socket.socket] = None
        self.new_client = False

    def _accept(self) -> None:
        if self.client is None:
            try:
                self.client, addr = self.srv.accept()
                self.client.setblocking(False)
                self.new_client = True
                print(f"client connected from {addr}", file=sys.stderr)
            except BlockingIOError:
                pass

    def write(self, data: bytes) -> None:
        self._accept()
        if self.client is None:
            return
        try:
            self.client.sendall(data)
        except (BlockingIOError, OSError):
            self._drop()

    def read(self) -> bytes:
        self._accept()
        if self.client is None:
            return b""
        try:
            data = self.client.recv(256)
            if data == b"":
                self._drop()
            return data
        except BlockingIOError:
            return b""
        except OSError:
            self._drop()
            return b""

    def _drop(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except OSError:
                pass
        self.client = None
        print("client disconnected", file=sys.stderr)

    def close(self) -> None:
        self._drop()
        self.srv.close()


class ManualPanel:
    """Optional Tk window (--gui): sliders and buttons that drive node.manual."""

    def __init__(self, node: "FakeNode"):
        import tkinter as tk
        self.tk = tk
        self.node = node
        self.root = tk.Tk()
        self.root.title("fake_node - manual control")
        self.root.attributes("-topmost", True)
        self.manual_on = tk.BooleanVar(value=True)
        self.sensor_dead = tk.BooleanVar(value=False)
        tk.Checkbutton(self.root, text="Manual values ON (off = simulated scenario)",
                       variable=self.manual_on).pack(anchor="w", padx=8, pady=(8, 0))
        self.vib = self._slider("Vibration (mm/s)", 0, 15, 0.1, 1.8)
        self.temp = self._slider("Temperature (C)", 20, 90, 0.5, 45.0)
        self.rpm = self._slider("RPM", 0, 3600, 10, 1450)
        tk.Checkbutton(self.root, text="Temperature sensor dead (nan -> FAULT)",
                       variable=self.sensor_dead).pack(anchor="w", padx=8)
        row = tk.Frame(self.root); row.pack(padx=8, pady=4, fill="x")
        for text, vals in (("Healthy", (1.8, 45.0)), ("Warn", (4.0, 45.0)),
                           ("Faulty", (9.0, 45.0)), ("Hot", (1.8, 72.0))):
            tk.Button(row, text=text, command=lambda v=vals: self._preset(*v)).pack(side="left", expand=True, fill="x")
        row2 = tk.Frame(self.root); row2.pack(padx=8, pady=4, fill="x")
        for text, ch in (("Motor ON", "o"), ("Motor OFF", "x"), ("Reset latch", "r")):
            tk.Button(row2, text=text, command=lambda c=ch: node.command(c)).pack(side="left", expand=True, fill="x")
        self.status = tk.Label(self.root, text="", font=("Consolas", 11), anchor="w", justify="left")
        self.status.pack(padx=8, pady=(4, 8), fill="x")

    def _slider(self, label, lo, hi, res, init):
        s = self.tk.Scale(self.root, from_=lo, to=hi, resolution=res, orient="horizontal",
                          label=label, length=320)
        s.set(init)
        s.pack(padx=8, fill="x")
        return s

    def _preset(self, vib, temp):
        self.manual_on.set(True)
        self.sensor_dead.set(False)
        self.vib.set(vib)
        self.temp.set(temp)

    def update(self) -> None:
        """Call regularly from the main loop; raises tkinter.TclError once the window is closed."""
        n = self.node
        if self.manual_on.get():
            n.manual["vib"] = float(self.vib.get())
            n.manual["rpm"] = float(self.rpm.get())
            n.manual["temp"] = float("nan") if self.sensor_dead.get() else float(self.temp.get())
        else:
            for k in ("vib", "rpm", "temp"):
                n.manual.pop(k, None)
        t = "nan" if math.isnan(n.last_temp) else f"{n.last_temp:.1f}"
        self.status.config(text=f"state: {n.state}   motor: {'ON' if n.motor else 'OFF'}\n"
                                f"vib {n.last_vib:.2f} mm/s   temp {t} C")
        self.root.update()


def _start_console_thread(q: "queue.Queue[str]") -> None:
    """Read typed lines from the terminal without blocking the main loop."""
    def worker() -> None:
        try:
            for line in sys.stdin:
                q.put(line)
        except Exception:
            pass
    threading.Thread(target=worker, daemon=True).start()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fake AcuSense node (serial output emulator).")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="normal")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--tcp", type=int, nargs="?", const=7777, default=None, metavar="PORT")
    g.add_argument("--port", help="real serial port, e.g. COM11 (one end of a virtual pair)")
    g.add_argument("--stdout", action="store_true")
    ap.add_argument("--baud", type=int, default=ac.BAUD_RATE)
    ap.add_argument("--period", type=float, default=1.0, help="seconds between lines (default 1.0)")
    ap.add_argument("--ramp-s", type=float, default=90.0, help="seconds for a fault to develop")
    ap.add_argument("--motor-on", action="store_true", help="start with the motor running (real node starts OFF)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gui", action="store_true", help="open the manual-control window (sliders)")
    ap.add_argument("--no-console", action="store_true", help="do not read typed commands from the terminal")
    ap.add_argument("--max-lines", type=int, default=0, help="exit after N data lines (0 = run forever)")
    args = ap.parse_args(argv)

    if args.port:
        transport = SerialTransport(args.port, args.baud)
        where = f"serial port {args.port}"
    elif args.stdout:
        transport = StdoutTransport()
        where = "stdout"
    else:
        port = args.tcp if args.tcp is not None else 7777
        transport = TcpTransport(port)
        where = f"TCP 127.0.0.1:{port}  (dashboard port: socket://127.0.0.1:{port})"
    print(f"fake_node: scenario={args.scenario}, output on {where}. Ctrl+C to stop.", file=sys.stderr)

    node = FakeNode(args.scenario, args.ramp_s, args.seed)
    if args.motor_on:
        node.command("o")
        node.pending.clear()

    panel = None
    if args.gui:
        try:
            panel = ManualPanel(node)
        except Exception as exc:                      # no tkinter / no display
            print(f"fake_node: --gui unavailable ({exc}); using the console only", file=sys.stderr)
    console_q: "queue.Queue[str]" = queue.Queue()
    if not args.no_console and sys.stdin is not None and sys.stdin.isatty():
        _start_console_thread(console_q)
        print("fake_node: type 'help' for manual commands (vib 9, temp 70, healthy, faulty ...)", file=sys.stderr)

    header_sent = False
    next_t = time.monotonic()
    count = 0
    try:
        while True:
            # commands (any time, not only once per period)
            for ch in transport.read().decode("ascii", errors="ignore"):
                node.command(ch)
            while not console_q.empty():
                msg = node.console(console_q.get_nowait())
                if msg:
                    print(msg, file=sys.stderr)
            if panel is not None:
                try:
                    panel.update()
                except Exception:                     # window closed
                    panel = None
            if getattr(transport, "new_client", False):
                transport.new_client = False      # a new TCP client = "the board just booted"
                header_sent = False
            if not header_sent:
                transport.write((",".join(ac.NODE_COLUMNS) + "\n").encode())
                transport.write(b"# fake_node: AcuSense node emulator, NOT real hardware\n")
                header_sent = True
            now = time.monotonic()
            if now >= next_t:
                next_t += args.period
                if next_t < now - 5:
                    next_t = now + args.period
                for line in node.step(1.024):
                    transport.write((line + "\n").encode())
                count += 1
                if args.max_lines and count >= args.max_lines:
                    break
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        transport.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
