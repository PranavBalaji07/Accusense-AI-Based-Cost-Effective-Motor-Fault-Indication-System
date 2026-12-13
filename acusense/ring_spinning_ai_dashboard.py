#!/usr/bin/env python3
"""
AcuSense dashboard (Tkinter) - live view of the ESP32 node + ML fault prediction.

This replaces the old "ring spinning AI dashboard". What stayed:
  * model loading from a joblib *bundle dict*
  * manual entry panel
  * colour-coded alert
What changed:
  * features/labels are read from the bundle (vibration mm/s + temperature C);
    the old 14 digital-twin features are gone
  * Live mode: pyserial in a background thread + queue (Tk is never blocked)
  * Record button writes labelled CSV rows for later retraining
  * optional ADVISORY auto-cut on ML alarm

STUDENT PROTOTYPE - NOT A SAFETY-RATED SYSTEM. The thresholds on the ESP32 and
the hardware e-stop are the real protection; the ML model is advisory.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import queue
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import serial
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from serial.tools import list_ports

import acusense_common as ac

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "acusense_model.joblib"
RECORDINGS_DIR = SCRIPT_DIR / "recordings"

PLOT_WINDOW_S = 300                 # rolling plot: last 5 minutes
STALE_AFTER_S = 3.0                 # no data for this long => "NO DATA"
AUTOCUT_PROB = 0.8                  # advisory auto-cut: min probability ...
AUTOCUT_WINDOWS = 3                 # ... for this many consecutive windows
POLL_MS = 50                        # how often Tk drains the serial queue
FAKE_NODE_URL = "socket://127.0.0.1:7777"

REC_LABELS = ("healthy", "bearing_fault", "overheating", "other")
REC_COLUMNS = ["pc_time_iso"] + list(ac.NODE_COLUMNS) + ["label"]

CLASS_COLORS = {0: "#2e9e4f", 1: "#e67e22", 2: "#d63031"}
STATE_COLORS = {"OK": "#2e9e4f", "WARN": "#f1c40f", "CUT": "#d63031", "FAULT": "#8e1b1b"}
GREY = "#7f8c8d"


# ==========================================================================
# Serial worker thread
# ==========================================================================
class SerialWorker(threading.Thread):
    """Reads lines from the node and writes single-char commands.

    All results are pushed to ``out_q`` as (worker_id, kind, payload) tuples:
        "connected" -> port name        "line" -> text
        "error" -> message              "disconnected" -> reason
    The thread never touches Tk.
    """

    def __init__(self, worker_id: int, port: str, baud: int, out_q: "queue.Queue"):
        super().__init__(daemon=True, name=f"serial-{worker_id}")
        self.worker_id = worker_id
        self.port = port
        self.baud = baud
        self.out_q = out_q
        self.cmd_q: "queue.Queue[bytes]" = queue.Queue()
        self._stop_evt = threading.Event()

    def stop(self) -> None:
        self._stop_evt.set()

    def send(self, data: bytes) -> None:
        self.cmd_q.put(data)

    def _emit(self, kind: str, payload) -> None:
        self.out_q.put((self.worker_id, kind, payload))

    def run(self) -> None:
        reason = "closed"
        ser = None
        try:
            # serial_for_url accepts "COM5" as well as "socket://host:port"
            # (used with fake_node.py when no hardware / no virtual COM pair exists).
            ser = serial.serial_for_url(self.port, do_not_open=True)
            ser.baudrate = self.baud
            ser.timeout = 0.1
            ser.write_timeout = 1.0
            try:
                # Keep DTR/RTS low: on ESP32-S3 native USB the DTR/RTS pattern
                # can reset the board (or enter the bootloader).
                ser.dtr = False
                ser.rts = False
            except (AttributeError, OSError, NotImplementedError):
                pass
            ser.open()
        except (serial.SerialException, OSError, ValueError) as exc:
            self._emit("error", f"Cannot open {self.port}: {exc}")
            self._emit("disconnected", "open failed")
            return

        self._emit("connected", self.port)
        buf = bytearray()
        try:
            while not self._stop_evt.is_set():
                # 1) outgoing commands
                try:
                    while True:
                        ser.write(self.cmd_q.get_nowait())
                except queue.Empty:
                    pass
                # 2) incoming bytes; own line splitter because readline() can
                #    return half a line when the timeout expires
                chunk = ser.read(ser.in_waiting or 1)
                if chunk:
                    buf.extend(chunk)
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            break
                        raw = bytes(buf[:nl])
                        del buf[: nl + 1]
                        self._emit("line", raw.decode("utf-8", errors="replace").rstrip("\r"))
                    if len(buf) > 4096:          # garbage without newline: don't grow forever
                        buf.clear()
        except (serial.SerialException, OSError) as exc:
            reason = f"connection lost: {exc}"
        finally:
            try:
                if ser is not None:
                    ser.close()
            except Exception:
                pass
            self._emit("disconnected", reason)


# ==========================================================================
# Dashboard
# ==========================================================================
class Dashboard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AcuSense - condition monitoring dashboard (prototype, not safety-rated)")
        self.geometry("1180x860")
        self.minsize(1000, 760)

        # model
        self.bundle: Optional[dict] = None
        self.node_columns: list[str] = list(ac.NODE_COLUMNS)

        # serial
        self.event_q: "queue.Queue" = queue.Queue()
        self.worker: Optional[SerialWorker] = None
        self.worker_counter = 0
        self.connected = False
        self.disconnecting = False
        self.last_rx = 0.0
        self.malformed_lines = 0

        # live data
        self.history: deque = deque()          # (t_monotonic, vib, temp)
        self.last_sample: Optional[ac.Sample] = None
        self.autocut = ac.AutoCutMonitor(AUTOCUT_PROB, AUTOCUT_WINDOWS)

        # recording
        self.rec_file = None
        self.rec_writer = None
        self.rec_rows = 0
        self.rec_path: Optional[Path] = None

        self._build_ui()
        self.refresh_ports()
        if DEFAULT_MODEL_PATH.is_file():
            self.load_model(DEFAULT_MODEL_PATH, interactive=False)
        else:
            self.model_info.set("No model loaded. Train one with train_model.py, then use 'Load model...'.")
        self._update_banner()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(POLL_MS, self._poll_events)
        self.after(1000, self._tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        # Banner (hidden unless there is a model/node mismatch)
        self.banner = tk.Label(self, text="", bg="#c0392b", fg="white", justify="left",
                               anchor="w", wraplength=1100, font=("Segoe UI", 10, "bold"), padx=8, pady=4)
        self.banner.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.banner.grid_remove()

        # ---------------- left column ----------------
        left = ttk.Frame(self, padding=6)
        left.grid(row=1, column=0, sticky="ns")

        mf = ttk.LabelFrame(left, text="Model", padding=6)
        mf.pack(fill="x", pady=3)
        self.model_info = tk.StringVar()
        ttk.Label(mf, textvariable=self.model_info, wraplength=300, justify="left").pack(anchor="w")
        ttk.Button(mf, text="Load model...", command=self.on_load_model).pack(anchor="w", pady=(4, 0))

        cf = ttk.LabelFrame(left, text="Live connection (115200 baud)", padding=6)
        cf.pack(fill="x", pady=3)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(cf, textvariable=self.port_var, width=38)
        self.port_combo.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(cf, text="Refresh", command=self.refresh_ports).grid(row=1, column=0, sticky="ew", pady=3, padx=(0, 2))
        self.connect_btn = ttk.Button(cf, text="Connect", command=self.on_connect_toggle)
        self.connect_btn.grid(row=1, column=1, sticky="ew", pady=3, padx=(2, 0))
        self.conn_var = tk.StringVar(value="Disconnected")
        ttk.Label(cf, textvariable=self.conn_var, wraplength=300).grid(row=2, column=0, columnspan=2, sticky="w")
        cf.columnconfigure(0, weight=1)
        cf.columnconfigure(1, weight=1)

        nf = ttk.LabelFrame(left, text="Node controls", padding=6)
        nf.pack(fill="x", pady=3)
        self.ctrl_buttons = []
        for i, (text, cmd) in enumerate((
                ("Motor ON (o)", "o"), ("Motor OFF (x)", "x"),
                ("Reset latch (r)", "r"), ("Learn baseline (b)", "b"),
                ("Query status (s)", "s"))):
            b = ttk.Button(nf, text=text, command=lambda c=cmd: self.send_cmd(c))
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
            self.ctrl_buttons.append(b)
        nf.columnconfigure(0, weight=1)
        nf.columnconfigure(1, weight=1)

        af = ttk.LabelFrame(left, text="ML auto-cut", padding=6)
        af.pack(fill="x", pady=3)
        self.autocut_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(af, text="Auto-cut on ML alarm", variable=self.autocut_var,
                        command=self.autocut.reset).pack(anchor="w")
        ttk.Label(af, wraplength=300, justify="left", foreground="#a04000",
                  text=("ADVISORY ONLY. Sends 'x' if a non-healthy class has p >= 0.8 for 3 consecutive "
                        "windows. The ESP32 thresholds and the hardware e-stop are the real protection.")
                  ).pack(anchor="w")

        rf = ttk.LabelFrame(left, text="Record labelled data", padding=6)
        rf.pack(fill="x", pady=3)
        self.rec_label_var = tk.StringVar(value=REC_LABELS[0])
        self.rec_combo = ttk.Combobox(rf, textvariable=self.rec_label_var, values=REC_LABELS, state="readonly", width=18)
        self.rec_combo.grid(row=0, column=0, sticky="w")
        self.rec_btn = ttk.Button(rf, text="Record", command=self.on_record_toggle)
        self.rec_btn.grid(row=0, column=1, padx=6)
        self.rec_var = tk.StringVar(value="Not recording")
        ttk.Label(rf, textvariable=self.rec_var, wraplength=300, justify="left").grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # ---------------- right column ----------------
        right = ttk.Frame(self, padding=6)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)
        right.rowconfigure(3, weight=1)

        self.ml_label = tk.Label(right, text="--", font=("Segoe UI", 24, "bold"), bg=GREY, fg="white", height=2)
        self.ml_label.grid(row=0, column=0, sticky="nsew", padx=(0, 3))
        self.node_label = tk.Label(right, text="NODE: --", font=("Segoe UI", 24, "bold"), bg=GREY, fg="white", height=2)
        self.node_label.grid(row=0, column=1, sticky="nsew", padx=(3, 0))
        ttk.Label(right, text="ML prediction (advisory)").grid(row=1, column=0, sticky="w")
        ttk.Label(right, text="ESP32 safety state (authoritative)").grid(row=1, column=1, sticky="w")

        # live numbers
        nums = ttk.Frame(right)
        nums.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        self.live_vars = {}
        for i, (key, title) in enumerate((("vib", "Vibration"), ("temp", "Temperature"), ("rpm", "RPM"),
                                          ("state", "State"), ("motor", "Motor"))):
            box = ttk.LabelFrame(nums, text=title, padding=4)
            box.grid(row=0, column=i, sticky="ew", padx=2)
            nums.columnconfigure(i, weight=1)
            var = tk.StringVar(value="--")
            ttk.Label(box, textvariable=var, font=("Segoe UI", 16, "bold")).pack()
            self.live_vars[key] = var

        # probabilities + plot
        mid = ttk.Frame(right)
        mid.grid(row=3, column=0, columnspan=2, sticky="nsew")
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(1, weight=1)
        self.prob_frame = ttk.LabelFrame(mid, text="Class probabilities", padding=4)
        self.prob_frame.grid(row=0, column=0, sticky="ew")
        self.prob_widgets: dict = {}

        self.fig = Figure(figsize=(7, 3.4), dpi=100)
        self.ax_v = self.fig.add_subplot(111)
        self.ax_t = self.ax_v.twinx()
        (self.line_v,) = self.ax_v.plot([], [], color="#2980b9", label="vibration (mm/s)")
        (self.line_t,) = self.ax_t.plot([], [], color="#d35400", label="temperature (C)")
        self.ax_v.set_xlabel("seconds (0 = now)")
        self.ax_v.set_ylabel("vibration (mm/s)", color="#2980b9")
        self.ax_t.set_ylabel("temperature (C)", color="#d35400")
        self.ax_v.set_xlim(-PLOT_WINDOW_S, 0)
        self.ax_v.grid(True, alpha=0.3)
        self.ax_v.legend(handles=[self.line_v, self.line_t], loc="upper left", fontsize=8)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=mid)
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")

        # ---------------- bottom: manual + log ----------------
        bottom = ttk.Frame(self, padding=6)
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew")
        bottom.columnconfigure(1, weight=1)

        man = ttk.LabelFrame(bottom, text="Manual entry (no hardware needed)", padding=6)
        man.grid(row=0, column=0, sticky="ns")
        ttk.Label(man, text="Vibration (mm/s)").grid(row=0, column=0, sticky="w")
        ttk.Label(man, text="Temperature (C)").grid(row=1, column=0, sticky="w")
        self.man_vib = tk.StringVar(value="2.0")
        self.man_temp = tk.StringVar(value="45")
        ttk.Entry(man, textvariable=self.man_vib, width=10).grid(row=0, column=1, padx=4, pady=2)
        ttk.Entry(man, textvariable=self.man_temp, width=10).grid(row=1, column=1, padx=4, pady=2)
        ttk.Button(man, text="Predict", command=self.on_manual_predict).grid(row=2, column=0, columnspan=2, sticky="ew", pady=3)
        self.man_result = tk.Label(man, text="--", font=("Segoe UI", 12, "bold"), bg=GREY, fg="white", width=26, height=2, wraplength=220)
        self.man_result.grid(row=3, column=0, columnspan=2, sticky="ew")

        logf = ttk.LabelFrame(bottom, text="Node messages / log", padding=4)
        logf.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        logf.columnconfigure(0, weight=1)
        self.log_text = tk.Text(logf, height=8, state="disabled", wrap="word", font=("Consolas", 9))
        sb = ttk.Scrollbar(logf, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        self._set_connected_ui(False)

    # ------------------------------------------------------------ helpers
    def log(self, text: str) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{stamp}] {text}\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 500:
            self.log_text.delete("1.0", f"{lines - 500}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    @staticmethod
    def _fmt(value: float, fmt: str, unit: str = "") -> str:
        return "--" if value is None or not math.isfinite(value) else f"{value:{fmt}}{unit}"

    def _set_connected_ui(self, connected: bool) -> None:
        self.connected = connected
        self.connect_btn.configure(text="Disconnect" if connected else "Connect",
                                   state="disabled" if self.disconnecting else "normal")
        for b in self.ctrl_buttons:
            b.configure(state="normal" if connected else "disabled")

    # -------------------------------------------------------------- model
    def on_load_model(self) -> None:
        path = filedialog.askopenfilename(title="Select model bundle", initialdir=str(SCRIPT_DIR),
                                          filetypes=[("joblib bundle", "*.joblib"), ("All files", "*.*")])
        if path:
            self.load_model(Path(path), interactive=True)

    def load_model(self, path: Path, interactive: bool) -> None:
        try:
            bundle = ac.load_bundle(path)
        except ac.BundleError as exc:
            self.model_info.set(f"Model NOT loaded: {exc}")
            self.log(f"model error: {exc}")
            if interactive:
                messagebox.showerror("Model", str(exc))
            return
        self.bundle = bundle
        self.autocut.reset()
        self.model_info.set(f"{path.name}\nclasses: {[ac.class_name(bundle, c) for c in bundle['classes']]}\n"
                            f"features: {bundle['features']}\ntrained on: {bundle['trained_on']}\n"
                            f"created: {bundle['created_utc']}")
        self.log(f"model loaded: {path.name}")
        self._rebuild_prob_widgets()
        self._update_banner()

    def _update_banner(self) -> None:
        problems = []
        if self.bundle is not None:
            problems += ac.feature_map_mismatches(self.bundle, self.node_columns)
            try:
                import sklearn
                if self.bundle.get("sklearn_version") != sklearn.__version__:
                    problems.append(f"model was saved with scikit-learn {self.bundle.get('sklearn_version')}, "
                                    f"this PC runs {sklearn.__version__}")
            except ImportError:
                pass
        if problems:
            self.banner.configure(text="MODEL / NODE MISMATCH:  " + "  |  ".join(problems))
            self.banner.grid()
        else:
            self.banner.grid_remove()

    def _rebuild_prob_widgets(self) -> None:
        for child in self.prob_frame.winfo_children():
            child.destroy()
        self.prob_widgets.clear()
        if self.bundle is None:
            return
        for i, cid in enumerate(self.bundle["classes"]):
            ttk.Label(self.prob_frame, text=ac.class_name(self.bundle, cid), width=16).grid(row=i, column=0, sticky="w")
            bar = ttk.Progressbar(self.prob_frame, maximum=100, length=300)
            bar.grid(row=i, column=1, padx=4, pady=1, sticky="ew")
            pct = tk.StringVar(value="--")
            ttk.Label(self.prob_frame, textvariable=pct, width=7).grid(row=i, column=2)
            self.prob_widgets[cid] = (bar, pct)
        self.prob_frame.columnconfigure(1, weight=1)

    def _show_probs(self, probs: Optional[dict]) -> None:
        for cid, (bar, pct) in self.prob_widgets.items():
            if probs is None or cid not in probs:
                bar["value"] = 0
                pct.set("--")
            else:
                bar["value"] = 100.0 * probs[cid]
                pct.set(f"{100.0 * probs[cid]:.1f} %")

    def _set_ml_label(self, text: str, color: str) -> None:
        self.ml_label.configure(text=text, bg=color)

    # ------------------------------------------------------------- manual
    def on_manual_predict(self) -> None:
        if self.bundle is None:
            self.man_result.configure(text="Load a model first", bg=GREY)
            return
        try:
            vib = float(self.man_vib.get().strip().replace(",", "."))
            temp = float(self.man_temp.get().strip().replace(",", "."))
        except ValueError:
            self.man_result.configure(text="Enter numbers only", bg=GREY)
            return
        if vib < 0 or not (-50 <= temp <= 300):
            self.man_result.configure(text="Value out of range", bg=GREY)
            return
        result = ac.predict_row(self.bundle, vib, temp)
        if result is None:
            self.man_result.configure(text="Invalid input", bg=GREY)
            return
        cid, probs = result
        self.man_result.configure(text=f"{ac.class_name(self.bundle, cid)}\n({100 * probs[cid]:.0f} %)",
                                  bg=CLASS_COLORS.get(cid, GREY))
        self._show_probs(probs)

    # ------------------------------------------------------------- serial
    def refresh_ports(self) -> None:
        items = [f"{p.device} - {p.description}" for p in sorted(list_ports.comports())]
        items.append(f"{FAKE_NODE_URL} - fake_node.py (no hardware)")
        self.port_combo["values"] = items
        if not self.port_var.get() and items:
            self.port_var.set(items[0])

    def on_connect_toggle(self) -> None:
        if self.connected and self.worker is not None:
            self.disconnecting = True
            self.worker.stop()          # worker emits "disconnected" within ~0.1 s; no join => Tk never blocks
            self.conn_var.set("Disconnecting...")
            self._set_connected_ui(True)
            return
        text = self.port_var.get().strip()
        if not text:
            messagebox.showinfo("Connect", "Select or type a COM port first.")
            return
        port = text.split(" - ")[0].strip()
        self.worker_counter += 1
        self.worker = SerialWorker(self.worker_counter, port, ac.BAUD_RATE, self.event_q)
        self.conn_var.set(f"Connecting to {port}...")
        self.connect_btn.configure(state="disabled")
        self.worker.start()

    def send_cmd(self, cmd: str) -> None:
        if not self.connected or self.worker is None:
            self.log("not connected - command ignored")
            return
        self.worker.send(cmd.encode("ascii"))
        self.log(f"sent '{cmd}'")

    def _poll_events(self) -> None:
        """Drain the serial queue on the Tk thread (bounded work per call)."""
        try:
            for _ in range(200):
                wid, kind, payload = self.event_q.get_nowait()
                current = self.worker.worker_id if self.worker is not None else None
                if wid != current:
                    continue                      # stale event from an old connection
                if kind == "connected":
                    self.disconnecting = False
                    self.conn_var.set(f"Connected: {payload}")
                    self._set_connected_ui(True)
                    self.malformed_lines = 0
                    self.node_columns = list(ac.NODE_COLUMNS)
                    self.log(f"connected to {payload}")
                    self.worker.send(b"s")        # ask for status; also proves the link works
                elif kind == "line":
                    self._handle_line(payload)
                elif kind == "error":
                    self.log(str(payload))
                    self.conn_var.set(str(payload))
                elif kind == "disconnected":
                    self._on_disconnected(str(payload))
        except queue.Empty:
            pass
        self.after(POLL_MS, self._poll_events)

    def _on_disconnected(self, reason: str) -> None:
        self.log(f"disconnected ({reason})")
        if self.rec_file is not None:
            self.stop_recording(f"stopped: {reason}")
        self.worker = None
        self.disconnecting = False
        self._set_connected_ui(False)
        if not self.conn_var.get().startswith("Cannot open"):
            self.conn_var.set(f"Disconnected ({reason})")
        self.node_label.configure(text="NODE: OFFLINE", bg=GREY)
        self._set_ml_label("--", GREY)
        self._show_probs(None)
        self.autocut.reset()
        for var in self.live_vars.values():
            var.set("--")

    def _handle_line(self, text: str) -> None:
        if ac.is_info_line(text):
            self.log("node: " + text.lstrip("# ").strip())
            return
        if ac.is_header_line(text):
            self.node_columns = ac.parse_header(text)
            self._update_banner()
            return
        sample = ac.parse_data_line(text)
        if sample is None:
            if text.strip():
                self.malformed_lines += 1
                if self.malformed_lines <= 5:
                    self.log(f"ignored malformed line: {text[:60]!r}")
            return
        self._on_sample(sample)

    # ------------------------------------------------------------- sample
    def _on_sample(self, s: ac.Sample) -> None:
        now = time.monotonic()
        self.last_rx = now
        self.last_sample = s
        self.live_vars["vib"].set(self._fmt(s.vib_mm_s, ".2f", " mm/s"))
        self.live_vars["temp"].set(self._fmt(s.temp_c, ".1f", " C"))
        self.live_vars["rpm"].set(self._fmt(s.rpm, ".0f"))
        self.live_vars["state"].set(s.state)
        self.live_vars["motor"].set("ON" if s.motor else "OFF")
        self.node_label.configure(text=f"NODE: {s.state}", bg=STATE_COLORS.get(s.state, GREY),
                                  fg="black" if s.state == "WARN" else "white")

        self.history.append((now, s.vib_mm_s, s.temp_c))
        while self.history and now - self.history[0][0] > PLOT_WINDOW_S:
            self.history.popleft()

        self._predict_live(s)

        if self.rec_writer is not None:
            self._write_record(s)

    def _predict_live(self, s: ac.Sample) -> None:
        if self.bundle is None:
            self._set_ml_label("No model loaded", GREY)
            return
        if not s.motor:
            # The model learned running-machine behaviour; vib ~ 0 is out of distribution.
            self._set_ml_label("Motor OFF - idle", GREY)
            self._show_probs(None)
            self.autocut.reset()
            return
        result = ac.predict_row(self.bundle, s.vib_mm_s, s.temp_c)
        if result is None:
            self._set_ml_label("No valid data", GREY)
            self._show_probs(None)
            self.autocut.reset()
            return
        cid, probs = result
        self._set_ml_label(f"{ac.class_name(self.bundle, cid)}  ({100 * probs[cid]:.0f} %)",
                           CLASS_COLORS.get(cid, GREY))
        self._show_probs(probs)

        if self.autocut_var.get():
            if self.autocut.update(cid, probs[cid]):
                self.send_cmd("x")
                self.log(f"AUTO-CUT (advisory): {ac.class_name(self.bundle, cid)} p={probs[cid]:.2f} "
                         f"for {AUTOCUT_WINDOWS} windows -> motor OFF sent")
        else:
            self.autocut.reset()

    # ----------------------------------------------------------- recording
    def on_record_toggle(self) -> None:
        if self.rec_file is not None:
            self.stop_recording("stopped")
            return
        if not self.connected:
            messagebox.showinfo("Record", "Connect to the node first.")
            return
        label = self.rec_label_var.get()
        try:
            RECORDINGS_DIR.mkdir(exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.rec_path = RECORDINGS_DIR / f"acusense_rec_{stamp}_{label}.csv"
            self.rec_file = open(self.rec_path, "w", newline="", encoding="utf-8")
            self.rec_writer = csv.writer(self.rec_file)
            self.rec_writer.writerow(REC_COLUMNS)
        except OSError as exc:
            self.rec_file = None
            self.rec_writer = None
            messagebox.showerror("Record", f"Cannot create file: {exc}")
            return
        self.rec_rows = 0
        self.rec_combo.configure(state="disabled")     # label must not change mid-file
        self.rec_btn.configure(text="Stop recording")
        self.rec_var.set(f"Recording '{label}' -> {self.rec_path.name}")
        self.log(f"recording started: {self.rec_path}")

    def _write_record(self, s: ac.Sample) -> None:
        def f(v: float) -> str:
            return "nan" if not math.isfinite(v) else f"{v:.4f}"
        try:
            self.rec_writer.writerow([dt.datetime.now().isoformat(timespec="milliseconds"), s.ms,
                                      f(s.vib_mm_s), f(s.acc_rms_g), f(s.acc_peak_g), f(s.crest),
                                      f(s.kurtosis), f(s.temp_c), f(s.rpm), s.state, s.motor,
                                      self.rec_label_var.get()])
            self.rec_file.flush()                       # survive a crash / unplug
            self.rec_rows += 1
            self.rec_var.set(f"Recording '{self.rec_label_var.get()}': {self.rec_rows} rows -> {self.rec_path.name}")
        except OSError as exc:
            self.stop_recording(f"write error: {exc}")

    def stop_recording(self, why: str) -> None:
        try:
            if self.rec_file is not None:
                self.rec_file.close()
        except OSError:
            pass
        name = self.rec_path.name if self.rec_path else "?"
        self.rec_file = None
        self.rec_writer = None
        self.rec_combo.configure(state="readonly")
        self.rec_btn.configure(text="Record")
        self.rec_var.set(f"Recording {why}: {self.rec_rows} rows saved to {name}")
        self.log(f"recording {why}: {self.rec_rows} rows -> {name}")

    # ---------------------------------------------------------- 1 Hz tick
    def _tick(self) -> None:
        now = time.monotonic()
        if self.connected and self.last_rx and now - self.last_rx > STALE_AFTER_S:
            self.node_label.configure(text="NODE: NO DATA", bg=GREY, fg="white")
        # slide the 5-minute window and redraw
        if self.history:
            xs = [t - now for (t, _, _) in self.history]
            self.line_v.set_data(xs, [v for (_, v, _) in self.history])
            self.line_t.set_data(xs, [tc for (_, _, tc) in self.history])
            for ax in (self.ax_v, self.ax_t):
                ax.relim()
                ax.autoscale_view(scalex=False)
            self.ax_v.set_xlim(-PLOT_WINDOW_S, 0)
            self.canvas.draw_idle()
        self.after(1000, self._tick)

    # --------------------------------------------------------------- exit
    def on_close(self) -> None:
        if self.rec_file is not None:
            self.stop_recording("stopped (app closed)")
        if self.worker is not None:
            self.worker.stop()
        self.destroy()


def main() -> None:
    Dashboard().mainloop()


if __name__ == "__main__":
    main()
