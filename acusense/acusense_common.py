"""
acusense_common.py - pure-Python helpers shared by the dashboard, the fake
node, the training script and the tests.

Nothing in here imports tkinter or touches hardware, so it can be unit-tested
on any machine.

STUDENT PROTOTYPE - not a safety-rated system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Serial protocol (must match acusense_node_v2.ino)
# --------------------------------------------------------------------------

BAUD_RATE = 115200

#: Column order of every data line sent by the node.
NODE_COLUMNS: tuple[str, ...] = (
    "ms", "vib_mm_s", "acc_rms_g", "acc_peak_g", "crest", "kurtosis",
    "temp_c", "rpm", "state", "motor",
)

#: Node safety states, in severity order.
NODE_STATES: tuple[str, ...] = ("OK", "WARN", "CUT", "FAULT")

#: Feature keys the node can provide to a model through ``feature_map``.
NODE_FEATURE_KEYS: tuple[str, ...] = ("vib_mm_s", "temp_c")

#: Class names expected from train_model.py (stored in the bundle as well).
DEFAULT_LABEL_NAMES = {0: "No fault", 1: "Bearing fault", 2: "Overheating"}

#: Dashboard recording labels -> class id (None = not usable for training).
RIG_LABEL_TO_CLASS = {"healthy": 0, "bearing_fault": 1, "overheating": 2, "other": None}


@dataclass(frozen=True)
class Sample:
    """One parsed data line from the node. NaN means "invalid / not available"."""
    ms: int
    vib_mm_s: float
    acc_rms_g: float
    acc_peak_g: float
    crest: float
    kurtosis: float
    temp_c: float
    rpm: float
    state: str
    motor: int


def _to_float(token: str) -> float:
    """Parse a float; the node prints 'nan' for invalid values.

    Infinities are mapped to NaN as well: a plot or a model must never see them.
    """
    value = float(token.strip())
    return value if math.isfinite(value) else float("nan")


def is_info_line(line: str) -> bool:
    """Info/debug lines from the node start with '#'."""
    return line.lstrip().startswith("#")


def is_header_line(line: str) -> bool:
    return line.strip().lower().startswith("ms,") and "vib_mm_s" in line


def parse_header(line: str) -> list[str]:
    return [c.strip() for c in line.strip().split(",")]


def parse_data_line(line: str) -> Optional[Sample]:
    """Parse one serial line. Returns None for anything that is not a valid data line.

    Tolerant on purpose: info lines, the header, blank lines, truncated lines
    (USB buffers can drop bytes) and garbage all return None instead of raising.
    """
    if not line:
        return None
    text = line.strip()
    if not text or text.startswith("#") or is_header_line(text):
        return None
    parts = text.split(",")
    if len(parts) != len(NODE_COLUMNS):
        return None
    try:
        state = parts[8].strip().upper()
        if state not in NODE_STATES:
            return None
        motor = int(parts[9].strip())
        if motor not in (0, 1):
            return None
        return Sample(
            ms=int(parts[0].strip()),
            vib_mm_s=_to_float(parts[1]),
            acc_rms_g=_to_float(parts[2]),
            acc_peak_g=_to_float(parts[3]),
            crest=_to_float(parts[4]),
            kurtosis=_to_float(parts[5]),
            temp_c=_to_float(parts[6]),
            rpm=_to_float(parts[7]),
            state=state,
            motor=motor,
        )
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Reference implementation of the firmware's velocity algorithm
# --------------------------------------------------------------------------

def velocity_rms_reference_mm_s(
    accel_ms2: Sequence[float] | np.ndarray,
    fs_hz: float = 1000.0,
    f_lo_hz: float = 10.0,
    f_hi_hz: float = 490.0,
) -> float:
    """Velocity RMS (mm/s) in [f_lo_hz, f_hi_hz] - mirrors computeFeatures() in the .ino.

    Steps (same as the firmware, on purpose, so the two can be cross-checked):
      1. remove the mean (gravity / DC offset)
      2. periodic Hann window
      3. FFT; single-sided mean-square per bin = 2|X|^2 / (N * sum(w^2))
         (Parseval with window-energy correction)
      4. divide each bin's mean-square by (2*pi*f)^2  (integration a -> v)
      5. sum over the band, sqrt, convert m/s -> mm/s
    """
    x = np.asarray(accel_ms2, dtype=np.float64)
    n = x.size
    if n < 8 or n & (n - 1):
        raise ValueError("record length must be a power of two >= 8")
    x = x - x.mean()
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))
    spec = np.fft.rfft(x * w)
    bin_hz = fs_hz / n
    k = np.arange(spec.size)
    f = k * bin_hz
    sel = (k > 0) & (k < n // 2) & (f >= f_lo_hz) & (f <= f_hi_hz)
    # firmware uses kLo = ceil(lo/bin), kHi = floor(hi/bin): identical to the mask above
    p = np.abs(spec[sel]) ** 2
    mean_sq_acc = 2.0 * p / (n * np.sum(w ** 2))
    omega = 2.0 * np.pi * f[sel]
    vel_ms = np.sqrt(np.sum(mean_sq_acc / omega ** 2))
    return float(vel_ms * 1000.0)


def time_domain_features_reference(accel_g: Sequence[float] | np.ndarray) -> dict:
    """acc_rms_g, acc_peak_g, crest, kurtosis (raw, Gaussian = 3) after mean removal."""
    x = np.asarray(accel_g, dtype=np.float64)
    d = x - x.mean()
    m2 = float(np.mean(d ** 2))
    rms = math.sqrt(m2)
    peak = float(np.max(np.abs(d)))
    if m2 < 1e-12:
        return {"acc_rms_g": rms, "acc_peak_g": peak, "crest": float("nan"), "kurtosis": float("nan")}
    return {
        "acc_rms_g": rms,
        "acc_peak_g": peak,
        "crest": peak / rms,
        "kurtosis": float(np.mean(d ** 4) / (m2 * m2)),
    }


# --------------------------------------------------------------------------
# Model bundle helpers
# --------------------------------------------------------------------------

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "model", "features", "medians", "classes", "label_names", "feature_map",
    "trained_on", "created_utc", "sklearn_version",
)


class BundleError(Exception):
    """Raised when a model file is not a valid AcuSense bundle."""


def load_bundle(path: str | Path) -> dict:
    """Load and validate a joblib bundle written by train_model.py."""
    import joblib  # local import: keeps the parser tests usable without sklearn

    path = Path(path)
    if not path.is_file():
        raise BundleError(f"model file not found: {path}")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # joblib/pickle raise many different types
        raise BundleError(f"could not read model file: {exc}") from exc
    if not isinstance(bundle, dict):
        raise BundleError("model file is not a bundle dict (expected output of train_model.py)")
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise BundleError(f"bundle is missing keys: {', '.join(missing)}")
    if not hasattr(bundle["model"], "predict_proba"):
        raise BundleError("bundle['model'] has no predict_proba()")
    if not isinstance(bundle["feature_map"], dict):
        raise BundleError("bundle['feature_map'] must be a dict")
    return bundle


def feature_map_mismatches(bundle: dict, node_columns: Iterable[str] = NODE_COLUMNS) -> list[str]:
    """Human-readable problems between the model and what the node provides.

    An empty list means the model can be fed directly from the node.
    """
    problems: list[str] = []
    node_columns = set(node_columns)
    fmap = bundle.get("feature_map", {})
    features = list(bundle.get("features", []))

    for key in NODE_FEATURE_KEYS:
        if key not in fmap:
            problems.append(f"feature_map has no entry for '{key}'")
        elif fmap[key] not in features:
            problems.append(f"feature_map['{key}'] = '{fmap[key]}' is not one of the model features {features}")
        if key not in node_columns:
            problems.append(f"node does not send column '{key}'")

    mapped = {fmap.get(k) for k in NODE_FEATURE_KEYS}
    for feat in features:
        if feat not in mapped:
            problems.append(f"model needs '{feat}' but the node has no such sensor (median will be used)")
    return problems


def build_feature_row(bundle: dict, vib_mm_s: float, temp_c: float):
    """One-row DataFrame in the bundle's feature order (median for unmapped features)."""
    import pandas as pd

    fmap = bundle["feature_map"]
    row = {}
    for feat in bundle["features"]:
        if feat == fmap.get("vib_mm_s"):
            row[feat] = vib_mm_s
        elif feat == fmap.get("temp_c"):
            row[feat] = temp_c
        else:
            row[feat] = bundle["medians"].get(feat, 0.0)
    return pd.DataFrame([row], columns=list(bundle["features"]))


def predict_row(bundle: dict, vib_mm_s: float, temp_c: float) -> Optional[tuple[int, dict[int, float]]]:
    """Return (class_id, {class_id: probability}) or None if an input is NaN/inf."""
    if not (math.isfinite(vib_mm_s) and math.isfinite(temp_c)):
        return None
    model = bundle["model"]
    proba = model.predict_proba(build_feature_row(bundle, vib_mm_s, temp_c))[0]
    classes = [int(c) for c in getattr(model, "classes_", bundle["classes"])]
    probs = {c: float(p) for c, p in zip(classes, proba)}
    best = max(probs, key=probs.get)
    return best, probs


def class_name(bundle: dict, class_id: int) -> str:
    return str(bundle["label_names"].get(class_id, f"class {class_id}"))


# --------------------------------------------------------------------------
# Auto-cut monitor (advisory ML alarm)
# --------------------------------------------------------------------------

class AutoCutMonitor:
    """Counts consecutive windows with a confident non-"No fault" prediction.

    update() returns True exactly when the motor-off command should be sent.
    This is ADVISORY: the ESP32 thresholds are the real protection.
    """

    def __init__(self, prob_threshold: float = 0.8, windows_required: int = 3, healthy_class: int = 0):
        self.prob_threshold = prob_threshold
        self.windows_required = windows_required
        self.healthy_class = healthy_class
        self.count = 0

    def reset(self) -> None:
        self.count = 0

    def update(self, class_id: Optional[int], prob: Optional[float]) -> bool:
        if class_id is None or prob is None or class_id == self.healthy_class or prob < self.prob_threshold:
            self.count = 0
            return False
        self.count += 1
        if self.count >= self.windows_required:
            self.count = 0
            return True
        return False
