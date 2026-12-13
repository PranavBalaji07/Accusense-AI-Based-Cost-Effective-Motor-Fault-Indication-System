#!/usr/bin/env python3
"""
train_model.py - train the AcuSense fault classifier.

Dataset (not shipped, download it yourself): Kaggle
"Industrial IoT Fault Detection Dataset" (author: ziya07), ~1000 rows.
The column names are NOT assumed - this script prints what it finds,
auto-detects the likely columns and lets you override them:

    python train_model.py --csv data/iiot.csv
    python train_model.py --csv data/iiot.csv --vib-col "Vibration" --temp-col "Temperature" --label-col "Fault"

Features = vibration (mm/s) + temperature (C) ONLY, because the rig has no
pressure sensor (use --use-pressure to override, the dashboard will then
warn that the node cannot supply it).

Outputs
    acusense_model.joblib           bundle dict (see BUNDLE KEYS below)
    reports/training_report.txt     full text report
    reports/confusion_matrix.png    test-set confusion matrix

IMPORTANT: a model trained on a public dataset describes a DIFFERENT machine.
Re-train with your own labelled rig logs (--extra-csv) before trusting it.
Student prototype, not a safety-rated system.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import re
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # file output only; works without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from acusense_common import DEFAULT_LABEL_NAMES, RIG_LABEL_TO_CLASS  # noqa: E402

SEED = 42
MIN_ROWS_PER_CLASS = 30
SUSPICIOUS_ACCURACY = 0.99


# --------------------------------------------------------------------------
# Report helper: everything printed is also written to reports/training_report.txt
# --------------------------------------------------------------------------
class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def warn(self, text: str) -> None:
        bar = "!" * 78
        self.say(bar)
        for ln in text.splitlines():
            self.say(f"!!! WARNING: {ln}")
        self.say(bar)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Column detection
# --------------------------------------------------------------------------
def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _find_override(df: pd.DataFrame, wanted: str) -> str:
    """Exact match first, then case/punctuation-insensitive match."""
    if wanted in df.columns:
        return wanted
    for c in df.columns:
        if _norm(c) == _norm(wanted):
            return c
    raise SystemExit(f"ERROR: column '{wanted}' not found. Available columns: {list(df.columns)}")


def _pick(df: pd.DataFrame, pattern: str, exclude: set, what: str, rep: Report) -> str:
    cands = [c for c in df.columns if c not in exclude and re.search(pattern, _norm(c))]
    if not cands:
        raise SystemExit(
            f"ERROR: could not auto-detect the {what} column. Columns are: {list(df.columns)}\n"
            f"       Pass it explicitly (e.g. --{'vib' if 'vib' in what else 'temp' if 'temp' in what else 'label'}-col NAME)."
        )
    if len(cands) > 1:
        rep.warn(f"several {what} column candidates {cands}; using '{cands[0]}'. Override if wrong.")
    return cands[0]


def detect_columns(df: pd.DataFrame, args: argparse.Namespace, rep: Report) -> dict:
    cols: dict[str, str | None] = {}

    # Label: prefer typical names, then anything that mentions fault/label/target.
    if args.label_col:
        label = _find_override(df, args.label_col)
    else:
        norm_map = {_norm(c): c for c in df.columns}
        label = None
        for pref in ("fault_label", "fault_type", "fault", "label", "target", "class", "fault_status"):
            if pref in norm_map:
                label = norm_map[pref]
                break
        if label is None:
            label = _pick(df, r"fault|label|target|class", set(), "label", rep)
    cols["label"] = label

    exclude = {label}
    cols["vib"] = _find_override(df, args.vib_col) if args.vib_col else _pick(df, r"vib", exclude, "vibration", rep)
    exclude.add(cols["vib"])
    cols["temp"] = _find_override(df, args.temp_col) if args.temp_col else _pick(df, r"temp", exclude, "temperature", rep)
    exclude.add(cols["temp"])

    cols["press"] = None
    if args.use_pressure:
        cols["press"] = (
            _find_override(df, args.pressure_col)
            if args.pressure_col
            else _pick(df, r"press", exclude, "pressure", rep)
        )
    return cols


def encode_labels(series: pd.Series, rep: Report) -> pd.Series:
    """Return integer class ids 0/1/2. Refuses to guess when values are unfamiliar."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        uniq = set(int(v) for v in numeric.unique())
        if not uniq <= {0, 1, 2}:
            raise SystemExit(
                f"ERROR: numeric label values {sorted(uniq)} are not a subset of {{0,1,2}}.\n"
                f"       Value counts:\n{series.value_counts().to_string()}\n"
                "       Please re-map the labels or edit this script."
            )
        return numeric.astype(int)

    mapped = {}
    for raw in series.dropna().unique():
        s = _norm(raw)
        if s.isdigit() and int(s) in (0, 1, 2):
            mapped[raw] = int(s)
        elif "bearing" in s:
            mapped[raw] = 1
        elif "overheat" in s or "over_heat" in s or "overtemp" in s:
            mapped[raw] = 2
        elif s in ("no_fault", "nofault", "normal", "healthy", "ok", "none") or s.startswith("no_"):
            mapped[raw] = 0
        else:
            raise SystemExit(
                f"ERROR: cannot map label text '{raw}' to 0/1/2. Unique values: {list(series.unique())}"
            )
    rep.say(f"Label text mapping used: {mapped}")
    return series.map(mapped).astype("Int64").dropna().astype(int)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def find_default_csv() -> Path:
    cands = sorted(Path("data").glob("*.csv")) + sorted(Path(".").glob("*.csv"))
    cands = [c for c in cands if "acusense_rec" not in c.name]
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(
        "ERROR: pass --csv PATH. "
        + ("No CSV found in ./data or ./" if not cands else f"Several CSV files found: {[str(c) for c in cands]}")
    )


def load_main_csv(args: argparse.Namespace, rep: Report):
    path = Path(args.csv) if args.csv else find_default_csv()
    if not path.is_file():
        raise SystemExit(f"ERROR: CSV not found: {path}")
    df = pd.read_csv(path)
    rep.say(f"Loaded {path}  shape={df.shape}")
    rep.say("Columns and dtypes:")
    rep.say(df.dtypes.to_string())
    rep.say("First rows:")
    rep.say(df.head(5).to_string())
    cols = detect_columns(df, args, rep)
    rep.say(f"Using columns: vibration='{cols['vib']}', temperature='{cols['temp']}', "
            f"label='{cols['label']}'" + (f", pressure='{cols['press']}'" if cols["press"] else ""))
    rep.say("Raw label values:")
    rep.say(df[cols["label"]].value_counts(dropna=False).to_string())
    rep.say(f"ASSUMPTION: '{cols['vib']}' is in mm/s and '{cols['temp']}' is in deg C. "
            "The CSV does not prove it - check the dataset page.")

    feat_cols = [cols["vib"], cols["temp"]] + ([cols["press"]] if cols["press"] else [])
    out = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in feat_cols})
    out["label"] = df[cols["label"]]
    return out, cols, feat_cols, path


def load_extra_csv(path: Path, cols: dict, feat_cols: list, rep: Report) -> pd.DataFrame:
    """Load a labelled rig log. Accepts the dashboard's recording format
    (vib_mm_s, temp_c, label, optional motor) or a file with the same
    columns as the main dataset."""
    df = pd.read_csv(path)
    rep.say(f"Extra CSV {path}: shape={df.shape}, columns={list(df.columns)}")
    if cols["press"]:
        rep.warn(f"--use-pressure is set but rig logs have no pressure: ignoring {path}")
        return pd.DataFrame(columns=feat_cols + ["label"])

    if {"vib_mm_s", "temp_c", "label"} <= set(df.columns):
        if "motor" in df.columns:
            before = len(df)
            df = df[pd.to_numeric(df["motor"], errors="coerce") == 1]
            rep.say(f"  kept {len(df)}/{before} rows with motor=1")
        lab = df["label"].astype(str).str.strip().str.lower().map(RIG_LABEL_TO_CLASS)
        unknown = df.loc[~df["label"].astype(str).str.strip().str.lower().isin(RIG_LABEL_TO_CLASS), "label"].unique()
        if len(unknown):
            rep.warn(f"unknown rig labels ignored: {list(unknown)}")
        keep = lab.notna()
        rep.say(f"  rows with usable label (healthy/bearing_fault/overheating): {int(keep.sum())}/{len(df)}")
        out = pd.DataFrame({
            cols["vib"]: pd.to_numeric(df.loc[keep, "vib_mm_s"], errors="coerce"),
            cols["temp"]: pd.to_numeric(df.loc[keep, "temp_c"], errors="coerce"),
            "label": lab[keep].astype(int),
        })
        return out

    # Otherwise: same column names as the main dataset.
    missing = [c for c in feat_cols + [cols["label"]] if c not in df.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} lacks columns {missing} (and is not a dashboard recording).")
    out = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in feat_cols})
    out["label"] = df[cols["label"]]
    return out


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def model_factories(seed: int) -> dict:
    return {
        # Scaling matters for LR (vibration and temperature have different ranges).
        "LogisticRegression": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
        # GradientBoosting has no class_weight; we pass balanced sample weights instead.
        "GradientBoosting": lambda: GradientBoostingClassifier(random_state=seed),
    }


def fit_model(name: str, model, X: pd.DataFrame, y: pd.Series):
    if name == "GradientBoosting":
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


def cross_validate(name: str, factory, X: pd.DataFrame, y: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        m = fit_model(name, factory(), X.iloc[tr], y.iloc[tr])
        scores.append(f1_score(y.iloc[va], m.predict(X.iloc[va]), average="macro", zero_division=0))
    return np.array(scores)


def save_confusion_png(cm: np.ndarray, names: list, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), labels=names, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the AcuSense fault classifier.")
    p.add_argument("--csv", help="Kaggle CSV (default: the only *.csv in ./data or ./)")
    p.add_argument("--vib-col", help="vibration column name (mm/s)")
    p.add_argument("--temp-col", help="temperature column name (deg C)")
    p.add_argument("--label-col", help="fault label column (0/1/2)")
    p.add_argument("--pressure-col", help="pressure column name (only with --use-pressure)")
    p.add_argument("--use-pressure", action="store_true",
                   help="also use pressure (the rig has no pressure sensor - default off)")
    p.add_argument("--extra-csv", nargs="*", default=[], help="labelled rig logs to add (dashboard recordings)")
    p.add_argument("--out", default="acusense_model.joblib", help="model bundle path")
    p.add_argument("--reports-dir", default="reports", help="folder for report + confusion matrix")
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rep = Report()
    rep.say(f"AcuSense training  {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}  "
            f"sklearn {sklearn.__version__}  pandas {pd.__version__}")

    # ---- load ----------------------------------------------------------
    data, cols, feat_cols, csv_path = load_main_csv(args, rep)
    n_main_raw = len(data)
    data["label"] = encode_labels(data["label"], rep).reindex(data.index)

    # Windows shells do not expand wildcards for Python, so do it here.
    extra_files: list[str] = []
    for pattern in args.extra_csv:
        matches = sorted(glob.glob(pattern))
        extra_files.extend(matches if matches else [pattern])
    args.extra_csv = extra_files

    extra_rows = 0
    for extra in args.extra_csv:
        ep = Path(extra)
        if not ep.is_file():
            raise SystemExit(f"ERROR: extra CSV not found: {ep}")
        ex = load_extra_csv(ep, cols, feat_cols, rep)
        if len(ex):
            ex["label"] = ex["label"].astype(int)
        extra_rows += len(ex)
        data = pd.concat([data, ex], ignore_index=True)

    # ---- clean ---------------------------------------------------------
    rep.say("")
    rep.say("=== Cleaning ===")
    n0 = len(data)
    data = data.dropna(subset=feat_cols + ["label"])
    rep.say(f"Dropped {n0 - len(data)} rows with NaN/non-numeric values ({n0} -> {len(data)})")
    n1 = len(data)
    data = data.drop_duplicates()
    rep.say(f"Dropped {n1 - len(data)} duplicate rows ({n1} -> {len(data)})")
    data["label"] = data["label"].astype(int)
    if len(data) < 20:
        raise SystemExit("ERROR: too few rows left after cleaning.")

    X = data[feat_cols].astype(float)
    y = data["label"]

    rep.say("")
    rep.say("=== Class balance (after cleaning) ===")
    counts = y.value_counts().sort_index()
    for cid, n in counts.items():
        rep.say(f"  class {cid} ({DEFAULT_LABEL_NAMES.get(cid, '?')}): {n} rows ({100.0 * n / len(y):.1f} %)")
    small = [int(c) for c, n in counts.items() if n < MIN_ROWS_PER_CLASS]
    if small:
        rep.warn(f"class(es) {small} have fewer than {MIN_ROWS_PER_CLASS} rows - metrics for them are unreliable.")
    if counts.size < 2:
        raise SystemExit("ERROR: need at least two classes to train.")
    if counts.min() < 4:
        raise SystemExit("ERROR: a class has fewer than 4 rows; cannot split/cross-validate.")

    # ---- split ---------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
    rep.say("")
    rep.say(f"=== Split: train={len(X_tr)} test={len(X_te)} (stratified 80/20, seed {args.seed}) ===")

    n_splits = int(min(5, y_tr.value_counts().min()))
    if n_splits < 5:
        rep.warn(f"smallest class has too few training rows for 5-fold CV; using {n_splits} folds.")
    if n_splits < 2:
        raise SystemExit("ERROR: not enough rows per class for cross-validation.")

    # ---- model selection (CV on train only) ----------------------------
    rep.say("")
    rep.say(f"=== {n_splits}-fold stratified CV on the training set (metric: macro-F1) ===")
    factories = model_factories(args.seed)
    cv_results = {}
    for name, factory in factories.items():
        scores = cross_validate(name, factory, X_tr, y_tr, n_splits, args.seed)
        cv_results[name] = scores
        rep.say(f"  {name:<20} macro-F1 = {scores.mean():.4f} +/- {scores.std():.4f}   folds={np.round(scores, 3).tolist()}")
    best_name = max(cv_results, key=lambda k: cv_results[k].mean())
    rep.say(f"Selected: {best_name}")

    # ---- final fit + single test evaluation ----------------------------
    model = fit_model(best_name, factories[best_name](), X_tr, y_tr)
    pred = model.predict(X_te)       # the test set is used exactly once
    acc = accuracy_score(y_te, pred)
    labels_present = [int(c) for c in model.classes_]
    names_present = [DEFAULT_LABEL_NAMES.get(c, f"class {c}") for c in labels_present]

    rep.say("")
    rep.say("=== Test-set evaluation (evaluated once) ===")
    rep.say(f"Accuracy: {acc:.4f}   Macro-F1: {f1_score(y_te, pred, average='macro', zero_division=0):.4f}")
    rep.say(classification_report(y_te, pred, labels=labels_present, target_names=names_present,
                                  digits=3, zero_division=0))
    cm = confusion_matrix(y_te, pred, labels=labels_present)
    rep.say("Confusion matrix (rows = true, cols = predicted; order: " + ", ".join(names_present) + ")")
    rep.say(np.array2string(cm))

    if acc > SUSPICIOUS_ACCURACY:
        rep.warn(f"test accuracy {acc:.1%} is above 99 %. This usually means synthetic data or label leakage.\n"
                 "Do NOT expect this performance on the real rig. Retrain with --extra-csv rig logs.")
    if len(X_te) < 100:
        rep.say(f"Note: the test set has only {len(X_te)} rows; accuracy has a wide confidence interval.")

    # ---- save ----------------------------------------------------------
    reports_dir = Path(args.reports_dir)
    save_confusion_png(cm, names_present, reports_dir / "confusion_matrix.png",
                       f"{best_name} - test accuracy {acc:.3f}")

    medians = {c: float(X_tr[c].median()) for c in feat_cols}
    trained_on = (f"{csv_path.name}: {n_main_raw} raw rows"
                  + (f" + {extra_rows} rows from {len(args.extra_csv)} rig log(s)" if extra_rows else "")
                  + f"; {len(data)} rows after cleaning; features={feat_cols}")
    bundle = {
        "model": model,
        "features": list(feat_cols),
        "medians": medians,
        "classes": labels_present,
        "label_names": dict(DEFAULT_LABEL_NAMES),
        "feature_map": {"vib_mm_s": cols["vib"], "temp_c": cols["temp"]},
        "trained_on": trained_on,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    out_path = Path(args.out)
    joblib.dump(bundle, out_path)
    rep.say("")
    rep.say(f"Saved model bundle -> {out_path}")
    rep.say(f"Saved confusion matrix -> {reports_dir / 'confusion_matrix.png'}")
    rep.say("REMINDER: this model describes the dataset's machine, not your rig. "
            "Record healthy/fault runs with the dashboard and retrain with --extra-csv.")
    rep.save(reports_dir / "training_report.txt")
    print(f"Saved report -> {reports_dir / 'training_report.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
