"""Model bundle loading/validation and an end-to-end run of train_model.py on synthetic data."""
import joblib
import numpy as np
import pandas as pd
import pytest

import acusense_common as ac
import train_model


def make_dataset(path, seed=0, n_per_class=200):
    """Synthetic stand-in with deliberately awkward column names (tests auto-detection)."""
    rng = np.random.default_rng(seed)
    rows = []
    for cls, (vm, vs, tm, ts) in {0: (2.0, 0.5, 45, 3), 1: (6.0, 1.0, 47, 3), 2: (2.5, 0.6, 75, 4)}.items():
        for _ in range(n_per_class):
            rows.append((rng.normal(vm, vs), rng.normal(tm, ts), rng.normal(5, 1), cls))
    df = pd.DataFrame(rows, columns=["Vibration (mm/s)", "Temperature (°C)", "Pressure (Bar)", "Fault Label"])
    df.to_csv(path, index=False)
    return df


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("train")
    csv = d / "iiot.csv"
    make_dataset(csv)
    out = d / "m.joblib"
    rc = train_model.main(["--csv", str(csv), "--out", str(out), "--reports-dir", str(d / "reports")])
    assert rc == 0
    return d, out


def test_training_writes_all_artifacts(trained):
    d, out = trained
    assert out.is_file()
    assert (d / "reports" / "training_report.txt").is_file()
    assert (d / "reports" / "confusion_matrix.png").is_file()


def test_bundle_has_required_keys_and_values(trained):
    _, out = trained
    b = ac.load_bundle(out)
    for key in ac.REQUIRED_BUNDLE_KEYS:
        assert key in b
    assert b["features"] == ["Vibration (mm/s)", "Temperature (°C)"]      # no pressure by default
    assert b["feature_map"] == {"vib_mm_s": "Vibration (mm/s)", "temp_c": "Temperature (°C)"}
    assert b["label_names"] == {0: "No fault", 1: "Bearing fault", 2: "Overheating"}
    assert b["classes"] == [0, 1, 2]
    assert set(b["medians"]) == set(b["features"])


def test_predictions_follow_the_physics(trained):
    _, out = trained
    b = ac.load_bundle(out)
    assert ac.predict_row(b, 2.0, 45.0)[0] == 0
    assert ac.predict_row(b, 7.0, 47.0)[0] == 1
    assert ac.predict_row(b, 2.5, 80.0)[0] == 2
    cid, probs = ac.predict_row(b, 2.0, 45.0)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_predict_row_rejects_nan(trained):
    _, out = trained
    b = ac.load_bundle(out)
    assert ac.predict_row(b, float("nan"), 40.0) is None
    assert ac.predict_row(b, 2.0, float("inf")) is None


def test_matching_bundle_has_no_mismatch(trained):
    _, out = trained
    assert ac.feature_map_mismatches(ac.load_bundle(out)) == []


def test_mismatch_detection():
    bundle = {"features": ["vib", "temp", "pressure"], "feature_map": {"vib_mm_s": "vib", "temp_c": "temp"}}
    problems = ac.feature_map_mismatches(bundle)
    assert any("pressure" in p for p in problems)
    bundle2 = {"features": ["vib"], "feature_map": {"vib_mm_s": "vib"}}
    assert any("temp_c" in p for p in ac.feature_map_mismatches(bundle2))
    # node that does not send temperature
    bundle3 = {"features": ["vib", "temp"], "feature_map": {"vib_mm_s": "vib", "temp_c": "temp"}}
    assert any("node does not send" in p for p in ac.feature_map_mismatches(bundle3, ["ms", "vib_mm_s"]))


def test_load_bundle_errors(tmp_path):
    with pytest.raises(ac.BundleError):
        ac.load_bundle(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    joblib.dump({"model": 1}, bad)
    with pytest.raises(ac.BundleError, match="missing keys"):
        ac.load_bundle(bad)
    notdict = tmp_path / "list.joblib"
    joblib.dump([1, 2, 3], notdict)
    with pytest.raises(ac.BundleError):
        ac.load_bundle(notdict)
    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"not a pickle")
    with pytest.raises(ac.BundleError):
        ac.load_bundle(garbage)


def test_use_pressure_flag_adds_feature(tmp_path):
    csv = tmp_path / "d.csv"
    make_dataset(csv)
    out = tmp_path / "p.joblib"
    train_model.main(["--csv", str(csv), "--use-pressure", "--out", str(out), "--reports-dir", str(tmp_path / "r")])
    b = ac.load_bundle(out)
    assert len(b["features"]) == 3
    assert any("pressure" in p.lower() for p in ac.feature_map_mismatches(b))


def test_explicit_column_overrides_and_extra_rig_csv(tmp_path):
    csv = tmp_path / "d.csv"
    make_dataset(csv)
    rig = tmp_path / "acusense_rec_x.csv"
    rows = ["pc_time_iso,ms,vib_mm_s,acc_rms_g,acc_peak_g,crest,kurtosis,temp_c,rpm,state,motor,label"]
    for i in range(40):
        rows.append(f"t,{i},2.0,0.1,0.2,1.5,3,44.0,1450,OK,1,healthy")
        rows.append(f"t,{i},6.5,0.1,0.2,1.5,3,{46.0 + i * 0.01},1450,WARN,1,bearing_fault")
        rows.append(f"t,{i},0.0,0.0,0.0,1.5,3,30.0,0,OK,0,healthy")     # motor off: must be skipped
        rows.append(f"t,{i},2.0,0.1,0.2,1.5,3,44.0,1450,OK,1,other")      # 'other': unusable
    rig.write_text("\n".join(rows) + "\n")
    out = tmp_path / "e.joblib"
    rc = train_model.main(["--csv", str(csv), "--vib-col", "vibration (mm/s)", "--temp-col", "Temperature (°C)",
                           "--label-col", "fault label", "--extra-csv", str(rig),
                           "--out", str(out), "--reports-dir", str(tmp_path / "r")])
    assert rc == 0
    assert "rig log" in ac.load_bundle(out)["trained_on"]


def test_unknown_numeric_labels_abort(tmp_path):
    df = make_dataset(tmp_path / "d.csv")
    df["Fault Label"] = df["Fault Label"] + 5
    df.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit):
        train_model.main(["--csv", str(tmp_path / "bad.csv"), "--out", str(tmp_path / "x.joblib"),
                          "--reports-dir", str(tmp_path / "r")])
