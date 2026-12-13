"""Manual-value console of fake_node: flip the emulated engine between healthy and faulty."""
import math

import fake_node as fn


def run(node, windows):
    last = None
    for _ in range(windows):
        last = node.step(1.024)[-1].split(",")
    return last            # fields of the last data line


def started(seed=1):
    node = fn.FakeNode("normal", seed=seed)
    node.command("o")
    node.pending.clear()
    return node


def test_healthy_stays_ok():
    node = started()
    row = run(node, 8)
    assert row[8] == "OK" and row[9] == "1"


def test_manual_vibration_warn_then_cut():
    node = started()
    run(node, 4)
    node.console("vib 4")
    assert run(node, 3)[8] == "WARN"
    node.console("vib 9")
    row = run(node, 3)
    assert row[8] == "CUT" and row[9] == "0"      # cut after 2 windows, motor off


def test_cut_latches_until_reset_then_motor_restarts():
    node = started()
    node.console("faulty")
    run(node, 5)
    assert node.state == "CUT"
    node.console("healthy")
    run(node, 2)
    assert node.state == "CUT"                    # still latched
    node.console("r")
    node.console("o")
    assert run(node, 5)[8] == "OK"


def test_manual_temperature_cut_and_sensor_dead():
    node = started()
    node.console("temp 72")
    assert run(node, 4)[8] == "CUT"
    node2 = started()
    node2.console("temp nan")
    row = run(node2, 5)
    assert row[6] == "nan" and row[8] == "FAULT"


def test_auto_clears_overrides():
    node = started()
    node.console("vib 9")
    node.console("auto")
    assert node.manual == {}
    assert run(node, 5)[8] == "OK"


def test_bad_input_is_rejected_without_crashing():
    node = started()
    assert "not a number" in node.console("vib abc")
    assert "between" in node.console("vib 999")
    assert "only 'temp'" in node.console("vib nan")
    assert "unknown command" in node.console("banana")
    assert node.manual == {}


def test_single_letter_commands_pass_through():
    node = fn.FakeNode("normal", seed=1)
    node.console("o")
    assert node.motor == 1
    node.console("x")
    assert node.motor == 0


def test_manual_rpm_and_data_line_format():
    node = started()
    node.console("rpm 3000")
    row = run(node, 2)
    assert abs(float(row[7]) - 3000) < 15
    assert len(row) == 10 and all(math.isfinite(float(v)) for v in row[:8])
