"""Tests for the serial line parser (acusense_common.parse_data_line) and fake_node output."""
import math

import pytest

import acusense_common as ac
import fake_node

GOOD = "12345,2.345,0.0712,0.2210,3.104,3.412,41.25,1480.3,OK,1"


def test_valid_line_is_parsed():
    s = ac.parse_data_line(GOOD)
    assert s is not None
    assert s.ms == 12345
    assert s.vib_mm_s == pytest.approx(2.345)
    assert s.acc_rms_g == pytest.approx(0.0712)
    assert s.acc_peak_g == pytest.approx(0.2210)
    assert s.crest == pytest.approx(3.104)
    assert s.kurtosis == pytest.approx(3.412)
    assert s.temp_c == pytest.approx(41.25)
    assert s.rpm == pytest.approx(1480.3)
    assert s.state == "OK"
    assert s.motor == 1


def test_crlf_and_whitespace_are_tolerated():
    assert ac.parse_data_line(GOOD + "\r\n") is not None
    assert ac.parse_data_line("  " + GOOD + "  ") is not None


def test_nan_values_become_float_nan():
    s = ac.parse_data_line("500,nan,nan,nan,nan,nan,nan,0.0,FAULT,0")
    assert s is not None
    assert math.isnan(s.vib_mm_s) and math.isnan(s.temp_c) and math.isnan(s.kurtosis)
    assert s.state == "FAULT" and s.motor == 0


def test_inf_is_mapped_to_nan():
    s = ac.parse_data_line("500,inf,0.1,0.2,1.4,3,40,0,OK,0")
    assert s is not None and math.isnan(s.vib_mm_s)


@pytest.mark.parametrize("line", [
    "# STATUS state=OK motor=0",                 # info line
    "   # indented info",
    "",                                          # blank
    "   ",
    "ms,vib_mm_s,acc_rms_g,acc_peak_g,crest,kurtosis,temp_c,rpm,state,motor",   # header
    "12345,2.3,0.07,0.22,3.1,3.4,41.2,1480",     # truncated (8 fields)
    "12345,2.3,0.07,0.22,3.1,3.4,41.2,1480,OK,1,99",   # too many fields
    "abc,2.3,0.07,0.22,3.1,3.4,41.2,1480,OK,1",  # bad ms
    "1,x,0.07,0.22,3.1,3.4,41.2,1480,OK,1",      # bad float
    "1,2,0.07,0.22,3.1,3.4,41.2,1480,BOOM,1",    # unknown state
    "1,2,0.07,0.22,3.1,3.4,41.2,1480,OK,7",      # bad motor flag
    "\x00\xff\xfe garbage",
])
def test_non_data_or_malformed_lines_return_none(line):
    assert ac.parse_data_line(line) is None


def test_info_and_header_helpers():
    assert ac.is_info_line("# hello")
    assert not ac.is_info_line(GOOD)
    hdr = ",".join(ac.NODE_COLUMNS)
    assert ac.is_header_line(hdr)
    assert ac.parse_header(hdr) == list(ac.NODE_COLUMNS)


def test_state_case_is_normalised():
    s = ac.parse_data_line("1,2,0.07,0.22,3.1,3.4,41.2,1480,warn,1")
    assert s is not None and s.state == "WARN"


def test_fake_node_lines_are_always_parseable_or_info():
    node = fake_node.FakeNode("normal", seed=1)
    node.command("o")
    parsed = 0
    for _ in range(30):
        for line in node.step():
            if line.startswith("#"):
                assert ac.parse_data_line(line) is None
            else:
                assert ac.parse_data_line(line) is not None, line
                parsed += 1
    assert parsed == 30


def test_fake_node_bearing_scenario_cuts_and_latches():
    node = fake_node.FakeNode("bearing", ramp_s=20.0, seed=2)
    node.command("o")
    last = None
    for _ in range(60):
        for line in node.step():
            s = ac.parse_data_line(line)
            if s:
                last = s
    assert last is not None and last.state == "CUT" and last.motor == 0
    node.pending.clear()
    node.command("o")                                  # refused while latched
    assert node.motor == 0
    node.command("r")
    node.command("o")
    assert node.motor == 1 and node.state == "OK"


def test_fake_node_sensor_scenario_goes_to_fault():
    node = fake_node.FakeNode("sensor", seed=3)
    node.command("o")
    states = []
    for _ in range(40):
        for line in node.step():
            s = ac.parse_data_line(line)
            if s:
                states.append(s.state)
    assert states[-1] == "FAULT"
