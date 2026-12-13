"""Python reference of the firmware's velocity algorithm vs known analytical cases.

The same algorithm (mean removal, periodic Hann, FFT, Parseval with window
correction, divide by 2*pi*f, 10-490 Hz band) is implemented in
acusense_node_v2.ino. If the reference passes these tests and the firmware
self-test (ACUSENSE_SELFTEST=1) prints PASS, the two agree.
"""
import math

import numpy as np
import pytest

import acusense_common as ac

FS = 1000.0
N = 1024
T = np.arange(N) / FS


def sine(amp, freq_hz, offset=0.0):
    return offset + amp * np.sin(2 * np.pi * freq_hz * T)


def test_50hz_10ms2_sine_gives_22_5_mm_s_rms():
    # v_peak = a / (2*pi*f) = 10 / 314.16 = 31.83 mm/s ; rms = peak / sqrt(2) = 22.5 mm/s
    v = ac.velocity_rms_reference_mm_s(sine(10.0, 50.0), FS)
    assert v == pytest.approx(22.5, rel=0.03)
    assert v * math.sqrt(2) == pytest.approx(31.8, rel=0.03)


def test_gravity_offset_is_removed():
    v = ac.velocity_rms_reference_mm_s(sine(10.0, 50.0, offset=9.80665), FS)
    assert v == pytest.approx(22.5, rel=0.03)


@pytest.mark.parametrize("freq", [23.4, 50.0, 97.7, 120.3, 333.3, 480.0])
def test_result_is_independent_of_bin_alignment(freq):
    # Summing power (instead of reading one bin) means tones between bins are not under-read.
    expected = 10.0 / (2 * math.pi * freq) / math.sqrt(2) * 1000.0
    assert ac.velocity_rms_reference_mm_s(sine(10.0, freq), FS) == pytest.approx(expected, rel=0.03)


def test_out_of_band_tone_is_rejected():
    # 5 Hz tone would be ~225 mm/s if it were in band; only Hann leakage may remain.
    assert ac.velocity_rms_reference_mm_s(sine(10.0, 5.0), FS) < 1.0


def test_two_tones_add_in_quadrature():
    x = sine(10.0, 50.0) + sine(5.0, 200.0)
    v1 = 10.0 / (2 * math.pi * 50.0) / math.sqrt(2) * 1000
    v2 = 5.0 / (2 * math.pi * 200.0) / math.sqrt(2) * 1000
    assert ac.velocity_rms_reference_mm_s(x, FS) == pytest.approx(math.hypot(v1, v2), rel=0.03)


def test_amplitude_scaling_is_linear():
    a = ac.velocity_rms_reference_mm_s(sine(2.0, 80.0), FS)
    b = ac.velocity_rms_reference_mm_s(sine(6.0, 80.0), FS)
    assert b == pytest.approx(3 * a, rel=1e-6)


def test_silence_gives_zero():
    assert ac.velocity_rms_reference_mm_s(np.zeros(N), FS) == pytest.approx(0.0, abs=1e-12)


def test_non_power_of_two_is_rejected():
    with pytest.raises(ValueError):
        ac.velocity_rms_reference_mm_s(np.zeros(1000), FS)


def test_time_domain_features_of_sine():
    g = sine(10.0, 50.0) / 9.80665
    f = ac.time_domain_features_reference(g + 1.0)           # +1 g offset must not matter
    assert f["acc_rms_g"] == pytest.approx(10 / math.sqrt(2) / 9.80665, rel=0.01)
    assert f["acc_peak_g"] == pytest.approx(10 / 9.80665, rel=0.01)
    assert f["crest"] == pytest.approx(math.sqrt(2), rel=0.02)
    assert f["kurtosis"] == pytest.approx(1.5, abs=0.05)     # raw kurtosis of a sine


def test_kurtosis_of_gaussian_noise_is_about_3():
    rng = np.random.default_rng(0)
    f = ac.time_domain_features_reference(rng.normal(0, 0.1, 200_000))
    assert f["kurtosis"] == pytest.approx(3.0, abs=0.1)
