import os
from pathlib import Path

import numpy as np
import pytest

from serdes_sim.channel import lossy_channel_impulse
from serdes_sim.touchstone import (
    crop_around_peak,
    differential_s21,
    frequency_response_to_impulse,
    read_touchstone,
    write_touchstone,
)


def _random_s(n_freq, n_ports, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.3, (n_freq, n_ports, n_ports)) + 1j * rng.normal(0, 0.3, (n_freq, n_ports, n_ports))


def test_round_trip_in_every_format_and_port_count(tmp_path):
    freq = np.linspace(0, 5e10, 7)
    for n_ports in (2, 4):
        s = _random_s(freq.size, n_ports, n_ports)
        for fmt in ("RI", "MA", "DB"):
            path = tmp_path / f"x_{fmt}.s{n_ports}p"
            write_touchstone(path, freq, s, fmt)
            f2, s2 = read_touchstone(path)
            assert np.allclose(f2, freq) and np.allclose(s2, s, rtol=1e-9, atol=1e-9), (n_ports, fmt)


def test_header_defaults_units_comments_and_line_wrapping(tmp_path):
    # GHz, MA (the Touchstone defaults), comments, and a 4-port matrix wrapped across lines
    values = " ".join(["1.0 0.0"] * 16)
    half = " ".join(["1.0 0.0"] * 8)
    text = "! comment\n# GHz S MA R 50\n2.5 " + half + "\n" + half + " ! trailing\n"
    path = tmp_path / "c.s4p"
    path.write_text(text)
    f, s = read_touchstone(path)
    assert f.tolist() == [2.5e9] and s.shape == (1, 4, 4) and np.allclose(s, 1.0)
    assert len(values.split()) == 32


def test_two_port_ordering_is_s11_s21_s12_s22(tmp_path):
    path = tmp_path / "t.s2p"
    path.write_text("# Hz S RI R 50\n1 0.1 0 0.2 0 0.3 0 0.4 0\n")  # S11 S21 S12 S22
    _, s = read_touchstone(path)
    assert np.allclose(s[0], [[0.1, 0.3], [0.2, 0.4]])


def test_invalid_files_raise(tmp_path):
    with pytest.raises(ValueError):
        read_touchstone(tmp_path / "noextension")
    bad = tmp_path / "bad.s4p"
    bad.write_text("# Hz S RI R 50\n1 0 0 0 0\n")
    with pytest.raises(ValueError):
        read_touchstone(bad)
    z = tmp_path / "z.s2p"
    z.write_text("# Hz Z RI R 50\n1 0 0 0 0 0 0 0 0\n")
    with pytest.raises(ValueError):
        read_touchstone(z)


def test_differential_s21_closed_form_and_port_choice():
    s = np.zeros((1, 4, 4), dtype=complex)
    # ideal differential through with pairs (0,2) near and (1,3) far: positive-to-positive 0.9, negative-to-negative 0.9
    s[0, 1, 0] = 0.9
    s[0, 3, 2] = 0.9
    assert abs(differential_s21(s, near=(0, 2), far=(1, 3))[0] - 0.9) < 1e-12
    # the same matrix read with the wrong pairing shows no through path
    assert abs(differential_s21(s, near=(0, 1), far=(2, 3))[0]) < 1e-12
    # a common-mode-only through path cancels in the differential response
    c = np.zeros((1, 4, 4), dtype=complex)
    c[0, 2, 0] = c[0, 3, 1] = c[0, 2, 1] = c[0, 3, 0] = 0.5
    assert abs(differential_s21(c)[0]) < 1e-12


def test_impulse_from_frequency_response_round_trips_a_known_channel():
    sps, n_fft = 16, 4096
    h = lossy_channel_impulse(12.0, sps, n_fft)
    symbol_rate = 53.12e9
    freq = np.fft.rfftfreq(n_fft, d=1.0 / (sps * symbol_rate))
    back = frequency_response_to_impulse(freq, np.fft.rfft(h), symbol_rate, sps, n_fft)
    assert np.allclose(back, h, atol=1e-10)


def test_missing_high_frequencies_are_zeroed_and_dc_is_extended_down():
    sps, n_fft = 8, 1024
    freq = np.array([1e9, 2e9, 3e9])  # first point above DC
    h = frequency_response_to_impulse(freq, np.array([0.5, 0.4, 0.3]) + 0j, 10e9, sps, n_fft)
    spec = np.fft.rfft(h)
    grid = np.fft.rfftfreq(n_fft, d=1.0 / (sps * 10e9))
    assert abs(spec[0] - 0.5) < 1e-9
    assert np.all(np.abs(spec[grid > 3e9]) < 1e-9)
    with pytest.raises(ValueError):
        frequency_response_to_impulse([2e9, 1e9], [1, 1], 1e9, 4)


def test_crop_around_peak_keeps_the_requested_window():
    h = np.zeros(1000)
    h[400] = 1.0
    c = crop_around_peak(h, samples_per_ui=10, pre_ui=5, post_ui=20)
    assert c.size == 50 + 200 + 1 and c[50] == 1.0
    assert crop_around_peak(h, 10, pre_ui=100, post_ui=2).size == 400 + 20 + 1  # clipped at the start


def test_dataset_helper_reports_missing_data_with_instructions(tmp_path):
    from serdes_sim.datasets import ieee_3ck_thru_impulse

    with pytest.raises(FileNotFoundError) as err:
        ieee_3ck_thru_impulse(tmp_path / "missing.s4p")
    assert "fetch_ieee_channel" in str(err.value)


def test_optional_ieee_channel_can_be_loaded():
    # Smoke-test only: no IEEE-derived golden measurements are redistributed.
    root = Path(__file__).resolve().parents[1]
    path = Path(os.environ.get("SERDES_IEEE_S4P", root / "data" / "ieee_3ck" / "Tp0_Tp5_28p5db_FQSFP_thru.s4p"))
    if not path.exists():
        pytest.skip("IEEE 802.3ck example channel not downloaded")
    from serdes_sim.datasets import SYMBOL_RATE_HZ, ieee_3ck_thru_impulse

    freq, s = read_touchstone(path)
    sdd = differential_s21(s, near=(0, 2), far=(1, 3))
    assert freq.ndim == 1 and freq.size > 1 and np.all(np.diff(freq) > 0)
    assert sdd.shape == freq.shape and np.isfinite(sdd).all()
    impulse, info = ieee_3ck_thru_impulse(path, samples_per_ui=16)
    assert info["symbol_rate_hz"] == SYMBOL_RATE_HZ
    assert impulse.ndim == 1 and impulse.size > 0 and np.isfinite(impulse).all()
