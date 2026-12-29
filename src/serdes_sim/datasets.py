"""Access to the optional IEEE 802.3ck example channel.

The data is not shipped with this repository. Download it once with
scripts/fetch_ieee_channel.py (read the IEEE terms first), or point the environment
variable SERDES_IEEE_S4P at an existing copy of Tp0_Tp5_28p5db_FQSFP_thru.s4p.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .touchstone import crop_around_peak, differential_s21, frequency_response_to_impulse, read_touchstone

SYMBOL_RATE_HZ = 53.12e9  # 106.24 Gb/s PAM4 per lane
# File name of the IEEE 802.3ck example thru channel (4-port Touchstone).
THRU_FILE = "Tp0_Tp5_28p5db_FQSFP_thru.s4p"
# This file lists the single-ended pairs as (1, 3) at one end and (2, 4) at the other.
NEAR_PORTS = (0, 2)
FAR_PORTS = (1, 3)


def default_path() -> Path:
    # An explicit location in the environment variable wins.
    env = os.environ.get("SERDES_IEEE_S4P")
    if env:
        return Path(env)
    # Otherwise the download location: <repository root>/data/ieee_3ck/<file>.
    return Path(__file__).resolve().parents[2] / "data" / "ieee_3ck" / THRU_FILE


def ieee_3ck_thru_impulse(path=None, samples_per_ui: int = 16, n_fft: int = 2**16, pre_ui: int = 8, post_ui: int = 200):
    """Oversampled impulse response of the IEEE 802.3ck Tp0-Tp5 28.5 dB thru channel.

    Returns (impulse, info) where info holds the file path, symbol rate, samples per UI,
    the insertion loss at DC and at the symbol-rate Nyquist frequency (dB), and the
    differential response itself. Raises FileNotFoundError with instructions when the
    data has not been downloaded.
    """
    # Use the given file, or the default location.
    path = Path(path) if path is not None else default_path()
    # The data is not shipped: explain how to get it.
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/fetch_ieee_channel.py` (or set SERDES_IEEE_S4P) to get the IEEE 802.3ck example channel."
        )
    # Frequencies and the 4x4 S-parameter matrices of the file.
    freq, s = read_touchstone(path)
    # Differential insertion loss (the signal path of a differential pair).
    sdd21 = differential_s21(s, NEAR_PORTS, FAR_PORTS)
    # Index of the frequency point closest to Nyquist (half the symbol rate).
    nyquist = int(np.argmin(np.abs(freq - SYMBOL_RATE_HZ / 2)))
    # Frequency response -> oversampled impulse response, cut to pre_ui..post_ui around its peak.
    impulse = crop_around_peak(frequency_response_to_impulse(freq, sdd21, SYMBOL_RATE_HZ, samples_per_ui, n_fft), samples_per_ui, pre_ui, post_ui)
    # Facts about the channel, for reports and checks.
    info = {
        "path": str(path),
        "symbol_rate_hz": SYMBOL_RATE_HZ,
        "samples_per_ui": samples_per_ui,
        # Gain at the first frequency point and at Nyquist, in dB (negative = loss).
        "loss_dc_db": float(20 * np.log10(abs(sdd21[0]))),
        "loss_nyquist_db": float(20 * np.log10(abs(sdd21[nyquist]))),
        "frequency_hz": freq,
        "sdd21": sdd21,
    }
    return impulse, info
