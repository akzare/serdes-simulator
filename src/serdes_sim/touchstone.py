"""Touchstone (.sNp) reading and writing, differential S21, and conversion to an impulse response.

Only what the simulator needs: Touchstone v1 files with ports >= 2, formats RI / MA / DB,
frequency units Hz..GHz. The data section is parsed as a flat stream of numbers, so it does
not matter how a file wraps its lines.

Port convention: the returned array s has shape (n_freq, n_ports, n_ports) and s[f, i, j]
is the wave leaving port i+1 when port j+1 is driven (row i, column j of the file's matrix).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Frequency unit names in the option line and their factor to Hz.
_UNITS = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


def read_touchstone(path, n_ports: int | None = None):
    """Read a Touchstone file. Returns (frequency_hz, s) with s of shape (n_freq, n, n).

    n_ports is taken from the file extension (.s4p) when not given.
    """
    path = Path(path)
    # Number of ports from the extension, e.g. ".s4p" -> 4.
    if n_ports is None:
        match = re.search(r"\.s(\d+)p$", path.name.lower())
        if not match:
            raise ValueError("cannot infer the number of ports from the file name; pass n_ports")
        n_ports = int(match.group(1))
    if n_ports < 1:
        raise ValueError("n_ports must be >= 1")
    unit, fmt = 1e9, "MA"  # Touchstone defaults: GHz, S, MA, R 50
    numbers: list[float] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            # Drop comments ("!" to the end of the line) and blank lines.
            line = line.split("!", 1)[0].strip()
            if not line:
                continue
            # Option line, e.g. "# GHz S MA R 50": frequency unit and number format.
            if line.startswith("#"):
                for token in line[1:].lower().split():
                    if token in _UNITS:
                        unit = _UNITS[token]
                    elif token in ("ri", "ma", "db"):
                        fmt = token.upper()
                    elif token in ("y", "z", "h", "g"):
                        raise ValueError("only S-parameter Touchstone files are supported")
                continue
            # Data line: collect every number, whatever the line wrapping.
            numbers.extend(float(x) for x in line.replace(",", " ").split())
    # One frequency value plus a number pair for each of the n x n parameters.
    per_freq = 1 + 2 * n_ports * n_ports
    if len(numbers) % per_freq:
        raise ValueError(f"data length {len(numbers)} is not a multiple of {per_freq} values per frequency")
    data = np.asarray(numbers, dtype=float).reshape(-1, per_freq)
    freq = data[:, 0] * unit
    # First and second number of each pair.
    a, b = data[:, 1::2], data[:, 2::2]
    if fmt == "RI":
        # Real and imaginary parts.
        values = a + 1j * b
    elif fmt == "MA":
        # Linear magnitude and angle in degrees.
        values = a * np.exp(1j * np.deg2rad(b))
    else:
        # Magnitude in dB and angle in degrees.
        values = 10.0 ** (a / 20.0) * np.exp(1j * np.deg2rad(b))
    # Row-major matrices, one per frequency.
    s = values.reshape(-1, n_ports, n_ports)
    if n_ports == 2:  # two-port files list S11 S21 S12 S22
        s = values.reshape(-1, 2, 2).transpose(0, 2, 1)
    return freq, s


def write_touchstone(path, frequency_hz, s, fmt: str = "RI") -> None:
    """Write a Touchstone v1 file in Hz (used by tests and for exporting synthetic channels)."""
    fmt = fmt.upper()
    if fmt not in ("RI", "MA", "DB"):
        raise ValueError("fmt must be RI, MA or DB")
    s = np.asarray(s, dtype=complex)
    n = s.shape[1]
    with open(path, "w", encoding="utf-8") as handle:
        # Option line: Hz, S-parameters, the chosen format, 50 ohm reference.
        handle.write(f"# Hz S {fmt} R 50\n")
        for k, f in enumerate(np.asarray(frequency_hz, dtype=float)):
            # Two-port files use column order (S11 S21 S12 S22), so transpose them.
            matrix = s[k].transpose() if n == 2 else s[k]
            flat = matrix.reshape(-1)
            # The two numbers of each parameter in the chosen format.
            if fmt == "RI":
                pairs = np.column_stack([flat.real, flat.imag])
            elif fmt == "MA":
                pairs = np.column_stack([np.abs(flat), np.rad2deg(np.angle(flat))])
            else:
                # dB magnitude; tiny values are clamped so log10 stays finite.
                pairs = np.column_stack([20 * np.log10(np.maximum(np.abs(flat), 1e-300)), np.rad2deg(np.angle(flat))])
            # One line per frequency: the frequency, then all number pairs.
            handle.write(f"{f:.12e} " + " ".join(f"{x:.12e}" for x in pairs.reshape(-1)) + "\n")


def differential_s21(s, near=(0, 1), far=(2, 3)) -> np.ndarray:
    """Differential-mode S21 (SDD21) of a 4-port: 0.5 * (S[f0,n0] - S[f0,n1] - S[f1,n0] + S[f1,n1]).

    near = (positive, negative) port indices at the driven end, far = same at the receiving
    end (0-based). The default suits files whose ports 1,2 form one end and 3,4 the other;
    the IEEE 802.3ck example files list the pairs as near = (0, 2), far = (1, 3).
    """
    s = np.asarray(s)
    n0, n1 = near
    f0, f1 = far
    # Drive the pair differentially (+ on n0, - on n1) and read the difference at the far end.
    return 0.5 * (s[:, f0, n0] - s[:, f0, n1] - s[:, f1, n0] + s[:, f1, n1])


def frequency_response_to_impulse(frequency_hz, response, symbol_rate_hz: float, samples_per_ui: int, n_fft: int = 2**16) -> np.ndarray:
    """Oversampled impulse response (samples_per_ui samples per UI) from a measured H(f).

    H is interpolated (real and imaginary parts separately) onto the FFT grid, set to zero
    above the highest measured frequency, and transformed back. The impulse keeps the
    channel's delay, so crop it with crop_around_peak before extracting a pulse response.
    The response must start at DC (or close to it); if the first point is above DC its value
    is extended down.
    """
    f = np.asarray(frequency_hz, dtype=float)
    h = np.asarray(response, dtype=complex)
    if f.shape != h.shape or f.ndim != 1 or f.size < 2:
        raise ValueError("frequency_hz and response must be 1-D arrays of equal length >= 2")
    if np.any(np.diff(f) <= 0):
        raise ValueError("frequency_hz must be strictly increasing")
    if n_fft < 4 or n_fft % 2:
        raise ValueError("n_fft must be an even integer >= 4")
    # Sample rate of the impulse response in Hz.
    fs = float(samples_per_ui) * float(symbol_rate_hz)
    # Non-negative FFT frequencies.
    grid = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    # Interpolate onto that grid: below the first point keep its real part (imaginary 0),
    # above the last point use 0.
    real = np.interp(grid, f, h.real, left=h.real[0], right=0.0)
    imag = np.interp(grid, f, h.imag, left=0.0, right=0.0)
    spectrum = real + 1j * imag
    # A real impulse response needs real values at DC and at the Nyquist bin.
    spectrum[0] = spectrum[0].real
    spectrum[-1] = spectrum[-1].real
    # Back to time.
    return np.fft.irfft(spectrum, n=n_fft)


def crop_around_peak(impulse, samples_per_ui: int, pre_ui: int = 8, post_ui: int = 200) -> np.ndarray:
    """Keep pre_ui UI before and post_ui UI after the largest sample (channel delay removed).

    Measured responses carry a long leading delay and, from the periodic FFT, a wrapped
    tail; cropping makes the later pulse-response extraction fast and well defined.
    """
    h = np.asarray(impulse, dtype=float)
    # Largest sample by magnitude.
    peak = int(np.argmax(np.abs(h)))
    # Start pre_ui UI before it (not before the array start), end post_ui UI after it.
    lo = max(peak - pre_ui * samples_per_ui, 0)
    return h[lo : peak + post_ui * samples_per_ui + 1]
