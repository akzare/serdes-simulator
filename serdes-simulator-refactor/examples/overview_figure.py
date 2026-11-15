"""Synthetic overview figure: eyes before/after equalization, BER, and the FEC cliff.

    python examples/overview_figure.py

Writes docs/figures/overview.png. Always uses a seeded synthetic channel so the
committed figure is reproducible and independent of external data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from serdes_sim.channel import lossy_channel_impulse, ui_pulse_response
from serdes_sim.ctle import apply_ctle, noise_shaping_taps
from serdes_sim.ctle_tuning import tune_ctle
from serdes_sim.eye import eye_traces, oversampled_pulse, symbol_spaced_to_oversampled
from serdes_sim.fec import KP4, codeword_failure_probability, symbol_error_probability_from_ber
from serdes_sim.link import LinkConfig, simulate_link
from serdes_sim.plotting import plot_ber, plot_eye, plot_pulse

SPS, SIGMA = 16, 0.09
RECEIVERS = {"FFE": {}, "FFE + DFE (8)": dict(dfe_taps=8), "FFE + MLSE [1, 0.5]": dict(mlse_memory=1, target=(1.0, 0.5))}


def main() -> None:
    h, label = lossy_channel_impulse(26.0, SPS), "synthetic 26 dB lossy channel"
    tuning = tune_ctle(h, SPS, SIGMA, 3, 12, pulse_pre=4, pulse_post=40, min_peaking_db=0.0)
    fz, fp1, fp2 = tuning.best
    h_ctle = apply_ctle(h, fz, fp1, fp2, SPS)
    pulse, cur = ui_pulse_response(h_ctle, SPS, 3, 40, normalize=False, phase="min_isi")
    noise = tuple(noise_shaping_taps(fz, fp1, fp2, SPS, n_taps=96))
    raw_pulse, raw_cur = ui_pulse_response(h, SPS, 3, 40, normalize=False, phase="min_isi")

    base = dict(pulse=pulse, cursor=cur, noise_taps=noise, ffe_pre=3, ffe_post=12, n_train=60_000, adaptation="ls", seed=11)
    trained = simulate_link(LinkConfig(noise_sigma=SIGMA, n_test=1000, **base))

    fig = plt.figure(figsize=(16, 8.2))
    grid = fig.add_gridspec(2, 3)
    rng = np.random.default_rng(5)
    levels = rng.choice([-3.0, -1.0, 1.0, 3.0], size=5000)
    stages = (
        ("raw channel", oversampled_pulse(h[: 70 * SPS], SPS)),
        ("+ tuned CTLE", oversampled_pulse(h_ctle[: 70 * SPS], SPS)),
        ("+ CTLE + FFE", np.convolve(oversampled_pulse(h_ctle[: 70 * SPS], SPS), symbol_spaced_to_oversampled(trained.ffe, SPS))),
    )
    for i, (name, p_os) in enumerate(stages):
        ax = fig.add_subplot(grid[0, i])
        plot_eye(ax, eye_traces(levels, p_os, SPS, n_ui=2, skip=80), SPS, scale=np.abs(p_os).max())
        ax.set_title(f"Eye: {name}")

    ax = fig.add_subplot(grid[1, 0])
    plot_pulse(ax, raw_pulse / raw_pulse[raw_cur], raw_cur, offset=-0.18, width=0.36, label="raw channel", n_pre=3, n_post=10)
    plot_pulse(ax, np.convolve(pulse, trained.ffe) / np.convolve(pulse, trained.ffe)[cur + 3], cur + 3, offset=0.18, width=0.36, label="after CTLE + FFE", n_pre=3, n_post=10)
    ax.set_title("Pulse response (main cursor = 1)")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(grid[1, 1])
    sigmas = [0.05, 0.065, 0.08, 0.095, 0.11]
    for i, (name, kw) in enumerate(RECEIVERS.items()):
        rs = [simulate_link(LinkConfig(noise_sigma=s, n_test=200_000, **base, **kw)) for s in sigmas]
        plot_ber(ax, sigmas, [r.ber for r in rs], ci=[r.ci for r in rs], label=name, color=f"C{i}")
    ax.set(xlabel="input noise sigma", title="BER by receiver (95% intervals)")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(grid[1, 2])
    ber = np.logspace(-5, -2, 200)
    ax.loglog(ber, np.maximum(codeword_failure_probability(KP4, symbol_error_probability_from_ber(ber)), 1e-30))
    ax.set(xlabel="pre-FEC BER (independent-error model)", ylabel="P(KP4 codeword fails)", ylim=(1e-20, 1.5), title="The FEC cliff")

    fig.suptitle(f"serdes-sim: {label}; CTLE tuned at sigma = {SIGMA}", fontsize=12)
    out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
