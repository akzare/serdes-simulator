"""Demo: BER versus noise, pulse response before/after equalization, LMS convergence.

Run from the repository root:  python examples/demo_equalization.py
Writes docs/figures/demo_equalization.png. Everything is seeded, so reruns reproduce
the same figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from serdes_sim.channel import lossy_channel_impulse, ui_pulse_response
from serdes_sim.link import LinkConfig, simulate_link

LOSS_DB = 12.0
SPS = 16
N_PRE, N_POST, N_DFE = 3, 12, 3
SIGMAS = np.linspace(0.3, 0.8, 6)


def _around(taps, center: int, lags) -> list[float]:
    """Samples of `taps` at center + lag for each lag (zero outside the array)."""
    return [float(taps[center + k]) if 0 <= center + k < len(taps) else 0.0 for k in lags]


def main() -> None:
    pulse, cursor = ui_pulse_response(lossy_channel_impulse(LOSS_DB, SPS), SPS, n_pre=2, n_post=40)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # 1) BER versus noise sigma
    ax = axes[0]
    ideal, ffe_only, ffe_dfe = [], [], []
    for sigma in SIGMAS:
        base = dict(noise_sigma=float(sigma), n_train=30_000, n_test=100_000, mu=0.01, seed=7)
        ideal.append(simulate_link(LinkConfig(pulse=np.array([1.0]), cursor=0, ffe_pre=1, ffe_post=1, **base)).ber)
        ffe_only.append(simulate_link(LinkConfig(pulse=pulse, cursor=cursor, ffe_pre=N_PRE, ffe_post=N_POST, **base)).ber)
        ffe_dfe.append(
            simulate_link(LinkConfig(pulse=pulse, cursor=cursor, ffe_pre=N_PRE, ffe_post=N_POST, dfe_taps=N_DFE, **base)).ber
        )
    fine = np.linspace(SIGMAS[0], SIGMAS[-1], 100)
    ax.semilogy(fine, 0.75 * norm.sf(1 / fine), "k--", label="theory: ideal channel, 0.75 Q(1/sigma)")
    ax.semilogy(SIGMAS, ideal, "ko", label="simulated: ideal channel")
    ax.semilogy(SIGMAS, ffe_only, "s-", label=f"{LOSS_DB:g} dB channel, FFE ({N_PRE}+{N_POST}+1 taps)")
    ax.semilogy(SIGMAS, ffe_dfe, "^-", label=f"{LOSS_DB:g} dB channel, FFE + {N_DFE}-tap DFE")
    ax.set_xlabel("noise sigma (PAM4 level units)")
    ax.set_ylabel("BER (100k test symbols)")
    ax.set_title("BER versus noise")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)

    # 2) Pulse response before and after the FFE
    ax = axes[1]
    sigma = 0.1
    cfg = LinkConfig(pulse=pulse, cursor=cursor, noise_sigma=sigma, ffe_pre=N_PRE, ffe_post=N_POST, dfe_taps=N_DFE, seed=7)
    res = simulate_link(cfg)
    after = np.convolve(pulse, res.ffe)
    lags = np.arange(-6, 11)
    ax.stem(lags - 0.12, _around(pulse, cursor, lags), linefmt="C0-", markerfmt="C0o", basefmt=" ", label="channel pulse response")
    ax.stem(lags + 0.12, _around(after, cursor + N_PRE, lags), linefmt="C1-", markerfmt="C1s", basefmt=" ", label="after FFE (before DFE)")
    ax.set_xlabel("symbol offset from main cursor")
    ax.set_ylabel("amplitude")
    ax.set_title(f"Pulse response, {LOSS_DB:g} dB channel\nDFE taps: {np.round(res.fb, 3).tolist()}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3) LMS convergence
    ax = axes[2]
    kernel = np.ones(500) / 500
    for label, dfe in (("FFE only", 0), (f"FFE + {N_DFE}-tap DFE", N_DFE)):
        r = simulate_link(LinkConfig(pulse=pulse, cursor=cursor, noise_sigma=sigma, ffe_pre=N_PRE, ffe_post=N_POST, dfe_taps=dfe, seed=7, mu=0.01))
        ax.semilogy(np.convolve(r.squared_error, kernel, mode="valid"), label=label)
    ax.set_xlabel("training symbol")
    ax.set_ylabel("mean squared error (500-symbol average)")
    ax.set_title("NLMS convergence (mu = 0.01)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "demo_equalization.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
