import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from serdes_sim.plotting import plot_ber, plot_eye, plot_pulse  # noqa: E402


def test_plot_pulse_draws_the_requested_window():
    fig, ax = plt.subplots()
    plot_pulse(ax, [0.1, 1.0, 0.5, 0.2, 0.1], cursor=1, n_pre=1, n_post=2)
    heights = [p.get_height() for p in ax.patches]
    assert heights == [0.1, 1.0, 0.5, 0.2]
    plt.close(fig)


def test_plot_eye_lines_overlays_traces_and_rejects_bad_input():
    fig, ax = plt.subplots()
    traces = np.random.default_rng(0).normal(size=(50, 16))
    plot_eye(ax, traces, samples_per_ui=8, style="lines")
    assert len(ax.lines) >= 50
    with pytest.raises(ValueError):
        plot_eye(ax, np.zeros(5), 8)
    with pytest.raises(ValueError):
        plot_eye(ax, traces, 8, style="scope")
    plt.close(fig)


def test_plot_eye_density_counts_every_sample_in_the_histogram():
    fig, ax = plt.subplots()
    traces = np.random.default_rng(1).normal(size=(200, 16))
    plot_eye(ax, traces, samples_per_ui=8)
    image = ax.images[0].get_array()
    # log1p of counts: the total count must equal the number of plotted samples
    assert abs(np.expm1(np.asarray(image)).sum() - traces.size) < 1e-6 * traces.size
    plt.close(fig)


def test_plot_ber_marks_zero_errors_at_the_upper_bound_not_at_zero():
    fig, ax = plt.subplots()
    plot_ber(ax, [1, 2, 3], [1e-2, 1e-3, 0.0], ci=[(0.5e-2, 2e-2), (0.5e-3, 2e-3), (0.0, 3e-6)], label="x")
    assert ax.get_yscale() == "log"
    triangles = [ln for ln in ax.lines if ln.get_marker() == "v"]
    assert len(triangles) == 1 and triangles[0].get_ydata()[0] == 3e-6
    plt.close(fig)
