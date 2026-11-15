"""Mutation check: break the package on purpose, one line at a time, and confirm the tests notice.

    python scripts/mutation_check.py          # needs pytest

Each mutation edits one line of one module, runs the relevant test files, and restores the
file. A mutation that no test catches ("SURVIVED") means a behavior is not pinned down yet.
The list below covers the modules added in v0.1; extend it when you add code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (description, module path, exact old text, new text, test-file name fragments)
MUTATIONS = [
    ("mlse: wrong predecessor in traceback", "src/serdes_sim/mlse.py", "state = state // 4 + top * int(back[t, state])", "state = state // 4 + int(back[t, state])", ["mlse"]),
    ("pda: worst-case ISI factor", "src/serdes_sim/pda.py", "return _SPACING * float(p[cursor]) - 2.0 * _LEVEL_MAX * isi", "return _SPACING * float(p[cursor]) - _LEVEL_MAX * isi", ["pda"]),
    ("ctle_tuning: noise term dropped from MMSE", "src/serdes_sim/ctle_tuning.py", "return float(signal_power * err @ err + w @ noise_cov @ w)", "return float(signal_power * err @ err)", ["ctle_tuning"]),
    ("ctle_tuning: autocovariance factor 2 removed", "src/serdes_sim/ctle_tuning.py", "return 2.0 * sigma_in**2 * trapezoid", "return 1.0 * sigma_in**2 * trapezoid", ["ctle_tuning"]),
    ("ctle: band edge counted twice", "src/serdes_sim/ctle.py", "inside = (shifted >= -sps / 2) & (shifted < sps / 2)", "inside = (shifted >= -sps / 2) & (shifted <= sps / 2)", ["tx_ctle", "ctle_tuning"]),
    ("fec: Forney exponent ignored", "src/serdes_sim/fec.py", "gf.pow_alpha((1 - code.fcr) * int(deg))", "gf.pow_alpha(0)", ["fec"]),
    ("fec: failure threshold off by one", "src/serdes_sim/fec.py", "return binom.sf(code.t, code.n, p)", "return binom.sf(code.t + 1, code.n, p)", ["fec"]),
    ("touchstone: SDD21 sign error", "src/serdes_sim/touchstone.py", "- s[:, f1, n0] + s[:, f1, n1]", "+ s[:, f1, n0] + s[:, f1, n1]", ["touchstone"]),
    ("touchstone: dB conversion uses /10", "src/serdes_sim/touchstone.py", "10.0 ** (a / 20.0) * np.exp", "10.0 ** (a / 10.0) * np.exp", ["touchstone"]),
    ("link: MLSE path misaligned by one symbol", "src/serdes_sim/link.py", "soft_all = y_ffe[delay:]\n        decided_all = mlse_pam4(soft_all, mlse_response)", "soft_all = y_ffe[delay + 1 :]\n        decided_all = mlse_pam4(soft_all, mlse_response)", ["link"]),
    ("metrics: confidence interval uses a one-sided tail", "src/serdes_sim/metrics.py", "tail = (1.0 - confidence) / 2.0", "tail = (1.0 - confidence)", ["metrics", "fec"]),
    ("adapt: least-squares DFE rows not reversed", "src/serdes_sim/adapt.py", "row = np.concatenate([row, ref[m - n_fb : m][::-1]])", "row = np.concatenate([row, ref[m - n_fb : m]])", ["adapt"]),
    ("channel: ISI ratio keeps the main cursor", "src/serdes_sim/channel.py", "ratios[phase] = (window.sum() - window[main - lo]) / window[main - lo]", "ratios[phase] = window.sum() / window[main - lo]", ["channel"]),
    ("eye: decision instant ignores the pulse peak", "src/serdes_sim/eye.py", "peak = int(np.argmax(np.abs(pulse)))\n    window = n_ui * sps", "peak = 0\n    window = n_ui * sps", ["pda", "eye"]),
    ("fixed_point: no upper saturation", "src/serdes_sim/fixed_point.py", "return np.clip(q, -full_scale, full_scale - lsb)", "return np.clip(q, -full_scale, 10 * full_scale)", ["fixed_point"]),
    ("channel: pulse amplitude divided by the oversampling factor", "src/serdes_sim/channel.py", "    pulse = np.convolve(h, np.ones(sps))\n    if isinstance(phase, str) and phase == \"peak\":", "    pulse = np.convolve(h, np.ones(sps)) / sps\n    if isinstance(phase, str) and phase == \"peak\":", ["channel"]),
    ("slicer: equal-Q rule uses the wrong weights", "src/serdes_sim/slicer.py", "else (m0 * s1 + m1 * s0) / total", "else (m0 * s0 + m1 * s1) / total", ["slicer"]),
    ("slicer: exponential average weights swapped", "src/serdes_sim/slicer.py", "means[k] = alpha * v + beta * means[k]", "means[k] = beta * v + alpha * means[k]", ["slicer"]),
    ("slicer: sliding window off by one", "src/serdes_sim/slicer.py", "start = np.maximum(0, i - window)", "start = np.maximum(0, i - window + 1)", ["slicer"]),
    ("slicer: legacy correction sign flipped", "src/serdes_sim/slicer.py", "out[j] = mid + ((s1 - s0) ** 2 / (2.0 * gap) if abs(gap) > 1e-12 else 0.0)", "out[j] = mid - ((s1 - s0) ** 2 / (2.0 * gap) if abs(gap) > 1e-12 else 0.0)", ["slicer"]),
    ("slicer: fine-tune moves levels the wrong way", "src/serdes_sim/slicer.py", "new_levels = np.asarray(levels, dtype=float) + shift", "new_levels = np.asarray(levels, dtype=float) - shift", ["slicer"]),
    ("hybrid: decision delay ignores the precursor taps", "src/serdes_sim/hybrid.py", "delay = decision_delay(cursor, n_pre)", "delay = cursor", ["hybrid"]),
    ("hybrid: cascade response read at the wrong tap", "src/serdes_sim/hybrid.py", "main = cursor + n_pre\n    else:", "main = cursor\n    else:", ["hybrid"]),
    ("hybrid: detector without an FFE starts at the main cursor", "src/serdes_sim/hybrid.py", "delay = 0  # the detector's g[0]", "delay = cursor  # the detector's g[0]", ["hybrid"]),
    ("hybrid: scoring includes the training span", "src/serdes_sim/hybrid.py", "m0 = train_end\n    m_end", "m0 = 0\n    m_end", ["hybrid"]),
]


def clear_bytecode() -> None:
    """Remove cached bytecode. A mutation that keeps a line the same length, restored within the
    same second, can otherwise leave a stale .pyc that Python happily reuses."""
    for cache in (ROOT / "src").rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def tests_fail(fragments) -> bool:
    files = sorted(str(p) for frag in fragments for p in (ROOT / "tests").glob(f"test_*{frag}*.py"))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *files], cwd=ROOT, capture_output=True, text=True, env=env)
    return result.returncode != 0


def main() -> int:
    survivors = []
    for description, rel, old, new, fragments in MUTATIONS:
        path = ROOT / rel
        original = path.read_text()
        if old not in original:
            print(f"SKIPPED  {description}: target text not found (code changed?)")
            continue
        clear_bytecode()
        path.write_text(original.replace(old, new, 1))
        try:
            caught = tests_fail(fragments)
        finally:
            path.write_text(original)
            clear_bytecode()
        print(f"{'CAUGHT  ' if caught else 'SURVIVED'} {description}")
        if not caught:
            survivors.append(description)
    print(f"\n{len(MUTATIONS) - len(survivors)} of {len(MUTATIONS)} mutations caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
