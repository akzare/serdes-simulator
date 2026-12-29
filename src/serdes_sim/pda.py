"""Peak-distortion analysis (PDA) of a symbol-spaced pulse response.

With PAM4 levels -3, -1, +1, +3 and a pulse response h, the received sample for
the symbol at the main cursor is h[c] * a0 plus ISI from its neighbours. Each ISI
term can add up to 3 * |h[k]|, so the worst-case vertical opening of every PAM4
eye is

    opening = 2 * h[c] - 2 * 3 * sum_{k != c} |h[k]|

(adjacent levels are 2 apart). A positive value means the eye is open even for the
worst possible data pattern, before noise; a negative value means some patterns
close the eye (an equalizer is needed, though the eye may still be usable
statistically).
"""

from __future__ import annotations

import itertools

import numpy as np

from .signal import LEVELS

# Largest level magnitude (3) and the distance between adjacent levels (2).
_LEVEL_MAX = float(np.max(np.abs(LEVELS)))
_SPACING = 2.0


def isi_summary(pulse, cursor: int) -> dict:
    """Main cursor, pre/post-cursor sums, and the ISI-to-main ratio of a pulse."""
    p = np.asarray(pulse, dtype=float)
    # The cursor must point inside the pulse and at a non-zero sample.
    if not 0 <= cursor < p.size:
        raise ValueError("cursor out of range")
    main = abs(p[cursor])
    if main == 0:
        raise ValueError("main cursor is zero")
    # Total magnitude of the samples before (pre-cursor) and after (post-cursor) the main one.
    pre = float(np.abs(p[:cursor]).sum())
    post = float(np.abs(p[cursor + 1 :]).sum())
    # isi_ratio > 1 means the worst-case ISI is larger than the main cursor.
    return {"main": float(p[cursor]), "pre_sum": pre, "post_sum": post, "isi_ratio": (pre + post) / main}


def worst_case_eye_height(pulse, cursor: int) -> float:
    """Worst-case vertical eye opening of a PAM4 link with this pulse response."""
    p = np.asarray(pulse, dtype=float)
    if not 0 <= cursor < p.size:
        raise ValueError("cursor out of range")
    # Sum of |h[k]| over every sample except the main cursor.
    isi = float(np.abs(np.delete(p, cursor)).sum())
    # Level gap (2 * h[c]) minus the worst ISI pushing each of the two levels inwards (3 * isi each).
    return _SPACING * float(p[cursor]) - 2.0 * _LEVEL_MAX * isi


def exhaustive_eye_heights(pulse, cursor: int, max_taps: int = 8) -> np.ndarray:
    """Exact worst-case opening of the three PAM4 eyes by enumerating every pattern.

    Brute force (4^(taps - 1) patterns), so limited to short pulses. Used to check
    worst_case_eye_height; the three values are equal for a symmetric level set.
    """
    p = np.asarray(pulse, dtype=float)
    # 4**(taps - 1) patterns grow fast; refuse long pulses.
    if p.size > max_taps:
        raise ValueError(f"exhaustive search limited to {max_taps} taps")
    if not 0 <= cursor < p.size:
        raise ValueError("cursor out of range")
    # The ISI taps: every sample except the main cursor.
    others = np.delete(p, cursor)
    # Every combination of neighbour levels, one row per data pattern.
    patterns = np.array(list(itertools.product(LEVELS.astype(float), repeat=others.size))) if others.size else np.zeros((1, 0))
    # ISI value of each pattern.
    isi = patterns @ others
    # The extremes: the worst pattern pushes a level down (lowest) or up (highest).
    lowest = isi.min()
    highest = isi.max()
    levels = LEVELS.astype(float)
    # Eye i: lowest possible upper level minus highest possible lower level.
    return np.array([(p[cursor] * levels[i + 1] + lowest) - (p[cursor] * levels[i] + highest) for i in range(3)])
