"""Charged-rune definitions (20 classes: {ε, A, B, C, D} x {+, -, +1/2, -1/2}) and diagnostics."""

from __future__ import annotations

import numpy as np

from krypton.sense.rail import Rail
from krypton.sense.t2l import Trace

MIN_TURN = np.pi / 8

BASE_RUNES = ("ε", "A", "B", "C", "D")
CHARGES = ("+", "-", "+1/2", "-1/2")
CHARGED_RUNE_NAMES: tuple[str, ...] = tuple(
    f"{r}^{c}" for r in BASE_RUNES for c in CHARGES
)
NUM_CHARGED_RUNES = len(CHARGED_RUNE_NAMES)  # 5 x 4 = 20


def _rune_id(base_idx: int, charge_idx: int) -> int:
    return base_idx * 4 + charge_idx


def charged_rune_labels(tr: Trace) -> np.ndarray:
    """Compute per-frame (N,) charged-rune labels in 0..19 on the T2L moment signal.

    Used strictly as auxiliary supervision for Stage 1A (Local Raw S4D) so the encoder
    learns to emit soft, threshold-free charged runes with their inner payload:
      - 5 base runes: ε (flat/linear at any angle), A (+,+), B (+,-), C (-,-), D (-,+)
      - 4 charges per contiguous run:
          '+'    : entire run >= 0 (including exact 0 baseline)
          '-'    : entire run < 0
          '+1/2' : crosses 0 with HEAD (start) in +
          '-1/2' : crosses 0 with HEAD (start) in -
    """
    m = np.asarray(tr.moment, dtype=np.float64)
    n = len(m)
    scale = max(float(np.abs(m).max()), 1e-2)
    mn = m / scale
    if float(np.abs(mn).max()) < 0.03:
        # Flat/straight line -> ε^+ (base_idx=0, charge_idx=0)
        return np.zeros(n, dtype=np.int64)

    # Light 3-point smoothing for clean trend derivatives
    kernel = np.array([0.25, 0.5, 0.25])
    ms = np.convolve(np.pad(mn, 1, mode="edge"), kernel, mode="valid")
    d1 = np.gradient(ms)
    d2 = np.gradient(d1)
    d2_eps = 0.03 * max(float(np.abs(d2).max()), 1e-6)

    # Per-frame base rune: 0 = ε (straight at any angle: |m''| tiny), 1..4 = A/B/C/D
    base = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if abs(d2[i]) < d2_eps:
            base[i] = 0  # ε: flat/linear at any slope!
        elif d1[i] >= 0 and d2[i] >= 0:
            base[i] = 1  # A: (+, +)
        elif d1[i] >= 0 and d2[i] < 0:
            base[i] = 2  # B: (+, -)
        elif d1[i] < 0 and d2[i] < 0:
            base[i] = 3  # C: (-, -)
        else:
            base[i] = 4  # D: (-, +)

    labels = np.zeros(n, dtype=np.int64)
    i = 0
    while i < n:
        b = int(base[i])
        j = i + 1
        while j < n and int(base[j]) == b:
            j += 1
        seg = mn[i:j]
        has_pos = bool(np.any(seg > 1e-3))
        has_neg = bool(np.any(seg < -1e-3))
        if has_pos and has_neg:
            # Crossing run: charge depends on whether HEAD (start) is in + or -
            head_pos = bool(seg[0] >= 0.0)
            charge_idx = 2 if head_pos else 3  # +1/2 or -1/2
        elif has_neg:
            charge_idx = 1  # -
        else:
            charge_idx = 0  # + (includes exact 0 baseline)
        labels[i:j] = _rune_id(b, charge_idx)
        i = j
    return labels


def diagnostic_word(rail: Rail) -> str:
    """Read a human-readable rune word (A, B, C, D, or ε) on the rail for diagnostics only."""
    sp = np.sign(np.sin(rail.theta))
    sk = np.sign(rail.kappa)
    letters: list[str] = []
    n = len(rail.s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sp[j] == sp[i] and sk[j] == sk[i]:
            j += 1
        turn = float(np.abs(np.trapezoid(rail.kappa[i:j], rail.s[i:j]))) if j - i > 1 else 0.0
        if turn >= MIN_TURN and sp[i] != 0 and sk[i] != 0:
            if sp[i] > 0 and sk[i] > 0:
                ch = "A"
            elif sp[i] > 0 and sk[i] < 0:
                ch = "B"
            elif sp[i] < 0 and sk[i] < 0:
                ch = "C"
            else:
                ch = "D"
            if not letters or letters[-1] != ch:
                letters.append(ch)
        i = j
    return "".join(letters) if letters else "ε"
