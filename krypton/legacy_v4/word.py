"""Charged-rune definitions (21 explicit classes: ε^0 + {ε, A, B, C, D} x {+, -, +1/2, -1/2})."""

from __future__ import annotations

import numpy as np

from krypton.stage1.preprocess.rail import Rail
from krypton.stage1.preprocess.t2l import Trace

MIN_TURN = np.pi / 8

BASE_RUNES = ("ε", "A", "B", "C", "D")
CHARGES = ("+", "-", "+1/2", "-1/2")
CHARGED_RUNE_NAMES: tuple[str, ...] = ("ε^0",) + tuple(
    f"{r}^{c}" for r in BASE_RUNES for c in CHARGES
)
NUM_CHARGED_RUNES = len(CHARGED_RUNE_NAMES)  # 1 (ε^0) + 5 x 4 = 21


def _rune_id(base_idx: int, charge_idx: int) -> int:
    return 1 + base_idx * 4 + charge_idx


def charged_rune_labels(tr: Trace) -> np.ndarray:
    """Compute per-frame (N,) charged-rune labels in 0..20 on the T2L moment signal.

    Used as auxiliary supervision for Stage 1A (Local Raw S4D) so the encoder learns
    threshold-free charged runes with their inner payload:
      - 0: ε^0 (dead-on the 0 baseline / quiet flat stretch)
      - 1..20: {ε, A, B, C, D} x {+, -, +1/2, -1/2}:
          '+'    : entire run > 0
          '-'    : entire run < 0
          '+1/2' : crosses 0 with HEAD (start) in +
          '-1/2' : crosses 0 with HEAD (start) in -
    """
    m = np.asarray(tr.moment, dtype=np.float64)
    n = len(m)
    scale = max(float(np.abs(m).max()), 1e-2)
    mn = m / scale
    if float(np.abs(mn).max()) < 0.03:
        # Entire signal sits dead-on 0 baseline -> ε^0
        return np.zeros(n, dtype=np.int64)

    kernel = np.array([0.25, 0.5, 0.25])
    ms = np.convolve(np.pad(mn, 1, mode="edge"), kernel, mode="valid")
    d1 = np.gradient(ms)
    d2 = np.gradient(d1)
    d1_eps = 0.02 * max(float(np.abs(d1).max()), 1e-6)
    d2_eps = 0.03 * max(float(np.abs(d2).max()), 1e-6)

    # -1 = ε^0 (dead-on zero baseline), 0 = ε (straight at any angle), 1..4 = A/B/C/D
    base = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if abs(ms[i]) < 0.02 and abs(d1[i]) < d1_eps:
            base[i] = -1  # ε^0
        elif abs(d2[i]) < d2_eps:
            base[i] = 0  # ε (linear/flat at non-zero height or slope)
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
        if b == -1:
            labels[i:j] = 0  # ε^0
        else:
            seg = mn[i:j]
            has_pos = bool(np.any(seg > 1e-3))
            has_neg = bool(np.any(seg < -1e-3))
            if has_pos and has_neg:
                head_pos = bool(seg[0] >= 0.0)
                charge_idx = 2 if head_pos else 3  # +1/2 or -1/2
            elif has_pos:
                charge_idx = 0  # +
            elif has_neg:
                charge_idx = 1  # -
            else:
                labels[i:j] = 0  # ε^0
                i = j
                continue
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
