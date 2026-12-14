"""What Level 2 is allowed to see about each rune. Nothing else crosses from Level 1 to Level 2.

Per rune, 24 numbers:
  letter    one-hot over ε A B C D
  charge    one-hot over (none) + - +1/2 -1/2
  ε-point   1 if this rune touches the previous one
  keep      Level 1's confidence that this is a real rune
  12 numbers measured on the rune's own slice (Level 1 computed them, see Level1._finish):
            log length, log duration, |area| share, peak, mean, log #dots inside, log(dot spacing / duration),
            swing (max - min of the moment), tension peak, sway swing, head time, tail time
"""

from __future__ import annotations

import numpy as np

from krypton.stage1.runes import CHARGES, LETTERS, Rune

NUMBER_KEYS = ("log_len", "log_dt", "area", "peak", "mean", "log_dots", "log_spacing_ratio", "swing", "tension",
               "sway", "t0", "t1")
N_TOKEN_FEATS = len(LETTERS) + len(CHARGES) + 2 + len(NUMBER_KEYS)


def token_features(runes: list[Rune]) -> np.ndarray:
    out = np.zeros((len(runes), N_TOKEN_FEATS), dtype=np.float32)
    for i, r in enumerate(runes):
        out[i, LETTERS.index(r.letter)] = 1.0
        out[i, len(LETTERS) + CHARGES.index(r.charge)] = 1.0
        out[i, 10] = float(r.eps_point_before)
        out[i, 11] = r.keep_prob
        out[i, 12:] = [r.numbers[k] for k in NUMBER_KEYS]
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)


def token_heads(runes: list[Rune]) -> list[float]:
    return [float(r.t0) for r in runes]
