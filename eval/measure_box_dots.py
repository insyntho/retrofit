"""Measure ideal-box widths and observed dots inside them, per frontier Rune (E-001 C9)."""

import numpy as np

from lib.curve import CurveConfig
from src.gen import GeneratorConfig, RuneGenerator, frontier_runes

cfg = GeneratorConfig(curve_config=CurveConfig())
rng = np.random.default_rng(0)
print(f"{'rune':20s} {'width':>6s} {'dots_med':>8s} {'<=3dots%':>8s} {'full[0,1]%':>10s}")
for r in frontier_runes():
    g = RuneGenerator(r, config=cfg)
    w, d, full = [], [], 0
    for _ in range(40):
        s = g.sample_positive(rng)
        b = s.target_box
        tau = np.unique(s.trace.tau)
        n = int(np.sum((tau >= b.time_start - 1e-9) & (tau <= b.time_end + 1e-9)))
        w.append(b.time_end - b.time_start)
        d.append(n)
        full += b.time_start <= 0.001 and b.time_end >= 0.999
    d_arr = np.array(d)
    print(
        f"{r.key:20s} {np.median(w):6.2f} {np.median(d_arr):8.0f} "
        f"{100 * np.mean(d_arr <= 3):8.0f} {100 * full / 40:10.0f}"
    )
