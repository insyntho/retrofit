"""Measure ideal-box widths and observed dots inside them, per Type (E-001 C9)."""

import numpy as np

from retrofit.curve import CurveConfig
from retrofit.generator import VALID_SHAPE_TYPES, GeneratorConfig, TypeGenerator

cfg = GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))
rng = np.random.default_rng(0)
print(f"{'type':18s} {'width':>6s} {'dots_med':>8s} {'<=3dots%':>8s} {'full[0,1]%':>10s}")
for t in VALID_SHAPE_TYPES:
    g = TypeGenerator(t, config=cfg)
    w, d, full = [], [], 0
    for _ in range(40):
        s = g.sample_positive(rng)
        b = s.target_box
        tau = np.unique(s.trace.tau)
        n = int(np.sum((tau >= b.time_start - 1e-9) & (tau <= b.time_end + 1e-9)))
        w.append(b.time_end - b.time_start)
        d.append(n)
        full += b.time_start <= 0.001 and b.time_end >= 0.999
    d = np.array(d)
    print(
        f"{t.value:18s} {np.median(w):6.2f} {np.median(d):8.0f} "
        f"{100 * np.mean(d <= 3):8.0f} {100 * full / 40:10.0f}"
    )
