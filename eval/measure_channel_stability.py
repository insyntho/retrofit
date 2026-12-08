"""Same clean curve + same timestamps, two independent noise draws -> per-channel agreement."""

import numpy as np

from lib.curve import CurveConfig, build_curve
from lib.io.contract import build_trace
from src.gen import (
    add_observation_noise,
    frontier_runes,
    sample_timestamps,
    sample_truth_recipe,
)
from src.gen.types import SamplingStyle

CH = [
    "height",
    "slope",
    "heading",
    "bend",
    "log_curve",
    "log_rate",
]
RIDE_CH = [
    "coaster_speed",
    "coaster_tan",
    "coaster_norm",
    "swing_x",
    "swing_y",
    "swing",
    "ruler",
]
cfg = CurveConfig()
rng = np.random.default_rng(1)
grid = np.linspace(0.02, 0.98, 200)
res: dict[str, list[float]] = {c: [] for c in CH + RIDE_CH}
for r in frontier_runes():
    for _ in range(12):
        t_obs, _n = sample_timestamps(rng, SamplingStyle.UNIFORM_JITTER)
        t_den = np.linspace(t_obs[0], t_obs[-1], 64)
        try:
            rec = sample_truth_recipe(r, rng, t_obs, t_den)
        except Exception:
            continue
        y = np.asarray(rec["y_obs"], float)
        curves = []
        for _k in range(2):
            yn = add_observation_noise(rng, y, noise_frac=0.02, n_replicates=1)
            curves.append(build_curve(build_trace(t_obs, yn, output_name="Y"), config=cfg))
        for c in CH:
            a = np.interp(grid, curves[0].time, getattr(curves[0], c))
            b = np.interp(grid, curves[1].time, getattr(curves[1], c))
            if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                res[c].append(float(np.corrcoef(a, b)[0, 1]))
        r0, r1 = curves[0].ride, curves[1].ride
        if r0 is not None and r1 is not None:
            for c in RIDE_CH:
                a = np.interp(grid, r0.time, getattr(r0, c))
                b = np.interp(grid, r1.time, getattr(r1, c))
                if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                    res[c].append(float(np.corrcoef(a, b)[0, 1]))
print(f"noise 2% of amplitude, uniform-jitter sampling, {len(frontier_runes())} runes x 12 curves")
print(f"{'channel':12s} {'median r':>9s} {'r<0.5 %':>8s}  (r = agreement between two noise draws)")
for c in CH + RIDE_CH:
    arr = np.array(res[c])
    print(f"{c:12s} {np.median(arr):9.2f} {100 * np.mean(arr < 0.5):8.0f}")
