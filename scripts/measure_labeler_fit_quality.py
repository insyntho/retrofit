"""Check the labeler's optimizer: does the fitted target beat the true curve's own RSS?

The true curve restricted to the window is inside the target family (E-001 C1), so a fitted
RSS clearly above the truth RSS means the multi-start optimizer missed the optimum.
"""

import sys

import numpy as np

from retrofit.curve import CurveConfig
from retrofit.generator import VALID_SHAPE_TYPES, GeneratorConfig, TypeGenerator
from retrofit.labeler import fit_type, observations

N_PER_TYPE = 12
cfg = GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))
rng = np.random.default_rng(11)
print(f"{'type':18s} {'fit>1.1x truth':>14s}  variants that failed")
only = sys.argv[1:]
for t in [x for x in VALID_SHAPE_TYPES if not only or x.value in only]:
    gen = TypeGenerator(t, config=cfg)
    bad = 0
    failed: set[str] = set()
    for _ in range(N_PER_TYPE):
        s = gen.sample_positive(rng)
        tau, u = observations(s.trace)
        u_true = np.interp(tau, s.truth.time, s.truth.height)
        rss_truth = float(np.sum((u - u_true) ** 2))
        fit = fit_type(t, tau, u, var_floor=1e-8)
        if fit.rss > 1.1 * rss_truth:
            bad += 1
            failed.add(s.truth.variant)
    print(f"{t.value:18s} {bad:>8d}/{N_PER_TYPE:<5d}  {', '.join(sorted(failed))}")
