"""Check the labeler's optimizer: does the fitted target beat the true curve's own RSS?"""

import sys

import numpy as np

from lib.curve import CurveConfig
from src.gen import GeneratorConfig, RuneGenerator, frontier_runes
from src.gen.labeler import fit_rune, observations

N_PER_RUNE = 12
cfg = GeneratorConfig(curve_config=CurveConfig())
rng = np.random.default_rng(11)
print(f"{'rune':20s} {'fit>1.1x truth':>14s}  variants that failed")
only = sys.argv[1:]
for r in [x for x in frontier_runes() if not only or x.key in only]:
    gen = RuneGenerator(r, config=cfg)
    bad = 0
    failed: set[str] = set()
    for _ in range(N_PER_RUNE):
        s = gen.sample_positive(rng)
        tau, u = observations(s.trace)
        u_true = np.interp(tau, s.truth.time, s.truth.height)
        rss_truth = float(np.sum((u - u_true) ** 2))
        fit = fit_rune(r, tau, u, var_floor=1e-8)
        if fit.rss > 1.1 * rss_truth:
            bad += 1
            failed.add(s.truth.variant)
    print(f"{r.key:20s} {bad:>8d}/{N_PER_RUNE:<5d}  {', '.join(sorted(failed))}")
