"""Label the generator's own ideal boxes with the computed labeler (evidence log E-005)."""

import collections

import numpy as np

from lib.curve import CurveConfig
from src.gen import GeneratorConfig, RuneGenerator, frontier_runes
from src.gen.labeler import label_window, observations

N_PER_RUNE = 12
cfg = GeneratorConfig(curve_config=CurveConfig())
rng = np.random.default_rng(5)

print(f"seed=5, {N_PER_RUNE} positives per Rune, delta=4 AICc, misfit chi2>3")
print(f"{'rune':20s} {'box: R/U/I':>12s} {'full: R/U/I':>12s}  top non-RUNE reasons on box")
for r in frontier_runes():
    gen = RuneGenerator(r, config=cfg)
    box_c: collections.Counter[str] = collections.Counter()
    full_c: collections.Counter[str] = collections.Counter()
    why: collections.Counter[str] = collections.Counter()
    for _ in range(N_PER_RUNE):
        s = gen.sample_positive(rng)
        tau, u = observations(s.trace)
        b = s.target_box
        wb = label_window(tau, u, r, b.time_start, b.time_end, noise=s.truth.noise)
        wf = label_window(tau, u, r, 0.0, 1.0, noise=s.truth.noise)
        box_c[wb.label.value] += 1
        full_c[wf.label.value] += 1
        if wb.label.value != "rune":
            rival = min(wb.fits[1:], key=lambda f: f.aicc).rune.key if len(wb.fits) > 1 else "-"
            why[f"{wb.reason}({rival})"] += 1

    def rui(c: collections.Counter[str]) -> str:
        return f"{c['rune']}/{c['underdetermined']}/{c['invalid']}"

    top = ", ".join(f"{k} x{v}" for k, v in why.most_common(2))
    print(f"{r.key:20s} {rui(box_c):>12s} {rui(full_c):>12s}  {top}")
