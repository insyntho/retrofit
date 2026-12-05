"""Label the generator's own ideal boxes with the computed labeler (evidence log E-005).

For each Type: draw positives, label (a) the generator's ideal box and (b) the full graph
[0, 1] against CONFUSABLE_NEIGHBORS on raw observations, and count verdicts and reasons.
"""

import collections

import numpy as np

from retrofit.curve import CurveConfig
from retrofit.generator import VALID_SHAPE_TYPES, GeneratorConfig, TypeGenerator
from retrofit.labeler import label_window, observations

N_PER_TYPE = 12
cfg = GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))
rng = np.random.default_rng(5)

print(f"seed=5, {N_PER_TYPE} positives per Type, delta=4 AICc, misfit chi2>3")
print(f"{'type':18s} {'box: T/U/I':>12s} {'full: T/U/I':>12s}  top non-TYPE reasons on box")
for t in VALID_SHAPE_TYPES:
    gen = TypeGenerator(t, config=cfg)
    box_c: collections.Counter[str] = collections.Counter()
    full_c: collections.Counter[str] = collections.Counter()
    why: collections.Counter[str] = collections.Counter()
    for _ in range(N_PER_TYPE):
        s = gen.sample_positive(rng)
        tau, u = observations(s.trace)
        b = s.target_box
        wb = label_window(tau, u, t, b.time_start, b.time_end, noise=s.truth.noise)
        wf = label_window(tau, u, t, 0.0, 1.0, noise=s.truth.noise)
        box_c[wb.label.value] += 1
        full_c[wf.label.value] += 1
        if wb.label.value != "type":
            rival = min(wb.fits[1:], key=lambda f: f.aicc).shape_type.value if wb.fits else "-"
            why[f"{wb.reason}({rival})"] += 1

    def tui(c: collections.Counter[str]) -> str:
        return f"{c['type']}/{c['underdetermined']}/{c['invalid']}"

    top = ", ".join(f"{k} x{v}" for k, v in why.most_common(2))
    print(f"{t.value:18s} {tui(box_c):>12s} {tui(full_c):>12s}  {top}")
