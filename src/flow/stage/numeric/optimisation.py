"""Pick the candidate whose own ride matches the rail's ride, compress, then simplify it.

Simplify: a tree whose basis columns all solve autonomous ODEs becomes an ODE system;
a concatenation of exponentials becomes one ODE whose rate switches at the junction;
anything else stays PCLIP (piecewise closed form inside the observed interval).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lib.grammar import resolved_args, word
from lib.rail import Rail, build_rail
from lib.t2l import Trace, ride
from src.model.reader.synth import GRID, true_letters

from ..symbolic.postprocess import Candidate
from .fitting import Fit, fit

DENSE = np.linspace(0.0, 1.0, 801)
SWITCHED = {"exp⧺exp", "line⧺exp"}


@dataclass
class Scored:
    candidate: Candidate
    fit: Fit
    trace_gap: float
    word: str
    word_gap: float
    rail_gap: float
    score: float


@dataclass
class Choice:
    best: Scored
    ranked: list[Scored]
    kind: str
    states: list[dict] = field(default_factory=list)


def _grid(tr: Trace):
    g = np.linspace(0, tr.s[-1], GRID)
    return np.stack([np.interp(g, tr.s, c) for c in tr.stack()])


def trace_gap(a: Trace, b: Trace) -> float:
    A, B = _grid(a), _grid(b)
    scale = np.abs(A).max(1, keepdims=True).clip(1e-9)
    return float(np.sqrt(np.mean(((A - B) / scale) ** 2)))


def edit(a: str, b: str) -> float:
    x, y = a.split(), b.split()
    d = np.arange(len(y) + 1, dtype=float)
    for i, u in enumerate(x, 1):
        prev, d[0] = d.copy(), i
        for j, v in enumerate(y, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (u != v))
    return float(d[-1] / max(len(x), len(y), 1))


def candidate_ride(f: Fit, rail: Rail):
    yd = f(DENSE)
    if not np.all(np.isfinite(yd)):
        return None, None, None
    r = build_rail(DENSE, yd, n=len(rail.s), y_span=1.0)
    tr = ride(r.s, r.theta, r.kappa)
    g = np.linspace(0, r.length, GRID)
    return r, tr, word(true_letters(r, yd, g, DENSE))


def choose(cands: list[Candidate], tn, yn, rail: Rail, trace: Trace, data_word: str) -> Choice:
    scored = []
    for cd in cands:
        f = fit(cd.template, tn, yn)
        r, tr, w = candidate_ride(f, rail)
        if tr is None:
            continue
        gap = trace_gap(trace, tr)
        wg = edit(w, data_word)
        rg = float(np.sqrt(np.mean((f(DENSE) - rail.spline(DENSE)) ** 2)))
        score = gap + rg + 0.5 * wg + 0.02 * cd.template.size - 0.05 * np.log(max(cd.p, 1e-6))
        scored.append(Scored(cd, f, gap, w, wg, rg, score))
    scored.sort(key=lambda s: s.score)
    best = compress(scored)
    T = best.candidate.template
    kind = form(T)
    return Choice(best, scored, kind, ode_states(best.fit) if kind == "ode" else [])


def compress(scored: list[Scored], rel: float = 0.1, slack: float = 0.02) -> Scored:
    """Among shapes that ride as well as the best one, take the most compressed tree."""
    tg = min(s.trace_gap for s in scored)
    rg = min(s.rail_gap for s in scored)
    ok = [
        s
        for s in scored
        if s.trace_gap <= tg * (1 + rel) + slack and s.rail_gap <= rg * (1 + rel) + slack
    ]
    ok = ok or scored[:1]
    rank = {"ode": 0, "switch": 1, "pclip": 2}
    return min(
        ok, key=lambda s: (rank[form(s.candidate.template)], s.candidate.template.size, s.score)
    )


def form(T) -> str:
    return "ode" if T.is_ode else "switch" if T.name in SWITCHED else "pclip"


def ode_states(f: Fit) -> list[dict]:
    """One dict per state: closed-form value in tau, rate in tau, and its weight in the output."""
    out = []
    cols = resolved_args(f.template, f.q)
    for j, ((kind, a), c) in enumerate(zip(cols, f.c, strict=False)):
        if kind == "one":
            continue
        n = f"x{j}"
        if kind == "t":
            out.append(dict(name=n, weight=c, value=lambda tau: tau, rate="1"))
        elif kind == "exp":
            out.append(
                dict(
                    name=n,
                    weight=c,
                    value=lambda tau, k=a[0]: np.exp(k * tau),
                    rate=f"{a[0]:.6g}*{n}",
                )
            )
        elif kind == "sig":
            k, c0 = a
            out.append(
                dict(
                    name=n,
                    weight=c,
                    value=lambda tau, k=k, c0=c0: 1 / (1 + np.exp(-k * (tau - c0))),
                    rate=f"{k:.6g}*{n}*(1 - {n})",
                )
            )
        elif kind in ("sin", "dsin"):
            lam, w = (0.0, a[0]) if kind == "sin" else a
            m = f"x{j + 1}"
            out.append(
                dict(
                    name=n,
                    weight=c,
                    value=lambda tau, lm=lam, w=w: np.exp(-lm * tau) * np.sin(w * tau),
                    rate=f"{-lam:.6g}*{n} + {w:.6g}*{m}",
                )
            )
            out.append(
                dict(
                    name=m,
                    weight=f.c[j + 1],
                    value=lambda tau, lm=lam, w=w: np.exp(-lm * tau) * np.cos(w * tau),
                    rate=f"{-lam:.6g}*{m} - {w:.6g}*{n}",
                )
            )
    return out
