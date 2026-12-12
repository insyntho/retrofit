"""Stage II: the numbers of any tree, fitted on the dots, warm-started from the rail.

Two passes per candidate model:
1. warm start: many random starts (drawn per node role, see `draw`) are fitted to the rail on
   a dense grid. The rail is only used to find a good basin; its numbers are never reported.
2. values: the best warm starts are refined by least squares on the dots themselves.

The outer c, s of the box enter linearly, so they are solved exactly for every trial of the
other numbers (variable projection) and never searched.

Only the honest numbers move. A tree's parameter vector can be redundant (in c + s·exp(a + b·t)
the a only rescales, which s already does). Redundant directions are flat, and a fitter
wanders along them until the numbers overflow. So before fitting, the numbers are chosen
greedily, keeping one only if its Jacobian column is not already spanned by the ones kept so
far (`free_mask`); the rest stay at their starting values. The number kept is the generic
rank, the same count as the cost (checked at a typical start drawn from the hints, where waves have
their real frequency). The greedy order matters for signs: signed linear numbers
(c, s, weights, offsets) are kept first, then knots, slopes and exponents, and line intercepts
last, because an intercept inside exp only scales by a positive factor e^a and could never
flip a sign that a frozen weight fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .grammar.cost import jacobian
from .grammar.tree import Model, Node

WARM_GRID = 120
WARM_STARTS = 64
KEEP = 5
DOT_REFINE = 3
BAD = 1e3


@dataclass(frozen=True)
class Hints:
    """What the word and the rail say about a span before any fit (never fitted values)."""

    cycles: float = 1.0  # loops of the square in the span (letters / 4)
    lo: float = 0.0  # span in box time
    hi: float = 1.0


@dataclass(frozen=True)
class Fit:
    model: Model
    params: np.ndarray
    rms: float  # on the target it was fitted to

    def __call__(self, t) -> np.ndarray:
        return self.model(np.asarray(t, float), self.params)


# ------------------------------------------------------------------ starts
def draw(
    u: Node, rng: np.random.Generator, hints: Hints, role: str = "top", signs=None
) -> list[float]:
    """Random numbers for a piece, in evaluation order, scaled to the role each line plays.

    `signs` (a list, consumed from the end) fixes the growth/decay sign of each exponential's
    line, so the starts can cover every sign pattern evenly instead of by luck."""
    signs = [] if signs is None else signs
    k = u.kind
    if k == "line":
        width = max(hints.hi - hints.lo, 1e-3)
        if role == "wave":
            freq = 2 * np.pi * max(hints.cycles, 0.25) / width * rng.uniform(0.85, 1.15)
            phase = rng.uniform(0, 2 * np.pi)
            return [phase - freq * hints.lo, freq]
        if role == "exp":
            sign = signs.pop() if signs else rng.choice([-1, 1])
            rate = sign * np.exp(rng.uniform(np.log(0.5), np.log(25))) / width
            return [-rate * rng.uniform(hints.lo, hints.hi), rate]
        if role == "positive":  # argument of ln or a power: a + b·t > 0 on the span
            b = rng.normal(0, 2)
            return [abs(b) * width + rng.uniform(0.1, 2.0) - b * hints.lo, b]
        return [rng.normal(0, 1), rng.normal(0, 2)]
    out: list[float] = []
    if k == "wave":
        return draw(u.children[0], rng, hints, "wave", signs)
    if k in ("exp", "ln", "pow"):
        out += draw(
            u.children[0], rng, hints, {"exp": "exp", "ln": "positive", "pow": "positive"}[k], signs
        )
        if k == "pow":
            out.append(rng.uniform(-3, 3))
        return out
    if k == "sum":
        for c in u.children:
            out += draw(c, rng, hints, role, signs)
        out += [rng.normal(0, 1) for _ in range(sum(u.weighted))]
        if u.offset:
            out.append(rng.uniform(0.5, 2.0) if role == "positive" else rng.normal(0, 1))
        return out
    if k == "prod":
        for c in u.children:
            out += draw(c, rng, hints, role, signs)
        return out
    raise ValueError(k)


def starts(model: Model, rng: np.random.Generator, hints: list[Hints], knots: list[float], n: int):
    """n starts; start i gives the exponentials the growth/decay signs of the bits of i."""
    m = sum(1 for piece in model.pieces for x in piece.walk() if x.kind == "exp")
    for i in range(n):
        signs = [1 if (i >> b) & 1 else -1 for b in range(m)]
        p = [0.0, 1.0] + list(knots) + [1.0] * len(knots)
        for piece, h in zip(model.pieces, hints, strict=True):
            p += draw(piece, rng, h, signs=signs)
        yield np.array(p, float)


# ------------------------------------------------------------------ honest numbers
PRIORITY = {
    "c": 0,
    "s": 0,
    "weight": 1,
    "offset": 1,
    "knot": 2,
    "slope": 3,
    "exponent": 3,
    "intercept": 4,
}


def free_mask(model: Model, p: np.ndarray, t: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    """Which parameters to fit, decided at a typical point p (a start drawn from the hints):
    c and s, then each parameter in PRIORITY order whose normalised Jacobian column has a part
    of size > tol outside the span of the columns already kept."""
    roles = model.roles()
    J = jacobian(model, p, t)
    mask = np.zeros(model.n_params, bool)
    mask[:2] = True
    if not np.all(np.isfinite(J)):
        mask[:] = True
        return mask
    J = J / np.maximum(np.linalg.norm(J, axis=0), 1e-300)
    keep = [0, 1]
    for j in sorted(range(2, J.shape[1]), key=lambda j: (PRIORITY[roles[j]], j)):
        Q, _ = np.linalg.qr(J[:, keep + [j]])
        if abs(Q[:, -1] @ J[:, j]) > tol:
            keep.append(j)
    mask[keep] = True
    return mask


# ------------------------------------------------------------------ least squares
def _project(model: Model, t, y, p):
    """Best c, s for the other numbers in p (exact linear least squares)."""
    with np.errstate(all="ignore"):
        g = model.shape(t, p)
    if not np.all(np.isfinite(g)) or np.abs(g).max() > 1e8:
        return None
    A = np.column_stack([np.ones_like(g), g])
    cs, *_ = np.linalg.lstsq(A, y, rcond=None)
    return cs


def _complete(model: Model, t, y, p: np.ndarray) -> np.ndarray | None:
    cs = _project(model, t, y, p)
    if cs is None:
        return None
    p = p.copy()
    p[:2] = cs
    return p


def refine(model: Model, t, y, p0: np.ndarray, mask: np.ndarray, max_nfev: int = 400) -> Fit:
    """Least squares over the free numbers (c, s projected out), others held at p0."""
    p0 = np.asarray(p0, float)
    free = mask.copy()
    free[:2] = False
    idx = np.flatnonzero(free)

    def residual(q):
        p = p0.copy()
        p[idx] = q
        p = _complete(model, t, y, p)
        return np.full_like(y, BAD) if p is None else model(t, p) - y

    q = p0[idx]
    if idx.size:
        try:
            q = least_squares(residual, q, method="trf", max_nfev=max_nfev, x_scale="jac").x
        except (ValueError, np.linalg.LinAlgError):
            pass
    p = p0.copy()
    p[idx] = q
    p = _complete(model, t, y, p)
    if p is None:
        return Fit(model, p0, np.inf)
    return Fit(model, p, _rms(model(t, p) - y))


def _rms(r) -> float:
    r = np.asarray(r, float)
    return float(np.sqrt(np.mean(r**2))) if np.all(np.isfinite(r)) else np.inf


# ------------------------------------------------------------------ the two passes
def _far(a: np.ndarray, b: np.ndarray, d: float = 0.5) -> bool:
    return bool(a.size) and float(np.abs(a - b).max()) > d


def _diverse(mask: np.ndarray, scored: list, k: int) -> list[np.ndarray]:
    """k starts to refine: first the best start of every sign pattern of the free shape numbers
    (rates, frequencies, phases, exponents, knots; not c, s), then the best of the rest that are
    not close to one already taken. The best few raw starts often share one basin."""
    shape = mask.copy()
    shape[:2] = False

    def sig(p):
        x = p[shape]
        return np.sign(x) * np.log1p(np.abs(x))

    finite = [(r, p) for r, p in scored if np.isfinite(r)]
    taken: list[np.ndarray] = []
    patterns: set = set()
    for _, p0 in finite:
        pat = tuple(np.sign(p0[shape]).astype(int))
        if pat not in patterns:
            patterns.add(pat)
            taken.append(p0)
    taken = taken[:k]
    for _, p0 in finite:
        if len(taken) >= k:
            break
        if all(_far(sig(p0), sig(q)) for q in taken):
            taken.append(p0)
    return taken or [scored[0][1]]


def fit_model(
    model: Model,
    dots: tuple[np.ndarray, np.ndarray],
    rail_curve,
    hints: list[Hints],
    knots: list[float],
    seed: int = 0,
    warm_starts: int = WARM_STARTS,
    window: tuple[float, float] = (0.0, 1.0),
    extra: tuple[np.ndarray, ...] = (),
) -> Fit:
    """Warm start on the rail over `window`, then values on the dots. Returns the best fit on
    the dots. `extra` starts (e.g. pieces fitted span by span) are always refined on the dots."""
    rng = np.random.default_rng(seed)
    tw = np.linspace(window[0], window[1], WARM_GRID)
    yw = rail_curve(tw)
    scored = []
    for p0 in starts(model, rng, hints, knots, warm_starts):
        p = _complete(model, tw, yw, p0)
        scored.append((np.inf if p is None else _rms(model(tw, p) - yw), p0))
    scored.sort(key=lambda z: z[0])
    if not np.isfinite(scored[0][0]) and not extra:
        return Fit(model, scored[0][1], np.inf)
    mask = free_mask(model, extra[0] if extra else scored[0][1], tw)
    warm = [refine(model, tw, yw, p0, mask, max_nfev=80) for p0 in _diverse(mask, scored, KEEP)]
    warm.sort(key=lambda f: f.rms)
    t, y = dots
    pool = list(extra) + [w.params for w in warm[:DOT_REFINE]]
    fits = [refine(model, t, y, p0, mask) for p0 in pool]
    return min(fits, key=lambda f: f.rms)
