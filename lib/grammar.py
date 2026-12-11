"""Rune grammar v5, deflated: expression trees over letters, charts and laws, with zero numbers.

Every template is a tree in the v5 laws (concatenation ⧺, sum +, product ×, power ^r,
chart composition ∘) whose leaves are lines (ε). Numerically a template is a linear
combination of basis columns whose shapes depend on a few nonlinear constants q.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LETTERS = ("ε", "A", "B", "C", "D")
KAPPA_STRAIGHT = 0.2
MIN_TURN = np.pi / 8


def _sig(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def _pos(x):
    return np.maximum(x, 0.0)


COLUMN = {
    "one": lambda t: np.ones_like(t),
    "t": lambda t: t,
    "exp": lambda t, k: np.exp(np.clip(k * t, -60, 60)),
    "sin": lambda t, w: np.sin(w * t),
    "cos": lambda t, w: np.cos(w * t),
    "dsin": lambda t, lam, w: np.exp(-lam * t) * np.sin(w * t),
    "dcos": lambda t, lam, w: np.exp(-lam * t) * np.cos(w * t),
    "sig": lambda t, k, c: _sig(k * (t - c)),
    "pow": lambda t, r, d: (t + d) ** r,
    "log": lambda t, d: np.log(t + d),
    "gam": lambda t, r, k: _pos(t) ** r * np.exp(-k * t),
    "bump": lambda t, c, w: np.exp(-0.5 * ((t - c) / w) ** 2),
    "hill": lambda t, n, K: _pos(t) ** n / (K**n + _pos(t) ** n),
    "hinge": lambda t, c: _pos(t - c),
    "sat": lambda t, c, k: 1 - np.exp(-k * _pos(t - c)),
    "pre": lambda t, c, k: 1 - np.exp(-k * np.minimum(t, c)),
}
AUTONOMOUS = {"one", "t", "exp", "sin", "cos", "dsin", "dcos", "sig"}


@dataclass
class Template:
    name: str
    tree: str
    expr: str
    q: dict[str, tuple[float, float, str]]
    cols: list[tuple[str, tuple[str, ...]]]
    groups: list[tuple[int, ...]]
    constraint: object = None
    extra: dict = field(default_factory=dict)

    def columns(self, t, qv) -> np.ndarray:
        return np.stack([COLUMN[k](t, *a) for k, a in resolved_args(self, qv)], -1)

    def __call__(self, t, qv, c):
        return self.columns(np.asarray(t, float), qv) @ np.asarray(c, float)

    @property
    def is_ode(self) -> bool:
        return all(k in AUTONOMOUS for k, _ in self.cols)

    @property
    def size(self) -> int:
        return len(self.q) + len(self.cols)

    def sample_q(self, rng) -> np.ndarray:
        for _ in range(200):
            qv = np.array([_draw(rng, *spec) for spec in self.q.values()])
            if self.constraint is None or self.constraint(dict(zip(self.q, qv, strict=False))):
                return qv
        return qv


def _draw(rng, lo, hi, kind):
    if kind == "log":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if kind == "slog":
        return float(rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


W = (2 * np.pi * 0.6, 2 * np.pi * 4.0, "log")
TEMPLATES = [
    Template("line", "ε", "a + b·t", {}, [("one", ()), ("t", ())], [(1,)]),
    Template(
        "exp",
        "exp∘ε",
        "a + b·exp(k·t)",
        {"k": (0.6, 9.0, "slog")},
        [("one", ()), ("exp", ("k",))],
        [(1,)],
    ),
    Template(
        "logistic",
        "logistic∘ε",
        "a + b·σ(k·(t − c))",
        {"k": (6.0, 45.0, "log"), "c": (0.12, 0.88, "lin")},
        [("one", ()), ("sig", ("k", "c"))],
        [(1,)],
    ),
    Template(
        "power",
        "ε^r",
        "a + b·(t + d)^r",
        {"r": (0.15, 3.5, "log"), "d": (0.005, 0.3, "log")},
        [("one", ()), ("pow", ("r", "d"))],
        [(1,)],
        lambda e: abs(np.log(e["r"])) > 0.35,
    ),
    Template(
        "log",
        "ε∘log",
        "a + b·log(t + d)",
        {"d": (0.003, 0.3, "log")},
        [("one", ()), ("log", ("d",))],
        [(1,)],
    ),
    Template(
        "wave",
        "(ABCD)^r",
        "a + b·sin(ω·t + φ)",
        {"w": W},
        [("one", ()), ("sin", ("w",)), ("cos", ("w",))],
        [(1, 2)],
    ),
    Template(
        "exp+exp",
        "exp∘ε + exp∘ε",
        "a + b·exp(−k₁·t) + c·exp(−k₂·t)",
        {"k1": (0.4, 30.0, "log"), "k2": (0.4, 30.0, "log")},
        [("one", ()), ("exp", ("nk1",)), ("exp", ("nk2",))],
        [(1,), (2,)],
        lambda e: e["k2"] / e["k1"] > 2.5,
    ),
    Template(
        "exp+line",
        "exp∘ε + ε",
        "a + b·t + c·exp(k·t)",
        {"k": (0.8, 12.0, "slog")},
        [("one", ()), ("t", ()), ("exp", ("k",))],
        [(1,), (2,)],
    ),
    Template(
        "exp×wave",
        "exp∘ε × (ABCD)^r",
        "a + b·exp(−λ·t)·sin(ω·t + φ)",
        {"lam": (0.6, 6.0, "log"), "w": (2 * np.pi * 0.9, 2 * np.pi * 4.5, "log")},
        [("one", ()), ("dsin", ("lam", "w")), ("dcos", ("lam", "w"))],
        [(1, 2)],
    ),
    Template(
        "line+wave",
        "ε + (ABCD)^r",
        "a + b·t + c·sin(ω·t + φ)",
        {"w": W},
        [("one", ()), ("t", ()), ("sin", ("w",)), ("cos", ("w",))],
        [(1,), (2, 3)],
    ),
    Template(
        "exp+wave",
        "exp∘ε + (ABCD)^r",
        "a + b·exp(−k·t) + c·sin(ω·t + φ)",
        {"k": (1.0, 15.0, "log"), "w": W},
        [("one", ()), ("exp", ("nk",)), ("sin", ("w",)), ("cos", ("w",))],
        [(1,), (2, 3)],
    ),
    Template(
        "power×exp",
        "ε^r × exp∘ε",
        "a + b·t^r·exp(−k·t)",
        {"r": (0.5, 4.0, "log"), "k": (1.5, 60.0, "log")},
        [("one", ()), ("gam", ("r", "k"))],
        [(1,)],
        lambda e: 0.04 < e["r"] / e["k"] < 0.7,
    ),
    Template(
        "logistic+line",
        "logistic∘ε + ε",
        "a + b·t + c·σ(k·(t − c₀))",
        {"k": (8.0, 45.0, "log"), "c": (0.15, 0.85, "lin")},
        [("one", ()), ("t", ()), ("sig", ("k", "c"))],
        [(1,), (2,)],
    ),
    Template(
        "wave+wave",
        "(ABCD)^r + (ABCD)^r",
        "a + b·sin(ω₁·t + φ₁) + c·sin(ω₂·t + φ₂)",
        {
            "w1": (2 * np.pi * 0.6, 2 * np.pi * 2.0, "log"),
            "w2": (2 * np.pi * 1.5, 2 * np.pi * 5.0, "log"),
        },
        [("one", ()), ("sin", ("w1",)), ("cos", ("w1",)), ("sin", ("w2",)), ("cos", ("w2",))],
        [(1, 2), (3, 4)],
        lambda e: e["w2"] / e["w1"] > 2.0,
    ),
    Template(
        "logistic+logistic",
        "logistic∘ε + logistic∘ε",
        "a + b·σ(k₁·(t − c₁)) + c·σ(k₂·(t − c₂))",
        {
            "k1": (8.0, 45.0, "log"),
            "c1": (0.1, 0.9, "lin"),
            "k2": (8.0, 45.0, "log"),
            "c2": (0.1, 0.9, "lin"),
        },
        [("one", ()), ("sig", ("k1", "c1")), ("sig", ("k2", "c2"))],
        [(1,), (2,)],
        lambda e: e["c2"] - e["c1"] > 0.25,
    ),
    Template(
        "bump",
        "exp∘(ε^2)",
        "a + b·exp(−(t − c)²/(2w²))",
        {"c": (0.1, 0.9, "lin"), "w": (0.04, 0.25, "log")},
        [("one", ()), ("bump", ("c", "w"))],
        [(1,)],
    ),
    Template(
        "hill",
        "logistic∘ε∘log",
        "a + b·tⁿ/(Kⁿ + tⁿ)",
        {"n": (1.5, 6.0, "log"), "K": (0.1, 0.7, "log")},
        [("one", ()), ("hill", ("n", "K"))],
        [(1,)],
    ),
    Template(
        "line⧺line",
        "ε ⧺ ε",
        "a + b·t + c·(t − c₀)₊",
        {"c": (0.15, 0.85, "lin")},
        [("one", ()), ("t", ()), ("hinge", ("c",))],
        [(1,), (2,)],
    ),
    Template(
        "line⧺exp",
        "ε ⧺ exp∘ε",
        "a + b·(1 − exp(−k·(t − c₀)₊))",
        {"c": (0.1, 0.6, "lin"), "k": (3.0, 30.0, "log")},
        [("one", ()), ("sat", ("c", "k"))],
        [(1,)],
    ),
    Template(
        "exp⧺exp",
        "exp∘ε ⧺ exp∘ε",
        "a + b·(1 − exp(−k₁·min(t, c₀))) + c·(1 − exp(−k₂·(t − c₀)₊))",
        {"c": (0.15, 0.85, "lin"), "k1": (2.0, 40.0, "log"), "k2": (2.0, 40.0, "log")},
        [("one", ()), ("pre", ("c", "k1")), ("sat", ("c", "k2"))],
        [(1,), (2,)],
    ),
]
INDEX = {T.name: i for i, T in enumerate(TEMPLATES)}


def by_name(name: str) -> Template:
    return TEMPLATES[INDEX[name]]


def resolved_args(T: Template, qv) -> list[tuple[str, tuple[float, ...]]]:
    env = dict(zip(T.q, qv, strict=False))
    env.update({"n" + k: -v for k, v in list(env.items())})
    return [(k, tuple(env[a] for a in args)) for k, args in T.cols]


def sample_coefs(T: Template, rng) -> np.ndarray:
    c = np.zeros(len(T.cols))
    c[0] = rng.normal()
    for g in T.groups:
        A = rng.uniform(0.3, 1.0) * rng.choice([-1, 1])
        if len(g) == 1:
            c[g[0]] = A
        else:
            ph = rng.uniform(0, 2 * np.pi)
            c[g[0]], c[g[1]] = A * np.cos(ph), A * np.sin(ph)
    return c


def letters(dy, kappa, s):
    """Per-position letter ids over arc length: ε where the rail runs straight."""
    lab = np.where(dy >= 0, np.where(kappa >= 0, 1, 2), np.where(kappa < 0, 3, 4))
    lab = np.where(np.abs(kappa) < KAPPA_STRAIGHT, 0, lab)
    ds = np.gradient(s)
    out = lab.copy()
    m = np.concatenate([[True], lab[1:] != lab[:-1], [True]])
    edges = np.flatnonzero(m)
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        if lab[a] and np.sum(np.abs(kappa[a:b]) * ds[a:b]) < MIN_TURN:
            out[a:b] = 0
    return out


def word(ids, min_frac: float = 0.015) -> str:
    ids = np.asarray(ids)
    n = len(ids)
    m = np.concatenate([[True], ids[1:] != ids[:-1], [True]])
    edges = np.flatnonzero(m)
    runs = [(int(ids[a]), b - a) for a, b in zip(edges[:-1], edges[1:], strict=False)]
    runs = [r for r in runs if r[1] >= min_frac * n] or runs
    out = []
    for k, _ in runs:
        if not out or out[-1] != k:
            out.append(k)
    return " ".join(LETTERS[k] for k in out)
