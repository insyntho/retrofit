"""Expression trees of the grammar: one atom, five laws.

Atom
    ε         the line            a + b·t                                   2 numbers

Laws (u, v are trees)
    u ⧺ v     concatenation       u before the knot k, v after it, glued     1 number (k)
                                  so the curve is continuous (C0)
    wave∘ε    power / repeat      sin(a + b·t): the square's loop ABCD       0 numbers
              of a looping block  repeated r = b/2π times (fractional)       (its line has 2)
    u^r       power               u^r on u > 0                               1 number (r)
    u + v     sum                 w_u·u + w_v·v + c                          see `Sum`
    u × v     product             u·v                                        0 numbers
    exp∘u     composition         exp(u)                                     0 numbers
    ln∘u      composition         ln(u) on u > 0                             0 numbers

Subtraction is a sum with a negative weight, division is a product with a power -1. The
logistic is sugar: (1 + exp∘ε)^-1 = (exp∘ε + c)^r at r = -1.

A Piece is a concatenation-free tree. A Model is c + s·(piece_1 ⧺ w_2·piece_2 ⧺ ...): the outer
c, s are the box's offset and scale, each later piece has its own scale w_j. Concatenation only
ever appears at the top (normal form rule N1 floats it there), so a Model is the whole grammar.

Every tree evaluates on numpy arrays and also as a sympy expression (for export).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

EXP_CLIP = 60.0


@dataclass(frozen=True)
class Node:
    kind: str
    children: tuple[Node, ...] = ()
    weighted: tuple[bool, ...] = ()  # Sum only: which children carry a weight
    offset: bool = False  # Sum only: whether the sum carries a constant

    # ---------------------------------------------------------------- structure
    @property
    def own_params(self) -> int:
        if self.kind == "line":
            return 2
        if self.kind == "pow":
            return 1
        if self.kind == "sum":
            return sum(self.weighted) + int(self.offset)
        return 0

    @property
    def n_params(self) -> int:
        return self.own_params + sum(c.n_params for c in self.children)

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)

    @property
    def depth(self) -> int:
        return 1 + max((c.depth for c in self.children), default=0)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    # ---------------------------------------------------------------- printing
    def __str__(self) -> str:
        k = self.kind
        if k == "line":
            return "ε"
        if k == "wave":
            return "wave∘ε"
        if k in ("exp", "ln"):
            a = str(self.children[0])
            return f"{k}∘{a}" if self.children[0].kind in ("line", "wave") else f"{k}∘({a})"
        if k == "pow":
            a = str(self.children[0])
            return f"{a}^r" if self.children[0].kind == "line" else f"({a})^r"
        if k == "sum":
            if len(self.children) == 1:
                (c,) = self.children
                body = ("w·" if self.weighted[0] else "") + _wrap(c, "prod")
                return f"{body} + c" if self.offset else body
            return " + ".join(_wrap(c, "sum") for c in self.children)
        if k == "prod":
            return " × ".join(_wrap(c, "prod") for c in self.children)
        raise ValueError(k)

    # ---------------------------------------------------------------- numbers
    def evaluate(self, t: np.ndarray, p: np.ndarray, i: int = 0) -> tuple[np.ndarray, int]:
        """Value on t with parameters read from p starting at index i. Returns (value, next i)."""
        k = self.kind
        if k == "line":
            return p[i] + p[i + 1] * t, i + 2
        vals = []
        for c in self.children:
            v, i = c.evaluate(t, p, i)
            vals.append(v)
        if k == "sum":
            out = np.zeros_like(t, dtype=float)
            for v, w in zip(vals, self.weighted, strict=True):
                if w:
                    out = out + p[i] * v
                    i += 1
                else:
                    out = out + v
            if self.offset:
                out = out + p[i]
                i += 1
            return out, i
        if k == "prod":
            out = vals[0]
            for v in vals[1:]:
                out = out * v
            return out, i
        (u,) = vals
        if k == "exp":
            return np.exp(np.clip(u, -EXP_CLIP, EXP_CLIP)), i
        if k == "ln":
            with np.errstate(all="ignore"):
                return np.where(u > 0, np.log(np.abs(u) + 1e-300), np.nan), i
        if k == "wave":
            return np.sin(u), i
        if k == "pow":
            with np.errstate(all="ignore"):
                return np.where(u > 0, np.abs(u) ** p[i], np.nan), i + 1
        raise ValueError(k)

    def roles(self) -> list[str]:
        """What each parameter does, in evaluation order."""
        if self.kind == "line":
            return ["intercept", "slope"]
        out = [r for c in self.children for r in c.roles()]
        if self.kind == "pow":
            out.append("exponent")
        if self.kind == "sum":
            out += ["weight"] * sum(self.weighted) + ["offset"] * int(self.offset)
        return out

    def symbolic(self, t: sp.Symbol, names: list[sp.Symbol]) -> sp.Expr:
        """sympy expression; parameter symbols are appended to `names` in evaluation order."""

        def new(prefix):
            s = sp.Symbol(f"{prefix}{len(names)}", real=True)
            names.append(s)
            return s

        k = self.kind
        if k == "line":
            a, b = new("a"), new("b")
            return a + b * t
        vals = [c.symbolic(t, names) for c in self.children]
        if k == "sum":
            out = sp.Integer(0)
            for v, w in zip(vals, self.weighted, strict=True):
                out += new("w") * v if w else v
            return out + new("c") if self.offset else out
        if k == "prod":
            return sp.Mul(*vals)
        (u,) = vals
        if k == "exp":
            return sp.exp(u)
        if k == "ln":
            return sp.log(u)
        if k == "wave":
            return sp.sin(u)
        if k == "pow":
            return u ** new("r")
        raise ValueError(k)


def _wrap(c: Node, parent: str) -> str:
    s = str(c)
    if c.kind == "sum" and (len(c.children) > 1 or c.offset):
        return f"({s})"
    if parent == "prod" and c.kind == "prod":
        return f"({s})"
    return s


# -------------------------------------------------------------------- constructors
LINE = Node("line")
WAVE = Node("wave", (LINE,))


def self_scaling(u: Node) -> bool:
    """u's family is closed under multiplication by any real constant (both signs)."""
    if u.kind in ("line", "sum"):
        return True
    if u.kind == "prod":
        return any(self_scaling(c) for c in u.children)
    return False


def shift_closed(u: Node) -> bool:
    """u's family is closed under adding any real constant."""
    if u.kind == "line":
        return True
    if u.kind == "sum":
        return u.offset or any(c.kind == "line" for c in u.children)
    return False


def Sum(*children: Node, offset: bool | None = None) -> Node:
    """w_1·u_1 + ... + c. A child gets a weight unless it already scales itself; the constant is
    dropped when a child already shifts itself (a line does)."""
    weighted = tuple(not self_scaling(c) for c in children)
    if offset is None:
        offset = not any(shift_closed(c) for c in children)
    return Node("sum", tuple(children), weighted, offset)


def Prod(*children: Node) -> Node:
    return Node("prod", tuple(children))


def Exp(u: Node) -> Node:
    return Node("exp", (u,))


def Ln(u: Node) -> Node:
    return Node("ln", (u,))


def Pow(u: Node) -> Node:
    return Node("pow", (u,))


def Affine(u: Node) -> Node:
    """w·u + c as a one-child sum: what a composition needs when its argument cannot scale or
    shift itself (e.g. exp∘(w·exp∘ε + c), the Gompertz curve)."""
    return Node("sum", (u,), (not self_scaling(u),), not shift_closed(u))


# -------------------------------------------------------------------- the model
@dataclass(frozen=True)
class Model:
    """c + s·(piece_1 ⧺ w_2·piece_2 ⧺ ...): knots between the pieces, each later piece with its
    own scale w_j, glued so the curve is continuous at every knot.

    Numbers: c, s, the knots, the scales, the pieces' own numbers. Each junction adds a knot
    and a scale and the glue removes an offset, so a concatenation costs the sum of its pieces'
    standalone costs (c + s·piece each)."""

    pieces: tuple[Node, ...]

    @property
    def n_knots(self) -> int:
        return len(self.pieces) - 1

    @property
    def n_params(self) -> int:
        return 2 + 2 * self.n_knots + sum(p.n_params for p in self.pieces)

    def __str__(self) -> str:
        return " ⧺ ".join(
            f"({p})" if len(self.pieces) > 1 and p.kind == "sum" else str(p) for p in self.pieces
        )

    @property
    def size(self) -> int:
        return sum(p.size for p in self.pieces)

    def roles(self) -> list[str]:
        head = ["c", "s"] + ["knot"] * self.n_knots + ["weight"] * self.n_knots
        return head + [r for p in self.pieces for r in p.roles()]

    def split(self, p: np.ndarray):
        """(c, s, knots, scales (1 for the first piece), [piece params])."""
        k = self.n_knots
        knots = np.sort(np.asarray(p[2 : 2 + k], float))
        scales = np.concatenate([[1.0], np.asarray(p[2 + k : 2 + 2 * k], float)])
        out, i = [], 2 + 2 * k
        for piece in self.pieces:
            out.append(np.asarray(p[i : i + piece.n_params], float))
            i += piece.n_params
        return p[0], p[1], knots, scales, out

    def glue(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scale w_j and offset d_j of every piece: piece j runs on [k_j, k_(j+1)) as
        w_j·piece_j + d_j, with w_1 = 1, d_1 = 0 and d_j = w_(j-1)·piece_(j-1)(k_j) + d_(j-1)
        - w_j·piece_j(k_j), so the curve is continuous at every knot."""
        _, _, knots, w, pp = self.split(p)
        d = np.zeros(len(self.pieces))
        for j in range(1, len(self.pieces)):
            k = np.array([knots[j - 1]])
            before, _ = self.pieces[j - 1].evaluate(k, pp[j - 1])
            after, _ = self.pieces[j].evaluate(k, pp[j])
            d[j] = w[j - 1] * before[0] + d[j - 1] - w[j] * after[0]
        return w, d

    def shape(self, t: np.ndarray, p: np.ndarray) -> np.ndarray:
        """The concatenation before the outer c, s."""
        t = np.asarray(t, float)
        _, _, knots, _, pp = self.split(p)
        w, d = self.glue(p)
        out, _ = self.pieces[0].evaluate(t, pp[0])
        for j in range(1, len(self.pieces)):
            here, _ = self.pieces[j].evaluate(t, pp[j])
            out = np.where(t < knots[j - 1], out, w[j] * here + d[j])
        return out

    def __call__(self, t, p) -> np.ndarray:
        with np.errstate(all="ignore"):
            return p[0] + p[1] * self.shape(t, p)
