"""Immutable AST nodes and the 11-action vocabulary for Krypton v3."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    LEAF = 0
    AFFINE = 1
    EXP = 2
    LN = 3
    POW = 4
    SQR = 5
    WAVE = 6
    ADD = 7
    MUL = 8
    CONCAT = 9
    DONE = 10


NUM_ACTIONS = len(Action)
ACTION_NAMES: tuple[str, ...] = tuple(a.name for a in Action)


class Node:
    """Base class for immutable expression tree nodes."""

    def depth(self) -> int:
        raise NotImplementedError

    def size(self) -> int:
        raise NotImplementedError

    def concat_count(self) -> int:
        raise NotImplementedError

    def sort_key(self) -> tuple:
        raise NotImplementedError

    def pretty(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Leaf(Node):
    """Straight line atom: a*t + b (drops +b inside scaled EXP)."""

    def depth(self) -> int:
        return 1

    def size(self) -> int:
        return 1

    def concat_count(self) -> int:
        return 0

    def sort_key(self) -> tuple:
        return (0,)

    def pretty(self) -> str:
        return "ε"


@dataclass(frozen=True)
class Unary(Node):
    child: Node

    def depth(self) -> int:
        return 1 + self.child.depth()

    def size(self) -> int:
        return 1 + self.child.size()

    def concat_count(self) -> int:
        return self.child.concat_count()


@dataclass(frozen=True)
class Affine(Unary):
    """Explicit scale & shift: w*u + c (never on LEAF/ADD/AFFINE, never at root)."""

    def sort_key(self) -> tuple:
        return (1, self.child.sort_key())

    def pretty(self) -> str:
        return f"aff({self.child.pretty()})"


@dataclass(frozen=True)
class Exp(Unary):
    """Pure exponential chart: exp(u)."""

    def sort_key(self) -> tuple:
        return (2, self.child.sort_key())

    def pretty(self) -> str:
        return f"exp({self.child.pretty()})"


@dataclass(frozen=True)
class Ln(Unary):
    """Pure natural log chart: ln(u_safe)."""

    def sort_key(self) -> tuple:
        return (3, self.child.sort_key())

    def pretty(self) -> str:
        return f"ln({self.child.pretty()})"


@dataclass(frozen=True)
class Pow(Unary):
    """Pure power chart on positive domain: (u_safe)^r."""

    def sort_key(self) -> tuple:
        return (4, self.child.sort_key())

    def pretty(self) -> str:
        return f"({self.child.pretty()})^r"


@dataclass(frozen=True)
class Sqr(Unary):
    """Pure square chart on all R: u^2 (singularity-free)."""

    def sort_key(self) -> tuple:
        return (5, self.child.sort_key())

    def pretty(self) -> str:
        return f"({self.child.pretty()})^2"


@dataclass(frozen=True)
class Wave(Unary):
    """Pure periodic wave chart: sin(u)."""

    def sort_key(self) -> tuple:
        return (6, self.child.sort_key())

    def pretty(self) -> str:
        return f"sin({self.child.pretty()})"


@dataclass(frozen=True)
class Periodic(Node):
    """Repeat operator: a smooth motif repeated with one shared period, spelled in its Fourier basis.

    u(t) = sum_{k=1..K} a_k cos(k w t) + b_k sin(k w t). Wave(Leaf) = sin(w t + phi) is exactly the K=1 case.
    One nonlinear parameter (w); at the root the 2K amplitudes are linear (VarPro), inside a chart they are
    nonlinear weights. Not a model action: Stage II offers it when the beam proposes a wave.
    """

    K: int = 1

    def depth(self) -> int:
        return 1

    def size(self) -> int:
        return 1 + 2 * self.K

    def concat_count(self) -> int:
        return 0

    def sort_key(self) -> tuple:
        return (10, self.K)

    def pretty(self) -> str:
        return f"rep{self.K}(ε)"


@dataclass(frozen=True)
class Binary(Node):
    left: Node
    right: Node

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def size(self) -> int:
        return 1 + self.left.size() + self.right.size()

    def concat_count(self) -> int:
        return self.left.concat_count() + self.right.concat_count()


@dataclass(frozen=True)
class Add(Binary):
    """Weighted sum: w1*u + w2*v + c (drops +c inside scaled EXP)."""

    def sort_key(self) -> tuple:
        return (7, self.left.sort_key(), self.right.sort_key())

    def pretty(self) -> str:
        return f"({self.left.pretty()} + {self.right.pretty()})"


@dataclass(frozen=True)
class Mul(Binary):
    """Product: u * v."""

    def sort_key(self) -> tuple:
        return (8, self.left.sort_key(), self.right.sort_key())

    def pretty(self) -> str:
        return f"({self.left.pretty()} × {self.right.pretty()})"


@dataclass(frozen=True)
class Concat(Binary):
    """Piecewise C0 concatenation at knot k: u (t < k), v (t >= k)."""

    def concat_count(self) -> int:
        return 1 + self.left.concat_count() + self.right.concat_count()

    def sort_key(self) -> tuple:
        return (9, self.left.sort_key(), self.right.sort_key())

    def pretty(self) -> str:
        return f"({self.left.pretty()} ⧺ {self.right.pretty()})"


UNARY_MAP: dict[Action, type[Unary]] = {
    Action.AFFINE: Affine,
    Action.EXP: Exp,
    Action.LN: Ln,
    Action.POW: Pow,
    Action.SQR: Sqr,
    Action.WAVE: Wave,
}

BINARY_MAP: dict[Action, type[Binary]] = {
    Action.ADD: Add,
    Action.MUL: Mul,
    Action.CONCAT: Concat,
}
