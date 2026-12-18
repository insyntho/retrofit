"""Open-Ended Symbolic GP ODE Expression Trees, Algebraic Simplifier, and Safe RK4 Integrator.

An organism in Hadron is a living symbolic differential equation in dimensionless
positive-quadrant space ``(t, y) in [0, 1]^2``:

- Order 1: ``dy/dt = F(t, y)`` with ``y(0) = y0``
- Order 2: ``d2y/dt2 = F(t, y, dy)`` with ``y(0) = y0, dy/dt(0) = v0``
- Optional piecewise C0 switch at ``t_sw``:
  ``t <= t_sw`` follows regime 1, ``t > t_sw`` follows regime 2 starting at ``(t_sw, y(t_sw))``

Expression trees are open-ended symbolic GP trees built strictly from:
  operators: ``+, -, *, /, exp, pow``
  terminals: ``y, dy (order 2), t, Const``

During Stories 1 & 2, internal dimensionless shape constants allow the ODE to
physically move and bend in ``[0, 1]^2``. On export, all constants are stripped
into canonical symbolic tokens ``k1, k2, ...`` for independent Stage II fitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BINARY_OPS: tuple[str, ...] = ("+", "-", "*", "/", "pow")
UNARY_OPS: tuple[str, ...] = ("neg", "exp")
MAX_TREE_DEPTH: int = 4
MAX_TREE_NODES: int = 13


@dataclass
class ExprNode:
    """Single node in an open-ended symbolic ODE expression tree."""

    op: str  # "const", "var", "neg", "exp", "+", "-", "*", "/", "pow"
    val: float = 0.0  # numeric value if op == "const"
    var: str = ""  # "y", "dy", "t" if op == "var"
    left: ExprNode | None = None
    right: ExprNode | None = None

    def clone(self) -> ExprNode:
        return ExprNode(
            op=self.op,
            val=self.val,
            var=self.var,
            left=self.left.clone() if self.left is not None else None,
            right=self.right.clone() if self.right is not None else None,
        )

    def size(self) -> int:
        s = 1
        if self.left is not None:
            s += self.left.size()
        if self.right is not None:
            s += self.right.size()
        return s

    def depth(self) -> int:
        d = 0
        if self.left is not None:
            d = max(d, 1 + self.left.depth())
        if self.right is not None:
            d = max(d, 1 + self.right.depth())
        return d

    def has_var(self, name: str | None = None) -> bool:
        if self.op == "var":
            return True if name is None else (self.var == name)
        if self.left is not None and self.left.has_var(name):
            return True
        if self.right is not None and self.right.has_var(name):
            return True
        return False

    def has_op(self, op_name: str) -> bool:
        if self.op == op_name:
            return True
        if self.left is not None and self.left.has_op(op_name):
            return True
        if self.right is not None and self.right.has_op(op_name):
            return True
        return False

    def collect_consts(self, out: list[ExprNode] | None = None) -> list[ExprNode]:
        if out is None:
            out = []
        if self.op == "const":
            out.append(self)
        if self.left is not None:
            self.left.collect_consts(out)
        if self.right is not None:
            self.right.collect_consts(out)
        return out

    def collect_nodes(
        self,
        out: list[tuple[ExprNode, ExprNode | None, str, int]] | None = None,
        parent: ExprNode | None = None,
        slot: str = "root",
        cur_depth: int = 0,
    ) -> list[tuple[ExprNode, ExprNode | None, str, int]]:
        if out is None:
            out = []
        out.append((self, parent, slot, cur_depth))
        if self.left is not None:
            self.left.collect_nodes(out, self, "left", cur_depth + 1)
        if self.right is not None:
            self.right.collect_nodes(out, self, "right", cur_depth + 1)
        return out

    def eval_scalar(self, t: float, y: float, dy: float) -> float:
        op = self.op
        if op == "const":
            return self.val
        if op == "var":
            if self.var == "y":
                return y
            if self.var == "dy":
                return dy
            return t
        if op == "neg":
            assert self.left is not None
            return -self.left.eval_scalar(t, y, dy)
        if op == "exp":
            assert self.left is not None
            v = self.left.eval_scalar(t, y, dy)
            if v > 12.0:
                v = 12.0
            elif v < -12.0:
                v = -12.0
            return math.exp(v)
        assert self.left is not None and self.right is not None
        a = self.left.eval_scalar(t, y, dy)
        b = self.right.eval_scalar(t, y, dy)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            if abs(b) < 1e-3:
                b = 1e-3 if b >= 0.0 else -1e-3
            return a / b
        if op == "pow":
            p = 3.0 if b > 3.0 else (-2.0 if b < -2.0 else b)
            aa = abs(a)
            if aa < 1e-7:
                return 0.0 if p > 0.0 else (1.0 if p == 0.0 else 1e4)
            # Keep sign for integer odd powers or standard positive-quadrant power
            res = aa**p
            if a < 0.0 and abs(p - round(p)) < 1e-6 and int(round(p)) % 2 == 1:
                res = -res
            return res if res < 1e4 else 1e4
        return 0.0

    def to_concrete_str(self) -> str:
        """Human-readable expression with current internal dimensionless constants."""
        return _fmt_expr(self, symbolic=False, k_counter=[0])

    def to_symbolic_str(self) -> str:
        """Pure parameter-free symbolic expression (constants stripped to k1, k2, ...)."""
        return _fmt_expr(self, symbolic=True, k_counter=[0])

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": self.op}
        if self.op == "const":
            d["val"] = round(float(self.val), 5)
        elif self.op == "var":
            d["var"] = self.var
        if self.left is not None:
            d["l"] = self.left.to_dict()
        if self.right is not None:
            d["r"] = self.right.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExprNode:
        return cls(
            op=str(raw["op"]),
            val=float(raw.get("val", 0.0)),
            var=str(raw.get("var", "")),
            left=cls.from_dict(raw["l"]) if "l" in raw else None,
            right=cls.from_dict(raw["r"]) if "r" in raw else None,
        )


def _fmt_expr(node: ExprNode, *, symbolic: bool, k_counter: list[int], prec: int = 0) -> str:
    op = node.op
    if op == "const":
        if not symbolic:
            return f"{node.val:.3g}"
        # Keep exact small integers 0 and 1 if they appear structurally
        if abs(node.val) < 1e-6:
            return "0"
        if abs(node.val - 1.0) < 1e-6:
            return "1"
        if abs(node.val + 1.0) < 1e-6:
            return "-1"
        k_counter[0] += 1
        return f"k{k_counter[0]}"
    if op == "var":
        return "y'" if node.var == "dy" else node.var
    if op == "neg":
        assert node.left is not None
        inner = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=3)
        if inner.startswith("-"):
            return inner[1:]
        return f"-{inner}"
    if op == "exp":
        assert node.left is not None
        inner = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=0)
        return f"exp({inner})"

    assert node.left is not None and node.right is not None
    if op == "+":
        # Pretty formatting for a + (-b) or a + const<0
        if not symbolic and node.right.op == "const" and node.right.val < 0:
            lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=1)
            s = f"{lhs} - {abs(node.right.val):.3g}"
        elif node.right.op == "neg" and node.right.left is not None:
            lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=1)
            rhs = _fmt_expr(node.right.left, symbolic=symbolic, k_counter=k_counter, prec=2)
            s = f"{lhs} - {rhs}"
        elif (
            node.right.op == "*"
            and node.right.left is not None
            and node.right.left.op == "const"
            and node.right.left.val < 0
            and node.right.right is not None
        ):
            lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=1)
            pos_c = ExprNode("const", val=abs(node.right.left.val))
            rhs = _fmt_expr(
                ExprNode("*", left=pos_c, right=node.right.right),
                symbolic=symbolic,
                k_counter=k_counter,
                prec=2,
            )
            s = f"{lhs} - {rhs}"
        else:
            lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=1)
            rhs = _fmt_expr(node.right, symbolic=symbolic, k_counter=k_counter, prec=1)
            s = f"{lhs} + {rhs}"
        return f"({s})" if prec > 1 else s

    if op == "-":
        lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=1)
        rhs = _fmt_expr(node.right, symbolic=symbolic, k_counter=k_counter, prec=2)
        s = f"{lhs} - {rhs}"
        return f"({s})" if prec > 1 else s

    if op == "*":
        if node.left.op == "const" and node.left.val < 0 and symbolic:
            pos_c = ExprNode("const", val=abs(node.left.val))
            lhs = _fmt_expr(pos_c, symbolic=True, k_counter=k_counter, prec=2)
            rhs = _fmt_expr(node.right, symbolic=True, k_counter=k_counter, prec=2)
            s = f"-{lhs}*{rhs}"
        else:
            lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=2)
            rhs = _fmt_expr(node.right, symbolic=symbolic, k_counter=k_counter, prec=2)
            s = f"{lhs}*{rhs}"
        return f"({s})" if prec > 2 else s

    if op == "/":
        lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=2)
        rhs = _fmt_expr(node.right, symbolic=symbolic, k_counter=k_counter, prec=3)
        s = f"{lhs}/{rhs}"
        return f"({s})" if prec > 2 else s

    if op == "pow":
        lhs = _fmt_expr(node.left, symbolic=symbolic, k_counter=k_counter, prec=3)
        if node.right.op == "const" and abs(node.right.val - round(node.right.val)) < 0.08:
            iv = int(round(node.right.val))
            rhs = str(iv)
        else:
            rhs = _fmt_expr(node.right, symbolic=symbolic, k_counter=k_counter, prec=3)
        s = f"{lhs}^{rhs}"
        return f"({s})" if prec > 3 else s

    return "?"


def simplify_expr(node: ExprNode) -> ExprNode:
    """Algebraically simplify an open-ended GP expression tree to eliminate bloat."""
    n = node.clone()
    if n.left is not None:
        n.left = simplify_expr(n.left)
    if n.right is not None:
        n.right = simplify_expr(n.right)

    op = n.op
    if op == "const":
        if not math.isfinite(n.val):
            return ExprNode("const", val=0.0)
        if abs(n.val) < 1e-5:
            return ExprNode("const", val=0.0)
        return ExprNode("const", val=float(max(-450.0, min(450.0, n.val))))

    if op == "neg":
        assert n.left is not None
        if n.left.op == "const":
            return ExprNode("const", val=-n.left.val)
        if n.left.op == "neg" and n.left.left is not None:
            return n.left.left
        return n

    if op == "exp":
        assert n.left is not None
        if n.left.op == "const":
            return ExprNode("const", val=math.exp(max(-12.0, min(12.0, n.left.val))))
        return n

    if op in BINARY_OPS:
        assert n.left is not None and n.right is not None
        a, b = n.left, n.right

        # Constant folding
        if a.op == "const" and b.op == "const":
            return ExprNode("const", val=n.eval_scalar(0.0, 0.0, 0.0))

        # Put constant on the left for commutative ops to canonicalize
        if op == "*" and b.op == "const" and a.op != "const":
            a, b = b, a
            n.left, n.right = a, b

        if op == "+":
            if a.op == "const" and abs(a.val) < 1e-4:
                return b
            if b.op == "const" and abs(b.val) < 1e-4:
                return a
            # Combine c1 + (c2 + x) -> (c1+c2) + x
            if a.op == "const" and b.op == "+" and b.left is not None and b.left.op == "const":
                return simplify_expr(
                    ExprNode("+", left=ExprNode("const", val=a.val + b.left.val), right=b.right)
                )
        elif op == "-":
            if b.op == "const" and abs(b.val) < 1e-4:
                return a
            if a.op == "const" and abs(a.val) < 1e-4:
                return simplify_expr(ExprNode("neg", left=b))
            if a.op == "var" and b.op == "var" and a.var == b.var:
                return ExprNode("const", val=0.0)
        elif op == "*":
            if (a.op == "const" and abs(a.val) < 1e-4) or (b.op == "const" and abs(b.val) < 1e-4):
                return ExprNode("const", val=0.0)
            if a.op == "const" and abs(a.val - 1.0) < 1e-4:
                return b
            if a.op == "const" and abs(a.val + 1.0) < 1e-4:
                return simplify_expr(ExprNode("neg", left=b))
            # Fold c1 * (c2 * x) -> (c1*c2) * x
            if a.op == "const" and b.op == "*" and b.left is not None and b.left.op == "const":
                return simplify_expr(
                    ExprNode("*", left=ExprNode("const", val=a.val * b.left.val), right=b.right)
                )
        elif op == "/":
            if a.op == "const" and abs(a.val) < 1e-4:
                return ExprNode("const", val=0.0)
            if b.op == "const" and abs(b.val - 1.0) < 1e-4:
                return a
            if b.op == "const" and abs(b.val) > 1e-3:
                return simplify_expr(
                    ExprNode("*", left=ExprNode("const", val=1.0 / b.val), right=a)
                )
            if a.op == "var" and b.op == "var" and a.var == b.var:
                return ExprNode("const", val=1.0)
        elif op == "pow":
            if b.op == "const":
                if abs(b.val) < 1e-3:
                    return ExprNode("const", val=1.0)
                if abs(b.val - 1.0) < 1e-3:
                    return a
            if a.op == "const" and abs(a.val) < 1e-4:
                return ExprNode("const", val=0.0)
    return n


@dataclass
class ODERegime:
    """Single smooth symbolic ODE regime (Order 1 or Order 2) on a time interval."""

    order: int  # 1 -> dy/dt = tree(t, y); 2 -> d2y/dt2 = tree(t, y, dy)
    tree: ExprNode
    v0: float = 0.0  # initial slope dy/dt at start of this regime (used when order == 2)

    def clone(self) -> ODERegime:
        return ODERegime(order=self.order, tree=self.tree.clone(), v0=self.v0)

    def simplify(self) -> ODERegime:
        self.tree = simplify_expr(self.tree)
        return self

    def complexity(self) -> float:
        # Symbolic node count + gentle Order-2 structural cost (so Order 1 wins when equal!)
        return float(self.tree.size()) + (1.5 if self.order == 2 else 0.0)

    def to_symbolic_str(self) -> str:
        lhs = "y''" if self.order == 2 else "y'"
        return f"{lhs} = {self.tree.to_symbolic_str()}"

    def to_concrete_str(self) -> str:
        lhs = "y''" if self.order == 2 else "y'"
        if self.order == 2:
            return f"{lhs} = {self.tree.to_concrete_str()}  [y'(0)={self.v0:.2g}]"
        return f"{lhs} = {self.tree.to_concrete_str()}"

    def get_params(self) -> np.ndarray:
        consts = self.tree.collect_consts()
        vals = [c.val for c in consts]
        if self.order == 2:
            vals.append(self.v0)
        return np.array(vals, dtype=np.float64)

    def set_params(self, vec: np.ndarray) -> None:
        consts = self.tree.collect_consts()
        for idx, c in enumerate(consts):
            c.val = float(max(-450.0, min(450.0, vec[idx])))
        if self.order == 2:
            self.v0 = float(max(-120.0, min(120.0, vec[len(consts)])))

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "tree": self.tree.to_dict(),
            "v0": round(float(self.v0), 5),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ODERegime:
        return cls(
            order=int(raw["order"]),
            tree=ExprNode.from_dict(raw["tree"]),
            v0=float(raw.get("v0", 0.0)),
        )


@dataclass
class SymbolicOrganism:
    """Living symbolic ODE organism (1 regime normally, or piecewise C0 switched regimes)."""

    regimes: list[ODERegime]
    switch_taus: list[float] = field(default_factory=list)  # length = len(regimes) - 1

    @classmethod
    def create_big_bang(cls, slope: float = 0.0) -> SymbolicOrganism:
        """Minimal complexity-1 Big Bang primitive: dy/dt = c (0 bends!)."""
        return cls(regimes=[ODERegime(order=1, tree=ExprNode("const", val=slope))])

    def clone(self) -> SymbolicOrganism:
        return SymbolicOrganism(
            regimes=[r.clone() for r in self.regimes],
            switch_taus=list(self.switch_taus),
        )

    def simplify(self) -> SymbolicOrganism:
        for r in self.regimes:
            r.simplify()
        return self

    def complexity(self) -> float:
        return sum(r.complexity() for r in self.regimes) + 4.5 * len(self.switch_taus)

    def n_switches(self) -> int:
        return len(self.switch_taus)

    def to_symbolic_str(self) -> str:
        if len(self.regimes) == 1:
            return self.regimes[0].to_symbolic_str()
        parts: list[str] = []
        for idx, reg in enumerate(self.regimes):
            if idx == 0:
                parts.append(f"[t <= {self.switch_taus[0]:.2f}]: {reg.to_symbolic_str()}")
            elif idx < len(self.switch_taus):
                parts.append(
                    f"[{self.switch_taus[idx - 1]:.2f} < t <= {self.switch_taus[idx]:.2f}]: "
                    f"{reg.to_symbolic_str()}"
                )
            else:
                parts.append(f"[t > {self.switch_taus[-1]:.2f}]: {reg.to_symbolic_str()}")
        return " | ".join(parts)

    def to_concrete_str(self) -> str:
        if len(self.regimes) == 1:
            return self.regimes[0].to_concrete_str()
        parts = [f"R{i + 1}: {r.to_concrete_str()}" for i, r in enumerate(self.regimes)]
        return " | ".join(parts)

    def get_params(self) -> np.ndarray:
        chunks = [r.get_params() for r in self.regimes]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    def set_params(self, vec: np.ndarray) -> None:
        pos = 0
        for r in self.regimes:
            cnt = len(r.tree.collect_consts()) + (1 if r.order == 2 else 0)
            r.set_params(vec[pos : pos + cnt])
            pos += cnt

    def to_dict(self) -> dict[str, Any]:
        return {
            "regimes": [r.to_dict() for r in self.regimes],
            "switch_taus": [round(float(t), 5) for t in self.switch_taus],
            "symbolic": self.to_symbolic_str(),
            "concrete": self.to_concrete_str(),
            "complexity": round(self.complexity(), 2),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SymbolicOrganism:
        return cls(
            regimes=[ODERegime.from_dict(r) for r in raw["regimes"]],
            switch_taus=[float(t) for t in raw.get("switch_taus", [])],
        )


@dataclass
class Trajectory:
    """Result of integrating a SymbolicOrganism forward from P_0 across [0, t_end]."""

    ts: np.ndarray  # [M] strictly increasing sample timestamps
    ys: np.ndarray  # [M] trajectory y(t)
    dys: np.ndarray  # [M] slope dy/dt(t)
    exploded: bool
    y_min: float
    floor_l2: float
    max_slope: float

    def eval(self, t_q: float | np.ndarray) -> np.ndarray:
        q = np.asarray(t_q, dtype=np.float64)
        scalar = q.ndim == 0
        out = np.interp(np.atleast_1d(q).reshape(-1), self.ts, self.ys).reshape(q.shape)
        return out[()] if scalar else out


def _safe_exp(v: float) -> float:
    if v > 12.0:
        v = 12.0
    elif v < -12.0:
        v = -12.0
    return math.exp(v)


def _safe_div(a: float, b: float) -> float:
    if -1e-3 < b < 1e-3:
        b = 1e-3 if b >= 0.0 else -1e-3
    return a / b


def _safe_pow(a: float, b: float) -> float:
    p = 3.0 if b > 3.0 else (-2.0 if b < -2.0 else b)
    aa = abs(a)
    if aa < 1e-7:
        return 0.0 if p > 0.0 else (1.0 if p == 0.0 else 1e4)
    res = aa**p
    if a < 0.0 and abs(p - round(p)) < 1e-6 and int(round(p)) % 2 == 1:
        res = -res
    return res if res < 1e4 else 1e4


def compile_expr_param(node: ExprNode) -> tuple[Any, list[float]]:
    """Compile an ExprNode into a zero-dispatch Python callable ``fn(t, y, dy, p)`` + param list."""
    params: list[float] = []

    def _build(nd: ExprNode) -> Any:
        op = nd.op
        if op == "const":
            idx = len(params)
            params.append(float(nd.val))
            return lambda t, y, dy, p, i=idx: p[i]
        if op == "var":
            if nd.var == "y":
                return lambda t, y, dy, p: y
            if nd.var == "dy":
                return lambda t, y, dy, p: dy
            return lambda t, y, dy, p: t
        if op == "neg":
            lf = _build(nd.left)  # type: ignore[arg-type]
            return lambda t, y, dy, p, a=lf: -a(t, y, dy, p)
        if op == "exp":
            lf = _build(nd.left)  # type: ignore[arg-type]
            return lambda t, y, dy, p, a=lf, se=_safe_exp: se(a(t, y, dy, p))
        lf = _build(nd.left)  # type: ignore[arg-type]
        rf = _build(nd.right)  # type: ignore[arg-type]
        if op == "+":
            return lambda t, y, dy, p, a=lf, b=rf: a(t, y, dy, p) + b(t, y, dy, p)
        if op == "-":
            return lambda t, y, dy, p, a=lf, b=rf: a(t, y, dy, p) - b(t, y, dy, p)
        if op == "*":
            return lambda t, y, dy, p, a=lf, b=rf: a(t, y, dy, p) * b(t, y, dy, p)
        if op == "/":
            return lambda t, y, dy, p, a=lf, b=rf, sd=_safe_div: sd(
                a(t, y, dy, p), b(t, y, dy, p)
            )
        if op == "pow":
            return lambda t, y, dy, p, a=lf, b=rf, sp=_safe_pow: sp(
                a(t, y, dy, p), b(t, y, dy, p)
            )
        return lambda t, y, dy, p: 0.0

    fn = _build(node)
    return fn, params


def _rk4_integrate_regime(
    reg: ODERegime,
    t_start: float,
    t_end: float,
    y_start: float,
    v_start: float,
    t_local_zero: float,
    n_steps: int,
) -> tuple[list[float], list[float], list[float], bool]:
    """Safe scalar RK4 integration of a single Order-1 or Order-2 symbolic ODE regime."""
    ts: list[float] = [t_start]
    ys: list[float] = [y_start]
    fn, params = compile_expr_param(reg.tree)
    order = reg.order

    if order == 1:
        y = y_start
        v0 = fn(t_start - t_local_zero, y, 0.0, params)
        if not math.isfinite(v0) or abs(v0) > 240.0:
            return ts, ys, [0.0], True
        dys: list[float] = [v0]
        dt = (t_end - t_start) / max(n_steps, 1)
        t = t_start
        for _ in range(n_steps):
            tl = t - t_local_zero
            k1 = fn(tl, y, 0.0, params)
            k2 = fn(tl + 0.5 * dt, y + 0.5 * dt * k1, 0.0, params)
            k3 = fn(tl + 0.5 * dt, y + 0.5 * dt * k2, 0.0, params)
            k4 = fn(tl + dt, y + dt * k3, 0.0, params)
            dy_step = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            y = y + dt * dy_step
            t = t + dt
            if not math.isfinite(y) or abs(y) > 4.5 or abs(dy_step) > 240.0:
                return ts, ys, dys, True
            ts.append(t)
            ys.append(y)
            dys.append(dy_step)
        return ts, ys, dys, False

    y = y_start
    v = v_start
    dys = [v]
    dt = (t_end - t_start) / max(n_steps, 1)
    t = t_start
    for _ in range(n_steps):
        tl = t - t_local_zero
        a1 = fn(tl, y, v, params)
        v2 = v + 0.5 * dt * a1
        a2 = fn(tl + 0.5 * dt, y + 0.5 * dt * v, v2, params)
        v3 = v + 0.5 * dt * a2
        a3 = fn(tl + 0.5 * dt, y + 0.5 * dt * v2, v3, params)
        v4 = v + dt * a3
        a4 = fn(tl + dt, y + dt * v3, v4, params)

        y = y + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        t = t + dt
        if not math.isfinite(y) or not math.isfinite(v) or abs(y) > 4.5 or abs(v) > 240.0:
            return ts, ys, dys, True
        ts.append(t)
        ys.append(y)
        dys.append(v)
    return ts, ys, dys, False


def integrate_organism(
    org: SymbolicOrganism,
    t0: float,
    y0: float,
    t_end: float,
    *,
    max_dt: float = 0.012,
) -> Trajectory:
    """Integrate the symbolic ODE organism from ``(t0, y0)`` through ``t_end``."""
    if t_end <= t0 + 1e-12:
        return Trajectory(
            ts=np.array([t0], dtype=np.float64),
            ys=np.array([y0], dtype=np.float64),
            dys=np.array([0.0], dtype=np.float64),
            exploded=False,
            y_min=y0,
            floor_l2=0.0,
            max_slope=0.0,
        )

    # Split [t0, t_end] at any active switch timestamps strictly inside (t0, t_end)
    cuts: list[tuple[float, float, ODERegime, float]] = []
    cur_t = t0
    for idx, reg in enumerate(org.regimes):
        seg_end = t_end
        if idx < len(org.switch_taus) and org.switch_taus[idx] < t_end:
            seg_end = org.switch_taus[idx]
        if seg_end > cur_t + 1e-9:
            t_local_zero = t0 if idx == 0 else org.switch_taus[idx - 1]
            cuts.append((cur_t, seg_end, reg, t_local_zero))
            cur_t = seg_end
        if cur_t >= t_end - 1e-9:
            break

    all_t: list[float] = []
    all_y: list[float] = []
    all_dy: list[float] = []
    cur_y = float(y0)
    exploded = False

    for seg_i, (ta, tb, reg, t_loc0) in enumerate(cuts):
        n_st = max(6, int(math.ceil((tb - ta) / max_dt)))
        v_init = reg.v0 if reg.order == 2 else 0.0
        st, sy, sdy, bad = _rk4_integrate_regime(reg, ta, tb, cur_y, v_init, t_loc0, n_st)
        if seg_i == 0:
            all_t.extend(st)
            all_y.extend(sy)
            all_dy.extend(sdy)
        else:
            all_t.extend(st[1:])
            all_y.extend(sy[1:])
            all_dy.extend(sdy[1:])
        cur_y = sy[-1]
        if bad:
            exploded = True
            break

    ts_arr = np.asarray(all_t, dtype=np.float64)
    ys_arr = np.asarray(all_y, dtype=np.float64)
    dys_arr = np.asarray(all_dy, dtype=np.float64)

    y_min = float(np.min(ys_arr)) if ys_arr.size else y0
    max_slope = float(np.max(np.abs(dys_arr))) if dys_arr.size else 0.0
    if ys_arr.size >= 2 and y_min < 0.0:
        neg = np.maximum(-0.5 * (ys_arr[:-1] + ys_arr[1:]), 0.0)
        dt_arr = np.maximum(np.diff(ts_arr), 0.0)
        floor_l2 = float(np.sqrt(np.sum((neg * neg) * dt_arr)))
    else:
        floor_l2 = 0.0

    return Trajectory(
        ts=ts_arr,
        ys=ys_arr,
        dys=dys_arr,
        exploded=exploded,
        y_min=y_min,
        floor_l2=floor_l2,
        max_slope=max_slope,
    )


# =========================================================================
# Open-Ended Symbolic GP Tree Generators & Homotopy Growth Mutations
# =========================================================================


def _allowed_vars(order: int) -> tuple[str, ...]:
    return ("y", "dy", "t") if order == 2 else ("y", "t")


def random_subtree(
    rng: np.random.Generator,
    order: int,
    *,
    max_depth: int = 2,
    allow_exp: bool = True,
) -> ExprNode:
    """Sample a clean random open-ended GP subtree over {+, -, *, /, exp, pow, y, y', t, c}."""
    vars_avail = _allowed_vars(order)
    if max_depth <= 0 or rng.random() < 0.45:
        if rng.random() < 0.72:
            # Bias slightly toward state variables y / dy so autonomous dynamics sprout first
            weights = [0.55, 0.25, 0.20] if order == 2 else [0.68, 0.32]
            v = str(rng.choice(vars_avail, p=weights))
            return ExprNode("var", var=v)
        return ExprNode("const", val=float(rng.uniform(-2.5, 2.5)))

    roll = float(rng.random())
    if roll < 0.22 and allow_exp:
        # exp(c * t) or exp(c * y)
        v = str(rng.choice(vars_avail))
        c = ExprNode("const", val=float(rng.uniform(-4.0, 2.0)))
        return ExprNode("exp", left=ExprNode("*", left=c, right=ExprNode("var", var=v)))
    if roll < 0.36:
        # pow(var, p) — includes quadratic y^2, fractional depletion y^0.5, etc.
        v = str(rng.choice(("y", "t")))
        p_val = float(rng.choice([0.5, 1.5, 2.0, 3.0])) if rng.random() < 0.65 else float(
            rng.uniform(0.3, 2.5)
        )
        return ExprNode("pow", left=ExprNode("var", var=v), right=ExprNode("const", val=p_val))
    if roll < 0.50:
        # Rational saturation form: var / (c + var)
        v = ExprNode("var", var=str(rng.choice(vars_avail)))
        c = ExprNode("const", val=float(rng.uniform(0.15, 2.0)))
        return ExprNode("/", left=v, right=ExprNode("+", left=c, right=v.clone()))

    op = str(rng.choice(("+", "-", "*", "/")))
    left = random_subtree(rng, order, max_depth=max_depth - 1, allow_exp=False)
    right = random_subtree(rng, order, max_depth=max_depth - 1, allow_exp=False)
    if op == "/" and right.op == "const" and abs(right.val) < 0.2:
        right.val = 1.0
    return ExprNode(op, left=left, right=right)


def mutate_regime_homotopy(
    reg: ODERegime,
    rng: np.random.Generator,
    *,
    allow_grow: bool = True,
    allow_prune: bool = True,
) -> ODERegime:
    """Apply an open-ended GP mutation to a single ODE regime (homotopy-smooth growth!)."""
    cand = reg.clone()
    roll = float(rng.random())

    # 1. Homotopy additive term sprout: F -> F + eps * T_new (smooth bend from old curve!)
    if allow_grow and roll < 0.36 and cand.tree.size() <= MAX_TREE_NODES - 3:
        term = random_subtree(rng, cand.order, max_depth=2)
        eps = float(rng.uniform(-0.35, 0.35))
        if abs(eps) < 0.05:
            eps = 0.15 if eps >= 0 else -0.15
        scaled = ExprNode("*", left=ExprNode("const", val=eps), right=term)
        cand.tree = simplify_expr(ExprNode("+", left=cand.tree, right=scaled))
        return cand

    # 2. Homotopy multiplicative / saturation modulation: F -> F * (1 + eps*T) or F / (1 + |eps|*y)
    if allow_grow and roll < 0.52 and cand.tree.size() <= MAX_TREE_NODES - 3:
        term = random_subtree(rng, cand.order, max_depth=1, allow_exp=False)
        eps = float(rng.uniform(-0.25, 0.25))
        mod = ExprNode(
            "+",
            left=ExprNode("const", val=1.0),
            right=ExprNode("*", left=ExprNode("const", val=eps), right=term),
        )
        op = "*" if rng.random() < 0.65 else "/"
        cand.tree = simplify_expr(ExprNode(op, left=cand.tree, right=mod))
        return cand

    # 3. Structural prune / hoist simplification (Story 2 bloat killer!)
    if allow_prune and roll < 0.72 and cand.tree.size() > 1:
        nodes = cand.tree.collect_nodes()
        non_leaf = [item for item in nodes if item[0].op in BINARY_OPS or item[0].op in UNARY_OPS]
        if non_leaf:
            nd, parent, slot, _ = non_leaf[int(rng.integers(0, len(non_leaf)))]
            if nd.op in BINARY_OPS and nd.left is not None and nd.right is not None:
                repl = nd.left.clone() if rng.random() < 0.5 else nd.right.clone()
            elif nd.left is not None:
                repl = nd.left.clone()
            else:
                repl = ExprNode("const", val=0.0)
            if parent is None:
                cand.tree = repl
            elif slot == "left":
                parent.left = repl
            else:
                parent.right = repl
            cand.tree = simplify_expr(cand.tree)
            return cand

    # 4. Point mutation on an existing operator or variable or constant
    nodes = cand.tree.collect_nodes()
    nd, parent, slot, depth = nodes[int(rng.integers(0, len(nodes)))]
    if nd.op == "const":
        if rng.random() < 0.25 and depth < MAX_TREE_DEPTH:
            # Upgrade constant into c * var
            v = str(rng.choice(_allowed_vars(cand.order)))
            repl = ExprNode("*", left=ExprNode("const", val=nd.val), right=ExprNode("var", var=v))
            if parent is None:
                cand.tree = repl
            elif slot == "left":
                parent.left = repl
            else:
                parent.right = repl
        else:
            step_c = max(0.6, abs(nd.val) * 0.25)
            nd.val = float(max(-450.0, min(450.0, nd.val + rng.normal(0.0, step_c))))
    elif nd.op == "var":
        if rng.random() < 0.55:
            nd.var = str(rng.choice(_allowed_vars(cand.order)))
        elif depth < MAX_TREE_DEPTH:
            # Wrap var in pow(var, p) or exp(c*var)
            if rng.random() < 0.55:
                p = float(rng.choice([0.5, 2.0]))
                repl = ExprNode("pow", left=nd.clone(), right=ExprNode("const", val=p))
            else:
                repl = ExprNode(
                    "exp",
                    left=ExprNode("*", left=ExprNode("const", val=-1.5), right=nd.clone()),
                )
            if parent is None:
                cand.tree = repl
            elif slot == "left":
                parent.left = repl
            else:
                parent.right = repl
    elif nd.op in ("+", "-", "*", "/"):
        nd.op = str(rng.choice(("+", "-", "*", "/")))
    elif nd.op == "pow" and nd.right is not None and nd.right.op == "const":
        nd.right.val = float(max(0.2, min(3.0, nd.right.val + rng.normal(0.0, 0.35))))

    if cand.tree.depth() > MAX_TREE_DEPTH or cand.tree.size() > MAX_TREE_NODES:
        return reg.clone()
    cand.tree = simplify_expr(cand.tree)
    return cand


def promote_to_order2(
    reg: ODERegime,
    y0: float,
    rng: np.random.Generator,
    *,
    init_slope: float | None = None,
    y_mid: float = 0.4,
    omega_sq_init: float | None = None,
    mode: int | None = None,
) -> ODERegime:
    """Promote a 1st-order ODE into a 2nd-order momentum ODE continuously (matching y'(0)!)."""
    v0 = float(init_slope) if init_slope is not None else float(reg.tree.eval_scalar(0.0, y0, 0.0))
    v0 = max(-100.0, min(100.0, v0))
    chosen_mode = int(rng.integers(0, 3)) if mode is None else int(mode)
    c_damp = -float(math.exp(rng.uniform(-0.5, 3.2)))  # [-25, -0.6]
    if omega_sq_init is not None:
        c_rest = -float(omega_sq_init * math.exp(rng.uniform(-0.22, 0.22)))
        c_rest = max(-420.0, min(-1.5, c_rest))
    else:
        c_rest = -float(math.exp(rng.uniform(1.2, 5.8)))  # [-330, -3.3]
    if chosen_mode == 0:
        # y'' = c1*dy + c2*y + c3 (centered around y_mid so waves stay inside [0, 1]!)
        t1 = ExprNode("*", left=ExprNode("const", val=c_damp), right=ExprNode("var", var="dy"))
        t2 = ExprNode("*", left=ExprNode("const", val=c_rest), right=ExprNode("var", var="y"))
        t3 = ExprNode("const", val=-c_rest * y_mid)
        tree = simplify_expr(ExprNode("+", left=ExprNode("+", left=t1, right=t2), right=t3))
    elif chosen_mode == 1:
        # y'' = c1*dy + c2*y (pure 2-term damped / Bateman overdamped law!)
        t1 = ExprNode("*", left=ExprNode("const", val=c_damp), right=ExprNode("var", var="dy"))
        t2 = ExprNode("*", left=ExprNode("const", val=c_rest), right=ExprNode("var", var="y"))
        tree = simplify_expr(ExprNode("+", left=t1, right=t2))
    else:
        term = random_subtree(rng, order=2, max_depth=2)
        t1 = ExprNode(
            "*", left=ExprNode("const", val=c_damp * 0.4), right=ExprNode("var", var="dy")
        )
        tree = simplify_expr(ExprNode("+", left=t1, right=term))
    return ODERegime(order=2, tree=tree, v0=v0)
