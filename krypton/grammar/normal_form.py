"""Confluent canonical normal form and subsumption checks for Krypton v3 ASTs.

Bijective algebraic equivalences (LHS == RHS):
  - Float CONCAT to top and right-associate.
  - Flatten nested ADD / MUL, unwrap direct AFFINE inside ADD, sort children by sort_key,
    and rebuild strictly left-associated.
  - ADD(LEAF, LEAF) -> LEAF
  - AFFINE(LEAF) -> LEAF, AFFINE(ADD) -> ADD, AFFINE(AFFINE(u)) -> AFFINE(u), root AFFINE(u) -> u
  - EXP(LN(u)) -> u, EXP(AFFINE(LN(u))) -> POW(u), LN(EXP(u)) -> u
  - POW(POW(u)) -> POW(u), SQR(POW(u)) -> POW(u), SQR(SQR(u)) -> POW(SQR(u))
    (POW(SQR(u)) and LN(SQR(u)) are preserved: sign-changing u yields Lorentzian peaks/troughs!)
  - POW(EXP(u)) -> EXP(AFFINE(u)), SQR(EXP(u)) -> EXP(AFFINE(u))
  - LN(POW(u)) -> AFFINE(LN(u))
  - EXP(ADD(u, LN(v))) -> MUL(POW(v), EXP(AFFINE(u)))

Subsumption pruning rules (LHS strictly subset of RHS; forbidden in sampler & validity mask):
  - MUL containing >= 2 EXP factors  <  EXP(ADD(...))
  - LN(MUL(u, v))                    <  ADD(LN(u), LN(v))
"""

from __future__ import annotations

from krypton.grammar.ast import (
    Add,
    Affine,
    Concat,
    Exp,
    Leaf,
    Ln,
    Mul,
    Node,
    Pow,
    Sqr,
    Unary,
    Wave,
)


def _wrap_affine(u: Node) -> Node:
    """Wrap u in Affine unless u already carries an affine scale/shift."""
    if isinstance(u, (Leaf, Add, Affine)):
        return u
    return Affine(u)


def _flatten_add(node: Node) -> list[Node]:
    if isinstance(node, Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _flatten_mul(node: Node) -> list[Node]:
    if isinstance(node, Mul):
        return _flatten_mul(node.left) + _flatten_mul(node.right)
    return [node]


def _flatten_concat(node: Node) -> list[Node]:
    if isinstance(node, Concat):
        return _flatten_concat(node.left) + _flatten_concat(node.right)
    return [node]


def _rebuild_left(cls: type[Add] | type[Mul], items: list[Node]) -> Node:
    acc = items[0]
    for item in items[1:]:
        acc = cls(acc, item)
    return acc


def _rebuild_right_concat(items: list[Node]) -> Node:
    acc = items[-1]
    for item in reversed(items[:-1]):
        acc = Concat(item, acc)
    return acc


def _float_concat(node: Node) -> Node:
    """Float all Concat nodes to the top (pointwise ops commute with piecewise splits)."""
    if isinstance(node, Leaf):
        return node
    if isinstance(node, Concat):
        return Concat(_float_concat(node.left), _float_concat(node.right))
    if isinstance(node, Unary):
        child = _float_concat(node.child)
        if isinstance(child, Concat):
            cls = type(node)
            return Concat(_float_concat(cls(child.left)), _float_concat(cls(child.right)))
        return type(node)(child)
    if isinstance(node, (Add, Mul)):
        left = _float_concat(node.left)
        right = _float_concat(node.right)
        cls = type(node)
        if isinstance(left, Concat):
            return Concat(
                _float_concat(cls(left.left, right)),
                _float_concat(cls(left.right, right)),
            )
        if isinstance(right, Concat):
            return Concat(
                _float_concat(cls(left, right.left)),
                _float_concat(cls(left, right.right)),
            )
        return cls(left, right)
    return node


def _norm_segment(node: Node) -> Node:
    """Bottom-up confluent canonicalization of a Concat-free AST segment."""
    if isinstance(node, Leaf):
        return node

    if isinstance(node, Affine):
        c = _norm_segment(node.child)
        return _wrap_affine(c)

    if isinstance(node, Exp):
        c = _norm_segment(node.child)
        if isinstance(c, Ln):
            return c.child
        # Confluent fix: EXP(AFFINE(LN(u))) = exp(w*ln(u) + c) = e^c * u^w -> POW(u)
        if isinstance(c, Affine) and isinstance(c.child, Ln):
            return _norm_segment(Pow(c.child.child))
        # EXP(ADD(u, LN(v))) -> MUL(POW(v), EXP(AFFINE(u)))
        if isinstance(c, Add):
            terms = _flatten_add(c)
            ln_terms = [t for t in terms if isinstance(t, Ln)]
            other_terms = [t for t in terms if not isinstance(t, Ln)]
            if ln_terms:
                factors: list[Node] = [_norm_segment(Pow(lt.child)) for lt in ln_terms]
                if other_terms:
                    other_sum = (
                        other_terms[0]
                        if len(other_terms) == 1
                        else _rebuild_left(Add, other_terms)
                    )
                    factors.append(_norm_segment(Exp(_wrap_affine(other_sum))))
                factors.sort(key=lambda n: n.sort_key())
                return _norm_segment(_rebuild_left(Mul, factors))
        return Exp(c)

    if isinstance(node, Ln):
        c = _norm_segment(node.child)
        if isinstance(c, Exp):
            return c.child
        if isinstance(c, Pow):
            return _norm_segment(_wrap_affine(Ln(c.child)))
        return Ln(c)

    if isinstance(node, Pow):
        c = _norm_segment(node.child)
        if isinstance(c, Pow):
            return Pow(c.child)
        if isinstance(c, Exp):
            return _norm_segment(Exp(_wrap_affine(c.child)))
        return Pow(c)

    if isinstance(node, Sqr):
        c = _norm_segment(node.child)
        if isinstance(c, Pow):
            return Pow(c.child)
        if isinstance(c, Sqr):
            # (u^2)^2 is symmetric for sign-changing u -> Pow(Sqr(u)), NOT Pow(u)!
            return Pow(c)
        if isinstance(c, Exp):
            return _norm_segment(Exp(_wrap_affine(c.child)))
        return Sqr(c)

    if isinstance(node, Wave):
        c = _norm_segment(node.child)
        return Wave(c)

    if isinstance(node, Add):
        raw_terms: list[Node] = []
        for t in _flatten_add(node):
            nt = _norm_segment(t)
            # Unwrap direct Affine inside Add (Add already owns per-term weight + shift)
            if isinstance(nt, Affine):
                nt = nt.child
            if isinstance(nt, Add):
                raw_terms.extend(_flatten_add(nt))
            else:
                raw_terms.append(nt)
        non_leaves = [t for t in raw_terms if not isinstance(t, Leaf)]
        has_leaf = len(non_leaves) < len(raw_terms)
        terms = ([Leaf()] if has_leaf else []) + non_leaves
        if len(terms) == 1:
            return terms[0]
        terms.sort(key=lambda n: n.sort_key())
        return _rebuild_left(Add, terms)

    if isinstance(node, Mul):
        factors = [_norm_segment(f) for f in _flatten_mul(node)]
        factors.sort(key=lambda n: n.sort_key())
        return _rebuild_left(Mul, factors)

    raise TypeError(f"Unexpected node in _norm_segment: {type(node)}")


def canonicalize(node: Node, *, strip_root_affine: bool = True) -> Node:
    """Rewrite any AST to its confluent canonical normal form."""
    floated = _float_concat(node)
    if isinstance(floated, Concat):
        segs = [_norm_segment(s) for s in _flatten_concat(floated)]
        if strip_root_affine:
            segs = [s.child if isinstance(s, Affine) else s for s in segs]
        return _rebuild_right_concat(segs)
    res = _norm_segment(floated)
    if strip_root_affine and isinstance(res, Affine):
        res = res.child
    return res


def has_subsumed_pattern(node: Node) -> bool:
    """Return True if the AST contains a strictly subsumed pattern:
    - MUL containing two or more EXP factors (subsumed by EXP(ADD(...)))
    - LN(MUL(...)) (subsumed by ADD(LN(...), LN(...)))
    """
    if isinstance(node, Leaf):
        return False
    if isinstance(node, Ln):
        if isinstance(node.child, Mul):
            return True
        return has_subsumed_pattern(node.child)
    if isinstance(node, Mul):
        factors = _flatten_mul(node)
        if sum(1 for f in factors if isinstance(f, Exp)) >= 2:
            return True
        return any(has_subsumed_pattern(f) for f in factors)
    if isinstance(node, Unary):
        return has_subsumed_pattern(node.child)
    if isinstance(node, (Add, Concat)):
        return has_subsumed_pattern(node.left) or has_subsumed_pattern(node.right)
    return False
