"""Normal form: one name per shape family.

Different trees can draw the same family of curves (exp∘ε × exp∘ε and exp∘ε are the same
family). The rules below rewrite a tree into one canonical tree without changing its family
on the domain where both sides are defined. They are applied bottom-up until nothing changes.
Each rule's identity is checked numerically in tests/test_normal_form.py.

    N1  concatenation floats to the top      pointwise laws commute with "u before k, v after"
    N2  flatten                              (u + v) + w = u + v + w,  (u × v) × w = u × v × w
    N3  one line per sum                     ε + ε = ε
    N4  product of exponentials              exp∘u × exp∘v = exp∘(u + v)   u, v scale themselves
    N5  inverse compositions                 exp∘ln∘u = u,  ln∘exp∘u = u
    N6  log of a product                     ln∘(u × v) = ln∘u + ln∘v      free scale, and at
                                                                           most one term that
                                                                           does not scale itself
    N7  power of a power                     (u^r)^q = u^(rq)
    N8  power of an exponential              (exp∘u)^r = exp∘u        when u scales itself
    N9  log of a power                       ln∘(u^r) = ln∘u          when the scale r is free
    N10 drop an affine wrapper               w·u + c = u              when the position already
                                                                      supplies the scale and shift
    N11 sort the terms of sums and products  (commutativity)

Two subtrees with the same structure still carry their own numbers, so u^r × u^q is NOT u^(r+q)
(the two bases differ) and ε × ε is a quadratic, not ε^2. No rule merges look-alike siblings.

N1 is structural: a Piece never contains a concatenation; a Model concatenates pieces.

A sum's terms carry their own weights unless they scale themselves. N4 and N6 are therefore
only applied where those weights add nothing (otherwise exp∘(w1·u + w2·v) would be a larger
family than exp∘u × exp∘v).

"Free scale" and "free shift" of a position: whether the context can absorb a constant factor
or a constant term of the subtree sitting there. The root has both (the box's c + s·...). A
sum's terms have a free scale (their weights). A factor of a product inherits the product's
free scale. The argument of exp has a free shift when exp's own scale is free (e^(u+c) = e^c
e^u). The argument of ln has a free scale when ln's shift is free (ln(cu) = ln c + ln u). The
argument of a power has a free scale when the power's scale is free ((cu)^r = c^r u^r). Those
last two scales are positive only, so they cannot stand in for a weight that sets a sign next
to a constant: (c - e^x)^r and (c + e^x)^r are different shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tree import Exp, Ln, Node, Pow, Prod, Sum, self_scaling, shift_closed


@dataclass(frozen=True)
class Context:
    scale: bool
    shift: bool
    signed: bool = True  # the free scale may be negative (False inside ln and powers)


ROOT = Context(True, True)


def key(u: Node) -> str:
    """Canonical text of a normal-form tree (children of + and × are sorted)."""
    if u.kind == "line":
        return "ε"
    if u.kind == "wave":
        return "wave"
    inner = ",".join(key(c) for c in u.children)
    if u.kind == "sum" and len(u.children) == 1:
        flags = ("w" if u.weighted[0] else "") + ("c" if u.offset else "")
        return f"aff{flags}({inner})"
    return f"{u.kind}({inner})"


def normal(u: Node, ctx: Context = ROOT) -> Node:
    while True:
        v = _step(u, ctx)
        if key(v) == key(u) and v == u:
            return v
        u = v


def _step(u: Node, ctx: Context) -> Node:
    k = u.kind
    if k in ("line", "wave"):
        return u
    if k == "sum":
        return _sum(u, ctx)
    if k == "prod":
        return _prod(u, ctx)
    (a,) = u.children
    if k == "exp":
        a = normal(a, Context(scale=False, shift=ctx.scale))
        if a.kind == "ln" and ctx.scale:  # N5 (u's sign comes back through the free scale)
            return a.children[0]
        return Exp(a)
    if k == "ln":
        a = normal(a, Context(scale=ctx.shift, shift=False, signed=False))
        if a.kind == "exp":  # N5
            return a.children[0]
        if a.kind == "prod" and ctx.scale:  # N6
            terms = [normal(Ln(f), Context(True, False)) for f in a.children]
            if sum(not self_scaling(t) for t in terms) <= 1:
                return Sum(*terms)
        if a.kind == "pow" and ctx.scale:  # N9
            return Ln(a.children[0])
        return Ln(a)
    if k == "pow":
        a = normal(a, Context(scale=ctx.scale, shift=False, signed=False))
        if a.kind == "pow":  # N7
            return a
        if a.kind == "exp" and self_scaling(a.children[0]):  # N8
            return a
        return Pow(a)
    raise ValueError(k)


def _sum(u: Node, ctx: Context) -> Node:
    if len(u.children) == 1:  # an affine wrapper w·a + c
        a = normal(u.children[0], Context(scale=True, shift=ctx.shift or u.offset))
        need_shift = not (ctx.shift or shift_closed(a))
        # a positive-only free scale cannot replace w when a constant stays: c - u != c + u
        scale_free = ctx.scale and (ctx.signed or not need_shift)
        need_scale = not (scale_free or self_scaling(a))
        if not need_scale and not need_shift:  # N10
            return a
        if a.kind == "sum" and len(a.children) > 1:  # N2: the wrapper merges into the sum
            return a
        return Node("sum", (a,), (need_scale,), need_shift)
    inner = Context(scale=True, shift=False)
    terms: list[Node] = []
    for c in u.children:
        c = normal(c, inner)
        if c.kind == "sum":  # N2
            terms.extend(c.children)
        else:
            terms.append(c)
    lines = [c for c in terms if c.kind == "line"]
    rest = [c for c in terms if c.kind != "line"]
    terms = rest + lines[:1]  # N3
    terms.sort(key=key)  # N11
    if len(terms) == 1:
        return normal(Node("sum", (terms[0],), (not self_scaling(terms[0]),), True), ctx)
    return Sum(*terms)


def _prod(u: Node, ctx: Context) -> Node:
    inner = Context(scale=ctx.scale, shift=False)
    factors: list[Node] = []
    for c in u.children:
        c = normal(c, inner)
        factors.extend(c.children if c.kind == "prod" else [c])  # N2
    exps = [f for f in factors if f.kind == "exp" and self_scaling(f.children[0])]
    if len(exps) > 1:  # N4
        merged = Exp(Sum(*(e.children[0] for e in exps)))
        factors = [f for f in factors if f.kind != "exp"] + [merged]
    kept = sorted(factors, key=key)  # N11
    if len(kept) == 1:
        return kept[0]
    return Prod(*kept)
