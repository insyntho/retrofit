"""The word side of every law: which words a tree can spell, before any number is chosen.

Each tree gets a language: the set of words its curves can read as, over all its numbers. The
language is built law by law from the calculus rules, using signs only. A stretch of curve is
labelled by the sign triple (sign y, sign y', sign y''); its square letter is the last two signs
(A = ++, B = +-, C = --, D = -+, and y'' = 0 is straight, ε).

    atom        ε           a + b·t: y'' = 0, y' = sign b, y may cross 0 once
    repeat      wave∘ε      sin(a + b·t): the four-letter loop, repeated (either direction
                            of b gives the same loop)
    sum         u + v       (u+v)^(k) = u^(k) + v^(k): each sign is the sign of a sum of two
                            signs (sign algebra: equal or zero -> that sign, opposite -> either)
    product     u × v       (uv)' = u'v + uv',  (uv)'' = u''v + 2u'v' + uv''  (for positive
                            factors this is the same as a sum in log: (uv)'/uv = u'/u + v'/v)
    composition h∘u         (h∘u)' = h'(u)·u',  (h∘u)'' = h''(u)·u'^2 + h'(u)·u''
                            exp: h' > 0, h'' > 0; ln: h' > 0, h'' < 0 (u > 0);
                            power u^r (u > 0): r > 1 like exp, 0 < r < 1 like ln, r < 0 flips
                            y' and keeps h'' > 0. So up/down is kept (flipped for r < 0) and
                            the bends are remapped: exp keeps A, D and may turn B, C convex.
    weight      w·u         w < 0 flips all three signs
    constant    u + c       sign y becomes free; y', y'' untouched
    concatenation u ⧺ v     word(u), then the corner letters, then word(v) (see compress.py)

Where a sign is "either", the curve may switch it any number of times inside the stretch, so
the language allows any sequence there. The language is therefore a SUPERSET of the true one:
the filter is sound (it never rejects a tree that can spell the word) but not complete (it may
let through a tree that cannot; the fit and the T2L judge reject those). Proof of soundness:
each rule above is the exact derivative rule, and "either" over-approximates the sign of a sum
of opposite-signed terms.

Every tree's family is closed under affine changes of time (all leaves are lines, and
a + b(αt + β) is a line), so a curve's restriction to any sub-window is again a curve of the
family: languages are factor-closed. We use that by letting a word start and end anywhere.

A language is a labelled graph: each node is a stretch with a fixed label, each edge a change
of stretch. A word is spelled by a walk, reading labels and merging repeats.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product as cartesian

from ..word import LETTER_OF
from .normal import key
from .tree import Node

Sign = int
Letter = tuple[Sign, Sign, Sign]


@dataclass(frozen=True)
class Graph:
    labels: tuple  # node -> label (a sign triple, or a square letter / "ε" after projection)
    succ: tuple[frozenset[int], ...]

    @property
    def size(self) -> int:
        return len(self.labels)


def _graph(labels: list, edges: set[tuple[int, int]]) -> Graph:
    succ = [set() for _ in labels]
    triples = bool(labels) and isinstance(labels[0], tuple)
    for a, b in edges:
        if a != b and (not triples or legal_step(labels[a], labels[b])):
            succ[a].add(b)
    return minimize(Graph(tuple(labels), tuple(frozenset(s) for s in succ)))


def minimize(g: Graph) -> Graph:
    """Quotient by forward bisimulation: nodes with the same label whose successors fall in the
    same classes spell the same walks, so merging them keeps the language."""
    cls = {lab: i for i, lab in enumerate(sorted(set(g.labels), key=repr))}
    part = [cls[lab] for lab in g.labels]
    while True:
        sig = [(part[i], frozenset(part[j] for j in g.succ[i])) for i in range(g.size)]
        ids: dict = {}
        new = [ids.setdefault(s, len(ids)) for s in sig]
        if len(ids) == len(set(part)):
            break
        part = new
    n = len(set(part))
    labels = [None] * n
    succ = [set() for _ in range(n)]
    for i in range(g.size):
        labels[part[i]] = g.labels[i]
        succ[part[i]].update(part[j] for j in g.succ[i])
    for i in range(n):
        succ[i].discard(i)
    return Graph(tuple(labels), tuple(frozenset(s) for s in succ))


# ------------------------------------------------------------------ sign algebra
def signsum(*terms: Sign) -> tuple[Sign, ...]:
    """Possible signs of a sum of terms with the given signs."""
    nz = {t for t in terms if t != 0}
    if not nz:
        return (0,)
    if len(nz) == 1:
        return (nz.pop(),)
    return (1, -1)


def legal_step(x: Letter, y: Letter) -> bool:
    """A smooth curve flips sign k (k = 0, 1) from + to - only where the next derivative is
    negative, and from - to + only where it is positive: y crosses 0 falling only while
    y' < 0, and y' turns from + to - only at a maximum, where y'' < 0. The sign of y'' is free
    (the third derivative is not tracked). A sign that is identically 0 is not constrained."""
    for k in (0, 1):
        a, b = x[k], y[k]
        if a and b and a != b:
            nxt = {x[k + 1], y[k + 1]} - {0}
            if nxt and b not in nxt:
                return False
    return True


def _valid(x: Letter) -> bool:
    """On a stretch, y'' != 0 forces y' not identically 0."""
    return not (x[1] == 0 and x[2] != 0)


def _letters(s0, s1, s2) -> list[Letter]:
    return [x for x in cartesian(s0, s1, s2) if _valid(x)]


# ------------------------------------------------------------------ leaves
def line() -> Graph:
    labels = [(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 0), (-1, 0, 0)]
    return _graph(labels, {(1, 0), (2, 3)})


def wave() -> Graph:
    loop = [(1, 1, -1), (1, -1, -1), (-1, -1, 1), (-1, 1, 1)]
    return _graph(loop, {(i, (i + 1) % 4) for i in range(4)})


# ------------------------------------------------------------------ unary maps
def _map(g: Graph, image) -> Graph:
    """Each stretch with label x becomes any walk over image(x) (free switches inside)."""
    nodes, index = [], {}
    for i, x in enumerate(g.labels):
        for o in image(x):
            index[i, o] = len(nodes)
            nodes.append(o)
    edges = set()
    for i, x in enumerate(g.labels):
        outs = image(x)
        for o in outs:
            for o2 in outs:
                edges.add((index[i, o], index[i, o2]))
            for j in g.succ[i]:
                for o2 in image(g.labels[j]):
                    edges.add((index[i, o], index[j, o2]))
    return _graph(nodes, edges)


def _restrict(g: Graph, keep) -> Graph:
    idx = [i for i, x in enumerate(g.labels) if keep(x)]
    pos = {i: k for k, i in enumerate(idx)}
    edges = {(pos[i], pos[j]) for i in idx for j in g.succ[i] if j in pos}
    return _graph([g.labels[i] for i in idx], edges)


def union(*gs: Graph) -> Graph:
    labels, edges, off = [], set(), 0
    for g in gs:
        labels.extend(g.labels)
        edges |= {(off + i, off + j) for i in range(g.size) for j in g.succ[i]}
        off += g.size
    return _graph(labels, edges)


def negate(g: Graph) -> Graph:
    return _map(g, lambda x: [(-x[0], -x[1], -x[2])])


def signed(g: Graph) -> Graph:
    return union(g, negate(g))


def shifted(g: Graph) -> Graph:
    return _map(g, lambda x: _letters((1, -1), (x[1],), (x[2],)))


def compose(g: Graph, h1: Sign, h2: Sign, value: tuple[Sign, ...], positive_arg: bool) -> Graph:
    """h∘u for a monotone h with sign h' = h1 and sign h'' = h2."""
    if positive_arg:
        g = _restrict(g, lambda x: x[0] == 1)

    def image(x):
        s1 = (h1 * x[1],)
        s2 = signsum(h2 * x[1] * x[1], h1 * x[2])
        return _letters(value, s1, s2)

    return _map(g, image)


# ------------------------------------------------------------------ binary laws
def combine(a: Graph, b: Graph, op) -> Graph:
    """Two curves on one time axis: any interleaving of their stretches. op(x, y) gives the
    possible letters of the result on a stretch where a reads x and b reads y."""
    nodes, index = [], {}
    for i, x in enumerate(a.labels):
        for j, y in enumerate(b.labels):
            for o in op(x, y):
                index[i, j, o] = len(nodes)
                nodes.append(o)
    edges = set()
    for i, x in enumerate(a.labels):
        for j, y in enumerate(b.labels):
            outs = op(x, y)
            moves = [(i, j)] + [(i2, j) for i2 in a.succ[i]] + [(i, j2) for j2 in b.succ[j]]
            moves += [(i2, j2) for i2 in a.succ[i] for j2 in b.succ[j]]
            for o in outs:
                src = index[i, j, o]
                for i2, j2 in moves:
                    for o2 in op(a.labels[i2], b.labels[j2]):
                        edges.add((src, index[i2, j2, o2]))
    return _graph(nodes, edges)


def _sum_op(x: Letter, y: Letter) -> list[Letter]:
    return _letters(signsum(x[0], y[0]), signsum(x[1], y[1]), signsum(x[2], y[2]))


def _prod_op(x: Letter, y: Letter) -> list[Letter]:
    s0 = (x[0] * y[0],)
    s1 = signsum(x[1] * y[0], x[0] * y[1])
    s2 = signsum(x[2] * y[0], x[1] * y[1], x[0] * y[2])
    return _letters(s0, s1, s2)


# ------------------------------------------------------------------ trees
@cache
def _language(k: str, u: Node) -> Graph:
    kind = u.kind
    if kind == "line":
        return line()
    if kind == "wave":
        return wave()
    kids = [language(c) for c in u.children]
    if kind == "sum":
        kids = [signed(g) if w else g for g, w in zip(kids, u.weighted, strict=True)]
        out = kids[0]
        for g in kids[1:]:
            out = combine(out, g, _sum_op)
        return shifted(out) if u.offset else out
    if kind == "prod":
        out = kids[0]
        for g in kids[1:]:
            out = combine(out, g, _prod_op)
        return out
    (g,) = kids
    if kind == "exp":
        return compose(g, 1, 1, (1,), positive_arg=False)
    if kind == "ln":
        return compose(g, 1, -1, (1, -1), positive_arg=True)
    if kind == "pow":
        regimes = [(1, 1), (1, -1), (-1, 1)]  # r > 1, 0 < r < 1, r < 0
        return union(*(compose(g, h1, h2, (1,), positive_arg=True) for h1, h2 in regimes))
    raise ValueError(kind)


def language(u: Node) -> Graph:
    return _language(key(u), u)


# ------------------------------------------------------------------ counting bends
INF = float("inf")


def exp_poly(u: Node):
    """If u is an exponential polynomial  sum_j P_j(t)·e^(lambda_j·t)  return its term shape
    (degree of the lambda = 0 polynomial or None, degrees of the lambda != 0 polynomials);
    otherwise None. Lines, exp∘ε, and sums, products and affine wrappers of these qualify."""
    if u.kind == "line":
        return (1, ())
    if u.kind == "exp" and u.children[0].kind == "line":
        return (None, (0,))
    if u.kind == "sum":
        parts = [exp_poly(c) for c in u.children]
        if any(p is None for p in parts):
            return None
        degs = [p[0] for p in parts if p[0] is not None] + ([0] if u.offset else [])
        return (max(degs) if degs else None, tuple(d for p in parts for d in p[1]))
    if u.kind == "prod":
        acc = (0, ())
        for c in u.children:
            p = exp_poly(c)
            if p is None:
                return None
            acc = _ep_times(acc, p)
        return acc
    return None


def _ep_times(x, y):
    (px, ex), (py, ey) = x, y
    poly = px + py if px is not None and py is not None else None
    exps = [a + b for a in ex for b in ey]
    exps += [a + py for a in ex] if py is not None else []
    exps += [px + b for b in ey] if px is not None else []
    return (poly, tuple(exps))


def _ep_plus(x, y):
    polys = [p for p in (x[0], y[0]) if p is not None]
    return (max(polys) if polys else None, x[1] + y[1])


def _ep_diff(x):
    """Derivative: the lambda = 0 polynomial loses a degree; the other terms keep theirs."""
    poly, exps = x
    return (poly - 1 if poly is not None and poly >= 1 else None, exps)


def _ep_zeros(ep) -> float:
    """Most real zeros of an exponential polynomial: (number of coefficients) - 1."""
    poly, exps = ep
    n = (poly + 1 if poly is not None else 0) + sum(d + 1 for d in exps)
    return max(n - 1, 0)


def bend_bounds(u: Node) -> tuple[float, float]:
    """(most extrema, most inflections) any curve of the family can show on any window.

    Exponential polynomials. A sum of terms P_j(t)·e^(lambda_j·t) with N coefficients in all
    has at most N - 1 real zeros. Proof by induction on N (Rolle): dividing by e^(lambda_1·t)
    keeps the zeros; differentiating deg P_1 + 1 times removes the first term and loses at most
    one zero per derivative; what is left has N - deg P_1 - 1 coefficients. Derivatives,
    sums and products of exponential polynomials are exponential polynomials, so y' and y''
    are counted the same way.

    Monotone compositions h∘u (exp, ln, power) of an exponential polynomial u:
        (h∘u)'  = h'(u)·u'                       h' != 0: the extrema of h∘u are those of u
        exp:    (h∘u)'' = e^u·(u'' + u'^2)
        ln:     (h∘u)'' = (u·u'' - u'^2) / u^2
        power:  (h∘u)'' = r·u^(r-2)·((r - 1)·u'^2 + u·u'')
    The brackets are exponential polynomials, counted as above. Anything else: no bound.

    The count treats every product of terms as a new term even when two exponents coincide
    (e^x·e^x and e^(2x) are counted twice), so it can be loose: the logistic gets <= 2
    inflections where the truth is 1. Loose is safe: the bound is only used to reject."""
    ep = exp_poly(u)
    if ep is not None:
        return _ep_zeros(_ep_diff(ep)), _ep_zeros(_ep_diff(_ep_diff(ep)))
    if u.kind in ("exp", "ln", "pow"):
        inner = exp_poly(u.children[0])
        if inner is None:
            return bend_bounds(u.children[0])[0], INF
        d1, d2 = _ep_diff(inner), _ep_diff(_ep_diff(inner))
        square = _ep_times(d1, d1)
        bracket = (
            _ep_plus(d2, square) if u.kind == "exp" else _ep_plus(_ep_times(inner, d2), square)
        )
        return _ep_zeros(d1), _ep_zeros(bracket)
    return INF, INF


def word_bends(word: str) -> tuple[int, int]:
    """(extrema, inflections) of a word: steps B->C, D->A and steps A<->B, C<->D."""
    ext = sum((a, b) in (("B", "C"), ("D", "A")) for a, b in zip(word, word[1:], strict=False))
    return ext, len(word) - 1 - ext if word else 0


@dataclass(frozen=True)
class Language:
    graph: Graph
    max_extrema: float
    max_inflections: float

    def accepts(self, word: str) -> bool:
        ext, inf = word_bends(word)
        if ext > self.max_extrema or inf > self.max_inflections:
            return False
        return accepts(self.graph, word)


@cache
def _skeleton(k: str, u: Node) -> Language:
    g = signed(language(u))  # the box's scale s may be negative
    labels = [LETTER_OF.get((x[1], x[2]), "ε") for x in g.labels]
    edges = {(i, j) for i in range(g.size) for j in g.succ[i]}
    return Language(_graph(labels, edges), *bend_bounds(u))


def piece_language(u: Node) -> Language:
    """The piece's words as square letters (ε = straight, silent), with the box's free sign
    and the bend counts the family allows."""
    return _skeleton(key(u), u)


def accepts(g: Graph, word: str) -> bool:
    """Can some walk of g spell `word`? Straight stretches are silent; repeats merge."""
    if not word:
        return True
    cur = {i for i, lab in enumerate(g.labels) if lab == word[0]}
    for prev, nxt in zip(word, word[1:], strict=False):
        cur = {j for i in _closure(g, cur, prev) for j in g.succ[i] if g.labels[j] == nxt}
        if not cur:
            return False
    return bool(cur)


def _closure(g: Graph, start: set[int], letter) -> set[int]:
    """Nodes reachable from start through stretches labelled `letter` or ε."""
    seen, stack = set(start), list(start)
    while stack:
        i = stack.pop()
        for j in g.succ[i]:
            if j not in seen and g.labels[j] in (letter, "ε"):
                seen.add(j)
                stack.append(j)
    return seen
