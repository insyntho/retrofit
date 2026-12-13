"""From the literal word to the shortest tree that rides like the data.

Order (Edy's): the literal word is written first, over the whole box, and it always exists:
its formula is the rail itself, n numbers (the dot values). Only then do we compress.

Bottom-up over the word, in three steps.

1. Units, cuts and spans. The word's stretches (bent letters and straight runs, each with its
   place in the box) are the units. A cut goes between two units, or through the corner of a
   bent unit (where its curvature peaks): concatenation glues pieces with junction letters, and
   a corner between two pieces is a bent letter of the word that belongs to neither piece
   (two lines glued at an angle read "A" or "C"). A span runs from one cut to another; its
   word is the letters of the units wholly inside it.

2. Span rewrites. A span's word asks the library which pieces can spell it (the word side of
   the laws, `language.py`); those are tried cheapest first. Each try fits the piece on the
   span's dots (warm-started from the rail over the span) and judges it on the T2L, locally:
   the dots inside the span take the piece's values, the others keep the data's, and that
   rail's ride must be within the floor of the data's ride; the piece's own curve over the span
   must read the span's word. Cap per span: fewer numbers than the span has dots.

3. Assembly. A candidate is one accepted piece per span, for a cut of the box into at most
   MAX_PIECES spans; its cost is the sum of the pieces' costs (a concatenation costs exactly
   that, see tree.Model). Candidates come out cheapest first by best-first search: a span not
   yet rewritten counts with the cheapest piece its menu still has, a lower bound, so the
   search only rewrites the spans a cheaper answer could need. The cheapest complete candidate
   is fitted on all dots (started from its span fits, glued continuously) and judged on the
   whole box. The first cost with an accepted candidate ends the search; among the candidates
   of that cost the one with the smallest gap is the answer (gaps within 1% of the floor are a
   tie, won by the tree with fewer nodes).

Caps: at most n - 1 numbers (n numbers thread any n dots and say nothing), hence always fewer
numbers than the literal word (n numbers, the dot values).

A ranker (the learned suggester) may reorder each span's menu within equal cost and cap how
many pieces of one cost get tried. It never adds a piece and never reorders costs.

If nothing under the cap is accepted, the literal word is the answer: it is never a failure,
it is "compressed this much: not at all".
"""

from __future__ import annotations

import heapq
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .fit import Fit, Hints, fit_model
from .grammar.library import Piece, matching
from .grammar.tree import Model
from .judge import Judge, Verdict
from .letters import Reading
from .rail import Rail
from .word import repair

MAX_PIECES = 3
INF = 10**9

Ranker = Callable[["Span", Piece], float]


@dataclass(frozen=True)
class Unit:
    letter: str  # "A".."D" or "ε"
    lo: float  # box time
    hi: float


@dataclass(frozen=True)
class Span:
    a: int  # from cut position a
    b: int  # to cut position b
    lo: float
    hi: float
    word: str
    dots: int  # dots inside [lo, hi]

    @property
    def hints(self) -> Hints:
        return Hints(max(len(self.word), 1) / 4.0, self.lo, self.hi)


@dataclass
class Rewrite:
    """One piece tried on one span."""

    span: Span
    piece: Piece
    fit: Fit
    verdict: Verdict
    seconds: float


@dataclass
class Assembly:
    """One candidate for the whole box: accepted span rewrites, refitted on all dots."""

    rewrites: tuple[Rewrite, ...]
    fit: Fit
    verdict: Verdict
    seconds: float

    @property
    def cost(self) -> int:
        return sum(r.piece.cost for r in self.rewrites)

    @property
    def model(self) -> Model:
        return self.fit.model

    def __str__(self) -> str:
        return str(self.model)


@dataclass
class Compression:
    literal_word: str
    literal_cost: int
    answer: Assembly | None  # None: the literal word stands
    rewrites: list[Rewrite] = field(default_factory=list)
    assemblies: list[Assembly] = field(default_factory=list)
    exhausted: bool = True  # False: a budget ran out before the search finished
    seconds: float = 0.0

    @property
    def cost(self) -> int:
        return self.answer.cost if self.answer else self.literal_cost


# ------------------------------------------------------------------ 1. units, cuts, spans
def units(reading: Reading, rail: Rail) -> list[Unit]:
    out = []
    for r in reading.runs:
        lo, hi = np.interp([r.s0, r.s1], rail.s, rail.t_of_s)
        out.append(Unit(r.letter, float(lo), float(hi)))
    return out


def cut_times(reading: Reading, rail: Rail) -> list[float | None]:
    """Time of every cut position: 2k is the start of unit k (2m the end of the box), 2k + 1 the
    corner of unit k (its curvature peak) when the unit is bent, None when it is straight."""
    out: list[float | None] = []
    for r in reading.runs:
        out.append(float(np.interp(r.s0, rail.s, rail.t_of_s)))
        if r.letter == "ε":
            out.append(None)
        else:
            inside = (rail.s >= r.s0) & (rail.s <= r.s1)
            k = np.flatnonzero(inside)[np.argmax(np.abs(rail.kappa[inside]))]
            out.append(float(rail.t_of_s[k]))
    out.append(float(rail.t_of_s[-1]))
    return out


def make_span(us: list[Unit], cuts: list[float | None], a: int, b: int, tau: np.ndarray) -> Span:
    """The span from cut a to cut b; its word is the letters of the units wholly inside it."""
    lo, hi = cuts[a], cuts[b]
    inside = [u.letter for k, u in enumerate(us) if 2 * k >= a and 2 * k + 2 <= b]
    word = repair(x for x in inside if x != "ε")
    return Span(a, b, lo, hi, word, int(np.sum((tau >= lo) & (tau <= hi))))


def segmentations(
    cuts: list[float | None], max_pieces: int = MAX_PIECES
) -> Iterator[tuple[tuple[int, int], ...]]:
    """Every way to cut the box into at most max_pieces spans at the usable cut positions."""
    last = len(cuts) - 1
    usable = [k for k in range(1, last) if cuts[k] is not None]
    for k in range(max_pieces):
        for inner in combinations(usable, k):
            bounds = (0, *inner, last)
            yield tuple(zip(bounds[:-1], bounds[1:], strict=False))


# ------------------------------------------------------------------ 2. span rewrites
class SpanMenu:
    """The pieces that can spell a span, cheapest first, rewritten lazily on demand.

    `ok[k]` is the k-th accepted rewrite in cost order once `known(k)`; `bound(k)` is a lower
    bound on its cost that needs no fit."""

    def __init__(
        self,
        span: Span,
        judge: Judge,
        cap: int,
        rank: Ranker | None,
        per_cost: int | None,
        seed: int,
        log: list[Rewrite],
    ):
        self.span, self.judge, self.seed, self.log = span, judge, seed, log
        self.rank, self.per_cost = rank, per_cost
        self.menu = matching(span.word, min(cap, span.dots - 1))
        self.ranked = False
        self.cursor = 0
        self.ok: list[Rewrite] = []

    def _order(self) -> None:
        """Rank and cap the menu, once, just before its first rewrite. Spans that are never
        rewritten never pay for the suggester (a long series has thousands of spans). Until
        then the unranked menu gives the bound: same cheapest cost, a superset of pieces."""
        menu = self.menu
        if self.rank is not None:
            menu = sorted(menu, key=lambda p: (p.cost, -self.rank(self.span, p)))
        if self.per_cost is not None:
            seen: Counter = Counter()
            kept = []
            for p in menu:
                seen[p.cost] += 1
                if seen[p.cost] <= self.per_cost:
                    kept.append(p)
            menu = kept
        self.menu, self.ranked = menu, True

    def bound(self, k: int) -> int:
        if k < len(self.ok):
            return self.ok[k].piece.cost
        if self.cursor < len(self.menu):
            return self.menu[self.cursor].cost
        return INF

    def known(self, k: int) -> bool:
        return k < len(self.ok) or self.cursor >= len(self.menu)

    def step(self) -> None:
        """Rewrite the span with the next piece of the menu."""
        if not self.ranked:
            self._order()
            if self.cursor >= len(self.menu):
                return
        piece = self.menu[self.cursor]
        self.cursor += 1
        s, j = self.span, self.judge
        inside = (j.tau >= s.lo) & (j.tau <= s.hi)
        t0 = time.perf_counter()
        fit = fit_model(
            Model((piece.tree,)),
            (j.tau[inside], j.v[inside]),
            j.rail.spline,
            [s.hints],
            [],
            self.seed,
            window=(s.lo, s.hi),
        )
        verdict = j.verdict(fit, s.lo, s.hi, s.word)
        rw = Rewrite(s, piece, fit, verdict, time.perf_counter() - t0)
        self.log.append(rw)
        if verdict.accepted:
            self.ok.append(rw)


# ------------------------------------------------------------------ 3. assembly
def stitch(rewrites: tuple[Rewrite, ...]) -> tuple[Model, np.ndarray]:
    """The concatenation of span fits as one Model and its starting numbers: c, s of the first
    piece, knots at the span joins, scales s_j / s_1, each piece's own numbers. The glue
    replaces the later pieces' offsets, so the start is continuous."""
    model = Model(tuple(r.piece.tree for r in rewrites))
    c, s = rewrites[0].fit.params[:2]
    s = s if abs(s) > 1e-12 else 1e-12
    knots = [r.span.lo for r in rewrites[1:]]
    scales = [r.fit.params[1] / s for r in rewrites[1:]]
    own = [x for r in rewrites for x in r.fit.params[2:]]
    return model, np.array([c, s, *knots, *scales, *own], float)


def assemble(judge: Judge, rewrites: tuple[Rewrite, ...], seed: int) -> Assembly:
    if len(rewrites) == 1:  # one span = the whole box: its rewrite already is the answer
        r = rewrites[0]
        return Assembly(rewrites, r.fit, r.verdict, 0.0)
    t0 = time.perf_counter()
    model, p0 = stitch(rewrites)
    fit = fit_model(
        model,
        (judge.tau, judge.v),
        judge.rail.spline,
        [r.span.hints for r in rewrites],
        [r.span.lo for r in rewrites[1:]],
        seed,
        extra=(p0,),
    )
    return Assembly(rewrites, fit, judge.verdict(fit), time.perf_counter() - t0)


def compress(
    judge: Judge,
    reading: Reading,
    rank: Ranker | None = None,
    per_cost: int | None = None,
    max_fits: int | None = None,
    max_seconds: float = 300.0,
    seed: int = 0,
) -> Compression:
    n = len(judge.tau)
    cap = n - 1
    us = units(reading, judge.rail)
    cuts = cut_times(reading, judge.rail)
    out = Compression(judge.word, n, None)
    menus: dict[tuple, SpanMenu] = {}  # one menu per distinct (lo, hi, word)
    by_cut: dict[tuple[int, int], tuple] = {}

    def menu(ij: tuple[int, int]) -> SpanMenu:
        if ij not in by_cut:
            span = make_span(us, cuts, *ij, judge.tau)
            key = (round(span.lo, 9), round(span.hi, 9), span.word)
            if key not in menus:
                menus[key] = SpanMenu(span, judge, cap, rank, per_cost, seed, out.rewrites)
            by_cut[ij] = key
        return menus[by_cut[ij]]

    heap: list = []
    seen: set = set()
    counter = 0

    def push(seg, idx) -> None:
        nonlocal counter
        bound = sum(menu(ij).bound(k) for ij, k in zip(seg, idx, strict=True))
        if bound <= cap:
            counter += 1
            heapq.heappush(heap, (bound, len(seg), counter, seg, idx))

    start = time.perf_counter()
    for seg in segmentations(cuts):
        if time.perf_counter() - start > max_seconds:
            out.exhausted = False
            break
        seen.add((seg, (0,) * len(seg)))
        push(seg, (0,) * len(seg))

    best_cost = INF
    accepted: list[Assembly] = []
    assembled: set = set()
    while heap:
        fits = len(out.rewrites) + len(out.assemblies)
        if (max_fits is not None and fits >= max_fits) or time.perf_counter() - start > max_seconds:
            out.exhausted = False
            break
        bound, _, _, seg, idx = heapq.heappop(heap)
        if bound > best_cost:
            break
        now = sum(menu(ij).bound(k) for ij, k in zip(seg, idx, strict=True))
        if now > bound:  # a shared menu moved on since this was queued: requeue at its true bound
            push(seg, idx)
            continue
        open_spans = [ij for ij, k in zip(seg, idx, strict=True) if not menu(ij).known(k)]
        if open_spans:  # rewrite one more piece of the first open span, then requeue
            menu(open_spans[0]).step()
            push(seg, idx)
            continue
        if any(k >= len(menu(ij).ok) for ij, k in zip(seg, idx, strict=True)):
            continue  # defensive: a span's menu ran out, this candidate cannot be completed
        rewrites = tuple(menu(ij).ok[k] for ij, k in zip(seg, idx, strict=True))
        for k in range(len(seg)):  # the next-cheapest neighbours of this candidate
            nxt = idx[:k] + (idx[k] + 1,) + idx[k + 1 :]
            if (seg, nxt) not in seen:
                seen.add((seg, nxt))
                push(seg, nxt)
        key = tuple((r.piece.key, round(r.span.lo, 3)) for r in rewrites)
        if key in assembled:
            continue
        assembled.add(key)
        a = assemble(judge, rewrites, seed)
        out.assemblies.append(a)
        if a.verdict.accepted:
            best_cost = a.cost
            accepted.append(a)
    if accepted:  # smallest gap; gaps within 1% of the floor are a tie, won by fewer nodes
        out.answer = min(
            accepted,
            key=lambda a: (round(a.verdict.gap / max(judge.floor, 1e-12), 2), a.model.size),
        )
    out.seconds = time.perf_counter() - start
    return out
