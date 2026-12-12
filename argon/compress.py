"""From the literal word to the shortest tree that rides like the data.

Order (Edy's): the literal word is written first, over the whole box, and it always exists:
its formula is the rail itself, n numbers (the dot values). Only then do we compress.

Bottom-up over the word. The word's stretches (bent letters and straight runs, each with its
place in the box) are the units. Every run of consecutive units is a span; every span's word
asks the library which pieces can spell it (the word side of the laws, `language.py`). A
candidate is a concatenation of pieces covering the box, one per span, glued continuously.
Its numbers are the pieces' numbers plus one knot per junction minus one glued offset per
junction, i.e. the sum of the pieces' honest costs.

Search. Candidates come out cheapest first (a lazy k-way merge over all segmentations), in
tiers of equal cost. Every candidate of a tier is fitted (fit.py) and judged (judge.py); the
first tier with an accepted candidate ends the search, and its accepted candidate with the
smallest trace gap is the answer: the cheapest tree that rides like the data, and among those
the one that rides closest. Caps: at most n - 1 numbers (n numbers thread any n dots and say
nothing), hence always fewer numbers than the literal word (n numbers, the dot values).

A ranker (the learned suggester) may be given with a per-tier budget: then only its top
`per_tier` candidates of each tier are tried. It never adds a candidate and never changes the
order of the tiers; it only decides which candidates of a tier get a fit.

If nothing under the cap is accepted, the literal word is the answer: it is never a failure,
it is "compressed this much: not at all".
"""

from __future__ import annotations

import heapq
import time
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


@dataclass(frozen=True)
class Unit:
    letter: str  # "A".."D" or "ε"
    lo: float  # box time
    hi: float


@dataclass(frozen=True)
class Span:
    i: int
    j: int  # units i .. j-1
    lo: float
    hi: float
    word: str

    @property
    def cycles(self) -> float:
        return max(len(self.word), 1) / 4.0


@dataclass(frozen=True)
class Candidate:
    spans: tuple[Span, ...]
    pieces: tuple[Piece, ...]

    @property
    def cost(self) -> int:
        return sum(p.cost for p in self.pieces)

    @property
    def model(self) -> Model:
        return Model(tuple(p.tree for p in self.pieces))

    def __str__(self) -> str:
        return str(self.model)


@dataclass
class Tried:
    candidate: Candidate
    fit: Fit
    verdict: Verdict
    seconds: float


@dataclass
class Compression:
    literal_word: str
    literal_cost: int
    answer: Tried | None  # None: the literal word stands
    tried: list[Tried] = field(default_factory=list)
    exhausted: bool = True

    @property
    def cost(self) -> int:
        return self.answer.candidate.cost if self.answer else self.literal_cost


# ------------------------------------------------------------------ units and spans
def units(reading: Reading, rail: Rail) -> list[Unit]:
    out = []
    for r in reading.runs:
        lo, hi = np.interp([r.s0, r.s1], rail.s, rail.t_of_s)
        out.append(Unit(r.letter, float(lo), float(hi)))
    return out


def spans(us: list[Unit]) -> list[Span]:
    out = []
    for i in range(len(us)):
        for j in range(i + 1, len(us) + 1):
            w = repair(u.letter for u in us[i:j] if u.letter != "ε")
            out.append(Span(i, j, us[i].lo, us[j - 1].hi, w))
    return out


def segmentations(m: int, max_pieces: int = MAX_PIECES) -> Iterator[tuple[tuple[int, int], ...]]:
    for k in range(max_pieces):
        for cuts in combinations(range(1, m), k):
            bounds = (0, *cuts, m)
            yield tuple(zip(bounds[:-1], bounds[1:], strict=False))


# ------------------------------------------------------------------ cheapest-first candidates
def candidates(us: list[Unit], cap: int, rank: Callable | None = None) -> Iterator[Candidate]:
    """All concatenations of matching pieces over all segmentations, cheapest first.

    Ties on cost: fewer pieces first, then the ranker's score (higher first), then library order.
    """
    by_span = {(s.i, s.j): s for s in spans(us)}
    menus: dict[tuple[int, int], list[Piece]] = {}
    heap: list = []
    seen: set = set()
    counter = 0

    def menu(ij):
        if ij not in menus:
            menus[ij] = matching(by_span[ij].word, cap)
        return menus[ij]

    def push(seg, idx):
        nonlocal counter
        if (seg, idx) in seen:
            return
        seen.add((seg, idx))
        pieces = tuple(menu(ij)[k] for ij, k in zip(seg, idx, strict=True))
        cost = sum(p.cost for p in pieces)
        if cost > cap:
            return
        cand = Candidate(tuple(by_span[ij] for ij in seg), pieces)
        score = -rank(cand) if rank else 0.0
        counter += 1
        heapq.heappush(heap, (cost, len(seg), score, counter, seg, idx, cand))

    for seg in segmentations(len(us)):
        if all(menu(ij) for ij in seg):
            push(seg, (0,) * len(seg))
    while heap:
        *_, seg, idx, cand = heapq.heappop(heap)
        yield cand
        for k in range(len(seg)):
            if idx[k] + 1 < len(menu(seg[k])):
                push(seg, idx[:k] + (idx[k] + 1,) + idx[k + 1 :])


# ------------------------------------------------------------------ the search
def tiers(gen: Iterator[Candidate]) -> Iterator[list[Candidate]]:
    tier: list[Candidate] = []
    for c in gen:
        if tier and c.cost != tier[0].cost:
            yield tier
            tier = []
        tier.append(c)
    if tier:
        yield tier


def compress(
    judge: Judge,
    reading: Reading,
    rank: Callable | None = None,
    per_tier: int | None = None,
    max_tries: int = 2000,
    max_seconds: float = 600.0,
    seed: int = 0,
) -> Compression:
    n = len(judge.tau)
    cap = n - 1
    us = units(reading, judge.rail)
    out = Compression(judge.word, n, None)
    start = time.perf_counter()
    for tier in tiers(candidates(us, cap, rank)):
        if rank is not None and per_tier is not None:
            tier = tier[:per_tier]
        accepted = []
        for cand in tier:
            if len(out.tried) >= max_tries or time.perf_counter() - start > max_seconds:
                out.exhausted = False
                break
            t0 = time.perf_counter()
            hints = [Hints(s.cycles, s.lo, s.hi) for s in cand.spans]
            knots = [s.lo for s in cand.spans[1:]]
            fit = fit_model(cand.model, (judge.tau, judge.v), judge.rail.spline, hints, knots, seed)
            verdict = judge.verdict(fit)
            out.tried.append(Tried(cand, fit, verdict, time.perf_counter() - t0))
            if verdict.accepted:
                accepted.append(out.tried[-1])
        if accepted:
            out.answer = min(accepted, key=lambda tr: tr.verdict.gap)
            break
        if not out.exhausted:
            break
    return out
