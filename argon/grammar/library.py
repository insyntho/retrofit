"""The pieces: every concatenation-free tree up to a size, in normal form, one per family.

Built once by growing trees from the atom with the laws (wave∘ε is the repeat law applied to
the atom), normalising each new tree, and keeping it if its canonical key is new. A piece's
cost is its honest number count (cost.piece_cost). The library is the only place formulas come
from: the compressor picks from it, the suggester ranks it, nothing invents new ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .cost import piece_cost
from .language import piece_language
from .normal import key, normal
from .tree import LINE, WAVE, Affine, Exp, Ln, Node, Pow, Prod, Sum

MAX_COST = 8
MAX_NODES = 6
MAX_NESTING = 2  # compositions inside compositions
CACHE = Path(__file__).with_name("library.json")


@dataclass(frozen=True)
class Piece:
    tree: Node
    cost: int

    @property
    def name(self) -> str:
        return str(self.tree)

    @property
    def key(self) -> str:
        return key(self.tree)


def _nesting(u: Node) -> int:
    inner = max((_nesting(c) for c in u.children), default=0)
    return inner + (u.kind in ("exp", "ln", "pow"))


def _grow(pool: list[Node]) -> list[Node]:
    out = []
    for u in pool:
        out += [Exp(u), Ln(u), Pow(u)]
        if u.kind not in ("line", "sum"):
            out += [Exp(Affine(u)), Ln(Affine(u)), Pow(Affine(u))]
    for i, u in enumerate(pool):
        for v in pool[i:]:
            out += [Sum(u, v), Prod(u, v)]
    return out


def build(max_cost: int = MAX_COST, max_nodes: int = MAX_NODES) -> list[Piece]:
    seen: dict[str, Piece] = {}
    frontier = [LINE, WAVE]
    for u in frontier:
        seen[key(u)] = Piece(u, piece_cost(u))
    while frontier:
        pool = [p.tree for p in seen.values()]
        fresh = []
        for u in _grow(pool):
            v = normal(u)
            k = key(v)
            if k in seen or v.size > max_nodes or _nesting(v) > MAX_NESTING:
                continue
            c = piece_cost(v)
            if c == 0 or c > max_cost:
                continue
            seen[k] = Piece(v, c)
            fresh.append(v)
        frontier = fresh
    return sorted(seen.values(), key=lambda p: (p.cost, p.tree.size, p.key))


def save(pieces: list[Piece], path: Path = CACHE) -> None:
    path.write_text(json.dumps([{"key": p.key, "cost": p.cost} for p in pieces], indent=0))


def parse(k: str) -> Node:
    """Inverse of normal.key."""
    if k == "ε":
        return LINE
    if k == "wave":
        return WAVE
    head, body = k.split("(", 1)
    flags = ""
    if head.startswith("aff"):
        head, flags = "aff", head[3:]
    body = body[:-1]
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    parts.append(body[start:])
    kids = [parse(p) for p in parts]
    return {
        "aff": lambda: Node("sum", (kids[0],), ("w" in flags,), "c" in flags),
        "exp": lambda: Exp(kids[0]),
        "ln": lambda: Ln(kids[0]),
        "pow": lambda: Pow(kids[0]),
        "sum": lambda: Sum(*kids),
        "prod": lambda: Prod(*kids),
    }[head]()


@lru_cache(maxsize=1)
def library() -> tuple[Piece, ...]:
    """The shipped library (library.json), rebuilt if missing."""
    if not CACHE.exists():
        save(build())
    rows = json.loads(CACHE.read_text())
    return tuple(Piece(parse(r["key"]), r["cost"]) for r in rows)


@lru_cache(maxsize=4096)
def matching(word: str, max_cost: int) -> tuple[Piece, ...]:
    """Pieces whose language can spell `word`, cheapest first (cached: spans share words)."""
    return tuple(
        p for p in library() if p.cost <= max_cost and piece_language(p.tree).accepts(word)
    )
