"""Stage I / step 4: postprocess. Turn Level 2's beam into the candidate list Stage II will fit.

  - canonical form + dedupe (two parses that spell the same formula count once)
  - keep each tree's knot hints (head times of the runes where a new piece started)
  - always add the plain line ε (cheap floor; the judge throws it out if it loses)
  - if any tree has a WAVE, also offer the repeat law rep_K and exp(rep_K) (PR #12); those are fit directly
"""

from __future__ import annotations

from dataclasses import dataclass

from krypton.grammar.ast import Binary, Leaf, Node, Unary, Wave
from krypton.grammar.normal_form import canonicalize


@dataclass
class Candidate:
    tree: Node
    knots: list[float]
    logp: float  # Level 2's score (for the record; Stage II does not use it)


def has_wave(n: Node) -> bool:
    if isinstance(n, Wave):
        return True
    if isinstance(n, Unary):
        return has_wave(n.child)
    if isinstance(n, Binary):
        return has_wave(n.left) or has_wave(n.right)
    return False


def candidates(beam: list[tuple[Node, list[float], float]]) -> tuple[list[Candidate], bool]:
    out, seen = [], set()
    for tree, knots, lp in beam:
        c = canonicalize(tree)
        if c not in seen:
            seen.add(c)
            out.append(Candidate(c, knots, lp))
    if Leaf() not in seen:
        out.append(Candidate(Leaf(), [], float("-inf")))
    return out, any(has_wave(c.tree) for c in out)
