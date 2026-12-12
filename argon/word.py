"""Letters and words on the square.

A letter is the pair (sign y', sign y'') on a stretch of the curve:

    A = (+, +)  rising, bending up        B = (+, -)  rising, bending down
    C = (-, -)  falling, bending down     D = (-, +)  falling, bending up

ε is a straight stretch (any slope). It carries no letter.

The square. Along a smooth curve one sign flips at a time. y'' may flip either way (an
inflection: A <-> B, C <-> D). y' flips only through an extremum, and the side is forced by
y'': a maximum needs y'' < 0 (B -> C), a minimum needs y'' > 0 (D -> A). So the legal steps
are exactly the six directed edges in EDGES, and a word is a walk on this graph.

Between any two letters there is exactly one shortest walk (checked by `bridge`, proved in
the Lean file of the rune-algebra thread). When a reading drops a too-gentle stretch, the
square forces the letters that must have been there: `repair` puts them back.
"""

from __future__ import annotations

from collections import deque

SQUARE = {"A": (1, 1), "B": (1, -1), "C": (-1, -1), "D": (-1, 1)}
LETTER_OF = {v: k for k, v in SQUARE.items()}
EDGES = frozenset({("A", "B"), ("B", "A"), ("C", "D"), ("D", "C"), ("B", "C"), ("D", "A")})
FLIP = {"A": "C", "B": "D", "C": "A", "D": "B"}


def legal(a: str, b: str) -> bool:
    return (a, b) in EDGES


def bridge(a: str, b: str) -> tuple[str, ...]:
    """Letters strictly between a and b on the unique shortest walk a -> ... -> b."""
    if a == b:
        return ()
    prev = {a: None}
    q = deque([a])
    while q:
        x = q.popleft()
        for u, v in EDGES:
            if u == x and v not in prev:
                prev[v] = x
                q.append(v)
    path, x = [], prev[b]
    while x != a:
        path.append(x)
        x = prev[x]
    return tuple(reversed(path))


def repair(letters) -> str:
    """Merge repeats and insert the forced letters wherever two neighbours are not a legal step."""
    out: list[str] = []
    for c in letters:
        if out and out[-1] == c:
            continue
        if out and not legal(out[-1], c):
            out.extend(bridge(out[-1], c))
        out.append(c)
    return "".join(out)


def is_walk(word: str) -> bool:
    return all(legal(a, b) for a, b in zip(word, word[1:], strict=False))


def flip(word: str) -> str:
    """The word of -y: both signs flip, A <-> C and B <-> D."""
    return "".join(FLIP[c] for c in word)
