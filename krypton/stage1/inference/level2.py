"""Level 2: build a formula out of Level 1's runes with the laws, shift-reduce style.

Level 2 never sees the T2L trace. Its whole input is the rune list: (letter, charge, ε-point flag, a few
numbers measured on that rune's own slice). See tokens.py for the exact list.

Moves (one per step, left to right, until everything is used up):
  SHIFT    take the next rune off the list and put it on the pile for the current piece
  LEAF     start a formula atom (a*t + b)                        } the laws, applied to the top of the
  AFFINE EXP LN POW SQR WAVE   wrap the top formula             }  formula stack of the current piece
  ADD MUL  combine the top two formulas                         }
  CONCAT   this piece is done: glue it to the next piece. The knot is the HEAD time of the next rune.
  DONE     list empty, one formula left -> that's the answer

So a word like  A+ · B+ ε C- D-  can come out as  exp(ε) ⧺ (exp(ε) + ε)  with the knot at C-'s head.
Repeat (rep_K, one motif repeated with one period) is offered by postprocess whenever a WAVE shows up,
same as PR #12.

This file holds the rules of the game (what move is legal when) and the beam search. The network that
scores moves is in stage1/model/builder.py.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import torch

from krypton.grammar.ast import (
    BINARY_MAP,
    UNARY_MAP,
    Action,
    Add,
    Affine,
    Concat,
    Exp,
    Leaf,
    Ln,
    Mul,
    Node,
    Periodic,
    Pow,
    Sqr,
    Wave,
)
from krypton.grammar.compiler import ast_to_actions, valid_action_mask
from krypton.grammar.normal_form import canonicalize


class Move(IntEnum):
    SHIFT = 0
    LEAF = 1
    AFFINE = 2
    EXP = 3
    LN = 4
    POW = 5
    SQR = 6
    WAVE = 7
    ADD = 8
    MUL = 9
    CONCAT = 10
    DONE = 11


NUM_MOVES = len(Move)
LAW_TO_GRAMMAR = {Move[a.name]: a for a in Action if a.name in Move.__members__ and a.name not in ("CONCAT", "DONE")}
GRAMMAR_TO_LAW = {v: k for k, v in LAW_TO_GRAMMAR.items()}
MAX_FORMULA_STEPS = 24  # per piece
MAX_PIECES = 3
TOP_KINDS = (type(None), Leaf, Affine, Exp, Ln, Pow, Sqr, Wave, Add, Mul, Periodic)
N_STATE = 7 + MAX_PIECES + len(TOP_KINDS) + 3


@dataclass
class ParseState:
    n_tokens: int
    token_t0: list[float]
    pos: int = 0  # next rune to shift
    piece_start: int = 0
    formula: list[Node] = field(default_factory=list)
    formula_steps: int = 0
    pieces: list[Node] = field(default_factory=list)
    knots: list[float] = field(default_factory=list)
    done: bool = False

    # ------------------------------------------------------------- legality
    def mask(self) -> np.ndarray:
        m = np.zeros(NUM_MOVES, dtype=bool)
        if self.done:
            return m
        shifted_here = self.pos > self.piece_start or self.n_tokens == 0
        if self.pos < self.n_tokens and self.formula_steps == 0:
            m[Move.SHIFT] = True
        if shifted_here:
            g = valid_action_mask(self.formula, step=self.formula_steps, max_steps=MAX_FORMULA_STEPS, max_concats=0)
            for law, ga in LAW_TO_GRAMMAR.items():
                m[law] = bool(g[ga])
        whole = len(self.formula) == 1 and not isinstance(self.formula[0], Affine)
        if whole and self.pos < self.n_tokens and len(self.pieces) < MAX_PIECES - 1:
            m[Move.CONCAT] = True
        if whole and self.pos == self.n_tokens:
            m[Move.DONE] = True
        if not m.any() and self.pos == self.n_tokens and self.formula:  # budget ran out: close with ADD
            m[Move.ADD if len(self.formula) >= 2 else Move.DONE] = True
        return m

    # ------------------------------------------------------------- one move
    def apply(self, mv: int) -> None:
        mv = Move(mv)
        if mv == Move.SHIFT:
            self.pos += 1
        elif mv == Move.LEAF:
            self.formula.append(Leaf())
            self.formula_steps += 1
        elif mv in (Move.ADD, Move.MUL):
            r, left = self.formula.pop(), self.formula.pop()
            self.formula.append(BINARY_MAP[LAW_TO_GRAMMAR[mv]](left, r))
            self.formula_steps += 1
        elif mv == Move.CONCAT:
            self.pieces.append(self.formula.pop())
            self.knots.append(float(self.token_t0[self.pos]))
            self.formula, self.formula_steps, self.piece_start = [], 0, self.pos
        elif mv == Move.DONE:
            self.pieces.append(self.formula.pop())
            self.done = True
        else:
            self.formula.append(UNARY_MAP[LAW_TO_GRAMMAR[mv]](self.formula.pop()))
            self.formula_steps += 1

    def result(self) -> tuple[Node, list[float]]:
        node = self.pieces[-1]
        for p in reversed(self.pieces[:-1]):
            node = Concat(p, node)
        return node, list(self.knots)

    # ------------------------------------------------------------- what the network is told about the state
    def features(self) -> np.ndarray:
        f = np.zeros(N_STATE, dtype=np.float32)
        f[min(len(self.formula), 6)] = 1.0
        f[7 + min(len(self.pieces), MAX_PIECES - 1)] = 1.0
        top = type(self.formula[-1]) if self.formula else type(None)
        f[7 + MAX_PIECES + TOP_KINDS.index(top)] = 1.0
        n = max(self.n_tokens, 1)
        f[-3] = self.formula_steps / MAX_FORMULA_STEPS
        f[-2] = self.pos / n
        f[-1] = (self.pos - self.piece_start) / n
        return f


# ---------------------------------------------------------------------------------------- gold moves (training)
def gold_moves(tree: Node, knots: list[float], token_t0: list[float]) -> list[int] | None:
    """Teacher moves for a known tree. Each rune goes to the piece its HEAD falls in. None if a piece gets no rune."""
    tree = canonicalize(tree)
    pieces = []
    node = tree
    while isinstance(node, Concat):
        pieces.append(node.left)
        node = node.right
    pieces.append(node)
    ks = sorted(knots)[: len(pieces) - 1]
    if len(ks) != len(pieces) - 1:
        return None
    which = np.searchsorted(np.asarray(ks), np.asarray(token_t0), side="right")
    counts = np.bincount(which, minlength=len(pieces)) if len(token_t0) else np.zeros(len(pieces), int)
    if len(counts) != len(pieces) or (len(token_t0) and np.any(counts == 0)):
        return None
    moves: list[int] = []
    for k, piece in enumerate(pieces):
        if k:
            moves.append(int(Move.CONCAT))
        moves += [int(Move.SHIFT)] * int(counts[k])
        moves += [int(GRAMMAR_TO_LAW[Action(a)]) for a in ast_to_actions(piece)[:-1]]
    moves.append(int(Move.DONE))
    return moves


def replay(moves: list[int], token_t0: list[float]) -> tuple[list[ParseState], bool]:
    """States before each move (for teacher forcing) + whether every move was legal."""
    st = ParseState(len(token_t0), list(token_t0))
    states, ok = [], True
    for mv in moves:
        states.append(copy.deepcopy(st))
        if not st.mask()[mv]:
            ok = False
            break
        st.apply(mv)
    return states, ok and st.done


# ---------------------------------------------------------------------------------------- beam search
@dataclass
class Beam:
    state: ParseState
    h: torch.Tensor
    logp: float
    last: int


def beam_search(builder, token_feats: np.ndarray, token_t0: list[float], *, width: int = 8, max_out: int = 8):
    """Best-first parse of the rune list. Returns [(tree, knot_hints, logp)] of distinct canonical trees."""
    builder.eval()
    with torch.no_grad():
        enc = builder.encode_one(torch.as_tensor(token_feats, dtype=torch.float32))
        beams = [Beam(ParseState(len(token_t0), list(token_t0)), builder.h0(), 0.0, -1)]
        finished: list[Beam] = []
        max_steps = len(token_t0) + MAX_PIECES * (MAX_FORMULA_STEPS + 1) + 1
        for _ in range(max_steps):
            cand: list[tuple[float, Beam, int, torch.Tensor]] = []
            for b in beams:
                logits, h = builder.step_one(enc, b.state, b.last, b.h)
                mask = torch.as_tensor(b.state.mask())
                if not mask.any():
                    continue
                lp = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
                k = min(width, int(mask.sum()))
                vals, idx = lp.topk(k)
                for v, i in zip(vals.tolist(), idx.tolist(), strict=True):
                    cand.append((b.logp + v, b, i, h))
            if not cand:
                break
            cand.sort(key=lambda c: -c[0])
            beams = []
            for lp, b, mv, h in cand:
                st = copy.deepcopy(b.state)
                st.apply(mv)
                nb = Beam(st, h, lp, mv)
                (finished if st.done else beams).append(nb)
                if len(beams) >= width:
                    break
            if len(finished) >= 4 * width or not beams:
                break
    finished.sort(key=lambda b: -b.logp)
    out, seen = [], set()
    for b in finished:
        tree, knots = b.state.result()
        c = canonicalize(tree)
        if c in seen:
            continue
        seen.add(c)
        out.append((c, knots, b.logp))
        if len(out) >= max_out:
            break
    return out
