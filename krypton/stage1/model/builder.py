"""The Level 2 network: scores the next shift-reduce move. Plain words for the parts:

  rune reader  a GRU run left to right over the rune list. A GRU ("gated recurrent unit") is a small memory
               cell: it reads one rune, updates a running summary, passes it on. Left to right only, so rune i's
               summary only knows runes 0..i (the next rune is shown separately as a one-step lookahead).
  move picker  a second GRU that reads, at every step: the last move, the rune just shifted, the next rune in
               line, the average of the runes in the current piece, and the parser state (stack depth, what is
               on top, how far along we are). It outputs a score for each of the 12 moves; illegal moves are
               blocked by the rules in inference/level2.py before picking.

No attention, no transformer. ~170k numbers at width 128.
"""

from __future__ import annotations

import torch
from torch import nn

from krypton.stage1.inference.level2 import N_STATE, NUM_MOVES, ParseState
from krypton.stage1.tokens import N_TOKEN_FEATS


class Builder(nn.Module):
    def __init__(self, d: int = 128):
        super().__init__()
        self.d = d
        self.tok_in = nn.Sequential(nn.Linear(N_TOKEN_FEATS, d), nn.GELU())
        self.tok_gru = nn.GRU(d, d, batch_first=True)
        self.move_emb = nn.Embedding(NUM_MOVES + 1, d)  # +1 = "no move yet"
        self.none_vec = nn.Parameter(torch.zeros(d))
        self.end_vec = nn.Parameter(torch.zeros(d))
        self.step_in = nn.Sequential(nn.Linear(4 * d + N_STATE, d), nn.GELU())
        self.dec = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, NUM_MOVES)

    # ---------------------------------------------------------------- shared
    def _pad_rows(self, enc: torch.Tensor) -> torch.Tensor:
        """enc (B, T, d) -> (B, T + 2, d) with row T = end-of-list, row T+1 = nothing-shifted-yet."""
        B = enc.shape[0]
        return torch.cat([enc, self.end_vec.expand(B, 1, -1), self.none_vec.expand(B, 1, -1)], 1)

    # ---------------------------------------------------------------- training (teacher forcing, batched)
    def encode(self, feats: torch.Tensor) -> torch.Tensor:
        return self.tok_gru(self.tok_in(feats))[0]

    def forward(self, feats, prev_move, last_idx, next_idx, piece_lo, piece_hi, state):
        """feats (B,T,F); per step (B,S): prev_move, last_idx, next_idx, piece_lo, piece_hi ints; state (B,S,N_STATE).

        last_idx/next_idx index into the padded rune rows (T = end of list, T+1 = nothing yet).
        Piece average = mean of runes [piece_lo, piece_hi).
        """
        enc = self.encode(feats)
        B, T, d = enc.shape
        rows = self._pad_rows(enc)
        g = lambda idx: torch.gather(rows, 1, idx.unsqueeze(-1).expand(-1, -1, d))  # noqa: E731
        cs = torch.cat([enc.new_zeros(B, 1, d), enc.cumsum(1)], 1)  # (B, T+1, d)
        gs = lambda idx: torch.gather(cs, 1, idx.unsqueeze(-1).expand(-1, -1, d))  # noqa: E731
        cnt = (piece_hi - piece_lo).clamp(min=1).unsqueeze(-1).float()
        piece_mean = (gs(piece_hi) - gs(piece_lo)) / cnt
        x = torch.cat([self.move_emb(prev_move), g(last_idx), g(next_idx), piece_mean, state], -1)
        h = self.dec(self.step_in(x))[0]
        return self.head(h)

    # ---------------------------------------------------------------- inference (one string, one step)
    def encode_one(self, feats: torch.Tensor) -> torch.Tensor:
        return self.encode(feats.unsqueeze(0))[0] if len(feats) else feats.new_zeros(0, self.d)

    def h0(self) -> torch.Tensor:
        return torch.zeros(1, 1, self.d)

    def step_one(self, enc: torch.Tensor, st: ParseState, last_move: int, h: torch.Tensor):
        T = enc.shape[0]
        last = enc[st.pos - 1] if st.pos > 0 else self.none_vec
        nxt = enc[st.pos] if st.pos < T else self.end_vec
        if st.pos > st.piece_start:
            pm = enc[st.piece_start:st.pos].mean(0)
        else:
            pm = torch.zeros(self.d)
        prev = torch.tensor(NUM_MOVES if last_move < 0 else last_move)
        state = torch.as_tensor(st.features())
        x = torch.cat([self.move_emb(prev), last, nxt, pm, state], -1)
        out, h = self.dec(self.step_in(x).view(1, 1, -1), h)
        return self.head(out[0, 0]), h
