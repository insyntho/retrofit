"""Grammar-Masked Autoregressive Compositional CFG Decoder + Auxiliary Heads.

Compiles the exact canonical grammar state machine from :mod:`lib.grammar` into
a tiny GPU-resident Deterministic Finite Automaton (DFA) so both training
(teacher forcing) and inference (batched beam search) mask 100% of illegal
continuations to ``-inf`` purely in vectorized PyTorch with zero CPU roundtrips.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.grammar import (
    AUTONOMY_CLASSES,
    BOS,
    EOS,
    MAX_SEQ_LEN,
    N_OP_FLAGS,
    OP_TOKENS,
    PAD,
    VOCAB_SIZE,
    valid_next_mask,
)
from src.model.helium.encoder import RMSNorm, SwiGLU


class GrammarAutomaton(nn.Module):
    """Exact GPU-resident DFA compiled from :func:`lib.grammar.valid_next_mask`.

    State layout:
    - ``0``: ``DEAD`` state (all-False mask, self-looping on all tokens).
    - ``1``: ``START`` state (empty prefix ``()``; accepts ``BOS`` or raw ``OP_*``).
    - ``2``: ``BOS`` state (prefix ``(BOS,)``; accepts ``OP_TOKENS``).
    - ``3``: ``DONE`` state (after valid ``EOS``; accepts only ``PAD`` -> ``DONE``).
    - ``4..S-1``: all reachable non-terminal canonical body prefixes.
    """

    DEAD_STATE: int = 0
    START_STATE: int = 1
    BOS_STATE: int = 2
    DONE_STATE: int = 3

    def __init__(self) -> None:
        super().__init__()
        transition, state_masks = self._compile_dfa()
        self.register_buffer("transition", transition, persistent=False)
        self.register_buffer("state_masks", state_masks, persistent=False)
        self.n_states: int = int(transition.shape[0])

    @classmethod
    def _compile_dfa(cls) -> tuple[torch.Tensor, torch.Tensor]:
        transitions: list[list[int]] = []
        masks: list[np.ndarray] = []

        def _alloc(mask_arr: np.ndarray) -> int:
            sid = len(transitions)
            transitions.append([cls.DEAD_STATE] * VOCAB_SIZE)
            masks.append(mask_arr.astype(bool, copy=True))
            return sid

        # 0: DEAD
        _alloc(np.zeros(VOCAB_SIZE, dtype=bool))
        # 1: START (empty prefix)
        _alloc(valid_next_mask(()))
        # 2: BOS_STATE (prefix [BOS])
        _alloc(valid_next_mask((BOS,)))
        # 3: DONE (post-EOS: only PAD is valid and self-loops)
        done_mask = np.zeros(VOCAB_SIZE, dtype=bool)
        done_mask[PAD] = True
        _alloc(done_mask)
        transitions[cls.DONE_STATE][PAD] = cls.DONE_STATE

        # START transitions on BOS -> BOS_STATE.
        transitions[cls.START_STATE][BOS] = cls.BOS_STATE

        # BFS over all valid non-terminal prefixes starting from (BOS,).
        prefix_to_state: dict[tuple[int, ...], int] = {(BOS,): cls.BOS_STATE}
        queue: deque[tuple[int, ...]] = deque([(BOS,)])

        while queue:
            prefix = queue.popleft()
            sid = prefix_to_state[prefix]
            mask = masks[sid]
            for tok in np.flatnonzero(mask):
                tok_int = int(tok)
                if tok_int == EOS:
                    transitions[sid][EOS] = cls.DONE_STATE
                    continue
                if tok_int == PAD:
                    transitions[sid][PAD] = cls.DONE_STATE
                    continue
                nxt = prefix + (tok_int,)
                if nxt not in prefix_to_state:
                    nxt_mask = valid_next_mask(nxt)
                    nxt_sid = _alloc(nxt_mask)
                    prefix_to_state[nxt] = nxt_sid
                    if len(nxt) < MAX_SEQ_LEN:
                        queue.append(nxt)
                transitions[sid][tok_int] = prefix_to_state[nxt]

        # Mirror OP_TOKENS directly out of START so raw body prefixes without BOS
        # match lib.grammar.valid_next_mask identically.
        for op in OP_TOKENS:
            transitions[cls.START_STATE][op] = transitions[cls.BOS_STATE][op]

        trans_t = torch.tensor(transitions, dtype=torch.long)
        mask_t = torch.from_numpy(np.stack(masks, axis=0))
        return trans_t, mask_t

    def step(
        self,
        states: torch.Tensor,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance DFA states by one token batch and return ``(next_states, next_masks)``."""
        in_range = (tokens >= 0) & (tokens < VOCAB_SIZE)
        safe_tok = tokens.clamp(0, VOCAB_SIZE - 1)
        next_states = torch.where(
            in_range,
            self.transition[states, safe_tok],
            torch.zeros_like(states),
        )
        return next_states, self.state_masks[next_states]

    def sequence_valid_mask(self, prefixes: torch.Tensor) -> torch.Tensor:
        """Compute exact valid-next-token masks ``[B, L, VOCAB_SIZE]`` on ``prefixes.device``.

        For each position ``t`` in ``0 .. L - 1``, output ``mask[:, t, :]`` equals
        ``lib.grammar.valid_next_mask(prefixes[b, :t + 1])`` identically.
        """
        bsz, seq_len = prefixes.shape
        if seq_len == 0:
            return torch.empty((bsz, 0, VOCAB_SIZE), dtype=torch.bool, device=prefixes.device)

        states = torch.full(
            (bsz,),
            self.START_STATE,
            dtype=torch.long,
            device=prefixes.device,
        )
        step_masks: list[torch.Tensor] = []
        for t in range(seq_len):
            states, step_mask = self.step(states, prefixes[:, t])
            step_masks.append(step_mask)
        return torch.stack(step_masks, dim=1)


class CrossQueryReadout(nn.Module):
    """Lightweight multi-head cross-query readout from GRU states into Log-NCDE path states."""

    def __init__(self, d_model: int, n_heads: int = 6, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def precompute_kv(self, path_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project path states into multi-head keys and values ``[B, H, K, Dh]``."""
        bsz, k_len, _ = path_states.shape
        kv_in = self.kv_norm(path_states)
        k = self.k_proj(kv_in).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward_with_kv(
        self,
        queries: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-query precomputed ``(k, v)`` from decoder states ``[B, L, d_model]``."""
        bsz, q_len, _ = queries.shape
        q = (
            self.q_proj(self.q_norm(queries))
            .view(bsz, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_drop(self.out_proj(merged))

    def forward(self, queries: torch.Tensor, path_states: torch.Tensor) -> torch.Tensor:
        k, v = self.precompute_kv(path_states)
        return self.forward_with_kv(queries, k, v)


class MaskedCFGDecoder(nn.Module):
    """Grammar-masked autoregressive CFG decoder with continuous-time cross-querying.

    Combines a 2-layer GRU initialized from ``global_ctx``, continuous-time
    cross-querying into ``path_states``, a SwiGLU output projection, an exact
    GPU-resident :class:`GrammarAutomaton` mask, and multi-task auxiliary heads
    (autonomy, operator flags, interior extremum, and chunk switch density).
    """

    def __init__(
        self,
        d_model: int = 384,
        n_cross_heads: int = 6,
        ffn_hidden: int | None = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_gru_layers = 2

        self.grammar = GrammarAutomaton()

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(MAX_SEQ_LEN, d_model)
        self.emb_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.init_h_proj = nn.Linear(d_model, self.n_gru_layers * d_model)
        self.init_h_norm = RMSNorm(d_model)

        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=self.n_gru_layers,
            batch_first=True,
            dropout=dropout if self.n_gru_layers > 1 else 0.0,
        )
        self.cross_query = CrossQueryReadout(
            d_model=d_model,
            n_heads=n_cross_heads,
            dropout=dropout,
        )
        self.post_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim=ffn_hidden, dropout=dropout)
        self.ffn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

        # Auxiliary multi-task supervision heads.
        self.autonomy_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(AUTONOMY_CLASSES)),
        )
        self.op_flags_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, N_OP_FLAGS),
        )
        self.extremum_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, max(d_model // 4, 32)),
            nn.SiLU(),
            nn.Linear(max(d_model // 4, 32), 1),
        )
        self.switch_density_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def _init_hidden(self, global_ctx: torch.Tensor) -> torch.Tensor:
        """Project ``global_ctx [B, D]`` to initial 2-layer GRU state ``[2, B, D]``."""
        bsz = global_ctx.shape[0]
        h0 = self.init_h_proj(global_ctx).view(bsz, self.n_gru_layers, self.d_model)
        h0 = self.init_h_norm(h0)
        return h0.transpose(0, 1).contiguous()

    def _decode_logits(
        self,
        gru_out: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Apply continuous-time cross-query readout + SwiGLU + vocabulary head."""
        h = gru_out + self.cross_query.forward_with_kv(gru_out, k, v)
        h = h + self.ffn_drop(self.ffn(self.post_norm(h)))
        return self.lm_head(self.out_norm(h))

    def forward_aux(
        self,
        path_states: torch.Tensor,
        global_ctx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Evaluate all auxiliary heads from ``(path_states, global_ctx)``."""
        return {
            "autonomy_logits": self.autonomy_head(global_ctx),
            "op_flag_logits": self.op_flags_head(global_ctx),
            "extremum_logit": self.extremum_head(global_ctx).squeeze(-1),
            "switch_density": self.switch_density_head(path_states).squeeze(-1),
        }

    def forward(
        self,
        path_states: torch.Tensor,
        global_ctx: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run auxiliary heads and (if ``target_tokens`` is given) grammar-masked teacher forcing.

        Parameters
        ----------
        path_states:
            Continuous-time encoder states ``[B, K, d_model]``.
        global_ctx:
            Fused global representation ``[B, d_model]``.
        target_tokens:
            Optional padded token sequences ``[B, MAX_SEQ_LEN]`` starting with ``BOS``.
            Decoder inputs are ``target_tokens[:, :-1]`` predicting ``target_tokens[:, 1:]``.
        """
        out: dict[str, torch.Tensor | None] = dict(self.forward_aux(path_states, global_ctx))
        if target_tokens is None:
            out["token_logits"] = None
            out["valid_mask"] = None
            return out

        dec_in = target_tokens[:, :-1]
        seq_len = dec_in.shape[1]
        if seq_len > MAX_SEQ_LEN:
            raise ValueError(f"Decoder input length {seq_len} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}.")

        pos = torch.arange(seq_len, device=dec_in.device, dtype=torch.long)
        x = self.emb_drop(self.tok_emb(dec_in) + self.pos_emb(pos).unsqueeze(0))

        h0 = self._init_hidden(global_ctx)
        gru_out, _ = self.gru(x, h0)
        k, v = self.cross_query.precompute_kv(path_states)
        raw_logits = self._decode_logits(gru_out, k, v)

        valid_mask = self.grammar.sequence_valid_mask(dec_in)
        masked_logits = raw_logits.masked_fill(~valid_mask, float("-inf"))

        out["token_logits"] = masked_logits
        out["valid_mask"] = valid_mask
        return out

    @torch.no_grad()
    def beam_search(
        self,
        path_states: torch.Tensor,
        global_ctx: torch.Tensor,
        beam_size: int = 12,
    ) -> list[list[tuple[tuple[int, ...], float]]]:
        """Exact batched grammar-masked beam search up to ``MAX_SEQ_LEN = 6``.

        Every emitted candidate is guaranteed to be a valid canonical body in
        ``G_norm``, with exact sequence probabilities satisfying ``sum(prob) <= 1``.
        """
        bsz = path_states.shape[0]
        device = path_states.device
        beam_size = max(1, int(beam_size))
        n_steps = MAX_SEQ_LEN - 1  # 5 token emissions after BOS

        k_base, v_base = self.cross_query.precompute_kv(path_states)
        gru_h = self._init_hidden(global_ctx)  # [2, B, D]

        cur_k = 1
        cur_tokens = torch.full((bsz, 1), BOS, dtype=torch.long, device=device)
        dfa_states = torch.full(
            (bsz, 1),
            self.grammar.BOS_STATE,
            dtype=torch.long,
            device=device,
        )
        beam_scores = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
        emitted: list[torch.Tensor] = []

        for step_idx in range(n_steps):
            flat_tok = cur_tokens.reshape(bsz * cur_k, 1)
            pos_vec = self.pos_emb.weight[step_idx].view(1, 1, self.d_model)
            x_step = self.tok_emb(flat_tok) + pos_vec

            gru_out, gru_h_next = self.gru(x_step, gru_h)

            if cur_k == 1:
                k_exp, v_exp = k_base, v_base
            else:
                k_exp = k_base.repeat_interleave(cur_k, dim=0)
                v_exp = v_base.repeat_interleave(cur_k, dim=0)

            logits = self._decode_logits(gru_out, k_exp, v_exp).view(bsz, cur_k, VOCAB_SIZE)

            # Exact grammar mask from current DFA state (zero NaN even for dead beams).
            step_mask = self.grammar.state_masks[dfa_states]  # [B, cur_k, V]
            has_valid = step_mask.any(dim=-1, keepdim=True)
            safe_mask = step_mask.clone()
            safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid.squeeze(-1))

            masked_logits = logits.float().masked_fill(~safe_mask, float("-inf"))
            log_probs = F.log_softmax(masked_logits, dim=-1)
            log_probs = log_probs.masked_fill(~step_mask, float("-inf"))

            cand_scores = beam_scores.unsqueeze(-1) + log_probs  # [B, cur_k, V]
            cand_flat = cand_scores.view(bsz, cur_k * VOCAB_SIZE)

            # Cap first step to the 5 legal combinator ops so no dead beams spawn.
            max_branch = len(OP_TOKENS) if step_idx == 0 else cur_k * VOCAB_SIZE
            next_k = min(beam_size, max_branch)

            top_scores, top_idx = torch.topk(cand_flat, k=next_k, dim=-1)
            parent_idx = top_idx // VOCAB_SIZE
            next_tok = top_idx % VOCAB_SIZE

            # Gather GRU hidden states for winning parent beams.
            gru_h_view = gru_h_next.view(self.n_gru_layers, bsz, cur_k, self.d_model)
            gather_idx = (
                parent_idx.unsqueeze(0)
                .unsqueeze(-1)
                .expand(self.n_gru_layers, bsz, next_k, self.d_model)
            )
            gru_h = gru_h_view.gather(2, gather_idx).reshape(
                self.n_gru_layers, bsz * next_k, self.d_model
            )

            # Gather previously emitted tokens along parent lineage and append next_tok.
            if emitted:
                prev_seq = torch.stack(emitted, dim=-1)  # [B, cur_k, step_idx]
                prev_gathered = prev_seq.gather(
                    1,
                    parent_idx.unsqueeze(-1).expand(bsz, next_k, step_idx),
                )
                emitted = [prev_gathered[:, :, j] for j in range(step_idx)]
            emitted.append(next_tok)

            parent_states = dfa_states.gather(1, parent_idx)
            dfa_states, _ = self.grammar.step(parent_states, next_tok)
            cur_tokens = next_tok
            beam_scores = top_scores
            cur_k = next_k

        # Single host transfer at the very end of decoding.
        seqs_cpu = torch.stack(emitted, dim=-1).cpu().tolist()  # [B, cur_k, n_steps]
        scores_cpu = beam_scores.cpu().tolist()  # [B, cur_k]

        results: list[list[tuple[tuple[int, ...], float]]] = []
        for b in range(bsz):
            hyps: list[tuple[tuple[int, ...], float]] = []
            seen: set[tuple[int, ...]] = set()
            for seq, lp in zip(seqs_cpu[b], scores_cpu[b], strict=True):
                if not math.isfinite(lp):
                    continue
                if EOS not in seq:
                    continue
                eos_pos = seq.index(EOS)
                body = tuple(int(tok) for tok in seq[:eos_pos])
                if not body or body in seen:
                    continue
                seen.add(body)
                hyps.append((body, min(1.0, math.exp(lp))))

            hyps.sort(key=lambda item: item[1], reverse=True)
            total_p = sum(p for _, p in hyps)
            if total_p > 1.0:
                hyps = [(body, p / total_p) for body, p in hyps]
            results.append(hyps)

        return results
