"""Masked beam search emitting top-K distinct canonical ASTs in milliseconds."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from krypton.grammar.ast import Action, Node
from krypton.grammar.compiler import ast_to_actions, valid_action_mask
from krypton.grammar.normal_form import canonicalize, has_subsumed_pattern
from krypton.legacy_v4.model.folder import KryptonModel, StackFrame


@dataclass
class BeamResult:
    ast: Node
    actions: list[int]
    log_prob: float
    pred_knots: list[float]


@dataclass
class _BeamState:
    d_s: torch.Tensor
    c_prev: torch.Tensor
    prev_act: int
    stack: list[StackFrame]
    actions: list[int]
    pred_knots: list[float]
    log_prob: float


@torch.no_grad()
def beam_search(
    model: KryptonModel,
    x: torch.Tensor,
    *,
    beam_width: int = 8,
    max_steps: int = 24,
) -> list[BeamResult]:
    """Run masked beam search on a single curve x of shape (256, 5) or (1, 256, 5).

    Restores model.training state in finally:, deduplicates canonical ASTs on the fly,
    and guarantees actions == ast_to_actions(ast) on every returned BeamResult.
    """
    was_training = model.training
    model.eval()
    try:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        device = next(model.parameters()).device
        x = x.to(device)

        H, h_global, _ = model.encoder(x)
        keys = model.attn.precompute_keys(H)
        zero = torch.zeros(model.d_model, device=device, dtype=x.dtype)

        beams: list[_BeamState] = [
            _BeamState(
                d_s=h_global[0],
                c_prev=h_global[0],
                prev_act=model.bos_id,
                stack=[],
                actions=[],
                pred_knots=[],
                log_prob=0.0,
            )
        ]
        completed: dict[Node, BeamResult] = {}

        for step in range(max_steps):
            if not beams:
                break
            candidates: list[_BeamState] = []

            for st in beams:
                prev_emb = model.action_emb.weight[st.prev_act]
                dec_in = torch.cat([prev_emb, st.c_prev], dim=-1).unsqueeze(0)
                d_new = model.dec_gru(dec_in, st.d_s.unsqueeze(0))
                c_new = model.attn(d_new, H, keys)[0]
                d_vec = d_new[0]

                logits = model._policy_logits(c_new, d_vec, st.stack, zero)
                mask = valid_action_mask([f.node for f in st.stack], step=step, max_steps=max_steps)
                mask_t = torch.from_numpy(mask).to(device)
                masked_logits = logits.masked_fill(~mask_t, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)

                valid_actions = torch.nonzero(mask_t, as_tuple=False).squeeze(-1).tolist()
                valid_actions.sort(key=lambda a: float(log_probs[a]), reverse=True)
                for act in valid_actions[:beam_width]:
                    new_lp = st.log_prob + float(log_probs[act])
                    new_actions = st.actions + [act]
                    if act == int(Action.DONE):
                        if len(st.stack) == 1:
                            canon = canonicalize(st.stack[0].node)
                            if not has_subsumed_pattern(canon):
                                prev = completed.get(canon)
                                if prev is None or new_lp > prev.log_prob:
                                    completed[canon] = BeamResult(
                                        ast=canon,
                                        actions=ast_to_actions(canon),
                                        log_prob=new_lp,
                                        pred_knots=sorted(st.pred_knots),
                                    )
                    else:
                        new_stack = model._apply_action(st.stack, act, c_new, zero)
                        new_knots = list(st.pred_knots)
                        if act == int(Action.CONCAT) and hasattr(model, "knot_head"):
                            k_logit = model.knot_head(torch.cat([c_new, new_stack[-1].vec], dim=-1))
                            new_knots.append(float(torch.sigmoid(k_logit).item()))
                        candidates.append(
                            _BeamState(
                                d_s=d_vec,
                                c_prev=c_new,
                                prev_act=act,
                                stack=new_stack,
                                actions=new_actions,
                                pred_knots=new_knots,
                                log_prob=new_lp,
                            )
                        )

            candidates.sort(key=lambda b: b.log_prob, reverse=True)
            beams = candidates[:beam_width]

        results = sorted(completed.values(), key=lambda r: r.log_prob, reverse=True)
        return results[:beam_width]
    finally:
        model.train(was_training)
