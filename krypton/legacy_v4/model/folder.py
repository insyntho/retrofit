"""Module B: Dyer Stack-GRU + FoldNet + Bahdanau Additive RNN Cross-Attention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from krypton.grammar.ast import BINARY_MAP, NUM_ACTIONS, UNARY_MAP, Action, Leaf, Node
from krypton.grammar.compiler import valid_action_mask
from krypton.legacy_v4.model.encoder import S4DEncoder


@dataclass
class StackFrame:
    """One element on the Dyer Stack-GRU: AST node + composed FoldNet vec + stack GRU state."""

    node: Node
    vec: torch.Tensor  # (D,)
    stack_h: torch.Tensor  # (D,)


class BahdanauAttention(nn.Module):
    """Classic Bahdanau (2015) additive RNN cross-attention (100% non-Transformer)."""

    def __init__(self, d_model: int, d_attn: int = 128) -> None:
        super().__init__()
        self.w_d = nn.Linear(d_model, d_attn, bias=False)
        self.w_h = nn.Linear(d_model, d_attn, bias=False)
        self.v = nn.Linear(d_attn, 1, bias=False)

    def precompute_keys(self, H: torch.Tensor) -> torch.Tensor:
        """H: (B, L, D) -> keys: (B, L, d_attn)."""
        return self.w_h(H)

    def forward(
        self,
        d_s: torch.Tensor,
        H: torch.Tensor,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        """d_s: (B, D), H: (B, L, D), keys: (B, L, d_attn) -> context c_s: (B, D)."""
        q = self.w_d(d_s).unsqueeze(1)  # (B, 1, d_attn)
        scores = self.v(torch.tanh(q + keys)).squeeze(-1)  # (B, L)
        weights = F.softmax(scores, dim=-1)  # (B, L)
        return torch.bmm(weights.unsqueeze(1), H).squeeze(1)  # (B, D)


class KryptonModel(nn.Module):
    """End-to-end Krypton Stage I: Causal S4D Encoder + Dyer Stack-GRU / FoldNet Decoder."""

    def __init__(
        self,
        in_channels: int = 5,
        d_model: int = 128,
        d_state: int = 64,
        n_layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder = S4DEncoder(
            in_channels=in_channels,
            d_model=d_model,
            d_state=d_state,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.attn = BahdanauAttention(d_model=d_model, d_attn=d_model)

        # Action embeddings (+1 for BOS token at index NUM_ACTIONS)
        self.bos_id = NUM_ACTIONS
        self.action_emb = nn.Embedding(NUM_ACTIONS + 1, d_model)

        # Decoder GRU: updates from [prev_action_emb, prev_context]
        self.dec_gru = nn.GRUCell(2 * d_model, d_model)

        # Dyer Stack-GRU cell: updates stack summary in O(1) on every push
        self.stack_gru = nn.GRUCell(d_model, d_model)

        # Bottom-up FoldNet composers
        self.leaf_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.fold_unary = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.fold_binary = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Policy head: [c_s, d_s, stack_gru_top, stack_top_1, stack_top_2, depth_scalar] -> 11 logits
        self.policy = nn.Sequential(
            nn.Linear(5 * d_model + 1, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, NUM_ACTIONS),
        )

        # Learned CONCAT knot head: predicts knot k in (0, 1) straight from [c_s, fold_vec]
        self.knot_head = nn.Linear(2 * d_model, 1)

    def _apply_action(
        self,
        stack: list[StackFrame],
        action: int,
        c_s: torch.Tensor,
        zero: torch.Tensor,
    ) -> list[StackFrame]:
        """Purely functional (beam-safe) stack transition with Dyer Stack-GRU update."""
        act = Action(action)
        new_stack = list(stack)
        act_e = self.action_emb.weight[action]  # (D,)

        if act == Action.DONE:
            return new_stack

        if act == Action.LEAF:
            fold_vec = self.leaf_proj(torch.cat([act_e, c_s], dim=-1))
            prev_sh = new_stack[-1].stack_h if new_stack else zero
            new_sh = self.stack_gru(fold_vec.unsqueeze(0), prev_sh.unsqueeze(0)).squeeze(0)
            new_stack.append(StackFrame(node=Leaf(), vec=fold_vec, stack_h=new_sh))
            return new_stack

        if act in UNARY_MAP:
            top = new_stack.pop()
            fold_vec = self.fold_unary(torch.cat([act_e, top.vec, c_s], dim=-1))
            prev_sh = new_stack[-1].stack_h if new_stack else zero
            new_sh = self.stack_gru(fold_vec.unsqueeze(0), prev_sh.unsqueeze(0)).squeeze(0)
            new_stack.append(StackFrame(node=UNARY_MAP[act](top.node), vec=fold_vec, stack_h=new_sh))
            return new_stack

        if act in BINARY_MAP:
            right = new_stack.pop()
            left = new_stack.pop()
            fold_vec = self.fold_binary(torch.cat([act_e, left.vec, right.vec, c_s], dim=-1))
            prev_sh = new_stack[-1].stack_h if new_stack else zero
            new_sh = self.stack_gru(fold_vec.unsqueeze(0), prev_sh.unsqueeze(0)).squeeze(0)
            new_stack.append(
                StackFrame(node=BINARY_MAP[act](left.node, right.node), vec=fold_vec, stack_h=new_sh)
            )
            return new_stack

        raise ValueError(f"Unexpected action {act}")

    def _policy_logits(
        self,
        c_s: torch.Tensor,
        d_s: torch.Tensor,
        stack: list[StackFrame],
        zero: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unmasked 11-action logits for a single item."""
        n = len(stack)
        sh_top = stack[-1].stack_h if n >= 1 else zero
        top1 = stack[-1].vec if n >= 1 else zero
        top2 = stack[-2].vec if n >= 2 else zero
        depth_feat = c_s.new_tensor([min(n, 8) / 8.0])
        feat = torch.cat([c_s, d_s, sh_top, top1, top2, depth_feat], dim=-1)
        return self.policy(feat)

    def forward_loss(
        self,
        x: torch.Tensor,
        target_actions: list[list[int]],
        rune_targets: torch.Tensor | None = None,
        rune_loss_weight: float = 0.25,
        max_steps: int = 24,
    ) -> tuple[torch.Tensor, float]:
        """Teacher-forced masked cross-entropy loss (+ optional 17-class charged-rune aux loss).

        x: (B, 256, 5)
        target_actions: list of B canonical action sequences ending in Action.DONE
        rune_targets: optional (B, 256) int64 tensor in 0..16 for Charged-Rune Wrapper supervision
        Returns (total_loss, exact_sequence_match_acc).
        """
        device = x.device
        B = x.shape[0]
        H, h_global, rune_logits = self.encoder(x)  # (B, L, D), (B, D), (B, L, 17)
        keys = self.attn.precompute_keys(H)  # (B, L, D)
        zero = torch.zeros(self.d_model, device=device, dtype=x.dtype)

        aux_loss = x.new_zeros(())
        if rune_targets is not None:
            aux_loss = F.cross_entropy(
                rune_logits.reshape(-1, rune_logits.shape[-1]),
                rune_targets.to(device).reshape(-1),
            )

        total_loss = x.new_zeros(())
        total_tokens = 0
        exact_hits = 0

        # Batched decoder GRU & attention step-by-step across max_T of the batch
        max_T = max(len(seq) for seq in target_actions)
        d_s = h_global  # (B, D)
        c_prev = h_global  # (B, D)
        prev_act = torch.full((B,), self.bos_id, dtype=torch.long, device=device)

        stacks: list[list[StackFrame]] = [[] for _ in range(B)]
        item_all_correct = [True] * B

        for step in range(max_T):
            dec_in = torch.cat([self.action_emb(prev_act), c_prev], dim=-1)  # (B, 2D)
            d_s = self.dec_gru(dec_in, d_s)  # (B, D)
            c_s = self.attn(d_s, H, keys)  # (B, D)

            active_idx = [b for b in range(B) if step < len(target_actions[b])]
            if not active_idx:
                break

            sh_tops = []
            top1s = []
            top2s = []
            depths = []
            masks_np = []
            targets = []
            for b in active_idx:
                st = stacks[b]
                n = len(st)
                sh_tops.append(st[-1].stack_h if n >= 1 else zero)
                top1s.append(st[-1].vec if n >= 1 else zero)
                top2s.append(st[-2].vec if n >= 2 else zero)
                depths.append(min(n, 8) / 8.0)

                m = valid_action_mask([f.node for f in st], step=step, max_steps=max_steps)
                tgt = target_actions[b][step]
                m[tgt] = True
                masks_np.append(m)
                targets.append(tgt)

            idx_t = torch.tensor(active_idx, dtype=torch.long, device=device)
            depth_t = torch.tensor(depths, dtype=x.dtype, device=device).unsqueeze(-1)
            feat_batch = torch.cat(
                [
                    c_s[idx_t],
                    d_s[idx_t],
                    torch.stack(sh_tops, dim=0),
                    torch.stack(top1s, dim=0),
                    torch.stack(top2s, dim=0),
                    depth_t,
                ],
                dim=-1,
            )
            mask_batch = torch.from_numpy(np.stack(masks_np, axis=0)).to(device)
            tgt_tensor = torch.tensor(targets, dtype=torch.long, device=device)

            logits = self.policy(feat_batch).masked_fill(~mask_batch, -1e9)
            total_loss = total_loss + F.cross_entropy(logits, tgt_tensor, reduction="sum")
            total_tokens += len(active_idx)

            preds = logits.argmax(dim=-1).tolist()
            next_prev = prev_act.clone()

            # Group non-DONE transitions by arity for batched FoldNet + 1 batched stack_gru call!
            leaf_b: list[int] = []
            unary_items: list[tuple[int, int, StackFrame]] = []
            binary_items: list[tuple[int, int, StackFrame, StackFrame]] = []
            for local_i, b in enumerate(active_idx):
                tgt = targets[local_i]
                if preds[local_i] != tgt:
                    item_all_correct[b] = False
                next_prev[b] = tgt
                act = Action(tgt)
                if act == Action.DONE:
                    continue
                if act == Action.LEAF:
                    leaf_b.append(b)
                elif act in UNARY_MAP:
                    top_f = stacks[b].pop()
                    unary_items.append((b, tgt, top_f))
                elif act in BINARY_MAP:
                    right_f = stacks[b].pop()
                    left_f = stacks[b].pop()
                    binary_items.append((b, tgt, left_f, right_f))

            push_b: list[int] = []
            push_nodes: list[Node] = []
            push_vecs: list[torch.Tensor] = []

            if leaf_b:
                lb_t = torch.tensor(leaf_b, dtype=torch.long, device=device)
                act_e = self.action_emb.weight[int(Action.LEAF)].unsqueeze(0).expand(len(leaf_b), -1)
                fvecs = self.leaf_proj(torch.cat([act_e, c_s[lb_t]], dim=-1))
                for k, b in enumerate(leaf_b):
                    push_b.append(b)
                    push_nodes.append(Leaf())
                    push_vecs.append(fvecs[k])

            if unary_items:
                ub_t = torch.tensor([it[0] for it in unary_items], dtype=torch.long, device=device)
                ua_t = torch.tensor([it[1] for it in unary_items], dtype=torch.long, device=device)
                u_in = torch.cat(
                    [self.action_emb(ua_t), torch.stack([it[2].vec for it in unary_items], dim=0), c_s[ub_t]],
                    dim=-1,
                )
                fvecs = self.fold_unary(u_in)
                for k, (b, act_i, top_f) in enumerate(unary_items):
                    push_b.append(b)
                    push_nodes.append(UNARY_MAP[Action(act_i)](top_f.node))
                    push_vecs.append(fvecs[k])

            if binary_items:
                bb_t = torch.tensor([it[0] for it in binary_items], dtype=torch.long, device=device)
                ba_t = torch.tensor([it[1] for it in binary_items], dtype=torch.long, device=device)
                b_in = torch.cat(
                    [
                        self.action_emb(ba_t),
                        torch.stack([it[2].vec for it in binary_items], dim=0),
                        torch.stack([it[3].vec for it in binary_items], dim=0),
                        c_s[bb_t],
                    ],
                    dim=-1,
                )
                fvecs = self.fold_binary(b_in)
                for k, (b, act_i, lf, rf) in enumerate(binary_items):
                    push_b.append(b)
                    push_nodes.append(BINARY_MAP[Action(act_i)](lf.node, rf.node))
                    push_vecs.append(fvecs[k])

            if push_b:
                pv_batch = torch.stack(push_vecs, dim=0)
                prev_sh_batch = torch.stack([stacks[b][-1].stack_h if stacks[b] else zero for b in push_b], dim=0)
                new_sh_batch = self.stack_gru(pv_batch, prev_sh_batch)
                for k, b in enumerate(push_b):
                    stacks[b].append(StackFrame(node=push_nodes[k], vec=push_vecs[k], stack_h=new_sh_batch[k]))

            prev_act = next_prev
            c_prev = c_s

        exact_hits = sum(1 for ok in item_all_correct if ok)
        action_loss = total_loss / max(total_tokens, 1)
        return action_loss + rune_loss_weight * aux_loss, exact_hits / B

    def forward_loss_compiled(
        self,
        x: torch.Tensor,
        plan: dict[str, torch.Tensor],
        rune_targets: torch.Tensor | None = None,
        rune_loss_weight: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% sync-free, branchless GPU-native teacher-forced loss for peak A100/H100 utilization.

        Zero CPU-GPU synchronizations inside the loop, zero .clone() copies, full Tensor-Core batching.
        Returns (total_loss, exact_match_acc_tensor).
        """
        device = x.device
        B = x.shape[0]
        D = self.d_model
        H, h_global, rune_logits = self.encoder(x)
        keys = self.attn.precompute_keys(H)

        aux_loss = x.new_zeros(())
        if rune_targets is not None:
            aux_loss = F.cross_entropy(
                rune_logits.float().reshape(-1, rune_logits.shape[-1]),
                rune_targets.long().reshape(-1),
            )

        actions = plan["actions"].long()  # (B, T)
        active = plan["active"]  # (B, T) bool
        masks = plan["masks"]  # (B, T, 11) bool
        top1_slot = plan["top1_slot"].long()  # (B, T)
        top2_slot = plan["top2_slot"].long()  # (B, T)
        parent_slot = plan["parent_slot"].long()  # (B, T)
        depth_feat = plan["depth_feat"]  # (B, T)
        arity = plan["arity"]  # (B, T) int8: 0=DONE/pad, 1=LEAF, 2=UNARY, 3=BINARY

        T = actions.shape[1]
        zero_slot = h_global.new_zeros((B, D))
        vecs_list: list[torch.Tensor] = [zero_slot]
        shs_list: list[torch.Tensor] = [zero_slot]
        b_arange = torch.arange(B, device=device)

        d_s = h_global
        c_prev = h_global
        prev_act = torch.full((B,), self.bos_id, dtype=torch.long, device=device)

        total_loss = h_global.new_zeros((), dtype=torch.float32)
        total_tokens = active.sum().clamp_min(1).float()
        all_correct = torch.ones(B, dtype=torch.bool, device=device)

        for step in range(T):
            act_mask = active[:, step]
            dec_in = torch.cat([self.action_emb(prev_act), c_prev], dim=-1)
            d_s = self.dec_gru(dec_in, d_s)
            c_s = self.attn(d_s, H, keys)

            # Gather top1, top2, parent from stacked history (no in-place mutation -> zero .clone()!)
            vecs_stack = torch.stack(vecs_list, dim=1)  # (B, step+1, D)
            shs_stack = torch.stack(shs_list, dim=1)  # (B, step+1, D)
            t1 = top1_slot[:, step]
            t2 = top2_slot[:, step]
            v_top1 = vecs_stack[b_arange, t1]
            v_top2 = vecs_stack[b_arange, t2]
            sh_top = shs_stack[b_arange, t1]
            df = depth_feat[:, step].unsqueeze(-1).to(c_s.dtype)

            feat = torch.cat([c_s, d_s, sh_top, v_top1, v_top2, df], dim=-1)
            logits = self.policy(feat).float().masked_fill(~masks[:, step], -1e9)
            tgt = actions[:, step]
            per_item_loss = F.cross_entropy(logits, tgt, reduction="none")
            total_loss = total_loss + (per_item_loss * act_mask.float()).sum()

            preds = logits.argmax(dim=-1)
            all_correct = all_correct & (~act_mask | (preds == tgt))

            # 100% branchless FoldNet (zero host-device syncs!)
            ar = arity[:, step]
            tgt_emb = self.action_emb(tgt)
            f_leaf = self.leaf_proj(torch.cat([tgt_emb, c_s], dim=-1))
            f_un = self.fold_unary(torch.cat([tgt_emb, v_top1, c_s], dim=-1))
            f_bin = self.fold_binary(torch.cat([tgt_emb, v_top2, v_top1, c_s], dim=-1))

            fvec = torch.where(
                (ar == 1).unsqueeze(-1),
                f_leaf,
                torch.where((ar == 2).unsqueeze(-1), f_un, torch.where((ar == 3).unsqueeze(-1), f_bin, zero_slot)),
            )
            p_slot = parent_slot[:, step]
            prev_sh = shs_stack[b_arange, p_slot]
            new_sh = self.stack_gru(fvec, prev_sh)
            vecs_list.append(fvec)
            shs_list.append(new_sh)

            prev_act = torch.where(act_mask, tgt, prev_act)
            c_prev = c_s

        action_loss = total_loss / total_tokens
        return action_loss + rune_loss_weight * aux_loss, all_correct.float().mean()


def compile_teacher_forcing_plan(
    A_arr: np.ndarray,
    L_arr: np.ndarray,
    *,
    max_steps: int = 32,
) -> dict[str, np.ndarray]:
    """Precompile deterministic stack slots & validity masks on CPU for GPU-native training."""
    N = len(L_arr)
    T = int(L_arr.max())
    actions = np.zeros((N, T), dtype=np.int64)
    active = np.zeros((N, T), dtype=bool)
    masks = np.zeros((N, T, NUM_ACTIONS), dtype=bool)
    top1_slot = np.zeros((N, T), dtype=np.int64)
    top2_slot = np.zeros((N, T), dtype=np.int64)
    parent_slot = np.zeros((N, T), dtype=np.int64)
    depth_feat = np.zeros((N, T), dtype=np.float32)
    arity = np.zeros((N, T), dtype=np.int8)

    for i in range(N):
        seq_len = int(L_arr[i])
        stack_nodes: list[Node] = []
        stack_slots: list[int] = []
        for step in range(seq_len):
            tgt = int(A_arr[i, step])
            actions[i, step] = tgt
            active[i, step] = True
            n = len(stack_slots)
            top1_slot[i, step] = stack_slots[-1] if n >= 1 else 0
            top2_slot[i, step] = stack_slots[-2] if n >= 2 else 0
            depth_feat[i, step] = min(n, 8) / 8.0

            m = valid_action_mask(stack_nodes, step=step, max_steps=max_steps)
            m[tgt] = True
            masks[i, step] = m

            act = Action(tgt)
            if act == Action.DONE:
                arity[i, step] = 0
            elif act == Action.LEAF:
                arity[i, step] = 1
                parent_slot[i, step] = stack_slots[-1] if stack_slots else 0
                stack_nodes.append(Leaf())
                stack_slots.append(step + 1)
            elif act in UNARY_MAP:
                arity[i, step] = 2
                u = stack_nodes.pop()
                stack_slots.pop()
                parent_slot[i, step] = stack_slots[-1] if stack_slots else 0
                stack_nodes.append(UNARY_MAP[act](u))
                stack_slots.append(step + 1)
            elif act in BINARY_MAP:
                arity[i, step] = 3
                r_node = stack_nodes.pop()
                l_node = stack_nodes.pop()
                stack_slots.pop()
                stack_slots.pop()
                parent_slot[i, step] = stack_slots[-1] if stack_slots else 0
                stack_nodes.append(BINARY_MAP[act](l_node, r_node))
                stack_slots.append(step + 1)

    return {
        "actions": actions,
        "active": active,
        "masks": masks,
        "top1_slot": top1_slot,
        "top2_slot": top2_slot,
        "parent_slot": parent_slot,
        "depth_feat": depth_feat,
        "arity": arity,
    }

