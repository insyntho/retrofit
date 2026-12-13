"""Exact bijection between canonical ASTs and 11-action postfix sequences + strict validity mask."""

from __future__ import annotations

import numpy as np

from krypton.grammar.ast import (
    BINARY_MAP,
    NUM_ACTIONS,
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
    Pow,
    Sqr,
    Wave,
)


def ast_to_actions(node: Node) -> list[int]:
    """Compile an AST into its deterministic postfix 11-action sequence ending in DONE."""
    out: list[int] = []

    def _emit(n: Node) -> None:
        if isinstance(n, Leaf):
            out.append(int(Action.LEAF))
        elif isinstance(n, Affine):
            _emit(n.child)
            out.append(int(Action.AFFINE))
        elif isinstance(n, Exp):
            _emit(n.child)
            out.append(int(Action.EXP))
        elif isinstance(n, Ln):
            _emit(n.child)
            out.append(int(Action.LN))
        elif isinstance(n, Pow):
            _emit(n.child)
            out.append(int(Action.POW))
        elif isinstance(n, Sqr):
            _emit(n.child)
            out.append(int(Action.SQR))
        elif isinstance(n, Wave):
            _emit(n.child)
            out.append(int(Action.WAVE))
        elif isinstance(n, Add):
            _emit(n.left)
            _emit(n.right)
            out.append(int(Action.ADD))
        elif isinstance(n, Mul):
            _emit(n.left)
            _emit(n.right)
            out.append(int(Action.MUL))
        elif isinstance(n, Concat):
            _emit(n.left)
            _emit(n.right)
            out.append(int(Action.CONCAT))
        else:
            raise TypeError(f"Unknown AST node: {type(n)}")

    _emit(node)
    out.append(int(Action.DONE))
    return out


def actions_to_ast(actions: list[int]) -> Node:
    """Execute a postfix 11-action sequence and return the resulting root AST."""
    stack: list[Node] = []
    for raw in actions:
        act = Action(raw)
        if act == Action.DONE:
            if len(stack) != 1:
                raise ValueError(f"DONE requires stack size 1, got {len(stack)}")
            return stack[0]
        if act == Action.LEAF:
            stack.append(Leaf())
        elif act in UNARY_MAP:
            if not stack:
                raise ValueError(f"Unary action {act.name} on empty stack")
            u = stack.pop()
            stack.append(UNARY_MAP[act](u))
        elif act in BINARY_MAP:
            if len(stack) < 2:
                raise ValueError(f"Binary action {act.name} with stack size {len(stack)}")
            right = stack.pop()
            left = stack.pop()
            stack.append(BINARY_MAP[act](left, right))
        else:
            raise ValueError(f"Unknown action: {raw}")
    raise ValueError("Action sequence terminated without DONE")


def _has_concat(node: Node) -> bool:
    return node.concat_count() > 0


def _flatten_add(node: Node) -> list[Node]:
    return _flatten_add(node.left) + _flatten_add(node.right) if isinstance(node, Add) else [node]


def _flatten_mul(node: Node) -> list[Node]:
    return _flatten_mul(node.left) + _flatten_mul(node.right) if isinstance(node, Mul) else [node]


def valid_action_mask(
    stack: list[Node],
    *,
    step: int = 0,
    max_steps: int = 32,
    max_concats: int = 2,
) -> np.ndarray:
    """Return boolean mask of shape (NUM_ACTIONS,) enforcing canonical v3 grammar & subsumption rules."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    n = len(stack)
    remaining = max_steps - step
    total_concats = sum(node.concat_count() for node in stack)

    can_push_leaf = remaining >= (n + 2)
    can_unary = n >= 1 and remaining >= (n + 1)
    can_binary = n >= 2 and remaining >= n

    if can_push_leaf:
        mask[Action.LEAF] = True

    if can_unary:
        top = stack[-1]
        if not _has_concat(top):
            if not isinstance(top, (Leaf, Add, Affine)):
                mask[Action.AFFINE] = True
            # Disallow EXP(LN), EXP(AFFINE(LN)), and EXP(ADD(..., LN(...)))
            exp_bad = (
                isinstance(top, Ln)
                or (isinstance(top, Affine) and isinstance(top.child, Ln))
                or (isinstance(top, Add) and any(isinstance(t, Ln) for t in _flatten_add(top)))
            )
            if not exp_bad:
                mask[Action.EXP] = True
            if not isinstance(top, (Exp, Pow, Mul)):
                mask[Action.LN] = True
            if not isinstance(top, (Pow, Exp)):
                mask[Action.POW] = True
            if not isinstance(top, (Pow, Sqr, Exp)):
                mask[Action.SQR] = True
            mask[Action.WAVE] = True

    if can_binary:
        left, right = stack[-2], stack[-1]
        if not _has_concat(left) and not _has_concat(right):
            # Strict left-associated, sorted ADD with no Affine children and at most 1 Leaf
            if (
                not isinstance(right, (Add, Affine))
                and not isinstance(left, Affine)
                and (not isinstance(left, Add) or left.right.sort_key() <= right.sort_key())
                and (isinstance(left, Add) or left.sort_key() <= right.sort_key())
            ):
                left_terms = _flatten_add(left)
                if not (isinstance(right, Leaf) and any(isinstance(t, Leaf) for t in left_terms)):
                    mask[Action.ADD] = True

            # Strict left-associated, sorted MUL with at most 1 EXP factor (subsumption rule)
            if (
                not isinstance(right, Mul)
                and (not isinstance(left, Mul) or left.right.sort_key() <= right.sort_key())
                and (isinstance(left, Mul) or left.sort_key() <= right.sort_key())
            ):
                left_factors = _flatten_mul(left)
                exp_count = sum(1 for f in left_factors if isinstance(f, Exp)) + (
                    1 if isinstance(right, Exp) else 0
                )
                if exp_count <= 1:
                    mask[Action.MUL] = True

        # Strict right-associated CONCAT (left cannot be Concat) with no root Affine segments
        if (
            total_concats < max_concats
            and not isinstance(left, (Concat, Affine))
            and not isinstance(right, Affine)
        ):
            mask[Action.CONCAT] = True

    if n == 1 and not isinstance(stack[0], Affine):
        mask[Action.DONE] = True

    # Safe fallback if step budget is exhausted: never bury CONCAT inside ADD!
    if not mask.any():
        if n == 1:
            mask[Action.DONE] = True
        elif n >= 2:
            if _has_concat(stack[-2]) or _has_concat(stack[-1]):
                mask[Action.CONCAT] = True
            else:
                mask[Action.ADD] = True
        else:
            mask[Action.LEAF] = True
    return mask
