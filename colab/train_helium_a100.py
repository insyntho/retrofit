#!/usr/bin/env python3
"""Self-contained Google Colab Pro A100 Trainer for Retrofit Helium.

Auto-generated from canonical repo modules (zero external repo imports; requires
only Python 3.10+, NumPy, and PyTorch preinstalled on Colab Pro).

Quickstart (Colab Pro A100 / colab-cli):
    python -u train_helium_a100.py --preset standard --out helium_standard.pt

Presets:
    fast      small  ( 2.4M params), 15,000 steps x 256 (~3.8M curves, ~15 min A100)
    standard  std    (10.8M params), 40,000 steps x 256 (~10.2M curves, ~50 min A100)
    max       large  (23.3M params), 70,000 steps x 384 (~26.9M curves, ~2.3 hr A100)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================================
# Bundled verbatim from lib/grammar.py
# ==========================================================================

# ---------------------------------------------------------------------------
# Token vocabulary (0 .. VOCAB_SIZE - 1)
# ---------------------------------------------------------------------------

PAD: int = 0
BOS: int = 1
EOS: int = 2

# Structural / combinator tokens (prefix notation)
OP_ATOM: int = 3
OP_ADD2: int = 4
OP_ADD3: int = 5
OP_MUL_OSC: int = 6
OP_ADD_OSC: int = 7

# Canonical chart-factored atoms (11 distinct, zero algebraic aliases)
LINE: int = 8  # t
LOG: int = 9  # ln(t + d)
EXP: int = 10  # exp(k * t)
LOGISTIC: int = 11  # sigma(k * (t - c))
HILL: int = 12  # t^n / (K^n + t^n)
POW: int = 13  # (t + d)^r
GAUSS: int = 14  # exp(-0.5 * ((t - c) / w)^2)
LOGNORM: int = 15  # exp(-0.5 * ((ln(t + d) - c) / w)^2)
GAMMA: int = 16  # t^r * exp(-k * t)
WAVE: int = 17  # sin(w * t + phi)
LOGWAVE: int = 18  # sin(w * ln(t + d) + phi)

# Envelope tokens for modulated oscillations (4 distinct)
ENV_EXP: int = 19  # exp(-lam * t)
ENV_POW: int = 20  # (t + d)^(-r)
ENV_LOGISTIC: int = 21  # sigma(k * (t - c))
ENV_GAUSS: int = 22  # exp(-0.5 * ((t - c) / w)^2)

VOCAB_SIZE: int = 23
MAX_SEQ_LEN: int = 6  # [BOS, OP_ADD_OSC, BASE, ENV, WAVE, EOS] or [BOS, OP_ADD3, A1, A2, A3, EOS]

TOKEN_NAMES: tuple[str, ...] = (
    "PAD",
    "BOS",
    "EOS",
    "OP_ATOM",
    "OP_ADD2",
    "OP_ADD3",
    "OP_MUL_OSC",
    "OP_ADD_OSC",
    "LINE",
    "LOG",
    "EXP",
    "LOGISTIC",
    "HILL",
    "POW",
    "GAUSS",
    "LOGNORM",
    "GAMMA",
    "WAVE",
    "LOGWAVE",
    "ENV_EXP",
    "ENV_POW",
    "ENV_LOGISTIC",
    "ENV_GAUSS",
)
NAME_TO_TOKEN: dict[str, int] = {name: idx for idx, name in enumerate(TOKEN_NAMES)}

OP_TOKENS: tuple[int, ...] = (OP_ATOM, OP_ADD2, OP_ADD3, OP_MUL_OSC, OP_ADD_OSC)
ATOM_TOKENS: tuple[int, ...] = (
    LINE,
    LOG,
    EXP,
    LOGISTIC,
    HILL,
    POW,
    GAUSS,
    LOGNORM,
    GAMMA,
    WAVE,
    LOGWAVE,
)
BASE_TOKENS: tuple[int, ...] = (LINE, LOG, EXP, LOGISTIC, HILL, POW)
ENV_TOKENS: tuple[int, ...] = (ENV_EXP, ENV_POW, ENV_LOGISTIC, ENV_GAUSS)
WAVE_TOKENS: tuple[int, ...] = (WAVE, LOGWAVE)

_OP_SET: frozenset[int] = frozenset(OP_TOKENS)
_ATOM_SET: frozenset[int] = frozenset(ATOM_TOKENS)
_BASE_SET: frozenset[int] = frozenset(BASE_TOKENS)
_ENV_SET: frozenset[int] = frozenset(ENV_TOKENS)
_WAVE_SET: frozenset[int] = frozenset(WAVE_TOKENS)

# Non-degeneracy rules for additive combinators:
# LINE and LOG collapse / appear at most once in any ADD2/ADD3.
# Nonlinear atoms appear at most twice in ADD3, except EXP (tri-exponential 3-compartment PK).
LINEAR_LIKE_ATOMS: frozenset[int] = frozenset({LINE, LOG})
TRI_REPEATABLE_ATOMS: frozenset[int] = frozenset({EXP})

# Strictly monotone single-atom families (Theorem 4.1)
MONOTONE_SINGLE_ATOMS: frozenset[int] = frozenset({LINE, LOG, EXP, LOGISTIC, HILL, POW})

# Autonomy and asymptotic classifications
AUTONOMY_CLASSES: tuple[str, ...] = (
    "autonomous_1d",
    "autonomous_2d",
    "autonomous_higher",
    "chart_autonomous_logt",
    "non_autonomous",
    "switched",
)
_AUTONOMY_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(AUTONOMY_CLASSES)}

ASYMPTOTIC_CLASSES: tuple[str, ...] = (
    "linear_growth",
    "bounded_saturation",
    "unbounded_power",
    "exp_growth_or_decay",
    "pulse_decay",
    "oscillatory",
    "mixed",
)

# Operator/primitive auxiliary flags (all non-control tokens 3..22)
OP_FLAG_TOKENS: tuple[int, ...] = tuple(range(OP_ATOM, VOCAB_SIZE))
OP_FLAG_NAMES: tuple[str, ...] = tuple(TOKEN_NAMES[tok] for tok in OP_FLAG_TOKENS)
N_OP_FLAGS: int = len(OP_FLAG_TOKENS)

# Human-readable short names for atoms and envelopes
_ATOM_SHORT_NAME: dict[int, str] = {
    LINE: "line",
    LOG: "log",
    EXP: "exp",
    LOGISTIC: "logistic",
    HILL: "hill",
    POW: "pow",
    GAUSS: "gauss",
    LOGNORM: "lognorm",
    GAMMA: "gamma",
    WAVE: "wave",
    LOGWAVE: "logwave",
}
_ENV_SHORT_NAME: dict[int, str] = {
    ENV_EXP: "exp",
    ENV_POW: "pow",
    ENV_LOGISTIC: "logistic",
    ENV_GAUSS: "gauss",
}

# Per-atom asymptotic class
_ATOM_ASYMPTOTIC: dict[int, str] = {
    LINE: "linear_growth",
    LOG: "unbounded_power",
    EXP: "exp_growth_or_decay",
    LOGISTIC: "bounded_saturation",
    HILL: "bounded_saturation",
    POW: "unbounded_power",
    GAUSS: "pulse_decay",
    LOGNORM: "pulse_decay",
    GAMMA: "pulse_decay",
    WAVE: "oscillatory",
    LOGWAVE: "oscillatory",
}

# Autonomous building-block sets for structural autonomy classification
_TIME_AUTONOMOUS_ATOMS: frozenset[int] = frozenset({LINE, EXP, LOGISTIC, WAVE})
_TIME_AUTONOMOUS_ENVS: frozenset[int] = frozenset({ENV_EXP, ENV_LOGISTIC})
_LOGT_AUTONOMOUS_ATOMS: frozenset[int] = frozenset({LOG, HILL, POW, LOGWAVE})


def autonomy_index(autonomy: str) -> int:
    """Return integer class index for an autonomy label."""
    if autonomy not in _AUTONOMY_TO_INDEX:
        raise ValueError(
            f"Unknown autonomy class: {autonomy!r}. Expected one of {AUTONOMY_CLASSES}"
        )
    return _AUTONOMY_TO_INDEX[autonomy]


# ---------------------------------------------------------------------------
# Grammar state machine: masking, validation, canonicalization
# ---------------------------------------------------------------------------


def _is_valid_add2_pair(a1: int, a2: int) -> bool:
    if a1 not in _ATOM_SET or a2 not in _ATOM_SET:
        return False
    if a1 > a2:
        return False
    if a1 == a2 and a1 in LINEAR_LIKE_ATOMS:
        return False
    return True


def _is_valid_add3_triple(a1: int, a2: int, a3: int) -> bool:
    if a1 not in _ATOM_SET or a2 not in _ATOM_SET or a3 not in _ATOM_SET:
        return False
    if not (a1 <= a2 <= a3):
        return False
    if (a1 == a2 and a1 in LINEAR_LIKE_ATOMS) or (a2 == a3 and a2 in LINEAR_LIKE_ATOMS):
        return False
    if a1 == a2 == a3 and a1 not in TRI_REPEATABLE_ATOMS:
        return False
    return True


def _is_valid_body(body: tuple[int, ...]) -> bool:
    if not body:
        return False
    op = body[0]
    if op == OP_ATOM:
        return len(body) == 2 and body[1] in _ATOM_SET
    if op == OP_ADD2:
        return len(body) == 3 and _is_valid_add2_pair(body[1], body[2])
    if op == OP_ADD3:
        return len(body) == 4 and _is_valid_add3_triple(body[1], body[2], body[3])
    if op == OP_MUL_OSC:
        return len(body) == 3 and body[1] in _ENV_SET and body[2] in _WAVE_SET
    if op == OP_ADD_OSC:
        return (
            len(body) == 4
            and body[1] in _BASE_SET
            and body[2] in _ENV_SET
            and body[3] in _WAVE_SET
        )
    return False


def valid_next_mask(prefix: Sequence[int]) -> np.ndarray:
    """Return boolean mask of shape ``(VOCAB_SIZE,)`` of legal next tokens.

    Accepts either a decoder prefix starting with ``BOS`` (e.g. ``[BOS]``,
    ``[BOS, OP_ADD2, LINE]``) or a raw body prefix without ``BOS`` (e.g. ``[]``,
    ``[OP_ADD2, LINE]``). Enforces canonical ordering ``a1 <= a2 <= a3``,
    non-degeneracy rules (at most one ``LINE`` or ``LOG``; at most two of any
    other nonlinear atom except tri-exponential ``EXP``), and dead-end freedom.
    """
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    seq = tuple(int(tok) for tok in prefix)

    # Strip optional single leading BOS.
    body = seq[1:] if (seq and seq[0] == BOS) else seq

    # Reject stray BOS inside body or out-of-range tokens.
    for tok in body:
        if tok < 0 or tok >= VOCAB_SIZE or tok == BOS:
            return mask

    # If EOS or PAD already appeared, only PAD is legal (provided prefix up to EOS is valid).
    if EOS in body or PAD in body:
        if EOS not in body:
            return mask
        eos_pos = body.index(EOS)
        before_eos = body[:eos_pos]
        after_eos = body[eos_pos + 1 :]
        if _is_valid_body(before_eos) and all(tok == PAD for tok in after_eos):
            mask[PAD] = True
        return mask

    if not body:
        mask[list(OP_TOKENS)] = True
        return mask

    op = body[0]
    if op not in _OP_SET:
        return mask

    n = len(body)
    if op == OP_ATOM:
        if n == 1:
            mask[list(ATOM_TOKENS)] = True
        elif n == 2 and body[1] in _ATOM_SET:
            mask[EOS] = True
        return mask

    if op == OP_ADD2:
        if n == 1:
            mask[list(ATOM_TOKENS)] = True
        elif n == 2:
            a1 = body[1]
            if a1 in _ATOM_SET:
                min_a2 = a1 + 1 if a1 in LINEAR_LIKE_ATOMS else a1
                for a2 in ATOM_TOKENS:
                    if a2 >= min_a2:
                        mask[a2] = True
        elif n == 3 and _is_valid_add2_pair(body[1], body[2]):
            mask[EOS] = True
        return mask

    if op == OP_ADD3:
        if n == 1:
            # Exclude the largest non-tri-repeatable atom (LOGWAVE) so every prefix
            # is guaranteed to have a valid completion (zero dead ends).
            max_atom = max(ATOM_TOKENS)
            for a1 in ATOM_TOKENS:
                if a1 == max_atom and a1 not in TRI_REPEATABLE_ATOMS:
                    continue
                mask[a1] = True
        elif n == 2:
            a1 = body[1]
            if a1 in _ATOM_SET:
                min_a2 = a1 + 1 if a1 in LINEAR_LIKE_ATOMS else a1
                max_atom = max(ATOM_TOKENS)
                for a2 in ATOM_TOKENS:
                    if a2 < min_a2:
                        continue
                    # Ensure at least one legal a3 exists after (a1, a2).
                    if a1 == a2 == max_atom and a1 not in TRI_REPEATABLE_ATOMS:
                        continue
                    mask[a2] = True
        elif n == 3:
            a1, a2 = body[1], body[2]
            if _is_valid_add2_pair(a1, a2):
                if a2 in LINEAR_LIKE_ATOMS:
                    min_a3 = a2 + 1
                elif a1 == a2 and a1 not in TRI_REPEATABLE_ATOMS:
                    min_a3 = a2 + 1
                else:
                    min_a3 = a2
                for a3 in ATOM_TOKENS:
                    if a3 >= min_a3:
                        mask[a3] = True
        elif n == 4 and _is_valid_add3_triple(body[1], body[2], body[3]):
            mask[EOS] = True
        return mask

    if op == OP_MUL_OSC:
        if n == 1:
            mask[list(ENV_TOKENS)] = True
        elif n == 2 and body[1] in _ENV_SET:
            mask[list(WAVE_TOKENS)] = True
        elif n == 3 and body[1] in _ENV_SET and body[2] in _WAVE_SET:
            mask[EOS] = True
        return mask

    if op == OP_ADD_OSC:
        if n == 1:
            mask[list(BASE_TOKENS)] = True
        elif n == 2 and body[1] in _BASE_SET:
            mask[list(ENV_TOKENS)] = True
        elif n == 3 and body[1] in _BASE_SET and body[2] in _ENV_SET:
            mask[list(WAVE_TOKENS)] = True
        elif n == 4 and body[1] in _BASE_SET and body[2] in _ENV_SET and body[3] in _WAVE_SET:
            mask[EOS] = True
        return mask

    return mask


def is_valid_sequence(tokens: Sequence[int]) -> bool:
    """Return True iff ``tokens`` is a valid canonical sequence in ``G_norm``.

    Accepts either a bare canonical body (e.g. ``(OP_ADD2, LINE, LOGISTIC)``) or
    a full bounded sequence ``[BOS, ..., EOS]`` with optional trailing ``PAD``
    tokens. Non-canonical orderings (e.g. ``(OP_ADD2, EXP, LINE)``) and
    degenerate duplicates (e.g. ``(OP_ADD2, LINE, LINE)``) return False.
    """
    seq = tuple(int(tok) for tok in tokens)
    if not seq:
        return False
    if any(tok < 0 or tok >= VOCAB_SIZE for tok in seq):
        return False

    if seq[0] == BOS:
        # Strip trailing PAD tokens; must terminate cleanly with EOS.
        end = len(seq)
        while end > 0 and seq[end - 1] == PAD:
            end -= 1
        trimmed = seq[:end]
        if len(trimmed) < 3 or len(trimmed) > MAX_SEQ_LEN or trimmed[-1] != EOS:
            return False
        body = trimmed[1:-1]
        if any(tok in (PAD, BOS, EOS) for tok in body):
            return False
        return _is_valid_body(body)

    if any(tok in (PAD, BOS, EOS) for tok in seq):
        return False
    return _is_valid_body(seq)


def canonicalize_tokens(tokens: Sequence[int]) -> tuple[int, ...]:
    """Strip control tokens, sort additive atoms, and collapse linear/log duplicates.

    Returns the canonical bare body tuple (without ``BOS``/``EOS``/``PAD``).
    Raises ``ValueError`` if the resulting token sequence is outside ``G_norm``.
    """
    seq = tuple(int(tok) for tok in tokens)
    if not seq:
        raise ValueError("Empty token sequence cannot be canonicalized")

    start = 1 if seq[0] == BOS else 0
    end = len(seq)
    while end > start and seq[end - 1] == PAD:
        end -= 1
    if end > start and seq[end - 1] == EOS:
        end -= 1
    body = seq[start:end]

    if not body or any(tok in (PAD, BOS, EOS) or tok < 0 or tok >= VOCAB_SIZE for tok in body):
        raise ValueError(f"Malformed token sequence: {tokens!r}")

    op = body[0]
    if op == OP_ATOM:
        result = body
    elif op in (OP_ADD2, OP_ADD3):
        expected_len = 3 if op == OP_ADD2 else 4
        if len(body) != expected_len or any(tok not in _ATOM_SET for tok in body[1:]):
            raise ValueError(f"Invalid additive token sequence: {tokens!r}")
        atoms = sorted(body[1:])
        # Collapse algebraically redundant duplicates of LINE or LOG.
        collapsed: list[int] = []
        for atom in atoms:
            if atom in LINEAR_LIKE_ATOMS and atom in collapsed:
                continue
            collapsed.append(atom)
        if len(collapsed) == 1:
            result = (OP_ATOM, collapsed[0])
        elif len(collapsed) == 2:
            result = (OP_ADD2, collapsed[0], collapsed[1])
        else:
            result = (OP_ADD3, collapsed[0], collapsed[1], collapsed[2])
    elif op in (OP_MUL_OSC, OP_ADD_OSC):
        result = body
    else:
        raise ValueError(f"Unknown combinator token {op} in {tokens!r}")

    if not _is_valid_body(result):
        raise ValueError(f"Token sequence {tokens!r} does not canonicalize into G_norm: {result!r}")
    return result


def pad_sequence(tokens: Sequence[int], max_len: int = MAX_SEQ_LEN) -> tuple[int, ...]:
    """Encode a valid sequence as ``(BOS, *canonical_body, EOS, PAD, ...)``."""
    body = canonicalize_tokens(tokens)
    full = (BOS, *body, EOS)
    if len(full) > max_len:
        raise ValueError(f"Sequence length {len(full)} exceeds max_len={max_len}")
    return full + (PAD,) * (max_len - len(full))


# ---------------------------------------------------------------------------
# AST metadata specification & symbolic descriptions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASTSpec:
    """Symbolic, structural, and algebraic metadata for a canonical G_norm AST."""

    tokens: tuple[int, ...]
    tree: str
    skeleton: str
    ode_skeleton: str | None
    autonomy: str
    asymptotic_class: str
    must_be_monotone: bool
    min_dots: int
    weak_form_family: str | None
    param_count: int


def _format_atom_term(atom: int, next_idx: int) -> tuple[str, int]:
    """Format one weighted atom term using placeholders ``k{next_idx}..``."""
    a = f"k{next_idx}"
    if atom == LINE:
        return f"{a}*t", next_idx + 1
    if atom == LOG:
        p1 = f"k{next_idx + 1}"
        return f"{a}*ln(t + {p1})", next_idx + 2
    if atom == EXP:
        p1 = f"k{next_idx + 1}"
        return f"{a}*exp({p1}*t)", next_idx + 2
    if atom == LOGISTIC:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}/(1 + exp(-{p1}*(t - {p2})))", next_idx + 3
    if atom == HILL:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}*t^{p1}/({p2}^{p1} + t^{p1})", next_idx + 3
    if atom == POW:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}*(t + {p1})^{p2}", next_idx + 3
    if atom == GAUSS:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}*exp(-0.5*((t - {p1})/{p2})^2)", next_idx + 3
    if atom == LOGNORM:
        p1, p2, p3 = f"k{next_idx + 1}", f"k{next_idx + 2}", f"k{next_idx + 3}"
        return f"{a}*exp(-0.5*((ln(t + {p1}) - {p2})/{p3})^2)", next_idx + 4
    if atom == GAMMA:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}*t^{p1}*exp(-{p2}*t)", next_idx + 3
    if atom == WAVE:
        p1, p2 = f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"{a}*sin({p1}*t + {p2})", next_idx + 3
    if atom == LOGWAVE:
        p1, p2, p3 = f"k{next_idx + 1}", f"k{next_idx + 2}", f"k{next_idx + 3}"
        return f"{a}*sin({p1}*ln(t + {p2}) + {p3})", next_idx + 4
    raise ValueError(f"Unknown atom token: {atom}")


def _format_env_factor(env: int, next_idx: int) -> tuple[str, int]:
    """Format an unscaled envelope factor using placeholders ``k{next_idx}..``."""
    if env == ENV_EXP:
        p1 = f"k{next_idx}"
        return f"exp(-{p1}*t)", next_idx + 1
    if env == ENV_POW:
        p1, p2 = f"k{next_idx}", f"k{next_idx + 1}"
        return f"(t + {p1})^(-{p2})", next_idx + 2
    if env == ENV_LOGISTIC:
        p1, p2 = f"k{next_idx}", f"k{next_idx + 1}"
        return f"1/(1 + exp(-{p1}*(t - {p2})))", next_idx + 2
    if env == ENV_GAUSS:
        p1, p2 = f"k{next_idx}", f"k{next_idx + 1}"
        return f"exp(-0.5*((t - {p1})/{p2})^2)", next_idx + 2
    raise ValueError(f"Unknown envelope token: {env}")


def _format_wave_factor(wave: int, next_idx: int) -> tuple[str, int]:
    """Format an unscaled oscillatory factor using placeholders ``k{next_idx}..``."""
    if wave == WAVE:
        p1, p2 = f"k{next_idx}", f"k{next_idx + 1}"
        return f"sin({p1}*t + {p2})", next_idx + 2
    if wave == LOGWAVE:
        p1, p2, p3 = f"k{next_idx}", f"k{next_idx + 1}", f"k{next_idx + 2}"
        return f"sin({p1}*ln(t + {p2}) + {p3})", next_idx + 3
    raise ValueError(f"Unknown wave token: {wave}")


def _build_tree_and_skeleton(body: tuple[int, ...]) -> tuple[str, str, int]:
    """Return ``(tree, skeleton, param_count)`` for a validated canonical body."""
    op = body[0]
    next_idx = 1  # k0 is always the root affine baseline shift
    terms: list[str] = []

    if op == OP_ATOM:
        a1 = body[1]
        tree = _ATOM_SHORT_NAME[a1]
        term, next_idx = _format_atom_term(a1, next_idx)
        terms.append(term)
    elif op in (OP_ADD2, OP_ADD3):
        atoms = body[1:]
        tree = " + ".join(_ATOM_SHORT_NAME[a] for a in atoms)
        for atom in atoms:
            term, next_idx = _format_atom_term(atom, next_idx)
            terms.append(term)
    elif op == OP_MUL_OSC:
        env, wave = body[1], body[2]
        tree = f"{_ENV_SHORT_NAME[env]} × {_ATOM_SHORT_NAME[wave]}"
        amp = f"k{next_idx}"
        next_idx += 1
        env_str, next_idx = _format_env_factor(env, next_idx)
        wave_str, next_idx = _format_wave_factor(wave, next_idx)
        if env == ENV_LOGISTIC:
            terms.append(f"{amp}*({env_str})*{wave_str}")
        else:
            terms.append(f"{amp}*{env_str}*{wave_str}")
    elif op == OP_ADD_OSC:
        base, env, wave = body[1], body[2], body[3]
        tree = f"{_ATOM_SHORT_NAME[base]} + {_ENV_SHORT_NAME[env]} × {_ATOM_SHORT_NAME[wave]}"
        base_term, next_idx = _format_atom_term(base, next_idx)
        terms.append(base_term)
        amp = f"k{next_idx}"
        next_idx += 1
        env_str, next_idx = _format_env_factor(env, next_idx)
        wave_str, next_idx = _format_wave_factor(wave, next_idx)
        if env == ENV_LOGISTIC:
            terms.append(f"{amp}*({env_str})*{wave_str}")
        else:
            terms.append(f"{amp}*{env_str}*{wave_str}")
    else:
        raise ValueError(f"Unsupported combinator: {op}")

    skeleton = "k0 + " + " + ".join(terms)
    return tree, skeleton, next_idx


_ODE_SKELETON_MAP: dict[tuple[int, ...], str] = {
    (OP_ATOM, LINE): "y' = k1",
    (OP_ATOM, LOG): "(t + k2)*y' = k1",
    (OP_ATOM, EXP): "y' = k1*(y - k0)",
    (OP_ATOM, LOGISTIC): "y' = k1*(y - k0)*(1 - (y - k0)/k2)",
    (OP_ATOM, HILL): "t*y' = k1*(y - k0)*(1 - (y - k0)/k2)",
    (OP_ATOM, POW): "(t + k2)*y' = k1*(y - k0)",
    (OP_ATOM, GAUSS): "y' = -k1*(t - k2)*(y - k0)",
    (OP_ATOM, LOGNORM): "(t + k3)*y' = -k1*(ln(t + k3) - k2)*(y - k0)",
    (OP_ATOM, GAMMA): "t*y' = (k1 - k2*t)*(y - k0)",
    (OP_ATOM, WAVE): "y'' + k1*(y - k0) = 0",
    (OP_ATOM, LOGWAVE): "(t + k2)^2*y'' + (t + k2)*y' + k1*(y - k0) = 0",
    (OP_ADD2, LINE, LOG): "(t + k2)*y'' + y' = k1",
    (OP_ADD2, LINE, EXP): "y'' + k1*y' = k2",
    (OP_ADD2, EXP, EXP): "y'' + k1*y' + k2*y = k3",
    (OP_ADD2, LINE, WAVE): "y'' + k1*y = k2*t + k3",
    (OP_ADD2, EXP, WAVE): "y''' + k1*y'' + k2*y' + k3*y = k4",
    (OP_ADD2, WAVE, WAVE): "y'''' + k1*y'' + k2*y = k3",
    (OP_ADD3, LINE, EXP, EXP): "y''' + k1*y'' + k2*y' = k3",
    (OP_ADD3, EXP, EXP, EXP): "y''' + k1*y'' + k2*y' + k3*y = k4",
    (OP_ADD3, LINE, EXP, WAVE): "y'''' + k1*y''' + k2*y'' + k3*y' = k4",
    (OP_ADD3, EXP, EXP, WAVE): "y'''' + k1*y''' + k2*y'' + k3*y' + k4*y = k5",
    (OP_ADD3, LINE, WAVE, WAVE): "y'''' + k1*y'' + k2*y = k3*t + k4",
    (OP_MUL_OSC, ENV_EXP, WAVE): "y'' + k1*y' + k2*y = k3",
    (OP_MUL_OSC, ENV_POW, LOGWAVE): "(t + k3)^2*y'' + k1*(t + k3)*y' + k2*(y - k0) = 0",
    (OP_ADD_OSC, LINE, ENV_EXP, WAVE): "y''' + k1*y'' + k2*y' = k3",
    (OP_ADD_OSC, EXP, ENV_EXP, WAVE): "y''' + k1*y'' + k2*y' + k3*y = k4",
}

# Exact weak-form annihilator key in lib/weak_form.py (None if no small linear annihilator).
_WEAK_FORM_FAMILY_MAP: dict[tuple[int, ...], str] = {
    (OP_ATOM, LINE): "line",
    (OP_ATOM, LOG): "log",
    (OP_ATOM, EXP): "exp",
    (OP_ATOM, LOGISTIC): "logistic",
    (OP_ATOM, HILL): "hill",
    (OP_ATOM, POW): "pow",
    (OP_ATOM, GAUSS): "gauss",
    (OP_ATOM, GAMMA): "gamma",
    (OP_ATOM, WAVE): "ode_2nd",
    (OP_ADD2, LINE, EXP): "exp+line",
    (OP_ADD2, EXP, EXP): "ode_2nd",
    (OP_ADD2, LINE, WAVE): "line+wave",
    (OP_ADD2, EXP, WAVE): "exp+wave",
    (OP_ADD2, WAVE, WAVE): "wave+wave",
    (OP_ADD3, LINE, EXP, EXP): "exp+wave",
    (OP_ADD3, EXP, EXP, EXP): "exp+wave",
    (OP_MUL_OSC, ENV_EXP, WAVE): "ode_2nd",
    (OP_ADD_OSC, LINE, ENV_EXP, WAVE): "exp+wave",
    (OP_ADD_OSC, EXP, ENV_EXP, WAVE): "exp+wave",
}

# Exact algebraic Prony / minimum-sample overrides where unshifted form lowers floor.
_MIN_DOTS_OVERRIDES: dict[tuple[int, ...], int] = {
    (OP_ADD2, EXP, EXP): 5,
}


def _classify_autonomy(body: tuple[int, ...]) -> str:
    op = body[0]
    if op == OP_ATOM:
        a = body[1]
        if a in (LINE, EXP, LOGISTIC):
            return "autonomous_1d"
        if a == WAVE:
            return "autonomous_2d"
        if a in _LOGT_AUTONOMOUS_ATOMS:
            return "chart_autonomous_logt"
        return "non_autonomous"

    if body in ((OP_ADD2, LINE, EXP), (OP_ADD2, EXP, EXP), (OP_MUL_OSC, ENV_EXP, WAVE)):
        return "autonomous_2d"

    if op in (OP_ADD2, OP_ADD3):
        atoms = body[1:]
        if all(a in _TIME_AUTONOMOUS_ATOMS for a in atoms):
            return "autonomous_higher"
        if all(a in (LOG, POW, LOGWAVE) for a in atoms):
            return "chart_autonomous_logt"
        return "non_autonomous"

    if op == OP_MUL_OSC:
        env, wave = body[1], body[2]
        if env in _TIME_AUTONOMOUS_ENVS and wave == WAVE:
            return "autonomous_higher"
        if env == ENV_POW and wave == LOGWAVE:
            return "chart_autonomous_logt"
        return "non_autonomous"

    if op == OP_ADD_OSC:
        base, env, wave = body[1], body[2], body[3]
        if base in _TIME_AUTONOMOUS_ATOMS and env in _TIME_AUTONOMOUS_ENVS and wave == WAVE:
            return "autonomous_higher"
        if base in (LOG, POW) and env == ENV_POW and wave == LOGWAVE:
            return "chart_autonomous_logt"
        return "non_autonomous"

    return "non_autonomous"


def _classify_asymptotics(body: tuple[int, ...]) -> str:
    op = body[0]
    if op == OP_ATOM:
        return _ATOM_ASYMPTOTIC[body[1]]
    if op == OP_MUL_OSC:
        return "oscillatory"
    if op == OP_ADD_OSC:
        return "mixed"
    if op in (OP_ADD2, OP_ADD3):
        classes = {_ATOM_ASYMPTOTIC[a] for a in body[1:]}
        if len(classes) == 1:
            return next(iter(classes))
        return "mixed"
    return "mixed"


@lru_cache(maxsize=512)
def _describe_canonical_ast(body: tuple[int, ...]) -> ASTSpec:
    tree, skeleton, param_count = _build_tree_and_skeleton(body)
    ode_skeleton = _ODE_SKELETON_MAP.get(body)
    autonomy = _classify_autonomy(body)
    asymptotic_class = _classify_asymptotics(body)
    must_be_monotone = body[0] == OP_ATOM and body[1] in MONOTONE_SINGLE_ATOMS
    min_dots = _MIN_DOTS_OVERRIDES.get(body, param_count + 1)
    weak_form_family = _WEAK_FORM_FAMILY_MAP.get(body)

    return ASTSpec(
        tokens=body,
        tree=tree,
        skeleton=skeleton,
        ode_skeleton=ode_skeleton,
        autonomy=autonomy,
        asymptotic_class=asymptotic_class,
        must_be_monotone=must_be_monotone,
        min_dots=min_dots,
        weak_form_family=weak_form_family,
        param_count=param_count,
    )


def describe_ast(tokens: Sequence[int]) -> ASTSpec:
    """Return full symbolic and structural ``ASTSpec`` for a ``G_norm`` sequence."""
    canonical = canonicalize_tokens(tokens)
    return _describe_canonical_ast(canonical)


def enumerate_all_valid_asts() -> list[tuple[int, ...]]:
    """Deterministically enumerate every valid canonical single-segment AST in ``G_norm``."""
    results: list[tuple[int, ...]] = []

    def _dfs(prefix: list[int]) -> None:
        mask = valid_next_mask(prefix)
        for tok in np.flatnonzero(mask):
            tok_int = int(tok)
            if tok_int == EOS:
                results.append(tuple(prefix[1:]))
            elif tok_int != PAD:
                prefix.append(tok_int)
                _dfs(prefix)
                prefix.pop()

    _dfs([BOS])
    return results


def operator_flags(tokens: Sequence[int]) -> np.ndarray:
    """Return binary ``float32`` vector of shape ``(N_OP_FLAGS,)`` of present tokens."""
    body = canonicalize_tokens(tokens)
    flags = np.zeros(N_OP_FLAGS, dtype=np.float32)
    for tok in body:
        idx = tok - OP_ATOM
        if 0 <= idx < N_OP_FLAGS:
            flags[idx] = 1.0
    return flags


def combine_regimes(
    regime_specs: list[ASTSpec],
    kink_taus: tuple[float, ...],
) -> dict[str, Any]:
    """Combine per-regime ``ASTSpec`` objects into a piecewise ``⧺`` representation."""
    if not regime_specs:
        raise ValueError("combine_regimes requires at least one regime ASTSpec")
    if len(kink_taus) != len(regime_specs) - 1:
        raise ValueError(
            f"Expected {len(regime_specs) - 1} kink_taus for {len(regime_specs)} regimes, "
            f"got {len(kink_taus)}"
        )

    taus = tuple(float(k) for k in kink_taus)
    if any(not (0.0 < k < 1.0) for k in taus) or any(
        taus[i] >= taus[i + 1] for i in range(len(taus) - 1)
    ):
        raise ValueError(f"kink_taus must be strictly increasing inside (0, 1): {taus!r}")

    if len(regime_specs) == 1:
        spec = regime_specs[0]
        return {
            "tree": spec.tree,
            "skeleton": spec.skeleton,
            "ode_skeleton": spec.ode_skeleton,
            "autonomy": spec.autonomy,
            "asymptotic_class": spec.asymptotic_class,
            "must_be_monotone": spec.must_be_monotone,
            "min_dots": spec.min_dots,
            "param_count": spec.param_count,
            "kink_taus": (),
            "intervals": ((0.0, 1.0),),
            "n_regimes": 1,
            "regimes": list(regime_specs),
            "is_switched": False,
        }

    boundaries = (0.0, *taus, 1.0)
    intervals = tuple((boundaries[i], boundaries[i + 1]) for i in range(len(regime_specs)))
    has_any_ode = any(spec.ode_skeleton is not None for spec in regime_specs)
    ode_combined = (
        " ⧺ ".join(
            spec.ode_skeleton if spec.ode_skeleton is not None else "none"
            for spec in regime_specs
        )
        if has_any_ode
        else None
    )

    return {
        "tree": " ⧺ ".join(spec.tree for spec in regime_specs),
        "skeleton": " ⧺ ".join(spec.skeleton for spec in regime_specs),
        "ode_skeleton": ode_combined,
        "autonomy": "switched",
        "asymptotic_class": regime_specs[-1].asymptotic_class,
        "must_be_monotone": False,
        "min_dots": sum(spec.min_dots for spec in regime_specs) + len(taus),
        "param_count": sum(spec.param_count for spec in regime_specs) + len(taus),
        "kink_taus": taus,
        "intervals": intervals,
        "n_regimes": len(regime_specs),
        "regimes": list(regime_specs),
        "is_switched": True,
    }

# ==========================================================================
# Bundled verbatim from src/model/helium/gpu_object.py
# ==========================================================================

MESH_M: int = 128
N_CHUNKS: int = 32
LOGSIG_DIM_D3: int = 14
LAM_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

_RIDGE: float = 1e-9
_ORIGIN_WEIGHT: float = 1e4
_PILOT_LAM_CAP: float = 1e-4
_ZERO_TAIL_TENSION: float = 50.0
_MAX_TENSION_ITERS: int = 6
_CI_Z: float = 1.96

Signature3 = tuple[torch.Tensor, torch.Tensor, torch.Tensor]



def _build_lyndon_basis_d3() -> tuple[torch.Tensor, torch.Tensor]:
    """Construct the exact ``27 x 8`` depth-3 Lyndon Hall-bracket basis and its left-inverse."""
    e = torch.eye(3, dtype=torch.float64)

    def br11(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a[:, None] * b[None, :] - b[:, None] * a[None, :]

    def br12(a: torch.Tensor, bc: torch.Tensor) -> torch.Tensor:
        return a[:, None, None] * bc[None, :, :] - bc[:, :, None] * a[None, None, :]

    def br21(ab: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return ab[:, :, None] * c[None, None, :] - c[:, None, None] * ab[None, :, :]

    basis_tensors = (
        br12(e[0], br11(e[0], e[1])),  # 001 -> [0, [0, 1]]
        br12(e[0], br11(e[0], e[2])),  # 002 -> [0, [0, 2]]
        br21(br11(e[0], e[1]), e[1]),  # 011 -> [[0, 1], 1]
        br12(e[0], br11(e[1], e[2])),  # 012 -> [0, [1, 2]]
        br21(br11(e[0], e[2]), e[1]),  # 021 -> [[0, 2], 1]
        br21(br11(e[0], e[2]), e[2]),  # 022 -> [[0, 2], 2]
        br12(e[1], br11(e[1], e[2])),  # 112 -> [1, [1, 2]]
        br21(br11(e[1], e[2]), e[2]),  # 122 -> [[1, 2], 2]
    )
    b_lyn = torch.stack([t.reshape(-1) for t in basis_tensors], dim=1).to(dtype=torch.float64)
    p_lyn = torch.linalg.pinv(b_lyn)
    return b_lyn, p_lyn


B_LYN, P_LYN = _build_lyndon_basis_d3()
_P_LYN_T_CPU: torch.Tensor = P_LYN.T.contiguous()


@lru_cache(maxsize=16)
def _get_p_lyn_t(device: torch.device) -> torch.Tensor:
    """Return cached ``27 x 8`` transposed Lyndon pseudoinverse on ``device`` in ``float64``."""
    return _P_LYN_T_CPU.to(device=device, dtype=torch.float64)


@dataclass(frozen=True)
class _MeshOperators:
    """Immutable precomputed mesh tensors for a given ``(m, device)``."""

    grid: torch.Tensor
    mids: torch.Tensor
    eye_m: torch.Tensor
    q0: torch.Tensor
    idx0: torch.Tensor


@lru_cache(maxsize=32)
def _get_mesh_operators(m: int, device: torch.device) -> _MeshOperators:
    """Precompute and cache read-only ``float64`` mesh operators on ``device``."""
    grid = torch.linspace(0.0, 1.0, m, dtype=torch.float64, device=device)
    mids = 0.5 * (grid[:-1] + grid[1:])
    eye_m = torch.eye(m, dtype=torch.float64, device=device)
    idx0 = torch.arange(m, dtype=torch.int64, device=device)

    h = 1.0 / (m - 1)
    h_mat = torch.zeros((m - 2, m), dtype=torch.float64, device=device)
    idx2 = idx0[:-2]
    h_mat[idx2, idx2] = 1.0
    h_mat[idx2, idx2 + 1] = -2.0
    h_mat[idx2, idx2 + 2] = 1.0
    q0 = (1.0 / (h**3)) * (h_mat.T @ h_mat)
    return _MeshOperators(grid=grid, mids=mids, eye_m=eye_m, q0=q0, idx0=idx0)


@dataclass(frozen=True)
class _ChunkPlan:
    """Static gather indices and validity mask for vectorized chunked Chen reductions."""

    step_idx_safe: torch.Tensor
    step_valid: torch.Tensor
    max_steps: int


@lru_cache(maxsize=64)
def _get_chunk_plan(t_len: int, n_chunks: int, device: torch.device) -> _ChunkPlan:
    """Build cached chunk step-gather plan matching ``lib.logsig.chunked_logsig_d3`` edges."""
    edges = torch.round(
        torch.linspace(0.0, float(max(t_len - 1, 0)), n_chunks + 1, dtype=torch.float64)
    ).to(dtype=torch.int64, device=device)
    counts = edges[1:] - edges[:-1]
    max_steps = int(counts.max().item()) if counts.numel() > 0 else 0
    if max_steps <= 0:
        empty_idx = torch.zeros((n_chunks, 0), dtype=torch.int64, device=device)
        empty_valid = torch.zeros((n_chunks, 0), dtype=torch.float64, device=device)
        return _ChunkPlan(step_idx_safe=empty_idx, step_valid=empty_valid, max_steps=0)

    offsets = torch.arange(max_steps, dtype=torch.int64, device=device)
    step_idx = edges[:-1, None] + offsets[None, :]
    step_valid = (offsets[None, :] < counts[:, None]).to(dtype=torch.float64)
    step_idx_safe = step_idx.clamp(0, max(t_len - 2, 0))
    return _ChunkPlan(step_idx_safe=step_idx_safe, step_valid=step_valid, max_steps=max_steps)


def _hat_basis_matrix_batch(
    tau: torch.Tensor,
    mask: torch.Tensor,
    m: int,
) -> torch.Tensor:
    """Build batched ``(B, N, M)`` hat-basis interpolation matrices on ``linspace(0, 1, M)``."""
    bsz, n_max = tau.shape
    h = 1.0 / (m - 1)
    pos = (tau / h).clamp(0.0, float(m - 1))
    j = torch.floor(pos).to(dtype=torch.int64).clamp_max(m - 2)
    frac = pos - j.to(dtype=tau.dtype)

    mask_f = mask.to(dtype=tau.dtype)
    w_left = (1.0 - frac) * mask_f
    w_right = frac * mask_f

    psi = tau.new_zeros((bsz, n_max, m))
    psi.scatter_(2, j.unsqueeze(-1), w_left.unsqueeze(-1))
    psi.scatter_(2, (j + 1).unsqueeze(-1), w_right.unsqueeze(-1))
    return psi


def _adaptive_q_unit_batch(
    alpha: torch.Tensor,
    h: float,
    idx0: torch.Tensor,
) -> torch.Tensor:
    """Build batched ``(B, M, M)`` adaptive roughness matrix ``(1/h^3) H^T diag(alpha^2) H``."""
    bsz, k = alpha.shape
    m = k + 2
    scale = 1.0 / (h**3)
    w = alpha * alpha

    diag0 = w.new_zeros((bsz, m))
    diag0[:, :k] += w
    diag0[:, 1 : k + 1] += 4.0 * w
    diag0[:, 2:] += w
    diag0.mul_(scale)

    diag1 = w.new_zeros((bsz, m - 1))
    diag1[:, :k] -= 2.0 * w
    diag1[:, 1:] -= 2.0 * w
    diag1.mul_(scale)

    diag2 = w * scale

    q_unit = w.new_zeros((bsz, m, m))
    idx1 = idx0[:-1]
    idx2 = idx0[:-2]
    q_unit[:, idx0, idx0] = diag0
    q_unit[:, idx1, idx1 + 1] = diag1
    q_unit[:, idx1 + 1, idx1] = diag1
    q_unit[:, idx2, idx2 + 2] = diag2
    q_unit[:, idx2 + 2, idx2] = diag2
    return q_unit


def _tension_matrix_batch(
    ten: torch.Tensor,
    h: float,
    idx0: torch.Tensor,
) -> torch.Tensor:
    """Build batched ``(B, M, M)`` tension matrix ``(1/h) D1^T diag(ten) D1``."""
    bsz, km1 = ten.shape
    m = km1 + 1
    u = ten * (1.0 / h)

    diag0 = u.new_zeros((bsz, m))
    diag0[:, :-1] += u
    diag0[:, 1:] += u

    t_mat = u.new_zeros((bsz, m, m))
    idx1 = idx0[:-1]
    t_mat[:, idx0, idx0] = diag0
    t_mat[:, idx1, idx1 + 1] = -u
    t_mat[:, idx1 + 1, idx1] = -u
    return t_mat


def _percentile_sorted(sorted_vals: torch.Tensor, q: float) -> torch.Tensor:
    """Exact NumPy-compatible linear-interpolation quantile along ``dim=-1`` of sorted values."""
    k = sorted_vals.shape[-1]
    pos = q * (k - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    if lo == hi:
        return sorted_vals[:, lo]
    return sorted_vals[:, lo] * (1.0 - frac) + sorted_vals[:, hi] * frac


def _safe_cholesky_batch(mat: torch.Tensor, eye_m: torch.Tensor) -> torch.Tensor:
    """Batched lower Cholesky factorization with per-element minimal jitter escalation."""
    chol, info = torch.linalg.cholesky_ex(mat, upper=False)
    failed = info != 0
    if not bool(failed.any()):
        return chol

    orig_shape = mat.shape
    m = orig_shape[-1]
    mat_flat = mat.reshape(-1, m, m)
    chol_flat = chol.reshape(-1, m, m)
    failed_flat = failed.reshape(-1).clone()

    for jitter in (1e-8, 1e-6, 1e-4):
        idx = torch.nonzero(failed_flat, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            break
        sub_mat = mat_flat.index_select(0, idx) + jitter * eye_m
        sub_chol, sub_info = torch.linalg.cholesky_ex(sub_mat, upper=False)
        succeeded = sub_info == 0
        if bool(succeeded.any()):
            ok_idx = idx[succeeded]
            chol_flat.index_copy_(0, ok_idx, sub_chol[succeeded])
            failed_flat.index_fill_(0, ok_idx, False)

    if bool(failed_flat.any()):
        raise torch.linalg.LinAlgError("Precision matrix failed batched Cholesky factorization.")
    return chol_flat.reshape(orig_shape)


def _select_reml_batch(
    psi: torch.Tensor,
    w: torch.Tensor,
    yn: torch.Tensor,
    w_mat: torch.Tensor,
    rhs_col: torch.Tensor,
    q_unit: torch.Tensor,
    df: torch.Tensor,
    eye_m: torch.Tensor,
    *,
    return_chol: bool,
    capture_pilot: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Batched REML selection over ``LAM_GRID`` minimizing exact restricted negative log-likelihood.

    Returns ``(best_lam [B], best_f [B, M], best_l [B, M, M] | None, f_pilot [B, M] | None)``.
    """
    bsz, m, _ = w_mat.shape
    device = w_mat.device
    q_is_shared = q_unit.ndim == 2
    ridge_eye = _RIDGE * eye_m

    best_reml = torch.full((bsz,), float("inf"), dtype=torch.float64, device=device)
    best_lam = torch.full((bsz,), LAM_GRID[0], dtype=torch.float64, device=device)
    best_f = torch.zeros((bsz, m), dtype=torch.float64, device=device)
    best_l = (
        eye_m.unsqueeze(0).expand(bsz, m, m).clone()
        if return_chol
        else None
    )
    f_pilot: torch.Tensor | None = None

    for lam in LAM_GRID:
        a_mat = w_mat + lam * q_unit + ridge_eye
        chol_l = _safe_cholesky_batch(a_mat, eye_m)
        f = torch.cholesky_solve(rhs_col, chol_l, upper=False).squeeze(-1)
        if capture_pilot and lam == _PILOT_LAM_CAP:
            f_pilot = f

        diag_l = torch.diagonal(chol_l, dim1=-2, dim2=-1)
        logdet = 2.0 * torch.log(diag_l).sum(dim=-1)
        res = torch.bmm(psi, f.unsqueeze(-1)).squeeze(-1) - yn
        rss_w = (w * (res * res)).sum(dim=-1)
        if q_is_shared:
            qf = f @ q_unit
        else:
            qf = torch.bmm(q_unit, f.unsqueeze(-1)).squeeze(-1)
        pen = lam * (f * qf).sum(dim=-1)
        s2 = ((rss_w + pen) / df).clamp_min(1e-12)
        reml = df * torch.log(s2) + logdet - (m - 2) * math.log(lam)

        improved = reml < best_reml
        best_reml = torch.where(improved, reml, best_reml)
        best_lam = torch.where(improved, best_lam.new_full((bsz,), lam), best_lam)
        best_f = torch.where(improved.unsqueeze(-1), f, best_f)
        if best_l is not None:
            best_l = torch.where(improved[:, None, None], chol_l, best_l)

    return best_lam, best_f, best_l, f_pilot


def _build_object_batch_f64(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    m: int = MESH_M,
) -> dict[str, torch.Tensor]:
    """Internal ``float64`` batched 3-pass Analog Object and Valley of Uncertainty builder."""
    if m < 8:
        raise ValueError(f"Mesh size m must be >= 8, got {m}.")
    if t.ndim != 2 or y.shape != t.shape or mask.shape != t.shape:
        raise ValueError(
            f"Expected t, y, mask of identical 2D shape [B, N], got "
            f"{tuple(t.shape)}, {tuple(y.shape)}, {tuple(mask.shape)}."
        )
    bsz, n_max = t.shape
    if origin_anchored.ndim != 1 or origin_anchored.shape[0] != bsz:
        raise ValueError(
            f"Expected origin_anchored of shape [{bsz}], got {tuple(origin_anchored.shape)}."
        )

    device = t.device
    ops = _get_mesh_operators(m, device)
    grid = ops.grid
    mids = ops.mids
    eye_m = ops.eye_m
    q0 = ops.q0
    idx0 = ops.idx0

    if bsz == 0:
        return {
            "grid": grid,
            "f": torch.empty((0, m), dtype=torch.float64, device=device),
            "sigma": torch.empty((0, m), dtype=torch.float64, device=device),
            "lower": torch.empty((0, m), dtype=torch.float64, device=device),
            "upper": torch.empty((0, m), dtype=torch.float64, device=device),
            "noise_est": torch.empty((0,), dtype=torch.float64, device=device),
            "lam": torch.empty((0,), dtype=torch.float64, device=device),
            "sigma_w2": torch.empty((0,), dtype=torch.float64, device=device),
            "alpha": torch.empty((0, m - 2), dtype=torch.float64, device=device),
            "tension": torch.empty((0, m - 1), dtype=torch.float64, device=device),
            "min_before_clip": torch.empty((0,), dtype=torch.float64, device=device),
            "dof_eff": torch.empty((0,), dtype=torch.float64, device=device),
            "t_max": torch.empty((0,), dtype=torch.float64, device=device),
            "y_max": torch.empty((0,), dtype=torch.float64, device=device),
        }
    if n_max == 0:
        raise ValueError("Input sequence dimension N_max must be >= 1 for non-empty batches.")

    h = 1.0 / (m - 1)
    mask_b = mask.to(device=device, dtype=torch.bool)
    origin_b = origin_anchored.to(device=device, dtype=torch.bool)

    # Moving-frame normalization Phi (sanitizing padded entries before scaling).
    t_clean = t.to(device=device, dtype=torch.float64).masked_fill(~mask_b, 0.0)
    y_clean = y.to(device=device, dtype=torch.float64).masked_fill(~mask_b, 0.0)
    t_max = t_clean.amax(dim=1, keepdim=True).clamp_min(1e-12)
    y_max = y_clean.amax(dim=1, keepdim=True).clamp_min(1e-12)
    tau = (t_clean / t_max).clamp(0.0, 1.0)
    yn = (y_clean / y_max).clamp(0.0, 1.0)

    # Linear hat-basis interpolation matrix Psi [B, N_max, M] and observation precision.
    psi = _hat_basis_matrix_batch(tau, mask_b, m)
    w = mask_b.to(dtype=torch.float64)
    w[:, 0] = torch.where(
        origin_b & mask_b[:, 0],
        w.new_full((bsz,), _ORIGIN_WEIGHT),
        w[:, 0],
    )
    w_psi = psi * w.unsqueeze(-1)
    w_mat = torch.bmm(w_psi.transpose(1, 2), psi)
    rhs_col = torch.bmm(psi.transpose(1, 2), (w * yn).unsqueeze(-1))

    n_eff = mask_b.sum(dim=1).to(dtype=torch.float64)
    df = (n_eff - 2.0).clamp_min(1.0)

    # ------------------------------------------------------------------
    # Pass 1: Global stationary REML smoothing spline
    # ------------------------------------------------------------------
    lam1, f1_pass, _, f_pilot = _select_reml_batch(
        psi,
        w,
        yn,
        w_mat,
        rhs_col,
        q0,
        df,
        eye_m,
        return_chol=False,
        capture_pilot=True,
    )

    # ------------------------------------------------------------------
    # Pass 2: Spatially adaptive roughness (Yue et al. 2014) + REML
    # ------------------------------------------------------------------
    if f_pilot is None:
        f_ref = f1_pass
    else:
        f_ref = torch.where((lam1 <= _PILOT_LAM_CAP).unsqueeze(-1), f1_pass, f_pilot)

    c = (f_ref[:, :-2] - 2.0 * f_ref[:, 1:-1] + f_ref[:, 2:]).abs() / (h**2)
    c_sorted = torch.sort(c, dim=1).values
    c_med = _percentile_sorted(c_sorted, 0.5)
    c_q75 = _percentile_sorted(c_sorted, 0.75)
    c_scale = torch.maximum(c_med, c_q75 * 0.25).clamp_min(1e-3)

    alpha = torch.rsqrt(1.0 + (c / c_scale.unsqueeze(-1)) ** 2)
    geo_mean = torch.exp(torch.log(alpha.clamp_min(1e-12)).mean(dim=1, keepdim=True))
    alpha = alpha / geo_mean

    q_unit = _adaptive_q_unit_batch(alpha, h, idx0)
    lam_star, f_adapt, chol_adapt, _ = _select_reml_batch(
        psi,
        w,
        yn,
        w_mat,
        rhs_col,
        q_unit,
        df,
        eye_m,
        return_chol=True,
        capture_pilot=False,
    )
    assert chol_adapt is not None
    q_adapt = lam_star[:, None, None] * q_unit

    # Effective degrees of freedom and robust noise scale on measured dots.
    v_mat = torch.linalg.solve_triangular(chol_adapt, psi.transpose(1, 2), upper=False)
    s_diag = w * (v_mat * v_mat).sum(dim=1)
    meas_mask = mask_b.clone()
    meas_mask[:, 0] = mask_b[:, 0] & (~origin_b)
    meas_f = meas_mask.to(dtype=torch.float64)

    res_adapt = torch.bmm(psi, f_adapt.unsqueeze(-1)).squeeze(-1) - yn
    n_meas = meas_f.sum(dim=1)
    dof_meas = (meas_f * s_diag).sum(dim=1)
    dof_eff = s_diag.sum(dim=1)
    rss_meas = (meas_f * (res_adapt * res_adapt)).sum(dim=1)
    sigma_eps = torch.sqrt((rss_meas / (n_meas - dof_meas).clamp_min(1.0)).clamp_min(1e-10))

    # ------------------------------------------------------------------
    # Pass 3: Positivity & anti-ringing dimensionless local tension
    # ------------------------------------------------------------------
    ten = torch.zeros((bsz, m - 1), dtype=torch.float64, device=device)
    bar = torch.zeros((bsz, m), dtype=torch.float64, device=device)

    # Clamp flat zero/LOD intervals so Gibbs ringing never lifts or dips flat zero tails.
    if n_max >= 2:
        pair_valid = mask_b[:, :-1] & mask_b[:, 1:]
        zero_pair = pair_valid & (yn[:, :-1] == 0.0) & (yn[:, 1:] == 0.0)
        in_zero_interval = (
            zero_pair[:, :, None]
            & (mids[None, None, :] >= tau[:, :-1, None] - 1e-12)
            & (mids[None, None, :] <= tau[:, 1:, None] + 1e-12)
        )
        ten = ten.masked_fill(in_zero_interval.any(dim=1), _ZERO_TAIL_TENSION)

    base_pos = w_mat + q_adapt + _RIDGE * eye_m
    f = f_adapt.clone()
    active = torch.ones(bsz, dtype=torch.bool, device=device)

    for it in range(_MAX_TENSION_ITERS):
        if it == 0:
            # Curves with ten == 0 and bar == 0 already have exact solution f_adapt.
            need_solve = (ten > 0.0).any(dim=-1)
            idx = torch.nonzero(need_solve, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                sub_ten = ten.index_select(0, idx)
                sub_a = base_pos.index_select(0, idx) + _tension_matrix_batch(sub_ten, h, idx0)
                sub_chol = _safe_cholesky_batch(sub_a, eye_m)
                sub_f = torch.cholesky_solve(
                    rhs_col.index_select(0, idx), sub_chol, upper=False
                ).squeeze(-1)
                f.index_copy_(0, idx, sub_f)
            active = f.amin(dim=-1) < -1e-9
        else:
            idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                break
            sub_ten = ten.index_select(0, idx)
            sub_bar = bar.index_select(0, idx)
            sub_a = base_pos.index_select(0, idx) + _tension_matrix_batch(sub_ten, h, idx0)
            sub_a.diagonal(dim1=-2, dim2=-1).add_(sub_bar)
            sub_chol = _safe_cholesky_batch(sub_a, eye_m)
            sub_f = torch.cholesky_solve(
                rhs_col.index_select(0, idx), sub_chol, upper=False
            ).squeeze(-1)
            f.index_copy_(0, idx, sub_f)
            active.index_copy_(0, idx, sub_f.amin(dim=-1) < -1e-9)

        if not bool(active.any()):
            break

        neg = (f < 0.0) & active.unsqueeze(-1)
        touch = neg[:, :-1] | neg[:, 1:]
        ten_next = torch.where(ten == 0.0, ten.new_full((1,), 1.0), ten * 4.0)
        ten = torch.where(touch, ten_next, ten)
        bar = bar + neg.to(dtype=torch.float64) * (10.0 * (2.0**it))

    min_before_clip = f.amin(dim=-1)
    f = f.clamp_min(0.0)

    # ------------------------------------------------------------------
    # Bayesian posterior std with honest IBM gap variance
    # ------------------------------------------------------------------
    qf_final = torch.bmm(q_unit, f.unsqueeze(-1)).squeeze(-1)
    j_adapt = (f * qf_final).sum(dim=-1)
    sigma_eps2 = sigma_eps * sigma_eps
    # Continuous Wahba IBM prior scale: J(f) ~ sigma_w^2 * chi^2_{n - 2} (mesh-independent).
    sigma_w2 = torch.maximum(sigma_eps2 / lam_star, j_adapt / df).clamp_min(1e-4)
    inv_sig_e2 = 1.0 / sigma_eps2.clamp_min(1e-8)

    w_bayes = w.clone()
    origin_cap = torch.minimum(w_bayes[:, 0], 1e11 / inv_sig_e2)
    w_bayes[:, 0] = torch.where(origin_b & mask_b[:, 0], origin_cap, w_bayes[:, 0])
    w_mat_bayes = torch.bmm((psi * w_bayes.unsqueeze(-1)).transpose(1, 2), psi)

    t_mat_final = _tension_matrix_batch(ten, h, idx0)
    inv_sig_w2 = 1.0 / sigma_w2
    a_bayes = (
        inv_sig_e2[:, None, None] * w_mat_bayes
        + inv_sig_w2[:, None, None] * (q_unit + t_mat_final)
        + _RIDGE * eye_m
    )
    chol_b = _safe_cholesky_batch(a_bayes, eye_m)
    l_inv = torch.linalg.solve_triangular(chol_b, eye_m.expand(bsz, m, m), upper=False)
    sigma_post = torch.sqrt((l_inv * l_inv).sum(dim=-2).clamp_min(0.0))

    lower = (f - _CI_Z * sigma_post).clamp_min(0.0)
    upper = f + _CI_Z * sigma_post

    return {
        "grid": grid,
        "f": f,
        "sigma": sigma_post,
        "lower": lower,
        "upper": upper,
        "noise_est": sigma_eps,
        "lam": lam_star,
        "sigma_w2": sigma_w2,
        "alpha": alpha,
        "tension": ten,
        "min_before_clip": min_before_clip,
        "dof_eff": dof_eff,
        "t_max": t_max.squeeze(-1),
        "y_max": y_max.squeeze(-1),
    }


@torch.no_grad()
def build_object_batch(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    m: int = MESH_M,
) -> dict[str, torch.Tensor]:
    """Construct batched continuous non-negative Analog Objects and Uncertainty Valleys.

    Parameters
    ----------
    t:
        Timestamps tensor of shape ``[B, N_max]`` (padded positions arbitrary when ``~mask``).
    y:
        Non-negative observations tensor of shape ``[B, N_max]``.
    mask:
        Boolean validity mask of shape ``[B, N_max]`` (``True`` for valid effective dots).
    origin_anchored:
        Boolean tensor of shape ``[B]`` (``True`` iff dot 0 is the pinned ``(0, 0)`` anchor).
    m:
        Uniform mesh resolution on ``[0, 1]`` (default ``MESH_M = 128``).

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary of ``float32`` tensors on ``t.device`` containing ``grid``, ``f``,
        ``sigma``, ``lower``, ``upper``, ``noise_est``, ``lam``, ``sigma_w2``,
        ``alpha``, ``tension``, ``min_before_clip``, ``dof_eff``, ``t_max``, ``y_max``.
    """
    out_f64 = _build_object_batch_f64(t, y, mask, origin_anchored, m=m)
    return {k: v.to(dtype=torch.float32) for k, v in out_f64.items()}


def step_signature_d3_batch(dx: torch.Tensor) -> Signature3:
    """Exact depth-3 signature ``exp(dx)`` for step increments ``dx`` of shape ``(..., 3)``."""
    arr = dx.to(dtype=torch.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected dx with last dimension 3, got shape {tuple(arr.shape)}.")
    s1 = arr
    s2 = 0.5 * (arr[..., :, None] * arr[..., None, :])
    s3 = (1.0 / 6.0) * (
        arr[..., :, None, None] * arr[..., None, :, None] * arr[..., None, None, :]
    )
    return s1, s2, s3


def chen_combine_d3_batch(a: Signature3, b: Signature3) -> Signature3:
    """Exact Chen tensor product ``A (x) B`` truncated at depth 3 in ``T_3(R^3)``."""
    a1, a2, a3 = a
    b1, b2, b3 = b
    c1 = a1 + b1
    c2 = a2 + a1[..., :, None] * b1[..., None, :] + b2
    c3 = (
        a3
        + a2[..., :, :, None] * b1[..., None, None, :]
        + a1[..., :, None, None] * b2[..., None, :, :]
        + b3
    )
    return c1, c2, c3


def _reduce_signatures_d3_batch(
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
) -> Signature3:
    """Associative binary-tree Chen reduction over the step axis preceding grade dimensions."""
    k = s1.shape[-2]
    while k > 1:
        half = k // 2
        even_end = 2 * half
        even = (
            s1[..., :even_end:2, :],
            s2[..., :even_end:2, :, :],
            s3[..., :even_end:2, :, :, :],
        )
        odd = (
            s1[..., 1:even_end:2, :],
            s2[..., 1:even_end:2, :, :],
            s3[..., 1:even_end:2, :, :, :],
        )
        c1, c2, c3 = chen_combine_d3_batch(even, odd)
        if k % 2 == 1:
            s1 = torch.cat((c1, s1[..., -1:, :]), dim=-2)
            s2 = torch.cat((c2, s2[..., -1:, :, :]), dim=-3)
            s3 = torch.cat((c3, s3[..., -1:, :, :, :]), dim=-4)
        else:
            s1, s2, s3 = c1, c2, c3
        k = s1.shape[-2]
    return s1[..., 0, :], s2[..., 0, :, :], s3[..., 0, :, :, :]


def signature_to_logsig_d3_batch(
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
) -> torch.Tensor:
    """Project batched depth-3 signatures ``(s1, s2, s3)`` to exact 14D Lyndon log-signatures."""
    a1 = s1.to(dtype=torch.float64)
    a2 = s2.to(dtype=torch.float64)
    a3 = s3.to(dtype=torch.float64)

    l1 = a1
    a1_outer = a1[..., :, None] * a1[..., None, :]
    l2 = a2 - 0.5 * a1_outer
    l2_coords = torch.stack(
        (
            0.5 * (l2[..., 0, 1] - l2[..., 1, 0]),
            0.5 * (l2[..., 0, 2] - l2[..., 2, 0]),
            0.5 * (l2[..., 1, 2] - l2[..., 2, 1]),
        ),
        dim=-1,
    )

    s1_s2 = a1[..., :, None, None] * a2[..., None, :, :]
    s2_s1 = a2[..., :, :, None] * a1[..., None, None, :]
    s1_cubed = a1_outer[..., :, :, None] * a1[..., None, None, :]
    l3 = a3 - 0.5 * (s1_s2 + s2_s1) + (1.0 / 3.0) * s1_cubed

    l3_flat = l3.reshape(*a1.shape[:-1], 27)
    p_lyn_t = _get_p_lyn_t(a1.device)
    l3_coords = l3_flat @ p_lyn_t

    return torch.cat((l1, l2_coords, l3_coords), dim=-1)


def chunked_logsig_d3_batch(
    X: torch.Tensor,
    n_chunks: int = N_CHUNKS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact batched chunked and global depth-3 Lyndon log-signatures for ``X [B, M, 3]``.

    Parameters
    ----------
    X:
        Batch of 3-channel paths of shape ``[B, M, 3]`` (typically ``[grid, f*, sigma]``).
    n_chunks:
        Number of contiguous chunks partitioning the elementary path increments (default ``32``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(chunk_logsig [B, n_chunks, 14], global_logsig [B, 14])`` in ``float32`` on ``X.device``.
    """
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError(f"Expected path batch X of shape [B, M, 3], got {tuple(X.shape)}.")
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}.")

    bsz, t_len, _ = X.shape
    device = X.device
    if bsz == 0 or t_len <= 1:
        return (
            torch.zeros((bsz, n_chunks, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
            torch.zeros((bsz, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
        )

    pts = X.to(dtype=torch.float64)
    dx = pts[:, 1:, :] - pts[:, :-1, :]  # [B, T - 1, 3]

    plan = _get_chunk_plan(t_len, n_chunks, device)
    if plan.max_steps == 0:
        return (
            torch.zeros((bsz, n_chunks, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
            torch.zeros((bsz, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
        )

    # Gather elementary increments per chunk and zero-pad shorter chunks with the Chen identity.
    chunk_dx = dx[:, plan.step_idx_safe, :] * plan.step_valid[None, :, :, None]
    s1, s2, s3 = step_signature_d3_batch(chunk_dx)
    c_s1, c_s2, c_s3 = _reduce_signatures_d3_batch(s1, s2, s3)

    chunk_logsig = signature_to_logsig_d3_batch(c_s1, c_s2, c_s3)
    g1, g2, g3 = _reduce_signatures_d3_batch(c_s1, c_s2, c_s3)
    global_logsig = signature_to_logsig_d3_batch(g1, g2, g3)

    return chunk_logsig.to(dtype=torch.float32), global_logsig.to(dtype=torch.float32)


@torch.no_grad()
def featurize_batch(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    *,
    m: int = MESH_M,
    n_chunks: int = N_CHUNKS,
) -> dict[str, torch.Tensor]:
    """End-to-end batched Analog Object construction and depth-3 log-signature featurization.

    Parameters
    ----------
    t:
        Timestamps tensor of shape ``[B, N_max]``.
    y:
        Non-negative observations tensor of shape ``[B, N_max]``.
    mask:
        Boolean validity mask of shape ``[B, N_max]``.
    origin_anchored:
        Boolean tensor of shape ``[B]`` indicating whether dot 0 is the pinned ``(0, 0)`` anchor.
    m:
        Uniform mesh resolution on ``[0, 1]`` (default ``128``).
    n_chunks:
        Number of contiguous log-signature chunks (default ``32``).

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary of ``float32`` tensors on ``t.device``:
        ``f [B, M]``, ``sigma [B, M]``, ``lower [B, M]``, ``upper [B, M]``,
        ``noise_est [B]``, ``chunk_logsig [B, n_chunks, 14]``,
        ``global_logsig [B, 14]``, and ``boundary_feats [B, 4]``
        (``[origin_anchored, f[:, 0], f[:, -1], noise_est]``).
    """
    obj = _build_object_batch_f64(t, y, mask, origin_anchored, m=m)
    bsz = obj["f"].shape[0]
    grid_b = obj["grid"].unsqueeze(0).expand(bsz, m)
    path_f64 = torch.stack((grid_b, obj["f"], obj["sigma"]), dim=-1)
    chunk_logsig, global_logsig = chunked_logsig_d3_batch(path_f64, n_chunks=n_chunks)

    f_f32 = obj["f"].to(dtype=torch.float32)
    sigma_f32 = obj["sigma"].to(dtype=torch.float32)
    lower_f32 = obj["lower"].to(dtype=torch.float32)
    upper_f32 = obj["upper"].to(dtype=torch.float32)
    noise_est_f32 = obj["noise_est"].to(dtype=torch.float32)
    origin_f32 = origin_anchored.to(device=t.device, dtype=torch.float32)
    boundary_feats = torch.stack(
        (origin_f32, f_f32[:, 0], f_f32[:, -1], noise_est_f32),
        dim=-1,
    )

    return {
        "f": f_f32,
        "sigma": sigma_f32,
        "lower": lower_f32,
        "upper": upper_f32,
        "noise_est": noise_est_f32,
        "chunk_logsig": chunk_logsig,
        "global_logsig": global_logsig,
        "boundary_feats": boundary_feats,
    }

# ==========================================================================
# Bundled verbatim from src/model/helium/gpu_synth.py
# ==========================================================================

MIN_POINTS: int = 5
MAX_POINTS: int = 50
DENSE_GRID_N: int = 256
MIN_TIME_DIFF: float = 1e-4

# Balanced domain-agnostic compositional prior across combinator complexities.
COMBINATOR_WEIGHTS: dict[int, float] = {
    OP_ATOM: 0.30,
    OP_ADD2: 0.35,
    OP_ADD3: 0.10,
    OP_MUL_OSC: 0.12,
    OP_ADD_OSC: 0.13,
}


def _uniform(
    shape: tuple[int, ...],
    lo: float,
    hi: float,
    device: torch.device,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, device=device, generator=gen)


def _log_uniform(
    shape: tuple[int, ...],
    lo: float,
    hi: float,
    device: torch.device,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    log_lo = math.log(lo)
    log_hi = math.log(hi)
    return torch.exp(log_lo + (log_hi - log_lo) * torch.rand(shape, device=device, generator=gen))


class GPUSynthGenerator:
    """Device-resident batched synthetic curve generator over all 387 ``G_norm`` ASTs."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.ast_bodies: list[tuple[int, ...]] = enumerate_all_valid_asts()
        self.n_asts: int = len(self.ast_bodies)

        padded = np.zeros((self.n_asts, MAX_SEQ_LEN), dtype=np.int64)
        autonomy_ids = np.zeros(self.n_asts, dtype=np.int64)
        op_flags = np.zeros((self.n_asts, N_OP_FLAGS), dtype=np.float32)

        ast_op = np.zeros(self.n_asts, dtype=np.int64)
        ast_a1 = np.zeros(self.n_asts, dtype=np.int64)
        ast_a2 = np.zeros(self.n_asts, dtype=np.int64)
        ast_a3 = np.zeros(self.n_asts, dtype=np.int64)
        ast_env = np.zeros(self.n_asts, dtype=np.int64)
        ast_wave = np.zeros(self.n_asts, dtype=np.int64)

        # Repetition tiers (0, 1, 2) and multi-occurrence flags for identical atoms.
        ast_tier1 = np.zeros(self.n_asts, dtype=np.int64)
        ast_tier2 = np.zeros(self.n_asts, dtype=np.int64)
        ast_tier3 = np.zeros(self.n_asts, dtype=np.int64)
        ast_multi1 = np.zeros(self.n_asts, dtype=bool)
        ast_multi2 = np.zeros(self.n_asts, dtype=bool)
        ast_multi3 = np.zeros(self.n_asts, dtype=bool)

        op_counts: dict[int, int] = {}
        for body in self.ast_bodies:
            op_counts[body[0]] = op_counts.get(body[0], 0) + 1

        weights = np.zeros(self.n_asts, dtype=np.float64)

        for i, body in enumerate(self.ast_bodies):
            padded[i] = pad_sequence(body, max_len=MAX_SEQ_LEN)
            spec = describe_ast(body)
            autonomy_ids[i] = autonomy_index(spec.autonomy)
            op_flags[i] = operator_flags(body)

            op = body[0]
            ast_op[i] = op
            weights[i] = COMBINATOR_WEIGHTS[op] / op_counts[op]

            if op == OP_ATOM:
                ast_a1[i] = body[1]
            elif op == OP_ADD2:
                a1, a2 = body[1], body[2]
                ast_a1[i], ast_a2[i] = a1, a2
                if a1 == a2:
                    ast_tier1[i], ast_tier2[i] = 0, 1
                    ast_multi1[i] = ast_multi2[i] = True
            elif op == OP_ADD3:
                a1, a2, a3 = body[1], body[2], body[3]
                ast_a1[i], ast_a2[i], ast_a3[i] = a1, a2, a3
                if a1 == a2 == a3:
                    ast_tier1[i], ast_tier2[i], ast_tier3[i] = 0, 1, 2
                    ast_multi1[i] = ast_multi2[i] = ast_multi3[i] = True
                elif a1 == a2:
                    ast_tier1[i], ast_tier2[i] = 0, 1
                    ast_multi1[i] = ast_multi2[i] = True
                elif a2 == a3:
                    ast_tier2[i], ast_tier3[i] = 0, 1
                    ast_multi2[i] = ast_multi3[i] = True
            elif op == OP_MUL_OSC:
                ast_env[i], ast_wave[i] = body[1], body[2]
            elif op == OP_ADD_OSC:
                ast_a1[i], ast_env[i], ast_wave[i] = body[1], body[2], body[3]

        weights /= weights.sum()

        dev = self.device
        self.padded_tokens = torch.from_numpy(padded).to(dev)
        self.autonomy_ids = torch.from_numpy(autonomy_ids).to(dev)
        self.op_flags_table = torch.from_numpy(op_flags).to(dev)
        self.sampling_weights = torch.from_numpy(weights.astype(np.float32)).to(dev)

        self.ast_op = torch.from_numpy(ast_op).to(dev)
        self.ast_a1 = torch.from_numpy(ast_a1).to(dev)
        self.ast_a2 = torch.from_numpy(ast_a2).to(dev)
        self.ast_a3 = torch.from_numpy(ast_a3).to(dev)
        self.ast_env = torch.from_numpy(ast_env).to(dev)
        self.ast_wave = torch.from_numpy(ast_wave).to(dev)

        self.ast_tier1 = torch.from_numpy(ast_tier1).to(dev)
        self.ast_tier2 = torch.from_numpy(ast_tier2).to(dev)
        self.ast_tier3 = torch.from_numpy(ast_tier3).to(dev)
        self.ast_multi1 = torch.from_numpy(ast_multi1).to(dev)
        self.ast_multi2 = torch.from_numpy(ast_multi2).to(dev)
        self.ast_multi3 = torch.from_numpy(ast_multi3).to(dev)

        self.dense_grid = torch.linspace(0.0, 1.0, DENSE_GRID_N, device=dev, dtype=torch.float32)

    def _sample_time_grids(
        self,
        n_points: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate batched irregular time grids ``t_obs [B, MAX_POINTS]`` and ``mask``."""
        bsz = n_points.shape[0]
        dev = self.device

        idx = torch.arange(MAX_POINTS, device=dev, dtype=torch.long).unsqueeze(0)  # [1, 50]
        mask = idx < n_points.unsqueeze(1)
        last_idx = (n_points - 1).unsqueeze(1)
        nm1 = last_idx.clamp_min(1).float()

        s = (idx.float() / nm1).clamp(0.0, 1.0)
        is_interior = (idx > 0) & (idx < last_idx)

        # Family 0: jittered uniform grid
        dt = 1.0 / nm1
        jit0 = (torch.rand((bsz, MAX_POINTS), device=dev, generator=gen) * 2.0 - 1.0) * (0.38 * dt)
        u0 = (s + jit0 * is_interior.float()).clamp(0.0, 1.0)

        # Family 1: front-loaded geometric / log-spaced (PK / decay style)
        alpha = _uniform((bsz, 1), 1.5, 4.5, dev, gen)
        geom = (torch.exp(alpha * s) - 1.0) / (torch.exp(alpha) - 1.0)
        jit1 = (torch.rand((bsz, MAX_POINTS), device=dev, generator=gen) * 2.0 - 1.0) * (0.15 * dt)
        u1 = (geom + jit1 * is_interior.float()).clamp(0.0, 1.0)

        # Family 2: uniform random sorted order statistics
        u2 = torch.rand((bsz, MAX_POINTS), device=dev, generator=gen)

        # Family 3: gappy / missing-block irregular
        gap_w = _uniform((bsz, 1), 0.18, 0.42, dev, gen)
        gap_max_start = (0.88 - gap_w).clamp_min(0.14)
        gap_start = 0.12 + (gap_max_start - 0.12) * torch.rand((bsz, 1), device=dev, generator=gen)
        raw_u3 = torch.rand((bsz, MAX_POINTS), device=dev, generator=gen) * (1.0 - gap_w)
        u3 = raw_u3 + torch.where(raw_u3 >= gap_start, gap_w, torch.zeros_like(gap_w))

        fam = torch.randint(0, 4, (bsz, 1), device=dev, generator=gen)
        u = torch.where(
            fam == 0,
            u0,
            torch.where(fam == 1, u1, torch.where(fam == 2, u2, u3)),
        )

        # Tag endpoints and padding so sorting orders interior points cleanly in [1 .. N-2].
        u_tagged = torch.where(
            idx == 0,
            torch.full_like(u, -1.0),
            torch.where(idx >= last_idx, 2.0 + 0.01 * idx.float(), u),
        )
        u_sorted, _ = torch.sort(u_tagged, dim=1)
        u_sorted = torch.where(idx == 0, torch.zeros_like(u_sorted), u_sorted)
        u_sorted = torch.where(idx >= last_idx, torch.ones_like(u_sorted), u_sorted)

        # Exact strict monotonicity guarantee: min_diff >= MIN_TIME_DIFF with exact [0, 1] ends.
        scale_t = 1.0 - nm1 * MIN_TIME_DIFF
        t_obs = scale_t * u_sorted + idx.float() * MIN_TIME_DIFF
        t_obs = torch.where(idx == 0, torch.zeros_like(t_obs), t_obs)
        t_obs = torch.where(idx == last_idx, torch.ones_like(t_obs), t_obs)
        t_obs = torch.where(mask, t_obs, torch.zeros_like(t_obs))
        return t_obs, mask

    def _normalize_dense_span(
        self,
        vals: torch.Tensor,
        zero_at_origin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize curve values to unit span on the dense ``[0, 1]`` slice ``vals[:, :D]``."""
        dense = vals[:, :DENSE_GRID_N]
        if zero_at_origin is not None:
            v0 = dense[:, 0:1]
            v_min = dense.min(dim=1, keepdim=True).values
            v_max = dense.max(dim=1, keepdim=True).values
            span = (v_max - v_min).clamp_min(1e-5)
            norm_free = (vals - v_min) / span
            norm_zero = (vals - v0) / span
            return torch.where(zero_at_origin.unsqueeze(1), norm_zero, norm_free)

        v_min = dense.min(dim=1, keepdim=True).values
        v_max = dense.max(dim=1, keepdim=True).values
        span = (v_max - v_min).clamp_min(1e-5)
        return (vals - v_min) / span

    def _eval_atom_slot(
        self,
        atom_ids: torch.Tensor,
        tiers: torch.Tensor,
        is_multi: torch.Tensor,
        t_eval: torch.Tensor,
        n_points: torch.Tensor,
        want_origin: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Vectorized evaluation of any batch of atom tokens on ``t_eval [B, M]``."""
        bsz = t_eval.shape[0]
        dev = self.device
        shape1 = (bsz, 1)
        m_flag = is_multi.unsqueeze(1)
        tier_col = tiers.unsqueeze(1)
        want_col = want_origin.unsqueeze(1)

        # Nyquist-aware oscillation cap based on sample count N.
        nyq_cap = (0.22 * n_points.float()).clamp(1.15, 5.0).unsqueeze(1)

        # 1. LINE: t
        f_line = t_eval

        # 2. LOG: ln(1 + t / d) normalized to [0, 1]
        log_d = _log_uniform(shape1, 0.005, 0.35, dev, gen)
        f_log = self._normalize_dense_span(torch.log1p(t_eval / log_d))

        # 3. EXP: exp(k * t) with tier separation for bi-/tri-exponential sums
        k_single = _log_uniform(shape1, 1.2, 8.0, dev, gen)
        k_t0 = _log_uniform(shape1, 5.0, 14.0, dev, gen)
        k_t1 = _log_uniform(shape1, 1.6, 3.8, dev, gen)
        k_t2 = _log_uniform(shape1, 0.45, 1.2, dev, gen)
        k_multi = torch.where(tier_col == 0, k_t0, torch.where(tier_col == 1, k_t1, k_t2))
        k_mag = torch.where(m_flag, k_multi, k_single)

        # Mix convex growth exp(+k*t) and concave saturating 1 - exp(-k*t) (both exact EXP).
        # For repeated EXP (bi/tri-exp), favor decaying/saturating compartments (80%).
        p_grow = torch.where(
            m_flag,
            torch.full(shape1, 0.20, device=dev),
            torch.full(shape1, 0.50, device=dev),
        )
        is_grow = torch.rand(shape1, device=dev, generator=gen) < p_grow
        exp_grow = torch.expm1(k_mag * t_eval) / torch.expm1(k_mag).clamp_min(1e-5)
        exp_sat = -torch.expm1(-k_mag * t_eval) / (-torch.expm1(-k_mag)).clamp_min(1e-5)
        f_exp = torch.where(is_grow, exp_grow, exp_sat)

        # 4. LOGISTIC: sigmoid(k * (t - c))
        c_logi_s = _uniform(shape1, 0.18, 0.82, dev, gen)
        c_logi_m = torch.where(
            tier_col == 0,
            _uniform(shape1, 0.15, 0.40, dev, gen),
            _uniform(shape1, 0.60, 0.85, dev, gen),
        )
        c_logi = torch.where(m_flag, c_logi_m, c_logi_s)
        k_logi = _log_uniform(shape1, 6.5, 28.0, dev, gen)
        f_logistic = self._normalize_dense_span(torch.sigmoid(k_logi * (t_eval - c_logi)))

        # 5. HILL: t^n / (K^n + t^n) — exact f(0) = 0
        k_hill_s = _uniform(shape1, 0.12, 0.65, dev, gen)
        k_hill_m = torch.where(
            tier_col == 0,
            _uniform(shape1, 0.10, 0.32, dev, gen),
            _uniform(shape1, 0.52, 0.82, dev, gen),
        )
        k_hill = torch.where(m_flag, k_hill_m, k_hill_s)
        is_mm = torch.rand(shape1, device=dev, generator=gen) < 0.25
        n_hill = torch.where(
            is_mm,
            torch.ones(shape1, device=dev),
            _log_uniform(shape1, 1.3, 6.0, dev, gen),
        )
        t_pos = t_eval.clamp_min(0.0)
        t_pow_n = torch.pow(t_pos, n_hill)
        k_pow_n = torch.pow(k_hill, n_hill)
        f_hill = self._normalize_dense_span(t_pow_n / (k_pow_n + t_pow_n).clamp_min(1e-12))

        # 6. POW: (t + d)^r avoiding linear band r in [0.85, 1.18]
        use_zero_shift = torch.rand(shape1, device=dev, generator=gen) < 0.60
        pow_d = torch.where(
            use_zero_shift,
            torch.zeros(shape1, device=dev),
            _log_uniform(shape1, 0.01, 0.30, dev, gen),
        )
        r_sub = _uniform(shape1, 0.22, 0.76, dev, gen)
        r_sup = _uniform(shape1, 1.35, 4.2, dev, gen)
        r_neg = -_uniform(shape1, 0.45, 3.2, dev, gen)
        u_r = torch.rand(shape1, device=dev, generator=gen)
        r_single = torch.where(
            use_zero_shift,
            torch.where(u_r < 0.5, r_sub, r_sup),
            torch.where(u_r < 0.33, r_sub, torch.where(u_r < 0.67, r_sup, r_neg)),
        )
        r_multi = torch.where(tier_col == 0, r_sub, r_sup)
        r_pow = torch.where(m_flag, r_multi, r_single)
        # Keep base strictly positive whenever r < 0.
        safe_d = torch.where(r_pow < 0.0, pow_d.clamp_min(0.02), pow_d)
        raw_pow = torch.pow((t_pos + safe_d).clamp_min(1e-8), r_pow)
        # Orient increasing from t=0: negate negative powers so f(0)=0, f(1)=1.
        raw_pow = torch.where(r_pow < 0.0, -raw_pow, raw_pow)
        f_pow = self._normalize_dense_span(raw_pow)

        # 7. GAUSS: exp(-0.5 * ((t - c) / w)^2)
        c_g_s = _uniform(shape1, 0.16, 0.84, dev, gen)
        c_g_m = torch.where(
            tier_col == 0,
            _uniform(shape1, 0.16, 0.40, dev, gen),
            _uniform(shape1, 0.60, 0.84, dev, gen),
        )
        c_gauss = torch.where(m_flag, c_g_m, c_g_s)
        w_gauss = _log_uniform(shape1, 0.055, 0.25, dev, gen)
        # For Case I, keep width tight enough when c < 0.5 so gauss(0) ~ 0 cleanly.
        w_gauss_cap = (c_gauss / 3.9).clamp_min(0.035)
        w_gauss = torch.where(
            want_col & (c_gauss < 0.5),
            torch.minimum(w_gauss, w_gauss_cap),
            w_gauss,
        )
        raw_gauss = torch.exp(-0.5 * ((t_eval - c_gauss) / w_gauss) ** 2)
        f_gauss = self._normalize_dense_span(raw_gauss, zero_at_origin=want_origin)

        # 8. LOGNORM: exp(-0.5 * ((ln(t + d) - ln(t_peak + d)) / w)^2)
        ln_d = _log_uniform(shape1, 0.001, 0.04, dev, gen)
        tp_ln_s = _uniform(shape1, 0.10, 0.58, dev, gen)
        tp_ln_m = torch.where(
            tier_col == 0,
            _uniform(shape1, 0.08, 0.28, dev, gen),
            _uniform(shape1, 0.45, 0.78, dev, gen),
        )
        tp_ln = torch.where(m_flag, tp_ln_m, tp_ln_s)
        mu_ln = torch.log(tp_ln + ln_d)
        w_ln = _uniform(shape1, 0.28, 0.95, dev, gen)
        raw_ln = torch.exp(-0.5 * ((torch.log(t_pos + ln_d) - mu_ln) / w_ln) ** 2)
        f_lognorm = self._normalize_dense_span(raw_ln, zero_at_origin=want_origin)

        # 9. GAMMA: (t / t_peak)^r * exp(-r * (t / t_peak - 1)) — exact f(0) = 0, peak = 1
        r_gam = _log_uniform(shape1, 0.65, 5.0, dev, gen)
        tp_gam_s = _uniform(shape1, 0.09, 0.65, dev, gen)
        tp_gam_m = torch.where(
            tier_col == 0,
            _uniform(shape1, 0.08, 0.28, dev, gen),
            _uniform(shape1, 0.46, 0.76, dev, gen),
        )
        tp_gam = torch.where(m_flag, tp_gam_m, tp_gam_s)
        ratio = t_pos / tp_gam
        log_gam = r_gam * torch.log(ratio.clamp_min(1e-12)) - r_gam * (ratio - 1.0)
        f_gamma = torch.where(
            t_pos > 0.0,
            torch.exp(log_gam.clamp(-60.0, 2.0)),
            torch.zeros_like(t_eval),
        )
        f_gamma = self._normalize_dense_span(f_gamma)

        # 10. WAVE: sin(w * t + phi)
        n_cyc_s = 1.0 + (nyq_cap - 1.0) * torch.rand(shape1, device=dev, generator=gen)
        n_cyc_lo = _uniform(shape1, 0.9, 1.7, dev, gen)
        n_cyc_hi = torch.maximum(
            n_cyc_lo * 1.75,
            2.1 + (nyq_cap - 2.1).clamp_min(0.4) * torch.rand(shape1, device=dev, generator=gen),
        )
        n_cyc_w = torch.where(m_flag, torch.where(tier_col == 0, n_cyc_lo, n_cyc_hi), n_cyc_s)
        w_wave = 2.0 * math.pi * n_cyc_w
        phi_free = _uniform(shape1, 0.0, 2.0 * math.pi, dev, gen)
        # For Case I, phi = -pi/2 gives 0.5*(1 - cos(w*t)) >= 0 with exact f(0) = 0.
        phi_wave = torch.where(want_col, torch.full(shape1, -0.5 * math.pi, device=dev), phi_free)
        f_wave = self._normalize_dense_span(torch.sin(w_wave * t_eval + phi_wave))

        # 11. LOGWAVE: sin(w * ln(t + d) + phi)
        lw_d = _log_uniform(shape1, 0.01, 0.18, dev, gen)
        lw_span_log = torch.log1p(1.0 / lw_d)
        nyq_lw = (0.20 * n_points.float()).clamp(1.1, 4.0).unsqueeze(1)
        n_cyc_lw_s = 1.0 + (nyq_lw - 1.0) * torch.rand(shape1, device=dev, generator=gen)
        n_cyc_lw_lo = _uniform(shape1, 0.9, 1.6, dev, gen)
        n_cyc_lw_hi = torch.maximum(n_cyc_lw_lo * 1.7, _uniform(shape1, 2.0, 3.6, dev, gen))
        n_cyc_lw = torch.where(
            m_flag,
            torch.where(tier_col == 0, n_cyc_lw_lo, n_cyc_lw_hi),
            n_cyc_lw_s,
        )
        w_lw = 2.0 * math.pi * n_cyc_lw / lw_span_log
        phi_lw_free = _uniform(shape1, 0.0, 2.0 * math.pi, dev, gen)
        phi_lw_orig = -0.5 * math.pi - w_lw * torch.log(lw_d)
        phi_lw = torch.where(want_col, phi_lw_orig, phi_lw_free)
        f_logwave = self._normalize_dense_span(torch.sin(w_lw * torch.log(t_pos + lw_d) + phi_lw))

        # Stack all 11 atoms into [B, 11, M] and gather by (atom_ids - LINE).
        all_atoms = torch.stack(
            (
                f_line,
                f_log,
                f_exp,
                f_logistic,
                f_hill,
                f_pow,
                f_gauss,
                f_lognorm,
                f_gamma,
                f_wave,
                f_logwave,
            ),
            dim=1,
        )
        active = atom_ids >= LINE
        gather_id = (atom_ids - LINE).clamp(0, 10).view(bsz, 1, 1).expand(bsz, 1, t_eval.shape[1])
        selected = all_atoms.gather(1, gather_id).squeeze(1)
        return torch.where(active.unsqueeze(1), selected, torch.zeros_like(selected))

    def _eval_modulated_osc(
        self,
        env_ids: torch.Tensor,
        wave_ids: torch.Tensor,
        t_eval: torch.Tensor,
        n_points: torch.Tensor,
        want_origin: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Evaluate ``env(t) * wave(t)`` for ``OP_MUL_OSC`` / ``OP_ADD_OSC``."""
        bsz = t_eval.shape[0]
        dev = self.device
        shape1 = (bsz, 1)
        t_pos = t_eval.clamp_min(0.0)
        want_col = want_origin.unsqueeze(1)

        # Envelopes (strictly positive in (0, 1])
        lam = _log_uniform(shape1, 1.5, 5.5, dev, gen)
        e_exp = torch.exp(-lam * t_eval)

        d_ep = _log_uniform(shape1, 0.04, 0.30, dev, gen)
        r_ep = _uniform(shape1, 0.8, 2.8, dev, gen)
        e_pow = torch.pow(1.0 + t_pos / d_ep, -r_ep)

        c_el = _uniform(shape1, 0.25, 0.75, dev, gen)
        k_el = _uniform(shape1, 8.0, 22.0, dev, gen)
        sign_el = torch.where(
            torch.rand(shape1, device=dev, generator=gen) < 0.5,
            torch.ones(shape1, device=dev),
            -torch.ones(shape1, device=dev),
        )
        # For Case I, falling logistic envelope admits exact non-negative e(0) - e(t)*cos(wt).
        k_el_eff = torch.where(want_col, -k_el.abs(), sign_el * k_el)
        e_logi = torch.sigmoid(k_el_eff * (t_eval - c_el))

        c_eg = _uniform(shape1, 0.22, 0.78, dev, gen)
        w_eg = _uniform(shape1, 0.12, 0.28, dev, gen)
        e_gauss = torch.exp(-0.5 * ((t_eval - c_eg) / w_eg) ** 2)

        all_envs = torch.stack((e_exp, e_pow, e_logi, e_gauss), dim=1)  # [B, 4, M]
        env_idx = (env_ids - ENV_EXP).clamp(0, 3).view(bsz, 1, 1).expand(bsz, 1, t_eval.shape[1])
        env_val = all_envs.gather(1, env_idx).squeeze(1)

        # Waves (centered in [-1, 1])
        nyq_cap = (0.22 * n_points.float()).clamp(1.2, 5.0).unsqueeze(1)
        n_cyc_w = 1.2 + (nyq_cap - 1.2).clamp_min(0.3) * torch.rand(
            shape1, device=dev, generator=gen
        )
        w_w = 2.0 * math.pi * n_cyc_w
        phi_w_free = _uniform(shape1, 0.0, 2.0 * math.pi, dev, gen)
        phi_w = torch.where(want_col, torch.full(shape1, -0.5 * math.pi, device=dev), phi_w_free)
        w_lin = torch.sin(w_w * t_eval + phi_w)

        lw_d = _log_uniform(shape1, 0.015, 0.18, dev, gen)
        n_cyc_lw = 1.2 + (nyq_cap.clamp_max(4.0) - 1.2).clamp_min(0.3) * torch.rand(
            shape1, device=dev, generator=gen
        )
        w_lw = 2.0 * math.pi * n_cyc_lw / torch.log1p(1.0 / lw_d)
        phi_lw_free = _uniform(shape1, 0.0, 2.0 * math.pi, dev, gen)
        phi_lw = torch.where(want_col, -0.5 * math.pi - w_lw * torch.log(lw_d), phi_lw_free)
        w_log = torch.sin(w_lw * torch.log(t_pos + lw_d) + phi_lw)

        wave_val = torch.where((wave_ids == LOGWAVE).unsqueeze(1), w_log, w_lin)

        prod = env_val * wave_val
        active = (env_ids >= ENV_EXP) & (wave_ids >= WAVE)
        norm_prod = self._normalize_dense_span(prod, zero_at_origin=want_origin)
        return torch.where(active.unsqueeze(1), norm_prod, torch.zeros_like(norm_prod))

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int = 32,
        *,
        random_scale: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample a complete batch of synthetic sparse curves 100% on ``self.device``.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - ``t``: ``[B, 50]`` float32 strictly increasing timestamps on ``mask``
            - ``y``: ``[B, 50]`` float32 strictly non-negative values (``y >= 0``)
            - ``mask``: ``[B, 50]`` bool valid-point mask
            - ``origin_anchored``: ``[B]`` bool Case I (``True``) vs Case II (``False``)
            - ``target_tokens``: ``[B, 6]`` int64 canonical ``G_norm`` padded sequence
            - ``autonomy_idx``: ``[B]`` int64 autonomy class index (``0..5``)
            - ``op_flags``: ``[B, 20]`` float32 multi-label primitive presence vector
            - ``has_extremum``: ``[B]`` float32 binary interior extremum indicator
            - ``n_points``: ``[B]`` int64 point counts in ``[5, 50]``
            - ``ast_idx``: ``[B]`` int64 index into ``enumerate_all_valid_asts()``
        """
        dev = self.device
        bsz = int(batch_size)
        shape1 = (bsz, 1)

        # 1. Sample canonical AST indices under balanced compositional prior.
        ast_idx = torch.multinomial(
            self.sampling_weights,
            num_samples=bsz,
            replacement=True,
            generator=generator,
        )
        ops = self.ast_op[ast_idx]
        a1 = self.ast_a1[ast_idx]
        a2 = self.ast_a2[ast_idx]
        a3 = self.ast_a3[ast_idx]
        env_ids = self.ast_env[ast_idx]
        wave_ids = self.ast_wave[ast_idx]

        # 2. Sample point counts N in [5, 50]: 90% Normal(25, 9) + 10% Uniform[5, 50].
        n_gauss = torch.randn(bsz, device=dev, generator=generator) * 9.0 + 25.0
        n_unif = torch.randint(
            MIN_POINTS, MAX_POINTS + 1, (bsz,), device=dev, generator=generator
        ).float()
        use_unif = torch.rand(bsz, device=dev, generator=generator) < 0.10
        n_points = (
            torch.where(use_unif, n_unif, n_gauss.round())
            .clamp(MIN_POINTS, MAX_POINTS)
            .long()
        )

        # 3. Sample irregular time grids and build combined [dense, obs] evaluation grid.
        t_obs, mask = self._sample_time_grids(n_points, gen=generator)
        t_dense = self.dense_grid.unsqueeze(0).expand(bsz, DENSE_GRID_N)
        t_eval = torch.cat((t_dense, t_obs), dim=1)  # [B, 256 + 50]

        # Target ~56% Case I initially because a small fraction of envelopes (e.g. ENV_GAUSS * WAVE)
        # cannot start at 0 while staying >= 0 and automatically promote to Case II -> ~50/50 split.
        want_origin = torch.rand(bsz, device=dev, generator=generator) < 0.56

        # 4. Evaluate all active symbolic terms in parallel on GPU.
        term1 = self._eval_atom_slot(
            a1,
            self.ast_tier1[ast_idx],
            self.ast_multi1[ast_idx],
            t_eval,
            n_points,
            want_origin,
            generator,
        )
        term2 = self._eval_atom_slot(
            a2,
            self.ast_tier2[ast_idx],
            self.ast_multi2[ast_idx],
            t_eval,
            n_points,
            want_origin,
            generator,
        )
        term3 = self._eval_atom_slot(
            a3,
            self.ast_tier3[ast_idx],
            self.ast_multi3[ast_idx],
            t_eval,
            n_points,
            want_origin,
            generator,
        )
        term_osc = self._eval_modulated_osc(
            env_ids, wave_ids, t_eval, n_points, want_origin, generator
        )

        # 5. Combine terms with non-negligible amplitudes (>= 0.35 relative weight).
        w1 = _uniform(shape1, 0.35, 1.0, dev, generator)
        w2 = _uniform(shape1, 0.35, 1.0, dev, generator)
        w3 = _uniform(shape1, 0.35, 1.0, dev, generator)
        w_osc = _uniform(shape1, 0.35, 1.0, dev, generator)

        # Random signs for Case II; positive (plus exact Bateman EXP-EXP) for Case I.
        s1_free = torch.where(
            torch.rand(shape1, device=dev, generator=generator) < 0.5, 1.0, -1.0
        )
        s2_free = torch.where(
            torch.rand(shape1, device=dev, generator=generator) < 0.5, 1.0, -1.0
        )
        s3_free = torch.where(
            torch.rand(shape1, device=dev, generator=generator) < 0.5, 1.0, -1.0
        )
        s_osc_free = torch.where(
            torch.rand(shape1, device=dev, generator=generator) < 0.5, 1.0, -1.0
        )

        want_col = want_origin.unsqueeze(1)
        is_bi_exp = (ops == OP_ADD2) & (a1 == EXP) & (a2 == EXP)
        make_bateman = (
            want_col
            & is_bi_exp.unsqueeze(1)
            & (torch.rand(shape1, device=dev, generator=generator) < 0.45)
        )

        s1 = torch.where(want_col, torch.ones(shape1, device=dev), s1_free)
        s2_origin = torch.where(
            make_bateman,
            -torch.ones(shape1, device=dev),
            torch.ones(shape1, device=dev),
        )
        s2 = torch.where(want_col, s2_origin, s2_free)
        # Ensure Bateman amplitude |w2| <= w1 so exp(-k_s t) - exp(-k_f t) >= 0 cleanly.
        w2_bateman = torch.minimum(w2, w1 * _uniform(shape1, 0.55, 0.98, dev, generator))
        w2 = torch.where(make_bateman, w2_bateman, w2)
        s3 = torch.where(want_col, torch.ones(shape1, device=dev), s3_free)
        s_osc = torch.where(want_col, torch.ones(shape1, device=dev), s_osc_free)

        # Assemble exact combinator expression g(t) = sum w_j * term_j(t).
        g_atom = (s1 * w1) * term1
        g_add2 = (s1 * w1) * term1 + (s2 * w2) * term2
        # Avoid accidental destructive cancellation in Case II ADD2.
        span_add2 = g_add2[:, :DENSE_GRID_N].max(dim=1, keepdim=True).values - g_add2[
            :, :DENSE_GRID_N
        ].min(dim=1, keepdim=True).values
        g_add2 = torch.where(span_add2 < 0.25, (s1 * w1) * term1 - (s2 * w2) * term2, g_add2)

        g_add3 = (s1 * w1) * term1 + (s2 * w2) * term2 + (s3 * w3) * term3
        span_add3 = g_add3[:, :DENSE_GRID_N].max(dim=1, keepdim=True).values - g_add3[
            :, :DENSE_GRID_N
        ].min(dim=1, keepdim=True).values
        g_add3 = torch.where(
            span_add3 < 0.25,
            (s1 * w1) * term1 + (s2 * w2) * term2 - (s3 * w3) * term3,
            g_add3,
        )

        g_mul_osc = (s_osc * w_osc) * term_osc
        g_add_osc = (s1 * w1) * term1 + (s_osc * w_osc) * term_osc
        span_ao = g_add_osc[:, :DENSE_GRID_N].max(dim=1, keepdim=True).values - g_add_osc[
            :, :DENSE_GRID_N
        ].min(dim=1, keepdim=True).values
        g_add_osc = torch.where(
            span_ao < 0.25,
            (s1 * w1) * term1 - (s_osc * w_osc) * term_osc,
            g_add_osc,
        )

        op_col = ops.unsqueeze(1)
        g = torch.where(
            op_col == OP_ATOM,
            g_atom,
            torch.where(
                op_col == OP_ADD2,
                g_add2,
                torch.where(
                    op_col == OP_ADD3,
                    g_add3,
                    torch.where(op_col == OP_MUL_OSC, g_mul_osc, g_add_osc),
                ),
            ),
        )

        # 6. Exact root affine baseline a + g(t) guaranteeing y >= 0 and exact Case I / Case II.
        g_dense = g[:, :DENSE_GRID_N]
        g0 = g_dense[:, 0:1]
        g_min = g_dense.min(dim=1, keepdim=True).values
        g_max = g_dense.max(dim=1, keepdim=True).values
        g_span = (g_max - g_min).clamp_min(1e-5)

        can_anchor = (g_min >= g0 - 2e-3 * g_span) & (g_max > g0 + 0.05 * g_span)
        origin_anchored = want_origin & can_anchor.squeeze(1)

        # Case I: exact origin anchor y(0) = 0, y(t) >= 0.
        y_case1 = ((g - g0) / (g_max - g0).clamp_min(1e-5)).clamp_min(0.0)

        # Case II: strictly positive initial value y(0) > 0, y(t) >= 0 everywhere.
        already_above = (g0 - g_min) > 0.08 * g_span
        zero_lift = already_above & (torch.rand(shape1, device=dev, generator=generator) < 0.30)
        offset = torch.where(
            zero_lift,
            torch.zeros(shape1, device=dev),
            _log_uniform(shape1, 0.08, 1.5, dev, generator) * g_span,
        )
        y_c2_raw = (g - g_min + offset).clamp_min(0.0)
        y_c2_max = y_c2_raw[:, :DENSE_GRID_N].max(dim=1, keepdim=True).values.clamp_min(1e-5)
        y_case2 = y_c2_raw / y_c2_max

        y_clean = torch.where(origin_anchored.unsqueeze(1), y_case1, y_case2)

        # 7. Exact continuous interior extremum label from dense clean curve.
        y_clean_dense = y_clean[:, :DENSE_GRID_N]
        dy = y_clean_dense[:, 1:] - y_clean_dense[:, :-1]
        has_up = (dy > 4e-5).any(dim=1)
        has_down = (dy < -4e-5).any(dim=1)
        has_extremum = (has_up & has_down).float()

        # 8. Realistic noise curriculum: 25% noiseless, 50% moderate (0.3-2.5%), 25% heavy (2.5-5%).
        y_obs_clean = y_clean[:, DENSE_GRID_N:]
        u_noise = torch.rand(shape1, device=dev, generator=generator)
        noise_mod = _uniform(shape1, 0.003, 0.025, dev, generator)
        noise_heavy = _uniform(shape1, 0.025, 0.050, dev, generator)
        noise_lvl = torch.where(
            u_noise < 0.25,
            torch.zeros(shape1, device=dev),
            torch.where(u_noise < 0.75, noise_mod, noise_heavy),
        )
        prop_frac = _uniform(shape1, 0.0, 0.6, dev, generator)
        sigma = noise_lvl * ((1.0 - prop_frac) + prop_frac * y_obs_clean)
        eps = torch.randn(y_obs_clean.shape, device=dev, generator=generator)
        y_noisy = (y_obs_clean + sigma * eps).clamp_min(0.0)

        # Preserve Case I exact (0, 0) anchor and Case II strictly positive y(0) > 0.
        y0_fixed = torch.where(
            origin_anchored,
            torch.zeros(bsz, device=dev),
            y_noisy[:, 0].clamp_min(1e-3),
        )
        y_noisy = torch.cat((y0_fixed.unsqueeze(1), y_noisy[:, 1:]), dim=1)
        y_noisy = torch.where(mask, y_noisy, torch.zeros_like(y_noisy))

        # Re-normalize valid observations onto [0, 1] with exact max == 1.0 (canonical gauge slice).
        y_max = y_noisy.max(dim=1, keepdim=True).values.clamp_min(1e-5)
        y_obs = torch.where(mask, y_noisy / y_max, torch.zeros_like(y_noisy))

        if random_scale:
            lam_t = torch.pow(10.0, _uniform(shape1, -3.0, 3.0, dev, generator))
            mu_y = torch.pow(10.0, _uniform(shape1, -3.0, 3.0, dev, generator))
            t_obs = torch.where(mask, t_obs * lam_t, torch.zeros_like(t_obs))
            y_obs = torch.where(mask, y_obs * mu_y, torch.zeros_like(y_obs))

        return {
            "t": t_obs,
            "y": y_obs,
            "mask": mask,
            "origin_anchored": origin_anchored,
            "target_tokens": self.padded_tokens[ast_idx],
            "autonomy_idx": self.autonomy_ids[ast_idx],
            "op_flags": self.op_flags_table[ast_idx],
            "has_extremum": has_extremum,
            "n_points": n_points,
            "ast_idx": ast_idx,
        }


_GENERATOR_CACHE: dict[torch.device, GPUSynthGenerator] = {}


def get_generator(device: str | torch.device = "cpu") -> GPUSynthGenerator:
    """Return a cached :class:`GPUSynthGenerator` resident on ``device``."""
    dev = torch.device(device)
    gen = _GENERATOR_CACHE.get(dev)
    if gen is None:
        gen = GPUSynthGenerator(device=dev)
        _GENERATOR_CACHE[dev] = gen
    return gen


def sample_batch(
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    *,
    random_scale: bool = False,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Sample a GPU-vectorized batch of synthetic curves on ``device``."""
    return get_generator(device).sample_batch(
        batch_size=batch_size,
        random_scale=random_scale,
        generator=generator,
    )

# ==========================================================================
# Bundled verbatim from src/model/helium/encoder.py
# ==========================================================================

# Depth-3 Lyndon log-signature structure for 3D path (tau, f*, sigma_post):
# 3 depth-1 increments + 3 depth-2 Levy areas + 8 depth-3 Hall brackets = 14.
LOGSIG_DIM: int = 14
BOUNDARY_DIM: int = 4


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (bf16-safe, float32 accumulation)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward network (Shazeer 2020)."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            raw = int(2 * (4 * d_model) / 3)
            hidden_dim = ((raw + 31) // 32) * 32
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class SignedLogNorm(nn.Module):
    """Learnable per-channel signed-log compression + RMSNorm for Lie coordinates.

    Computes ``sign(x) * log1p(|x| / scale)`` in float32 with a learnable
    per-channel log-scale so depth-1 increments, depth-2 Levy areas, and
    depth-3 Hall brackets are cleanly conditioned despite orders-of-magnitude
    scale differences.
    """

    def __init__(
        self,
        dim: int,
        init_scales: tuple[float, ...] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if init_scales is not None:
            if len(init_scales) != dim:
                raise ValueError(f"Expected {dim} init_scales, got {len(init_scales)}.")
            init_t = torch.tensor(init_scales, dtype=torch.float32).clamp_min(1e-5).log()
        elif dim == LOGSIG_DIM:
            # Depth-aware default scale: depth-1 (3), depth-2 (3), depth-3 (8).
            scales = (0.05,) * 3 + (0.005,) * 3 + (0.0005,) * 8
            init_t = torch.tensor(scales, dtype=torch.float32).log()
        else:
            init_t = torch.zeros(dim, dtype=torch.float32)

        self.log_scale = nn.Parameter(init_t)
        self.norm = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        scale = torch.exp(self.log_scale.float().clamp(-10.0, 4.0))
        compressed = torch.sign(x_f32) * torch.log1p(x_f32.abs() / scale)
        return self.norm(compressed.to(x.dtype))


def _build_skew_basis(block_dim: int) -> torch.Tensor:
    """Build constant basis ``(n_skew, block_dim * block_dim)`` spanning ``so(b)``."""
    n_skew = block_dim * (block_dim - 1) // 2
    basis = torch.zeros(n_skew, block_dim, block_dim, dtype=torch.float32)
    idx = 0
    for r in range(block_dim):
        for c in range(r + 1, block_dim):
            basis[idx, r, c] = 1.0
            basis[idx, c, r] = -1.0
            idx += 1
    return basis.reshape(n_skew, block_dim * block_dim)


def _parallel_linear_scan(
    transitions: torch.Tensor,
    forcing: torch.Tensor,
) -> torch.Tensor:
    """Exact parallel prefix associative scan for ``h_k = T_k @ h_{k-1} + v_k``.

    Uses Hillis-Steele doubling over the chunk axis ``dim=1`` with associative
    composition ``(T_2, v_2) o (T_1, v_1) = (T_2 @ T_1, T_2 @ v_1 + v_2)``.
    Executes in ``ceil(log2(K))`` batched matmuls (5 steps for ``K = 32``) using
    pure out-of-place tensor operations (autograd- and ``torch.compile``-safe).

    Parameters
    ----------
    transitions:
        Transition matrices ``T`` of shape ``[N, K, n_blocks, b, b]``.
    forcing:
        Forcing vectors ``v`` of shape ``[N, K, n_blocks, b]``.

    Returns
    -------
    torch.Tensor
        Recurrence states ``h`` of shape ``[N, K, n_blocks, b]`` with ``h_{-1} = 0``.
    """
    k_len = transitions.shape[1]
    if k_len == 1:
        return forcing

    a = transitions
    b = forcing
    offset = 1
    while offset < k_len:
        a_hi = a[:, offset:]
        b_lo = b[:, :-offset]
        b_hi = b[:, offset:]
        b_upd = torch.matmul(a_hi, b_lo.unsqueeze(-1)).squeeze(-1) + b_hi
        b = torch.cat((b[:, :offset], b_upd), dim=1)

        next_offset = offset * 2
        if next_offset < k_len:
            a_lo = a[:, :-offset]
            a_upd = torch.matmul(a_hi, a_lo)
            a = torch.cat((a[:, :offset], a_upd), dim=1)
        offset = next_offset

    return b


def _matrix_exp_taylor4_sq(m_mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    """Scaling-and-squaring 4th-order Taylor approximation of ``exp(M)``.

    Evaluates ``E = sum_{j=0}^4 (0.5 * M)^j / j!`` followed by one squaring
    ``T = E @ E``. For dissipative ``M = A_skew - diag(d)`` with ``||M||_2 <= 1.4``,
    error is ``< 1e-3``, strictly contractive (``||T||_2 <= 1``), inversion-free,
    and pure batched matmuls.
    """
    x = 0.5 * m_mat
    x2 = torch.matmul(x, x)
    x3 = torch.matmul(x2, x)
    x4 = torch.matmul(x2, x2)
    e_half = eye + x + 0.5 * x2 + (1.0 / 6.0) * x3 + (1.0 / 24.0) * x4
    return torch.matmul(e_half, e_half)


class BiSLiCELayer(nn.Module):
    """Bidirectional Structured Linear Controlled Differential Equation layer.

    Splits ``d_model = n_blocks * block_dim`` into independent ``block_dim x block_dim``
    dissipative linear ODE blocks driven by continuous-time path controls ``u_k``
    and layer state ``h_k``. Runs both a forward causal scan (``0 -> K-1``) and
    a backward costate scan (``K-1 -> 0``) in a single fused parallel associative
    prefix scan, followed by RMSNorm + residual + SwiGLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        d_ctrl: int,
        block_dim: int = 8,
        ffn_hidden: int | None = None,
        dropout: float = 0.0,
        max_rot: float = 0.55,
        max_decay: float = 0.60,
    ) -> None:
        super().__init__()
        if d_model % block_dim != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by block_dim ({block_dim}).")

        self.d_model = d_model
        self.d_ctrl = d_ctrl
        self.block_dim = block_dim
        self.n_blocks = d_model // block_dim
        self.n_skew = block_dim * (block_dim - 1) // 2
        self.max_rot = max_rot
        self.max_decay = max_decay

        self.norm1 = RMSNorm(d_model)
        self.h_to_ctrl = nn.Linear(d_model, d_ctrl, bias=False)
        self.ctrl_norm = RMSNorm(d_ctrl)

        # Per direction (fwd & bwd) and per block: n_skew skew coords + block_dim decay coords.
        per_block_gen = self.n_skew + block_dim
        self.gen_proj = nn.Linear(d_ctrl, 2 * self.n_blocks * per_block_gen, bias=True)

        # Multi-scale decay bias spanning near-conservative memory to fast local damping.
        decay_grid = torch.linspace(-3.5, 0.8, self.n_blocks, dtype=torch.float32)
        decay_init = decay_grid[:, None].expand(self.n_blocks, block_dim).contiguous()
        self.decay_bias = nn.Parameter(
            torch.stack((decay_init, decay_init.clone()), dim=0)
        )  # [2, n_blocks, b]

        # Controlled forcing: multiplicative gate + additive drive from path control.
        self.v_base_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_ctrl_proj = nn.Linear(d_ctrl, 4 * d_model, bias=True)

        self.scan_norm = RMSNorm(2 * d_model)
        self.out_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim=ffn_hidden, dropout=dropout)

        # Constant skew-symmetric Lie algebra basis and identity matrix.
        self.register_buffer("skew_basis", _build_skew_basis(block_dim), persistent=False)
        self.register_buffer("eye_b", torch.eye(block_dim, dtype=torch.float32), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # Start close to small rotations and gentle forcing for smooth deep gradient flow.
        nn.init.normal_(self.gen_proj.weight, std=0.02)
        nn.init.zeros_(self.gen_proj.bias)
        nn.init.normal_(self.v_ctrl_proj.weight, std=0.02)
        nn.init.zeros_(self.v_ctrl_proj.bias)

    def _build_transitions(self, gen_raw: torch.Tensor) -> torch.Tensor:
        """Build stable dissipative transitions ``[2*B, K, n_blocks, b, b]`` in float32."""
        # gen_raw: [2*B, K, n_blocks, n_skew + b]
        gen_f32 = gen_raw.float()
        skew_raw = gen_f32[..., : self.n_skew]
        decay_raw = gen_f32[..., self.n_skew :]

        # Smooth radial bounding: ||A_skew||_2 <= ||A_skew||_F <= sqrt(2) * max_rot.
        skew_norm = torch.linalg.vector_norm(skew_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        skew_scale = (self.max_rot * torch.tanh(skew_norm / self.max_rot)) / skew_norm
        skew_bounded = skew_raw * skew_scale

        a_skew = torch.matmul(skew_bounded, self.skew_basis.float()).unflatten(
            -1, (self.block_dim, self.block_dim)
        )

        # Positive diagonal decay in (0, max_decay) with multi-scale bias.
        # Split bias across the stacked [fwd, bwd] batch halves.
        bsz = gen_f32.shape[0] // 2
        b_fwd = self.decay_bias[0].float().unsqueeze(0).unsqueeze(0).expand(bsz, -1, -1, -1)
        b_bwd = self.decay_bias[1].float().unsqueeze(0).unsqueeze(0).expand(bsz, -1, -1, -1)
        decay_bias = torch.cat((b_fwd, b_bwd), dim=0)
        decay = self.max_decay * torch.sigmoid(decay_raw + decay_bias)

        m_mat = a_skew - torch.diag_embed(decay)
        return _matrix_exp_taylor4_sq(m_mat, self.eye_b.float())

    def forward(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        h_init_fwd: torch.Tensor | None = None,
        h_init_bwd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one bidirectional SLiCE continuous-time layer.

        Parameters
        ----------
        h:
            Path hidden states ``[B, K, d_model]``.
        u:
            Path log-signature control stream ``[B, K, d_ctrl]``.
        h_init_fwd, h_init_bwd:
            Optional boundary initial states ``[B, d_model]`` at ``tau=0`` and ``tau=1``.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            ``(h_out [B, K, d_model], h_fwd_last [B, d_model], h_bwd_first [B, d_model])``.
        """
        bsz, k_len, _ = h.shape
        orig_dtype = h.dtype

        h_norm = self.norm1(h)
        ctrl = self.ctrl_norm(u + self.h_to_ctrl(h_norm))

        # Generate forward and backward ODE generators simultaneously.
        gen = self.gen_proj(ctrl).view(bsz, k_len, 2, self.n_blocks, self.n_skew + self.block_dim)
        gen_fwd = gen[:, :, 0]
        gen_bwd = gen[:, :, 1].flip(1)
        gen_both = torch.cat((gen_fwd, gen_bwd), dim=0)  # [2*B, K, n_blocks, n_skew + b]

        # Generate controlled forcing vectors for both directions.
        v_base = self.v_base_proj(h_norm)
        g_fwd, g_bwd, b_fwd, b_bwd = self.v_ctrl_proj(ctrl).chunk(4, dim=-1)
        v_fwd = (v_base * F.silu(g_fwd) + b_fwd).view(bsz, k_len, self.n_blocks, self.block_dim)
        v_bwd = (
            (v_base * F.silu(g_bwd) + b_bwd)
            .view(bsz, k_len, self.n_blocks, self.block_dim)
            .flip(1)
        )
        v_both = torch.cat((v_fwd, v_bwd), dim=0).float()

        # Build matrix-exponential transitions and run fused O(log K) scan in float32.
        t_both = self._build_transitions(gen_both)

        if h_init_fwd is not None or h_init_bwd is not None:
            init_fwd = (
                h_init_fwd.float().view(bsz, self.n_blocks, self.block_dim)
                if h_init_fwd is not None
                else torch.zeros(
                    bsz, self.n_blocks, self.block_dim, device=h.device, dtype=torch.float32
                )
            )
            init_bwd = (
                h_init_bwd.float().view(bsz, self.n_blocks, self.block_dim)
                if h_init_bwd is not None
                else torch.zeros(
                    bsz, self.n_blocks, self.block_dim, device=h.device, dtype=torch.float32
                )
            )
            init_both = torch.cat((init_fwd, init_bwd), dim=0)
            v0 = v_both[:, 0] + torch.matmul(t_both[:, 0], init_both.unsqueeze(-1)).squeeze(-1)
            v_both = torch.cat((v0.unsqueeze(1), v_both[:, 1:]), dim=1)

        states_both = _parallel_linear_scan(t_both, v_both)
        h_fwd, h_bwd_rev = states_both.chunk(2, dim=0)
        h_bwd = h_bwd_rev.flip(1)

        h_fwd_flat = h_fwd.reshape(bsz, k_len, self.d_model).to(orig_dtype)
        h_bwd_flat = h_bwd.reshape(bsz, k_len, self.d_model).to(orig_dtype)

        merged = torch.cat((h_fwd_flat, h_bwd_flat), dim=-1)
        h = h + self.drop(self.out_proj(self.scan_norm(merged)))
        h = h + self.drop(self.ffn(self.norm2(h)))

        return h, h_fwd_flat[:, -1], h_bwd_flat[:, 0]


class MultiQueryPathPool(nn.Module):
    """Fixed-query attentive pooling over continuous path states (O(K * M), zero self-attn)."""

    def __init__(self, d_model: int, n_queries: int = 4) -> None:
        super().__init__()
        if d_model % n_queries != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_queries ({n_queries})."
            )
        self.d_model = d_model
        self.n_queries = n_queries
        self.val_dim = d_model // n_queries
        self.scale = 1.0 / math.sqrt(d_model)
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * (1.0 / math.sqrt(d_model)))
        self.norm = RMSNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, self.val_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, path_states: torch.Tensor) -> torch.Tensor:
        x = self.norm(path_states)
        keys = self.k_proj(x)  # [B, K, D]
        vals = self.v_proj(x)  # [B, K, D // M]
        scores = torch.einsum("md,bkd->bmk", self.queries, keys) * self.scale
        weights = F.softmax(scores.float(), dim=-1).to(vals.dtype)
        pooled = torch.einsum("bmk,bkd->bmd", weights, vals)
        return self.out_proj(pooled.flatten(1))


class LogNCDEEncoder(nn.Module):
    """Deep Bidirectional Log-NCDE / SLiCE continuous-time path encoder.

    Parameters
    ----------
    d_model:
        Hidden dimension of continuous path states and global context.
    n_layers:
        Number of stacked :class:`BiSLiCELayer` blocks.
    block_dim:
        Size ``b`` of each independent ``b x b`` linear ODE block.
    d_ctrl:
        Dimension of the projected chunk log-signature control stream.
    ffn_hidden:
        Hidden width of each SwiGLU block.
    n_pool_queries:
        Number of learned fixed queries for global multi-query pooling.
    dropout:
        Residual dropout probability.
    chunk_logsig_dim:
        Dimension of per-chunk depth-3 Lyndon log-signatures (default 14).
    global_logsig_dim:
        Dimension of global depth-3 Lyndon log-signature (default 14).
    boundary_dim:
        Dimension of dimensionless G-invariant boundary features (default 4).
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 6,
        block_dim: int = 8,
        d_ctrl: int = 48,
        ffn_hidden: int | None = 256,
        n_pool_queries: int = 4,
        dropout: float = 0.05,
        chunk_logsig_dim: int = LOGSIG_DIM,
        global_logsig_dim: int = LOGSIG_DIM,
        boundary_dim: int = BOUNDARY_DIM,
    ) -> None:
        super().__init__()
        if d_model % block_dim != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by block_dim ({block_dim}).")

        self.d_model = d_model
        self.n_layers = n_layers
        self.block_dim = block_dim
        self.n_blocks = d_model // block_dim
        self.d_ctrl = d_ctrl

        # Depth-aware SignedLogNorm for chunk and global depth-3 Lyndon log-signatures.
        chunk_scales = (
            (0.05,) * 3 + (0.005,) * 3 + (0.0005,) * 8
            if chunk_logsig_dim == LOGSIG_DIM
            else None
        )
        global_scales = (
            (0.5,) * 3 + (0.1,) * 3 + (0.02,) * 8
            if global_logsig_dim == LOGSIG_DIM
            else None
        )
        self.chunk_norm = SignedLogNorm(chunk_logsig_dim, init_scales=chunk_scales)
        self.global_norm = SignedLogNorm(global_logsig_dim, init_scales=global_scales)
        self.boundary_norm = SignedLogNorm(boundary_dim, init_scales=(1.0,) * boundary_dim)

        # Control stream and continuous-time initial state embeddings.
        self.ctrl_proj = nn.Sequential(
            nn.Linear(chunk_logsig_dim, d_ctrl),
            nn.SiLU(),
            nn.Linear(d_ctrl, d_ctrl),
            RMSNorm(d_ctrl),
        )
        self.chunk_stem = nn.Sequential(
            nn.Linear(chunk_logsig_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_logsig_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.boundary_proj = nn.Sequential(
            nn.Linear(boundary_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            RMSNorm(d_model),
        )

        # Boundary-conditioned forward (tau=0) and backward (tau=1) initial states for layer 0.
        self.init_fwd_proj = nn.Linear(boundary_dim, d_model)
        self.init_bwd_proj = nn.Linear(boundary_dim, d_model)

        self.layers = nn.ModuleList(
            [
                BiSLiCELayer(
                    d_model=d_model,
                    d_ctrl=d_ctrl,
                    block_dim=block_dim,
                    ffn_hidden=ffn_hidden,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_path_norm = RMSNorm(d_model)
        self.pool = MultiQueryPathPool(d_model, n_queries=n_pool_queries)

        # Fuse multi-query pool + h_fwd[:, -1] + h_bwd[:, 0] + global_logsig + boundary_feats.
        self.global_fuse = nn.Sequential(
            RMSNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(d_model, d_model, bias=False),
            RMSNorm(d_model),
        )

    def forward(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode continuous path log-signatures into path states and global context.

        Parameters
        ----------
        chunk_logsig:
            Per-chunk depth-3 Lyndon log-signatures ``[B, K, 14]``.
        global_logsig:
            Global depth-3 Lyndon log-signature over ``[0, 1]``, ``[B, 14]``.
        boundary_feats:
            Dimensionless boundary features ``[B, 4]`` =
            ``[origin_anchored, f*(0), f*(1), noise_est]``.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(path_states [B, K, d_model], global_ctx [B, d_model])``.
        """
        c_norm = self.chunk_norm(chunk_logsig)
        g_norm = self.global_norm(global_logsig)
        b_norm = self.boundary_norm(boundary_feats)

        u = self.ctrl_proj(c_norm)  # [B, K, d_ctrl]
        h = self.chunk_stem(c_norm)  # [B, K, d_model]

        h_init_fwd = self.init_fwd_proj(b_norm)
        h_init_bwd = self.init_bwd_proj(b_norm)

        h_fwd_last = h[:, -1]
        h_bwd_first = h[:, 0]
        for idx, layer in enumerate(self.layers):
            h, h_fwd_last, h_bwd_first = layer(
                h,
                u,
                h_init_fwd=h_init_fwd if idx == 0 else None,
                h_init_bwd=h_init_bwd if idx == 0 else None,
            )

        path_states = self.final_path_norm(h)
        pooled = self.pool(path_states)
        g_emb = self.global_proj(g_norm)
        b_emb = self.boundary_proj(b_norm)

        fused_in = torch.cat((pooled, h_fwd_last, h_bwd_first, g_emb, b_emb), dim=-1)
        global_ctx = self.global_fuse(fused_in)
        return path_states, global_ctx

# ==========================================================================
# Bundled verbatim from src/model/helium/decoder.py
# ==========================================================================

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

# ==========================================================================
# Bundled verbatim from src/model/helium/net.py
# ==========================================================================

HELIUM_PRESETS: dict[str, dict[str, Any]] = {
    "small": {
        "d_model": 192,
        "n_layers": 4,
        "block_dim": 8,
        "n_blocks": 24,
        "d_ctrl": 32,
        "ffn_hidden": 160,
        "n_pool_queries": 4,
        "n_cross_heads": 4,
        "dropout": 0.05,
    },
    "standard": {
        "d_model": 384,
        "n_layers": 6,
        "block_dim": 8,
        "n_blocks": 48,
        "d_ctrl": 48,
        "ffn_hidden": 256,
        "n_pool_queries": 4,
        "n_cross_heads": 6,
        "dropout": 0.05,
    },
    "large": {
        "d_model": 512,
        "n_layers": 8,
        "block_dim": 8,
        "n_blocks": 64,
        "d_ctrl": 64,
        "ffn_hidden": 384,
        "n_pool_queries": 4,
        "n_cross_heads": 8,
        "dropout": 0.08,
    },
}


@dataclass
class HeliumConfig:
    """Architecture and multi-task loss configuration for :class:`HeliumModel`."""

    d_model: int = 384
    n_layers: int = 6
    block_dim: int = 8
    n_blocks: int = 48
    d_ctrl: int = 48
    ffn_hidden: int = 256
    n_pool_queries: int = 4
    n_cross_heads: int = 6
    dropout: float = 0.05
    chunk_logsig_dim: int = LOGSIG_DIM
    global_logsig_dim: int = LOGSIG_DIM
    boundary_dim: int = BOUNDARY_DIM
    n_chunks: int = 32
    aux_autonomy_weight: float = 0.25
    aux_op_flags_weight: float = 0.35
    aux_extremum_weight: float = 0.15

    def __post_init__(self) -> None:
        if self.n_blocks * self.block_dim != self.d_model:
            if self.d_model % self.block_dim == 0:
                self.n_blocks = self.d_model // self.block_dim
            else:
                raise ValueError(
                    f"d_model ({self.d_model}) must equal n_blocks ({self.n_blocks}) * "
                    f"block_dim ({self.block_dim})."
                )
        if self.d_model % self.n_cross_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_cross_heads ({self.n_cross_heads})."
            )

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> HeliumConfig:
        """Construct a :class:`HeliumConfig` from a named preset."""
        if name not in HELIUM_PRESETS:
            raise ValueError(
                f"Unknown Helium preset {name!r}. Choose from {tuple(HELIUM_PRESETS)}."
            )
        kwargs = dict(HELIUM_PRESETS[name])
        kwargs.update(overrides)
        return cls(**kwargs)


class HeliumModel(nn.Module):
    """Continuous-time Log-NCDE encoder + grammar-masked autoregressive CFG decoder."""

    def __init__(self, cfg: HeliumConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else HeliumConfig()

        self.encoder = LogNCDEEncoder(
            d_model=self.cfg.d_model,
            n_layers=self.cfg.n_layers,
            block_dim=self.cfg.block_dim,
            d_ctrl=self.cfg.d_ctrl,
            ffn_hidden=self.cfg.ffn_hidden,
            n_pool_queries=self.cfg.n_pool_queries,
            dropout=self.cfg.dropout,
            chunk_logsig_dim=self.cfg.chunk_logsig_dim,
            global_logsig_dim=self.cfg.global_logsig_dim,
            boundary_dim=self.cfg.boundary_dim,
        )
        self.decoder = MaskedCFGDecoder(
            d_model=self.cfg.d_model,
            n_cross_heads=self.cfg.n_cross_heads,
            ffn_hidden=self.cfg.ffn_hidden,
            dropout=self.cfg.dropout,
        )

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> HeliumModel:
        """Instantiate a :class:`HeliumModel` from a named :class:`HeliumConfig` preset."""
        return cls(HeliumConfig.from_preset(name, **overrides))

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return total parameter count."""
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def forward(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Encode continuous path log-signatures and decode symbolic CFG + auxiliary heads."""
        path_states, global_ctx = self.encoder(chunk_logsig, global_logsig, boundary_feats)
        return self.decoder(path_states, global_ctx, target_tokens=target_tokens)

    def compute_loss(
        self,
        out: Mapping[str, torch.Tensor | None],
        batch: Mapping[str, torch.Tensor],
        label_smoothing: float = 0.03,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute grammar-masked CFG cross-entropy + multi-task auxiliary losses.

        Label smoothing mass is distributed strictly over the legal grammar tokens
        at each step so masked ``-inf`` entries never introduce NaNs in forward or
        backward passes.
        """
        token_logits = out["token_logits"]
        if token_logits is None:
            raise ValueError(
                "compute_loss requires out['token_logits'] (pass target_tokens to forward)."
            )

        target_tokens = batch["target_tokens"]
        targets = target_tokens[:, 1:]  # [B, L]
        valid_mask = out.get("valid_mask")
        if valid_mask is None:
            valid_mask = self.decoder.grammar.sequence_valid_mask(target_tokens[:, :-1])

        non_pad = targets != PAD
        logits_f32 = token_logits.float()

        # Guard against malformed all-False rows while keeping exact -inf on illegal tokens.
        has_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = valid_mask.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid.squeeze(-1))
        masked_logits = logits_f32.masked_fill(~safe_mask, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        safe_log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))

        safe_targets = targets.clamp(0, VOCAB_SIZE - 1)
        smooth = float(label_smoothing)
        if smooth > 0.0:
            n_valid = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1).float()
            eff_smooth = torch.where(n_valid > 1.0, smooth, torch.zeros_like(n_valid))
            q_smooth = (eff_smooth / n_valid) * valid_mask.float()
            one_hot = F.one_hot(safe_targets, num_classes=VOCAB_SIZE).float()
            q_target = (1.0 - eff_smooth) * one_hot + q_smooth
            pos_loss = -(q_target * safe_log_probs).sum(dim=-1)
        else:
            pos_loss = -safe_log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)

        denom = non_pad.float().sum().clamp_min(1.0)
        cfg_loss = (pos_loss * non_pad.float()).sum() / denom

        total_loss = cfg_loss
        metrics: dict[str, float] = {}

        # Auxiliary autonomy classification CE.
        autonomy_logits = out["autonomy_logits"]
        assert autonomy_logits is not None
        if "autonomy_idx" in batch:
            aut_targets = batch["autonomy_idx"].long()
            autonomy_loss = F.cross_entropy(autonomy_logits.float(), aut_targets)
            total_loss = total_loss + self.cfg.aux_autonomy_weight * autonomy_loss
            autonomy_acc = (autonomy_logits.argmax(dim=-1) == aut_targets).float().mean()
            metrics["autonomy_loss"] = float(autonomy_loss.detach().item())
            metrics["autonomy_acc"] = float(autonomy_acc.detach().item())

        # Auxiliary multi-label primitive flags BCE.
        op_flag_logits = out["op_flag_logits"]
        assert op_flag_logits is not None
        if "op_flags" in batch:
            op_targets = batch["op_flags"].float()
            op_flags_loss = F.binary_cross_entropy_with_logits(op_flag_logits.float(), op_targets)
            total_loss = total_loss + self.cfg.aux_op_flags_weight * op_flags_loss
            op_acc = ((op_flag_logits > 0.0) == (op_targets > 0.5)).float().mean()
            metrics["op_flags_loss"] = float(op_flags_loss.detach().item())
            metrics["op_flags_acc"] = float(op_acc.detach().item())

        # Auxiliary interior extremum binary BCE.
        extremum_logit = out["extremum_logit"]
        assert extremum_logit is not None
        if "has_extremum" in batch:
            ext_targets = batch["has_extremum"].float()
            extremum_loss = F.binary_cross_entropy_with_logits(extremum_logit.float(), ext_targets)
            total_loss = total_loss + self.cfg.aux_extremum_weight * extremum_loss
            ext_acc = ((extremum_logit > 0.0) == (ext_targets > 0.5)).float().mean()
            metrics["extremum_loss"] = float(extremum_loss.detach().item())
            metrics["extremum_acc"] = float(ext_acc.detach().item())

        with torch.no_grad():
            preds = masked_logits.argmax(dim=-1)
            tok_correct = ((preds == targets) & non_pad).float().sum() / denom
            seq_correct = ((preds == targets) | (~non_pad)).all(dim=1).float().mean()

        metrics["loss"] = float(total_loss.detach().item())
        metrics["cfg_loss"] = float(cfg_loss.detach().item())
        metrics["token_acc"] = float(tok_correct.item())
        metrics["seq_acc"] = float(seq_correct.item())
        return total_loss, metrics

    @torch.no_grad()
    def predict_beam(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
        beam_size: int = 12,
    ) -> dict[str, Any]:
        """Run exact grammar-masked beam search and calibrated auxiliary predictions."""
        path_states, global_ctx = self.encoder(chunk_logsig, global_logsig, boundary_feats)
        beams = self.decoder.beam_search(path_states, global_ctx, beam_size=beam_size)
        aux = self.decoder.forward_aux(path_states, global_ctx)
        return {
            "beams": beams,
            "autonomy_probs": F.softmax(aux["autonomy_logits"].float(), dim=-1),
            "op_flag_probs": torch.sigmoid(aux["op_flag_logits"].float()),
            "extremum_prob": torch.sigmoid(aux["extremum_logit"].float()),
            "switch_density": torch.sigmoid(aux["switch_density"].float()),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Save model configuration, weights, and optional metadata dictionary."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.cfg),
            "state_dict": self.state_dict(),
            "extra": extra if extra is not None else {},
        }
        torch.save(payload, target)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple[HeliumModel, dict[str, Any]]:
        """Load a saved :class:`HeliumModel` checkpoint onto ``device``."""
        return load_checkpoint(path, device=device)


def save_checkpoint(
    model: HeliumModel,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Module-level helper to save a :class:`HeliumModel` checkpoint."""
    model.save_checkpoint(path, extra=extra)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[HeliumModel, dict[str, Any]]:
    """Load a :class:`HeliumModel` and extra metadata dict from ``path``."""
    target = Path(path)
    try:
        payload = torch.load(target, map_location=device, weights_only=True)
    except Exception:
        payload = torch.load(target, map_location=device, weights_only=False)

    cfg = HeliumConfig(**payload["config"])
    model = HeliumModel(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    extra = payload.get("extra", {})
    return model, extra

# ==========================================================================
# Bundled verbatim from src/model/helium/train.py
# ==========================================================================

TRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "model_size": "small",
        "steps": 15_000,
        "batch_size": 256,
        "gen_chunk_size": 256,
        "lr": 8e-4,
        "min_lr": 2e-5,
        "warmup_steps": 600,
        "weight_decay": 1e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.998,
        "eval_every": 1_000,
        "save_every": 2_500,
        "log_every": 100,
        "val_samples": 1_024,
        "val_beam_size": 8,
    },
    "standard": {
        "model_size": "standard",
        "steps": 40_000,
        "batch_size": 256,
        "gen_chunk_size": 256,
        "lr": 5e-4,
        "min_lr": 1e-5,
        "warmup_steps": 1_500,
        "weight_decay": 1.5e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.999,
        "eval_every": 2_000,
        "save_every": 5_000,
        "log_every": 200,
        "val_samples": 2_048,
        "val_beam_size": 8,
    },
    "max": {
        "model_size": "large",
        "steps": 70_000,
        "batch_size": 384,
        "gen_chunk_size": 192,
        "lr": 4e-4,
        "min_lr": 8e-6,
        "warmup_steps": 2_500,
        "weight_decay": 2e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.9992,
        "eval_every": 2_500,
        "save_every": 5_000,
        "log_every": 250,
        "val_samples": 2_048,
        "val_beam_size": 8,
    },
}


@dataclass
class TrainConfig:
    """Complete training hyperparameter configuration."""

    preset: str = "standard"
    model_size: str = "standard"
    steps: int = 40_000
    batch_size: int = 256
    gen_chunk_size: int = 256
    lr: float = 5e-4
    min_lr: float = 1e-5
    warmup_steps: int = 1_500
    weight_decay: float = 1.5e-2
    grad_clip: float = 1.0
    label_smoothing: float = 0.03
    ema_decay: float = 0.999
    eval_every: int = 2_000
    save_every: int = 5_000
    log_every: int = 200
    val_samples: int = 2_048
    val_beam_size: int = 8
    mesh_m: int = MESH_M
    n_chunks: int = N_CHUNKS
    seed: int = 42
    use_compile: bool = True
    use_amp: bool = True
    random_scale: bool = False
    out: str = "models/helium_standard.pt"
    resume: str | None = None
    device: str = "auto"

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> TrainConfig:
        if name not in TRAIN_PRESETS:
            raise ValueError(
                f"Unknown training preset {name!r}. Choose from {tuple(TRAIN_PRESETS)}."
            )
        kwargs: dict[str, Any] = {"preset": name, **TRAIN_PRESETS[name]}
        kwargs["out"] = f"models/helium_{name}.pt"
        for key, val in overrides.items():
            if val is not None:
                kwargs[key] = val
        return cls(**kwargs)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _configure_cuda_perf(device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Enable TF32 and return ``(amp_dtype, use_grad_scaler)`` for the target device."""
    if device.type != "cuda":
        return None, False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _unwrap_model(model: nn.Module) -> HeliumModel:
    """Strip ``torch.compile`` wrapper if present so checkpoints never contain ``_orig_mod.``."""
    raw = getattr(model, "_orig_mod", model)
    assert isinstance(raw, HeliumModel)
    return raw


def _build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Build AdamW (fused on CUDA) excluding norms, biases, and 1D scales from weight decay."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "log_scale" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine annealing down to ``cfg.min_lr``."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    denom = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, float(step - cfg.warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def _extract_body_tokens(target_tokens: torch.Tensor) -> list[tuple[int, ...]]:
    """Strip BOS/EOS/PAD from ``[B, MAX_SEQ_LEN]`` target sequences into canonical body tuples."""
    rows = target_tokens.detach().cpu().tolist()
    bodies: list[tuple[int, ...]] = []
    for row in rows:
        body: list[int] = []
        for tok in row:
            if tok == BOS:
                continue
            if tok in (EOS, PAD):
                break
            body.append(int(tok))
        bodies.append(tuple(body))
    return bodies


@torch.no_grad()
def _sample_and_featurize(
    synth: GPUSynthGenerator,
    batch_size: int,
    *,
    gen_chunk_size: int,
    mesh_m: int,
    n_chunks: int,
    random_scale: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Generate and featurize ``batch_size`` curves strictly on ``synth.device``."""
    chunk = max(1, min(int(gen_chunk_size), int(batch_size)))
    if chunk >= batch_size:
        raw = synth.sample_batch(batch_size, random_scale=random_scale, generator=generator)
        feats = featurize_batch(
            raw["t"],
            raw["y"],
            raw["mask"],
            raw["origin_anchored"],
            m=mesh_m,
            n_chunks=n_chunks,
        )
        return {
            "chunk_logsig": feats["chunk_logsig"],
            "global_logsig": feats["global_logsig"],
            "boundary_feats": feats["boundary_feats"],
            "target_tokens": raw["target_tokens"],
            "autonomy_idx": raw["autonomy_idx"],
            "op_flags": raw["op_flags"],
            "has_extremum": raw["has_extremum"],
        }

    parts: dict[str, list[torch.Tensor]] = {
        "chunk_logsig": [],
        "global_logsig": [],
        "boundary_feats": [],
        "target_tokens": [],
        "autonomy_idx": [],
        "op_flags": [],
        "has_extremum": [],
    }
    remaining = int(batch_size)
    while remaining > 0:
        cur = min(chunk, remaining)
        raw = synth.sample_batch(cur, random_scale=random_scale, generator=generator)
        feats = featurize_batch(
            raw["t"],
            raw["y"],
            raw["mask"],
            raw["origin_anchored"],
            m=mesh_m,
            n_chunks=n_chunks,
        )
        parts["chunk_logsig"].append(feats["chunk_logsig"])
        parts["global_logsig"].append(feats["global_logsig"])
        parts["boundary_feats"].append(feats["boundary_feats"])
        parts["target_tokens"].append(raw["target_tokens"])
        parts["autonomy_idx"].append(raw["autonomy_idx"])
        parts["op_flags"].append(raw["op_flags"])
        parts["has_extremum"].append(raw["has_extremum"])
        remaining -= cur

    return {k: torch.cat(v, dim=0) for k, v in parts.items()}


@torch.no_grad()
def _update_ema(ema_model: HeliumModel, live_model: HeliumModel, decay: float, step: int) -> None:
    """Update EMA weights in-place using warmup-adjusted decay."""
    eff_decay = min(decay, float(1 + step) / float(10 + step))
    for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters(), strict=True):
        p_ema.mul_(eff_decay).add_(p_live.detach(), alpha=1.0 - eff_decay)
    for b_ema, b_live in zip(ema_model.buffers(), live_model.buffers(), strict=True):
        b_ema.copy_(b_live)


@torch.no_grad()
def evaluate_validation(
    model: HeliumModel,
    val_data: dict[str, torch.Tensor],
    val_bodies: list[tuple[int, ...]],
    *,
    eval_batch_size: int = 256,
    beam_size: int = 8,
    amp_dtype: torch.dtype | None = None,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate teacher-forced losses + exact autoregressive beam Top-1/Top-5 + aux metrics."""
    was_training = model.training
    model.eval()

    total_n = int(val_data["target_tokens"].shape[0])
    loss_sum = 0.0
    cfg_loss_sum = 0.0
    tok_acc_sum = 0.0
    seq_acc_sum = 0.0
    aut_acc_sum = 0.0
    ext_acc_sum = 0.0
    tp = 0.0
    fp = 0.0
    fn = 0.0
    beam_top1_hits = 0
    beam_top5_hits = 0

    for start in range(0, total_n, eval_batch_size):
        end = min(total_n, start + eval_batch_size)
        sub = {k: v[start:end] for k, v in val_data.items()}
        bsz = end - start

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            out = model(
                sub["chunk_logsig"],
                sub["global_logsig"],
                sub["boundary_feats"],
                target_tokens=sub["target_tokens"],
            )
            _, metrics = model.compute_loss(out, sub, label_smoothing=0.0)
            pred_beam = model.predict_beam(
                sub["chunk_logsig"],
                sub["global_logsig"],
                sub["boundary_feats"],
                beam_size=beam_size,
            )

        loss_sum += metrics["loss"] * bsz
        cfg_loss_sum += metrics["cfg_loss"] * bsz
        tok_acc_sum += metrics["token_acc"] * bsz
        seq_acc_sum += metrics["seq_acc"] * bsz
        aut_acc_sum += metrics.get("autonomy_acc", 0.0) * bsz
        ext_acc_sum += metrics.get("extremum_acc", 0.0) * bsz

        op_pred = out["op_flag_logits"] > 0.0  # type: ignore[operator]
        op_true = sub["op_flags"] > 0.5
        tp += float((op_pred & op_true).sum().item())
        fp += float((op_pred & (~op_true)).sum().item())
        fn += float(((~op_pred) & op_true).sum().item())

        for i, hyps in enumerate(pred_beam["beams"]):
            truth = val_bodies[start + i]
            top_bodies = [body for body, _ in hyps[:5]]
            if top_bodies and top_bodies[0] == truth:
                beam_top1_hits += 1
            if truth in top_bodies:
                beam_top5_hits += 1

    if was_training:
        model.train()

    f1_denom = 2.0 * tp + fp + fn
    op_f1 = (2.0 * tp / f1_denom) if f1_denom > 0.0 else 0.0
    denom = float(max(1, total_n))
    return {
        "val_loss": loss_sum / denom,
        "val_cfg_loss": cfg_loss_sum / denom,
        "val_token_acc": tok_acc_sum / denom,
        "val_seq_acc": seq_acc_sum / denom,
        "val_beam_top1": float(beam_top1_hits) / denom,
        "val_beam_top5": float(beam_top5_hits) / denom,
        "val_autonomy_acc": aut_acc_sum / denom,
        "val_op_flags_f1": op_f1,
        "val_extremum_acc": ext_acc_sum / denom,
    }


def _save_resume_state(
    path: Path,
    *,
    live_model: HeliumModel,
    ema_model: HeliumModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_top1: float,
    best_loss: float,
    train_cfg: TrainConfig,
    history: list[dict[str, Any]],
) -> None:
    """Save full resumable training state alongside inference checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(live_model.cfg),
            "train_config": asdict(train_cfg),
            "step": step,
            "best_top1": best_top1,
            "best_loss": best_loss,
            "model_state_dict": live_model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
        },
        path,
    )


def train_helium(cfg: TrainConfig) -> dict[str, Any]:
    """Run full GPU-native training loop and save the best EMA inference checkpoint."""
    device = _resolve_device(cfg.device)
    amp_dtype, use_scaler = (
        _configure_cuda_perf(device) if cfg.use_amp else (None, False)
    )

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model_cfg = HeliumConfig.from_preset(cfg.model_size, n_chunks=cfg.n_chunks)
    live_model = HeliumModel(model_cfg).to(device)
    ema_model = copy.deepcopy(live_model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = _build_optimizer(live_model, cfg.lr, cfg.weight_decay, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_top1 = -1.0
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    if cfg.resume:
        resume_path = Path(cfg.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            live_model.load_state_dict(ckpt["model_state_dict"])
            ema_model.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt.get("step", 0))
            best_top1 = float(ckpt.get("best_top1", -1.0))
            best_loss = float(ckpt.get("best_loss", float("inf")))
            history = list(ckpt.get("history", []))
        elif "state_dict" in ckpt:
            live_model.load_state_dict(ckpt["state_dict"])
            ema_model.load_state_dict(ckpt["state_dict"])
        print(f"[resume] Loaded {resume_path} at step {start_step} (best_top1={best_top1:.4f})")

    train_model: nn.Module = live_model
    compiled = False
    if cfg.use_compile and device.type == "cuda":
        try:
            train_model = torch.compile(live_model, mode="default")
            compiled = True
        except Exception as exc:
            print(f"[warn] torch.compile skipped ({exc}); continuing in eager mode.")

    synth = GPUSynthGenerator(device=device)
    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(cfg.seed + start_step * 7919)

    val_gen = torch.Generator(device=device)
    val_gen.manual_seed(cfg.seed + 999_983)

    print(
        f"[helium] device={device} | preset={cfg.preset} | model={cfg.model_size} "
        f"({live_model.num_parameters():,} params) | steps={cfg.steps} | "
        f"batch={cfg.batch_size} | amp={amp_dtype} | compile={compiled}"
    )

    t_val_build = time.perf_counter()
    val_data = _sample_and_featurize(
        synth,
        cfg.val_samples,
        gen_chunk_size=cfg.gen_chunk_size,
        mesh_m=cfg.mesh_m,
        n_chunks=cfg.n_chunks,
        random_scale=cfg.random_scale,
        generator=val_gen,
    )
    val_bodies = _extract_body_tokens(val_data["target_tokens"])
    print(
        f"[val] Cached {cfg.val_samples} GPU validation curves in "
        f"{time.perf_counter() - t_val_build:.2f}s"
    )

    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = out_path.with_name(f"{out_path.stem}_latest{out_path.suffix}")
    history_path = out_path.with_name(f"{out_path.stem}_history.json")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_model.train()
    t0 = time.perf_counter()
    window_t0 = t0
    window_steps = 0
    running = {
        "loss": 0.0,
        "cfg_loss": 0.0,
        "token_acc": 0.0,
        "seq_acc": 0.0,
        "autonomy_acc": 0.0,
    }
    last_val: dict[str, float] = {}

    for step in range(start_step + 1, cfg.steps + 1):
        lr_now = _cosine_lr(step - 1, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        batch = _sample_and_featurize(
            synth,
            cfg.batch_size,
            gen_chunk_size=cfg.gen_chunk_size,
            mesh_m=cfg.mesh_m,
            n_chunks=cfg.n_chunks,
            random_scale=cfg.random_scale,
            generator=train_gen,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            out = train_model(
                batch["chunk_logsig"],
                batch["global_logsig"],
                batch["boundary_feats"],
                target_tokens=batch["target_tokens"],
            )
            loss, metrics = live_model.compute_loss(
                out,
                batch,
                label_smoothing=cfg.label_smoothing,
            )

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(live_model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(live_model.parameters(), cfg.grad_clip)
            optimizer.step()

        _update_ema(ema_model, _unwrap_model(train_model), cfg.ema_decay, step)

        window_steps += 1
        for key in running:
            running[key] += metrics.get(key, 0.0)

        should_log = (step % cfg.log_every == 0) or (step == 1) or (step == cfg.steps)
        if should_log:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - window_t0)
            steps_per_s = window_steps / dt
            curves_per_s = steps_per_s * cfg.batch_size
            eta_min = (cfg.steps - step) / max(1e-6, steps_per_s) / 60.0
            vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            inv = 1.0 / max(1, window_steps)
            print(
                f"step {step:6d}/{cfg.steps} | lr={lr_now:.2e} | "
                f"loss={running['loss'] * inv:.4f} (cfg={running['cfg_loss'] * inv:.4f}) | "
                f"tok={running['token_acc'] * inv:.3f} seq={running['seq_acc'] * inv:.3f} "
                f"aut={running['autonomy_acc'] * inv:.3f} | "
                f"{curves_per_s:7.0f} curves/s | vram={vram_gb:.2f}GB | eta={eta_min:.1f}m",
                flush=True,
            )
            window_t0 = time.perf_counter()
            window_steps = 0
            for key in running:
                running[key] = 0.0

        should_eval = (step % cfg.eval_every == 0) or (step == cfg.steps)
        if should_eval:
            last_val = evaluate_validation(
                ema_model,
                val_data,
                val_bodies,
                eval_batch_size=min(256, cfg.val_samples),
                beam_size=cfg.val_beam_size,
                amp_dtype=amp_dtype,
                device=device,
            )
            rec = {"step": step, "lr": lr_now, **last_val}
            history.append(rec)
            print(
                f"  [VAL step {step}] loss={last_val['val_loss']:.4f} | "
                f"beam@1={last_val['val_beam_top1']:.4f} "
                f"beam@5={last_val['val_beam_top5']:.4f} | "
                f"tok={last_val['val_token_acc']:.4f} "
                f"aut={last_val['val_autonomy_acc']:.4f} "
                f"opF1={last_val['val_op_flags_f1']:.4f} "
                f"ext={last_val['val_extremum_acc']:.4f}",
                flush=True,
            )

            improved = (last_val["val_beam_top1"] > best_top1) or (
                last_val["val_beam_top1"] == best_top1 and last_val["val_loss"] < best_loss
            )
            if improved:
                best_top1 = last_val["val_beam_top1"]
                best_loss = last_val["val_loss"]
                ema_model.save_checkpoint(
                    out_path,
                    extra={
                        "step": step,
                        "preset": cfg.preset,
                        "model_size": cfg.model_size,
                        "val_metrics": last_val,
                        "train_config": asdict(cfg),
                    },
                )
                print(
                    f"  [SAVE BEST] -> {out_path} "
                    f"(beam@1={best_top1:.4f}, val_loss={best_loss:.4f})",
                    flush=True,
                )

            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if (step % cfg.save_every == 0) or (step == cfg.steps):
            _save_resume_state(
                latest_path,
                live_model=_unwrap_model(train_model),
                ema_model=ema_model,
                optimizer=optimizer,
                step=step,
                best_top1=best_top1,
                best_loss=best_loss,
                train_cfg=cfg,
                history=history,
            )

    if not out_path.exists():
        ema_model.save_checkpoint(
            out_path,
            extra={
                "step": cfg.steps,
                "preset": cfg.preset,
                "model_size": cfg.model_size,
                "val_metrics": last_val,
                "train_config": asdict(cfg),
            },
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "out": str(out_path),
        "latest": str(latest_path),
        "history": str(history_path),
        "steps": cfg.steps,
        "elapsed_s": elapsed,
        "best_val_beam_top1": best_top1,
        "best_val_loss": best_loss,
        "last_val": last_val,
    }
    print(
        f"[done] Trained {cfg.steps} steps in {elapsed / 60.0:.2f}m | "
        f"best beam@1={best_top1:.4f} | checkpoint={out_path}"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train HeliumModel 100% on-GPU.")
    ap.add_argument("--preset", choices=tuple(TRAIN_PRESETS), default="standard")
    ap.add_argument("--model-size", choices=("small", "standard", "large"), default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--gen-chunk-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--val-samples", type=int, default=None)
    ap.add_argument("--val-beam-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--random-scale", action="store_true")
    ap.add_argument("--compile", dest="use_compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.add_argument("--amp", dest="use_amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="use_amp", action="store_false")
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig.from_preset(
        args.preset,
        model_size=args.model_size,
        steps=args.steps,
        batch_size=args.batch_size,
        gen_chunk_size=args.gen_chunk_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_every=args.log_every,
        val_samples=args.val_samples,
        val_beam_size=args.val_beam_size,
        seed=args.seed,
        out=args.out,
        resume=args.resume,
        device=args.device,
        random_scale=args.random_scale,
        use_compile=args.use_compile,
        use_amp=args.use_amp,
    )
    return train_helium(cfg)

if __name__ == "__main__":
    main()
