"""Affine-Quotiented Compositional Normal-Form Context-Free Grammar (G_norm).

Defines Retrofit's prefix-order symbolic expression grammar over chart-factored
mathematical atoms, envelopes, and combinators. Eliminates nested affine
duplicates, commutative ordering duplicates (A + B vs B + A), and algebraically
collapsing sums (LINE + LINE, LOG + LOG) at the grammar level.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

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
