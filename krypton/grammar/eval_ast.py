r"""Single-source-of-truth AST parameterization and vectorized evaluation for Krypton v3.

Implements all v3 identifiability and numerical safety rules:
  - Pure charts:
      * EXP: max-shifted when multiplicatively scaled (is_scaled=True), soft clamp +-18.
      * LN: unconditionally positive u_safe >= 1e-3 on dense grid; direct child drops +b/+c.
      * POW: unconditionally positive u_safe^r (r in [-6, 6] \ {0, 1}); direct child drops +b/+c.
      * SQR: u^2 on all R (singularity-free).
      * WAVE: sin(u) (unscaled child so Wave(Exp(Leaf)) is NOT trapped in (0, 1]!).
  - Explicit AFFINE (w*u + c), dropping +c inside scaled EXP or LN/POW positivity shift.
  - LEAF (a*t + b), dropping +b inside scaled EXP or LN/POW positivity shift.
  - ADD (w1*u + w2*v + c), dropping +c inside scaled EXP or LN/POW positivity shift.
  - Multi-column Variable Projection (Golub & Pereyra 1973) at root solved via SVD/QR (not normal eqs!).
  - CONCAT glued C0 using dense grid td (eliminating sparse-dot chord discrepancy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.grammar.ast import (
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

EXP_CLAMP = 18.0
POS_FLOOR = 1e-3


@dataclass(frozen=True)
class ParamSpec:
    name: str
    role: str  # 'rate', 'shift', 'freq', 'phase', 'exp_r', 'pos_delta', 'weight', 'knot'
    lo: float
    hi: float


def _flatten_add(node: Node) -> list[Node]:
    if isinstance(node, Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _flatten_concat(node: Node) -> list[Node]:
    if isinstance(node, Concat):
        return _flatten_concat(node.left) + _flatten_concat(node.right)
    return [node]


def collect_param_specs(root: Node) -> list[ParamSpec]:
    """Return ordered list of nonlinear parameter specs for any AST."""
    specs: list[ParamSpec] = []

    def _add(role: str, lo: float, hi: float) -> None:
        specs.append(ParamSpec(f"p{len(specs)}_{role}", role, lo, hi))

    def _walk(
        node: Node,
        *,
        drop_const: bool = False,
        in_wave: bool = False,
        is_scaled: bool = True,
    ) -> None:
        if isinstance(node, Periodic):
            _add("freq", 1e-2, float(np.inf))
            for _k in range(2 * node.K):
                _add("weight", -50.0, 50.0)
            return
        if isinstance(node, Leaf):
            if in_wave:
                _add("freq", 1e-2, float(np.inf))
                _add("phase", -np.pi, np.pi)
            elif drop_const:
                _add("rate", -12.0, 12.0)
            else:
                _add("rate", -6.0, 6.0)
                _add("shift", -1.5, 1.5)
        elif isinstance(node, Affine):
            _walk(node.child, drop_const=False, in_wave=False, is_scaled=True)
            if in_wave:
                _add("freq", 1e-2, float(np.inf))
                _add("phase", -np.pi, np.pi)
            elif drop_const:
                _add("weight", -8.0, 8.0)
            else:
                _add("weight", -8.0, 8.0)
                _add("shift", -3.0, 3.0)
        elif isinstance(node, Exp):
            # Only drop inner constant & max-shift when Exp is in a multiplicatively scaled context!
            _walk(node.child, drop_const=is_scaled, in_wave=False, is_scaled=False)
        elif isinstance(node, Ln):
            # u_safe = u - min(u) + shift cancels any direct additive constant in node.child!
            _walk(node.child, drop_const=True, in_wave=False, is_scaled=False)
            _add("pos_delta", -6.0, 1.5)
        elif isinstance(node, Pow):
            # u_safe = u - min(u) + shift cancels any direct additive constant in node.child!
            _walk(node.child, drop_const=True, in_wave=False, is_scaled=False)
            _add("pos_delta", -6.0, 1.5)
            _add("exp_r", -6.0, 6.0)
        elif isinstance(node, Sqr):
            _walk(node.child, drop_const=False, in_wave=False, is_scaled=False)
        elif isinstance(node, Wave):
            # Child of Wave is NOT multiplicatively scaled (so Wave(Exp(Leaf)) can oscillate freely!)
            _walk(node.child, drop_const=False, in_wave=True, is_scaled=False)
        elif isinstance(node, Add):
            terms = _flatten_add(node)
            for t_node in terms:
                _walk(t_node, drop_const=False, in_wave=False, is_scaled=True)
                _add("weight", -6.0, 6.0)
            if not drop_const:
                _add("shift", -3.0, 3.0)
        elif isinstance(node, Mul):
            _walk(node.left, drop_const=False, in_wave=False, is_scaled=is_scaled)
            _walk(node.right, drop_const=False, in_wave=False, is_scaled=is_scaled)
        elif isinstance(node, Concat):
            raise ValueError("CONCAT must be floated to the top before parameter collection")

    def _walk_root_segment(seg: Node) -> None:
        if isinstance(seg, Leaf):
            return
        if isinstance(seg, Periodic):
            _add("freq", 1e-2, float(np.inf))
            return
        if isinstance(seg, Add):
            for term in _flatten_add(seg):
                if isinstance(term, Leaf):
                    continue
                if isinstance(term, Periodic):
                    _add("freq", 1e-2, float(np.inf))
                    continue
                _walk(term, drop_const=False, in_wave=False, is_scaled=True)
            return
        _walk(seg, drop_const=False, in_wave=False, is_scaled=True)

    if isinstance(root, Concat):
        segs = _flatten_concat(root)
        for _ in range(len(segs) - 1):
            _add("knot", 0.0, 1.0)
        for seg in segs:
            _walk_root_segment(seg)
    else:
        _walk_root_segment(root)
    return specs


def eval_basis_columns(
    root: Node,
    theta: np.ndarray,
    t: np.ndarray,
    *,
    t_dense: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Evaluate linear VarPro basis columns Phi(t; theta) of shape (len(t), M).

    Supports both single theta (P,) -> (N, M) and batched theta (B, P) -> (B, N, M).
    Returns (Phi, saturated) where saturated=True if any EXP input hit +-EXP_CLAMP.
    """
    t = np.asarray(t, dtype=np.float64)
    td = t if t_dense is None else np.asarray(t_dense, dtype=np.float64)
    theta_arr = np.asarray(theta, dtype=np.float64)
    batched = theta_arr.ndim == 2
    if not batched:
        theta_arr = theta_arr[None, :]  # (1, P)

    B = theta_arr.shape[0]
    N = t.shape[0]
    Nd = td.shape[0]
    t_b = np.broadcast_to(t[None, :], (B, N))
    td_b = np.broadcast_to(td[None, :], (B, Nd))
    idx = [0]
    saturated = [False]

    def _next() -> np.ndarray:
        v = theta_arr[:, idx[0] : idx[0] + 1]  # (B, 1)
        idx[0] += 1
        return v

    def _eval(
        node: Node,
        *,
        drop_const: bool = False,
        in_wave: bool = False,
        is_scaled: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (val_on_t, val_on_td), each (B, N) / (B, Nd)."""
        if isinstance(node, Periodic):
            w = _next()
            u = np.zeros_like(t_b)
            ud = np.zeros_like(td_b)
            for k in range(1, node.K + 1):
                a, b = _next(), _next()
                u = u + a * np.cos(k * w * t_b) + b * np.sin(k * w * t_b)
                ud = ud + a * np.cos(k * w * td_b) + b * np.sin(k * w * td_b)
            return u, ud
        if isinstance(node, Leaf):
            if in_wave:
                w = _next()
                ph = _next()
                return w * t_b + ph, w * td_b + ph
            if drop_const:
                a = _next()
                return a * t_b, a * td_b
            a = _next()
            b = _next()
            return a * t_b + b, a * td_b + b

        if isinstance(node, Affine):
            u, ud = _eval(node.child, drop_const=False, in_wave=False, is_scaled=True)
            if in_wave:
                w = _next()
                ph = _next()
                return w * u + ph, w * ud + ph
            if drop_const:
                w = _next()
                return w * u, w * ud
            w = _next()
            c = _next()
            return w * u + c, w * ud + c

        if isinstance(node, Exp):
            u, ud = _eval(node.child, drop_const=is_scaled, in_wave=False, is_scaled=False)
            if is_scaled:
                u_max = np.max(ud, axis=1, keepdims=True)
                us = u - u_max
                uds = ud - u_max
            else:
                us = u
                uds = ud
            # Only OVERFLOW is saturation. A max-shifted (or fast-decaying) exp sliding below e^-18 is
            # numerically zero, which is the correct value, not a pathology (fast absorption phases do this).
            if np.any(uds > EXP_CLAMP) or np.any(us > EXP_CLAMP):
                saturated[0] = True
            us = np.clip(us, -EXP_CLAMP, EXP_CLAMP)
            uds = np.clip(uds, -EXP_CLAMP, EXP_CLAMP)
            return np.exp(us), np.exp(uds)

        if isinstance(node, Ln):
            u, ud = _eval(node.child, drop_const=True, in_wave=False, is_scaled=False)
            delta = _next()
            u_min = np.min(ud, axis=1, keepdims=True)
            shift = np.exp(np.clip(delta, -8.0, 4.0)) + POS_FLOOR
            u_safe = np.maximum(u - u_min + shift, POS_FLOOR)
            ud_safe = np.maximum(ud - u_min + shift, POS_FLOOR)
            return np.log(u_safe), np.log(ud_safe)

        if isinstance(node, Pow):
            u, ud = _eval(node.child, drop_const=True, in_wave=False, is_scaled=False)
            delta = _next()
            r = np.clip(_next(), -6.0, 6.0)
            u_min = np.min(ud, axis=1, keepdims=True)
            shift = np.exp(np.clip(delta, -8.0, 4.0)) + POS_FLOOR
            u_safe = np.maximum(u - u_min + shift, POS_FLOOR)
            ud_safe = np.maximum(ud - u_min + shift, POS_FLOOR)
            log_u = np.clip(r * np.log(u_safe), -EXP_CLAMP, EXP_CLAMP)
            log_ud = np.clip(r * np.log(ud_safe), -EXP_CLAMP, EXP_CLAMP)
            return np.exp(log_u), np.exp(log_ud)

        if isinstance(node, Sqr):
            u, ud = _eval(node.child, drop_const=False, in_wave=False, is_scaled=False)
            return u * u, ud * ud

        if isinstance(node, Wave):
            u, ud = _eval(node.child, drop_const=False, in_wave=True, is_scaled=False)
            return np.sin(u), np.sin(ud)

        if isinstance(node, Add):
            terms = _flatten_add(node)
            acc = np.zeros_like(t_b)
            accd = np.zeros_like(td_b)
            for tn in terms:
                u, ud = _eval(tn, drop_const=False, in_wave=False, is_scaled=True)
                w = _next()
                acc = acc + w * u
                accd = accd + w * ud
            if not drop_const:
                c = _next()
                acc = acc + c
                accd = accd + c
            return acc, accd

        if isinstance(node, Mul):
            lu, lud = _eval(node.left, drop_const=False, in_wave=False, is_scaled=is_scaled)
            ru, rud = _eval(node.right, drop_const=False, in_wave=False, is_scaled=is_scaled)
            return lu * ru, lud * rud

        raise ValueError(f"Unexpected node in _eval: {type(node)}")

    def _fourier_cols(K: int) -> list[tuple[np.ndarray, np.ndarray]]:
        w = _next()
        out = []
        for k in range(1, K + 1):
            out.append((np.cos(k * w * t_b), np.cos(k * w * td_b)))
            out.append((np.sin(k * w * t_b), np.sin(k * w * td_b)))
        return out

    def _seg_cols(seg: Node) -> list[tuple[np.ndarray, np.ndarray]]:
        if isinstance(seg, Leaf):
            return [(t_b, td_b)]
        if isinstance(seg, Periodic):
            return _fourier_cols(seg.K)
        if isinstance(seg, Add):
            cols: list[tuple[np.ndarray, np.ndarray]] = []
            for term in _flatten_add(seg):
                if isinstance(term, Periodic):
                    cols.extend(_fourier_cols(term.K))
                    continue
                if isinstance(term, Leaf):
                    cols.append((t_b, td_b))
                else:
                    cols.append(_eval(term, drop_const=False, in_wave=False, is_scaled=True))
            return cols
        return [_eval(seg, drop_const=False, in_wave=False, is_scaled=True)]

    if isinstance(root, Concat):
        segs = _flatten_concat(root)
        raw_knots = [_next() for _ in range(len(segs) - 1)]
        knots = np.sort(np.concatenate(raw_knots, axis=1), axis=1)  # (B, K)
        all_cols: list[np.ndarray] = [np.ones_like(t_b)]
        for s_idx, seg in enumerate(segs):
            raw_cols = _seg_cols(seg)
            lo = np.zeros((B, 1)) if s_idx == 0 else knots[:, s_idx - 1 : s_idx]
            hi = np.ones((B, 1)) if s_idx == len(segs) - 1 else knots[:, s_idx : s_idx + 1]
            # Glue C0 using the DENSE grid td (eliminating sparse-dot chord discrepancy!)
            for _, col_d in raw_cols:
                c_glued = np.empty((B, N), dtype=np.float64)
                for b in range(B):
                    t_clip = np.clip(t, lo[b, 0], hi[b, 0])
                    f_clip = np.interp(t_clip, td, col_d[b])
                    f_lo = np.interp(lo[b, 0], td, col_d[b])
                    c_glued[b] = f_clip - f_lo
                all_cols.append(c_glued)
        phi = np.stack(all_cols, axis=-1)  # (B, N, M)
    else:
        cols = [np.ones_like(t_b)] + [u for u, _ in _seg_cols(root)]
        phi = np.stack(cols, axis=-1)  # (B, N, M)

    if not batched:
        return phi[0], saturated[0]
    return phi, saturated[0]


def solve_varpro(phi: np.ndarray, y: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Variable Projection via SVD (avoids squaring condition number in Phi^T Phi).

    Works for both unbatched phi (N, M) and batched phi (B, N, M) against y (N,).
    Returns (coefs, y_hat).
    """
    y = np.asarray(y, dtype=np.float64)
    if phi.ndim == 2:
        c, *_ = np.linalg.lstsq(phi, y, rcond=rcond)
        return c, phi @ c
    # Batched SVD solve: phi (B, N, M)
    u, s, vt = np.linalg.svd(phi, full_matrices=False)  # u:(B,N,K), s:(B,K), vt:(B,K,M)
    cutoff = rcond * np.maximum(s[:, :1], 1.0)
    s_inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    uty = np.einsum("bnk,n->bk", u, y)
    c = np.einsum("bkm,bk->bm", vt, s_inv * uty)
    y_hat = np.einsum("bnm,bm->bn", phi, c)
    return c, y_hat


def honest_param_count(root: Node, theta: np.ndarray, t_dense: np.ndarray | None = None) -> int:
    """Count honest parameters: nonlinear params + VarPro linear columns (with SVD rank check)."""
    td = np.linspace(0.0, 1.0, 256) if t_dense is None else t_dense
    phi, _ = eval_basis_columns(root, theta, td, t_dense=td)
    s = np.linalg.svd(phi, compute_uv=False)
    lin_rank = int(np.sum(s > 1e-8 * max(s[0], 1.0))) if len(s) else 0
    return lin_rank + len(theta)
