"""100% GPU-vectorized Compositional CFG Synthetic Curve Generator for Helium.

Generates batches of positive-quadrant sparse time series strictly obeying
Axioms A1-A4 and the canonical affine-quotiented grammar ``G_norm`` from
:mod:`lib.grammar`, with zero Python sample loops:

- Samples across all 387 canonical single-segment ASTs under a balanced
  domain-agnostic compositional prior (30% ATOM, 35% ADD2, 10% ADD3,
  12% MUL_OSC, 13% ADD_OSC).
- Sample sizes follow a bell curve on ``N in [5, 50]`` peaking around 25
  (90% Normal(25, 9) + 10% Uniform[5, 50]).
- ~50/50 split between Case I (``origin_anchored = True``, first dot pinned
  at ``(0, 0)``) and Case II (``origin_anchored = False``, ``t[0] = 0, y[0] > 0``).
- Four mixed irregular time-grid families (jittered uniform, front-loaded
  geometric, uniform order statistics, and gappy missing-block irregular) with
  strict monotonicity ``min_diff >= 1e-4``.
- Non-degenerate, well-separated multi-term compositions with exact continuous
  ``has_extremum`` labels and a realistic mixed proportional/additive noise
  curriculum.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from lib.grammar import (
    ENV_EXP,
    EXP,
    LINE,
    LOGWAVE,
    MAX_SEQ_LEN,
    N_OP_FLAGS,
    OP_ADD2,
    OP_ADD3,
    OP_ADD_OSC,
    OP_ATOM,
    OP_MUL_OSC,
    WAVE,
    autonomy_index,
    describe_ast,
    enumerate_all_valid_asts,
    operator_flags,
    pad_sequence,
)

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
