"""Multi-Null A Contrario Flatness Gate and Deterministic Exhaustive NOT kink detector.

Implements:
1. Multi-Null A Contrario Flatness Gate across ``{line, exp, pow}`` single-regime
   geodesic nulls using exact finite-sample F-tests against a compact bank of
   alternatives (quadratic, cubic S-bend, 1-knot continuous hinges) paired with
   the exact combinatorial Wald-Wolfowitz residual sign-run test.
2. Deterministic Exhaustive Narrowest-Over-Threshold (NOT) Scenario-2 ``C^0``-kink
   detector with Theorem 4.4 ``C^0``-vs-``C^2`` local regularity gating.
3. Leave-one-out local-quadratic Studentized NFA outlier detection (``NFA < 0.1``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from lib.gauge import GaugeSlice
from lib.object_field import AnalogObject

_NOT_MIN_PTS: int = 6
_NOT_MIN_SERIES: int = 7
_NOT_MAX_SPLITS: int = 2
_NOT_NFA_THRESH: float = 0.05
_NOT_QUAD_RATIO: float = 0.45
_NOT_CUBIC_RATIO: float = 0.80
_NOT_MAX_ENDPOINTS: int = 45
_OUTLIER_NFA_THRESH: float = 0.1
_OUTLIER_MIN_ABS_RES: float = 0.03


@dataclass(frozen=True)
class SaliencyReport:
    """A Contrario null-gate, ``C^0``-kink segmentation, and outlier saliency summary."""

    is_flat_null: bool
    best_null: str | None
    nfa_line: float
    nfa_exp: float
    nfa_pow: float
    nfa_min: float
    kink_taus: tuple[float, ...]
    regimes: tuple[tuple[float, float], ...]
    outlier_indices: tuple[int, ...]

    @property
    def single_null(self) -> str | None:
        """Accepted single-regime null (``'line'``, ``'exp'``, ``'pow'``), or ``None``."""
        return self.best_null

    @property
    def is_single_null(self) -> bool:
        """True if at least one of ``{line, exp, pow}`` fits with ``NFA >= 1.0``."""
        return self.best_null is not None

    @property
    def is_linear_null(self) -> bool:
        """Alias for ``is_flat_null`` (linear null accepted with ``nfa_line >= 1.0``)."""
        return self.is_flat_null

    @property
    def nfa_best(self) -> float:
        """Largest NFA across the three single-regime nulls."""
        return max(self.nfa_line, self.nfa_exp, self.nfa_pow)


def _ols_fit(x_mat: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve OLS via normal equations with SVD fallback; returns ``(rss, residuals, coef)``."""
    xtx = x_mat.T @ x_mat
    xty = x_mat.T @ y
    try:
        coef = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(x_mat, y, rcond=None)
    res = y - x_mat @ coef
    rss = float(np.dot(res, res))
    return rss, res, coef


def _ols_rss(x_mat: np.ndarray, y: np.ndarray) -> float:
    """Fast residual sum of squares for small full-rank OLS design matrices."""
    rss, _, _ = _ols_fit(x_mat, y)
    return rss


def _exact_runs_pvalue(residuals: np.ndarray) -> float:
    """Exact combinatorial Wald-Wolfowitz lower-tail p-value for residual sign runs.

    Tests whether the observed number of sign runs ``R`` is unusually small
    (indicating systematic curvature/structure rather than white noise) using
    exact integer binomial counts without asymptotic approximation.
    """
    max_abs = float(np.max(np.abs(residuals))) if residuals.size > 0 else 0.0
    if max_abs <= 0.0:
        return 1.0
    nz = residuals[np.abs(residuals) > 1e-14 * max_abs]
    if nz.shape[0] < 4:
        return 1.0

    signs = nz > 0.0
    n_pos = int(np.sum(signs))
    n_neg = int(signs.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 1.0

    r_obs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    total = math.comb(n_pos + n_neg, n_pos)
    if total == 0:
        return 1.0

    count = 0
    for r in range(2, r_obs + 1):
        if r % 2 == 0:
            k = r // 2
            count += 2 * math.comb(n_pos - 1, k - 1) * math.comb(n_neg - 1, k - 1)
        else:
            k = (r - 1) // 2
            count += (
                math.comb(n_pos - 1, k) * math.comb(n_neg - 1, k - 1)
                + math.comb(n_pos - 1, k - 1) * math.comb(n_neg - 1, k)
            )
    return float(min(max(count / total, 0.0), 1.0))


def _single_null_nfa(x: np.ndarray, z: np.ndarray) -> float:
    """Compute exact finite-sample A Contrario NFA against linear null ``z ~ a + b * x``."""
    n = int(x.shape[0])
    if n < 4:
        return 1.0

    x_std = float(np.std(x))
    if x_std <= 1e-15:
        return 1.0
    u = (x - float(np.mean(x))) / x_std

    ones = np.ones(n, dtype=np.float64)
    x0 = np.column_stack((ones, u))
    rss0, r0, _ = _ols_fit(x0, z)
    tss = float(np.sum((z - float(np.mean(z))) ** 2))

    # Build compact bank of interior hinge knot indices.
    knots = list(range(2, n - 2)) if n >= 6 else list(range(1, n - 1))
    if len(knots) > 12:
        idxs = np.round(np.linspace(0, len(knots) - 1, 12)).astype(np.int64)
        knots = [knots[int(i)] for i in idxs]

    n_tests = 1 + (1 if n >= 5 else 0) + len(knots) + 1
    if rss0 <= 1e-24 * max(tss, 1.0):
        return float(n_tests)

    p_vals: list[float] = []

    # 1. Global quadratic (3 params, df1=1, df2=n-3).
    x2 = np.column_stack((ones, u, u**2))
    rss2 = _ols_rss(x2, z)
    if rss2 <= 1e-24 * max(rss0, 1.0):
        p_vals.append(0.0)
    else:
        f2 = max(rss0 - rss2, 0.0) / (rss2 / (n - 3))
        p_vals.append(float(stats.f.sf(f2, 1, n - 3)))

    # 2. Global cubic S-bend (4 params, df1=2, df2=n-4).
    if n >= 5:
        x3 = np.column_stack((ones, u, u**2, u**3))
        rss3 = _ols_rss(x3, z)
        if rss3 <= 1e-24 * max(rss0, 1.0):
            p_vals.append(0.0)
        else:
            f3 = (max(rss0 - rss3, 0.0) / 2.0) / (rss3 / (n - 4))
            p_vals.append(float(stats.f.sf(f3, 2, n - 4)))

    # 3. 1-knot continuous hinges (3 params, df1=1, df2=n-3).
    for k in knots:
        hinge = np.maximum(0.0, u - u[k])
        xh = np.column_stack((ones, u, hinge))
        rssh = _ols_rss(xh, z)
        if rssh <= 1e-24 * max(rss0, 1.0):
            p_vals.append(0.0)
        else:
            fh = max(rss0 - rssh, 0.0) / (rssh / (n - 3))
            p_vals.append(float(stats.f.sf(fh, 1, n - 3)))

    # 4. Exact combinatorial Wald-Wolfowitz residual sign-run test.
    p_vals.append(_exact_runs_pvalue(r0))

    return float(len(p_vals) * min(p_vals))


def _evaluate_multi_null(gauge: GaugeSlice) -> tuple[float, float, float, float, str | None]:
    """Evaluate ``{line, exp, pow}`` nulls on raw measured dots.

    Returns ``(nfa_line, nfa_exp, nfa_pow, nfa_min, best_null)``.
    """
    tau_raw = gauge.tau_raw
    yn_raw = gauge.yn_raw
    n_raw = int(tau_raw.shape[0])

    nfa_line = _single_null_nfa(tau_raw, yn_raw)
    applicable: list[tuple[str, float]] = [("line", nfa_line)]

    # Semi-log exponential null: only valid when all measured values are strictly positive.
    if n_raw >= 4 and bool(np.all(yn_raw > 0.0)):
        nfa_exp = _single_null_nfa(tau_raw, np.log(yn_raw))
        applicable.append(("exp", nfa_exp))
    else:
        nfa_exp = 0.0

    # Log-log power-law null: valid when all interior positive-time dots have yn > 0.
    nfa_pow = 0.0
    if tau_raw[0] > 0.0:
        if n_raw >= 4 and bool(np.all(yn_raw > 0.0)):
            nfa_pow = _single_null_nfa(np.log(tau_raw), np.log(yn_raw))
            applicable.append(("pow", nfa_pow))
    elif yn_raw[0] == 0.0:
        # Origin-anchored power law y = c * t^b requires b > 0 so lim_{t->0+} y(t) = 0.
        pos_t = tau_raw[1:]
        pos_y = yn_raw[1:]
        if pos_t.shape[0] >= 4 and bool(np.all(pos_y > 0.0)):
            log_t = np.log(pos_t)
            log_y = np.log(pos_y)
            _, _, coef = _ols_fit(
                np.column_stack((np.ones(pos_t.shape[0], dtype=np.float64), log_t)),
                log_y,
            )
            if float(coef[1]) > 0.0:
                nfa_pow = _single_null_nfa(log_t, log_y)
                applicable.append(("pow", nfa_pow))

    nfa_min = min(val for _, val in applicable)

    best_null: str | None = None
    best_score = -1.0
    for name, score in applicable:
        if score >= 1.0 and score > best_score:
            best_score = score
            best_null = name

    return float(nfa_line), float(nfa_exp), float(nfa_pow), float(nfa_min), best_null


def _passes_vertex_c0(tau: np.ndarray, yn: np.ndarray, b: int, lo: int, hi: int) -> bool:
    """Theorem 4.4 local vertex check on the 5 immediate points ``[b-2 .. b+2]``.

    Compares the 3-parameter continuous 1-kink anchored at ``b`` against the
    3-parameter smooth quadratic on the immediate 5-point vertex stencil (both
    have ``df = 2``). Smooth ``C^2`` curves obey Taylor's theorem locally so
    the smooth quadratic strictly beats a sharp V-hinge.
    """
    if b - 2 < lo or b + 2 > hi:
        return False
    ts5 = tau[b - 2 : b + 3]
    ys5 = yn[b - 2 : b + 3]
    span5 = float(ts5[-1] - ts5[0])
    if span5 <= 1e-12:
        return False
    u5 = (ts5 - ts5[0]) / span5
    ub5 = float(u5[2])
    if ub5 < 0.15 or ub5 > 0.85:
        return False

    ones5 = np.ones(5, dtype=np.float64)
    rss_quad5 = _ols_rss(np.column_stack((ones5, u5, u5**2)), ys5)
    if rss_quad5 <= 1e-24:
        return False
    rss_kink5 = _ols_rss(np.column_stack((ones5, u5, np.maximum(u5 - ub5, 0.0))), ys5)
    return rss_kink5 < rss_quad5


def _passes_offgrid_vertex_c0(tau: np.ndarray, yn: np.ndarray, b: int, lo: int, hi: int) -> bool:
    """Theorem 4.4 straddling 6-point check ``[b-2 .. b+3]`` for off-grid ``C^0`` kinks.

    Tests a 3-parameter midpoint hinge ``0.5 * (u[2] + u[3])`` against both the
    3-parameter smooth quadratic and 4-parameter smooth cubic. Smooth inflections
    (logistic S-bends, waves) are eliminated by the cubic comparison.
    """
    if b - 2 < lo or b + 3 > hi:
        return False
    ts6 = tau[b - 2 : b + 4]
    ys6 = yn[b - 2 : b + 4]
    span6 = float(ts6[-1] - ts6[0])
    if span6 <= 1e-12:
        return False
    u6 = (ts6 - ts6[0]) / span6
    ub6 = 0.5 * float(u6[2] + u6[3])
    if ub6 < 0.15 or ub6 > 0.85:
        return False
    ones6 = np.ones(6, dtype=np.float64)
    rss_quad6 = _ols_rss(np.column_stack((ones6, u6, u6**2)), ys6)
    rss_cubic6 = _ols_rss(np.column_stack((ones6, u6, u6**2, u6**3)), ys6)
    if rss_quad6 <= 1e-24 or rss_cubic6 <= 1e-24:
        return False
    rss_kink6 = _ols_rss(np.column_stack((ones6, u6, np.maximum(u6 - ub6, 0.0))), ys6)
    return rss_kink6 < 0.5 * rss_quad6 and rss_kink6 < rss_cubic6


def _detect_kinks_not(tau: np.ndarray, yn: np.ndarray) -> tuple[int, ...]:
    """Deterministic Exhaustive NOT (Scenario-2 ``C^0``-kink detector).

    Returns sorted interior knot indices in ``(0, len(tau) - 1)`` (at most 2 splits).
    """
    n = int(tau.shape[0])
    if n < _NOT_MIN_SERIES:
        return ()

    # Deterministic endpoint lattice: exhaustive for N <= 50, evenly capped above.
    if n <= 50:
        endpoints = np.arange(n, dtype=np.int64)
    else:
        endpoints = np.unique(
            np.round(np.linspace(0, n - 1, _NOT_MAX_ENDPOINTS)).astype(np.int64)
        )

    n_intervals = 0
    for i in range(endpoints.shape[0]):
        s = int(endpoints[i])
        for j in range(i + 1, endpoints.shape[0]):
            if int(endpoints[j]) - s + 1 >= _NOT_MIN_PTS:
                n_intervals += 1
    if n_intervals == 0:
        return ()

    def best_in_segment(lo: int, hi: int) -> tuple[int, float, int] | None:
        seg_pts = endpoints[(endpoints >= lo) & (endpoints <= hi)]
        if seg_pts.shape[0] < 2:
            return None
        # Ensure exact segment boundaries are always included after a split.
        if seg_pts[0] != lo:
            seg_pts = np.concatenate((np.array([lo], dtype=np.int64), seg_pts))
        if seg_pts[-1] != hi:
            seg_pts = np.concatenate((seg_pts, np.array([hi], dtype=np.int64)))

        best: tuple[int, float, int] | None = None
        for i in range(seg_pts.shape[0]):
            s = int(seg_pts[i])
            for j in range(i + 1, seg_pts.shape[0]):
                e = int(seg_pts[j])
                m = e - s + 1
                if m < _NOT_MIN_PTS:
                    continue
                if best is not None and m > best[0]:
                    break

                ts = tau[s : e + 1]
                ys = yn[s : e + 1]
                span = float(ts[-1] - ts[0])
                if span <= 1e-12:
                    continue
                u = (ts - ts[0]) / span
                ones = np.ones(m, dtype=np.float64)

                rss_1 = _ols_rss(np.column_stack((ones, u)), ys)
                if rss_1 <= 1e-12:
                    continue
                rss_quad = _ols_rss(np.column_stack((ones, u, u**2)), ys)
                if rss_quad <= 1e-24:
                    continue

                best_k: tuple[float, int, np.ndarray, bool] | None = None
                for k in range(2, m - 2):
                    tb = float(u[k])
                    b_idx = s + k
                    if 0.18 <= tb <= 0.82 and _passes_vertex_c0(tau, yn, b_idx, lo, hi):
                        hinge = np.maximum(u - tb, 0.0)
                        rss_k = _ols_rss(np.column_stack((ones, u, hinge)), ys)
                        if best_k is None or rss_k < best_k[0]:
                            best_k = (rss_k, b_idx, hinge, False)
                    # Evaluate off-grid midpoint hinge only when >= 3 dots sit on each side.
                    if m >= 7 and k + 1 <= m - 3:
                        tb_mid = 0.5 * (tb + float(u[k + 1]))
                        if 0.18 <= tb_mid <= 0.82 and _passes_offgrid_vertex_c0(
                            tau, yn, b_idx, lo, hi
                        ):
                            hinge_mid = np.maximum(u - tb_mid, 0.0)
                            rss_mid = _ols_rss(np.column_stack((ones, u, hinge_mid)), ys)
                            if best_k is None or rss_mid < best_k[0]:
                                best_k = (rss_mid, b_idx, hinge_mid, True)

                if best_k is None:
                    continue
                rss_kink, b_idx, hinge, is_offgrid = best_k

                # Theorem 4.4 C^0 regularity gate: 1-kink strictly beats smooth quadratic.
                quad_ratio = 0.20 if is_offgrid else _NOT_QUAD_RATIO
                if rss_kink >= quad_ratio * rss_quad:
                    continue

                # Guard against smooth inflection/S-bend shoulders on wider windows:
                # 4-param C^0-kinked quadratic must also beat 4-param smooth cubic.
                rss_cubic = _ols_rss(np.column_stack((ones, u, u**2, u**3)), ys)
                if rss_cubic > 1e-24:
                    rss_qk = _ols_rss(np.column_stack((ones, u, u**2, hinge)), ys)
                    if rss_qk > _NOT_CUBIC_RATIO * rss_cubic:
                        continue

                # Exact F-test of 1-kink (3 params) vs 1-line (2 params).
                if rss_kink <= 1e-24 * max(rss_1, 1.0):
                    pval = 0.0
                else:
                    f_stat = max(rss_1 - rss_kink, 0.0) / (rss_kink / (m - 3))
                    pval = float(stats.f.sf(f_stat, 1, m - 3))

                if n_intervals * pval <= _NOT_NFA_THRESH:
                    cand = (m, pval, b_idx)
                    if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                        best = cand
        return best

    segments: list[tuple[int, int]] = [(0, n - 1)]
    kink_indices: list[int] = []
    for _ in range(_NOT_MAX_SPLITS):
        best_seg_idx: int | None = None
        best_cand: tuple[int, float, int] | None = None
        for idx, (lo, hi) in enumerate(segments):
            if hi - lo + 1 < _NOT_MIN_PTS:
                continue
            cand = best_in_segment(lo, hi)
            if cand is not None and (
                best_cand is None or (cand[0], cand[1]) < (best_cand[0], best_cand[1])
            ):
                best_cand = cand
                best_seg_idx = idx
        if best_cand is None or best_seg_idx is None:
            break
        _, _, b_idx = best_cand
        kink_indices.append(b_idx)
        lo, hi = segments.pop(best_seg_idx)
        segments.append((lo, b_idx))
        segments.append((b_idx, hi))

    kink_indices.sort()
    return tuple(kink_indices)


def _detect_outliers_loo(
    gauge: GaugeSlice,
    kink_indices: tuple[int, ...],
) -> tuple[int, ...]:
    """Leave-one-out local-quadratic Studentized NFA outlier detector (``NFA < 0.1``).

    Returns sorted indices into ``gauge.tau`` for interior measured dots whose
    externally Studentized LOO prediction residual passes ``N_meas * p < 0.1``.
    Boundary endpoints and confirmed ``C^0`` kink vertices are excluded.
    """
    n = gauge.n_total
    start = 1 if gauge.origin_prepended else 0
    idx_m = np.arange(start, n, dtype=np.int64)
    n_m = int(idx_m.shape[0])
    if n_m < 6:
        return ()

    tm = gauge.tau[idx_m]
    ym = gauge.yn[idx_m]
    k_nb = min(6, n_m - 1)
    ones_nb = np.ones(k_nb, dtype=np.float64)
    e0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u_res = np.zeros(n_m, dtype=np.float64)
    raw_res = np.zeros(n_m, dtype=np.float64)

    for k in range(n_m):
        order = np.argsort(np.abs(tm - tm[k]))
        nb = order[order != k][:k_nb]
        t_nb = tm[nb]
        y_nb = ym[nb]
        t_c = tm[k]
        scale = max(float(np.max(np.abs(t_nb - t_c))), 1e-12)
        d = (t_nb - t_c) / scale
        x_mat = np.column_stack((ones_nb, d, d**2))
        _, _, coef = _ols_fit(x_mat, y_nb)
        pred = float(coef[0])

        xtx = x_mat.T @ x_mat + 1e-12 * np.eye(3, dtype=np.float64)
        h_ext = float(np.linalg.solve(xtx, e0)[0])
        r = float(ym[k]) - pred
        raw_res[k] = r
        u_res[k] = r / math.sqrt(1.0 + max(h_ext, 0.0))

    kink_set = set(kink_indices)
    df_t = max(n_m - 4, 2)
    flagged: list[int] = []
    for k in range(1, n_m - 1):
        g_idx = int(idx_m[k])
        if g_idx in kink_set:
            continue
        if abs(raw_res[k]) < _OUTLIER_MIN_ABS_RES:
            continue
        others = np.delete(u_res, k)
        sig_loo = math.sqrt(float(np.mean(others**2)))
        t_stat = abs(float(u_res[k])) / max(sig_loo, 1e-8)
        pval = float(2.0 * stats.t.sf(t_stat, df_t))
        if n_m * pval < _OUTLIER_NFA_THRESH:
            flagged.append(g_idx)

    return tuple(flagged)


def analyze_saliency(gauge: GaugeSlice, obj: AnalogObject) -> SaliencyReport:
    """Run the Multi-Null A Contrario Gate, Exhaustive NOT kink detector, and LOO outlier test."""
    _ = obj  # Retained in public signature for downstream/diagnostic extensibility.
    nfa_line, nfa_exp, nfa_pow, nfa_min, best_null = _evaluate_multi_null(gauge)
    is_flat_null = nfa_line >= 1.0

    if not is_flat_null and best_null is None and gauge.n_total >= _NOT_MIN_SERIES:
        kink_indices = _detect_kinks_not(gauge.tau, gauge.yn)
    else:
        kink_indices = ()

    kink_taus = tuple(float(gauge.tau[idx]) for idx in kink_indices)
    boundaries = (0.0, *kink_taus, 1.0)
    regimes = tuple((boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1))

    outlier_indices = _detect_outliers_loo(gauge, kink_indices)

    return SaliencyReport(
        is_flat_null=is_flat_null,
        best_null=best_null,
        nfa_line=nfa_line,
        nfa_exp=nfa_exp,
        nfa_pow=nfa_pow,
        nfa_min=nfa_min,
        kink_taus=kink_taus,
        regimes=regimes,
        outlier_indices=outlier_indices,
    )
