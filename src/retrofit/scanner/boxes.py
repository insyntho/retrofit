"""Alpha episode slicing, Theta context envelopes, and tight Beta bend boxes."""

import numpy as np
from scipy.signal import find_peaks

from retrofit.types import Alpha, Beta, FloatArray, Theta, Trajectory

_ALPHA_LOW_SCORE = 0.55
_ALPHA_MIN_GAP = 0.10
_ALPHA_ACTIVE_SCORE = 1.0
_BETA_Z_CRIT = 1.96
_BETA_PEAK_HEIGHT = 1.1
_BETA_PEAK_PROM = 0.5
_BETA_VALLEY_FRAC = 0.12
_BETA_EDGE_MIN = 0.48
_THETA_STEEP_DU = 2.0
_THETA_FLANK_TURN = 0.45
_THETA_MERGE_GAP = 0.06
_PERIODIC_MIN_BETAS = 4
_PERIODIC_MIN_EXTREMA = 3


def _contiguous_true_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def _count_slope_extrema(du: FloatArray) -> int:
    nonzero = np.where(np.abs(du) > 1e-4, np.sign(du), 0.0)
    clean = nonzero[nonzero != 0.0]
    if clean.size < 2:
        return 0
    return int(np.sum(np.diff(clean) != 0.0))


def _effective_z(trajectory: Trajectory) -> FloatArray:
    sigma_base = max(float(np.median(trajectory.sigma_u)), 0.01)
    gap_damping = 1.0 + 1.5 * (trajectory.sigma_u / sigma_base - 1.0)
    gap_damping = np.maximum(gap_damping, 1.0)
    return np.maximum(trajectory.z_lin, trajectory.z_log) / gap_damping


def _slice_alphas(
    trajectory: Trajectory,
    bend_score: FloatArray,
) -> tuple[tuple[float, ...], tuple[Alpha, ...]]:
    tau = trajectory.tau
    active_idx = np.flatnonzero(bend_score >= _ALPHA_ACTIVE_SCORE)
    if active_idx.size == 0:
        box = Alpha(
            index=0,
            tau_start=0.0,
            tau_end=1.0,
            u_min=float(np.min(trajectory.u)),
            u_max=float(np.max(trajectory.u)),
        )
        return (), (box,)

    first_active = int(active_idx[0])
    last_active = int(active_idx[-1])
    low_bend = bend_score < _ALPHA_LOW_SCORE

    cuts: list[float] = []
    for s_idx, e_idx in _contiguous_true_spans(low_bend):
        if s_idx <= first_active or e_idx >= last_active:
            continue
        if float(tau[e_idx] - tau[s_idx]) < _ALPHA_MIN_GAP:
            continue
        valley = bend_score[s_idx : e_idx + 1]
        min_val = float(np.min(valley))
        mid_tau = 0.5 * float(tau[s_idx] + tau[e_idx])
        near_min = np.flatnonzero(valley <= min_val + 0.05) + s_idx
        best_idx = int(near_min[np.argmin(np.abs(tau[near_min] - mid_tau))])
        cuts.append(float(tau[best_idx]))

    boundaries = [0.0, *cuts, 1.0]
    alphas: list[Alpha] = []
    for idx, (t_start, t_end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        i0 = int(np.searchsorted(tau, t_start, side="left"))
        i1 = int(np.searchsorted(tau, t_end, side="right")) - 1
        i1 = max(i1, i0)
        u_slice = trajectory.u[i0 : i1 + 1]
        alphas.append(
            Alpha(
                index=idx,
                tau_start=t_start,
                tau_end=t_end,
                u_min=float(np.min(u_slice)),
                u_max=float(np.max(u_slice)),
            )
        )
    return tuple(cuts), tuple(alphas)


def _find_beta_spans_in_alpha(
    dtheta: FloatArray,
    z_eff: FloatArray,
    i0: int,
    i1: int,
) -> list[tuple[int, int, int, int]]:
    candidates: list[tuple[int, int, int, int]] = []
    n_seg = i1 - i0 + 1
    if n_seg < 3:
        return candidates

    n_grid = dtheta.size
    peak_dist = max(2, round(0.03 * n_grid))
    win_half = max(3, round(0.03 * n_grid))

    for sign_val in (1, -1):
        vals = np.maximum(sign_val * dtheta[i0 : i1 + 1], 0.0)
        peaks, _ = find_peaks(
            vals,
            height=_BETA_PEAK_HEIGHT,
            prominence=_BETA_PEAK_PROM,
            distance=peak_dist,
        )
        for p_rel in peaks:
            p = i0 + int(p_rel)
            win = slice(max(i0, p - win_half), min(i1 + 1, p + win_half + 1))
            if float(np.max(z_eff[win])) < _BETA_Z_CRIT:
                continue
            thresh = max(_BETA_VALLEY_FRAC * float(vals[p_rel]), _BETA_EDGE_MIN)
            left, right = p, p
            while left > i0 and sign_val * dtheta[left - 1] >= thresh:
                left -= 1
            while right < i1 and sign_val * dtheta[right + 1] >= thresh:
                right += 1
            candidates.append((left, right, p, sign_val))

    candidates.sort(key=lambda item: item[2])
    resolved: list[tuple[int, int, int, int]] = []
    for left, right, peak, sign_val in candidates:
        if resolved and resolved[-1][1] >= left:
            prev_l, prev_r, prev_p, prev_s = resolved[-1]
            split = prev_p + int(np.argmin(np.abs(dtheta[prev_p : peak + 1])))
            resolved[-1] = (prev_l, min(prev_r, split), prev_p, prev_s)
            left = max(left, split)
            right = max(right, left)
        resolved.append((left, right, peak, sign_val))
    return resolved


def _gentle_curve_fallback(
    trajectory: Trajectory,
    dtheta: FloatArray,
    i0: int,
    i1: int,
) -> list[tuple[int, int, int, int]]:
    sigma_base = max(float(np.median(trajectory.sigma_u)), 0.01)
    gap_damping = np.maximum(1.0 + 1.5 * (trajectory.sigma_u / sigma_base - 1.0), 1.0)
    z_lin_eff = trajectory.z_lin / gap_damping
    seg = z_lin_eff[i0 : i1 + 1]
    peak_rel = int(np.argmax(seg))
    if float(seg[peak_rel]) < 2.5:
        return []
    p = i0 + peak_rel
    sign_val = 1 if float(dtheta[p]) >= 0.0 else -1
    left, right = p, p
    while (
        left > i0 and float(z_lin_eff[left - 1]) >= 1.5 and float(dtheta[left - 1]) * sign_val > 0.0
    ):
        left -= 1
    while (
        right < i1
        and float(z_lin_eff[right + 1]) >= 1.5
        and float(dtheta[right + 1]) * sign_val > 0.0
    ):
        right += 1
    return [(left, right, p, sign_val)]


def _build_thetas_in_alpha(
    trajectory: Trajectory,
    dtheta: FloatArray,
    beta_spans: list[tuple[int, int, int, int]],
    i0: int,
    i1: int,
) -> list[tuple[int, int, list[int]]]:
    if not beta_spans:
        return []

    tau = trajectory.tau
    du = trajectory.du
    groups: list[tuple[int, int, list[int]]] = []

    for local_b_idx, (left, right, _, _) in enumerate(beta_spans):
        tl, tr = left, right
        while tl > i0 and (
            abs(du[tl - 1]) >= _THETA_STEEP_DU or abs(dtheta[tl - 1]) >= _THETA_FLANK_TURN
        ):
            tl -= 1
        while tr < i1 and (
            abs(du[tr + 1]) >= _THETA_STEEP_DU or abs(dtheta[tr + 1]) >= _THETA_FLANK_TURN
        ):
            tr += 1

        if groups and float(tau[tl] - tau[groups[-1][1]]) <= _THETA_MERGE_GAP:
            prev_tl, prev_tr, b_list = groups[-1]
            groups[-1] = (prev_tl, max(prev_tr, tr), [*b_list, local_b_idx])
        else:
            groups.append((tl, tr, [local_b_idx]))
    return groups


def extract_boxes(
    trajectory: Trajectory,
    bend_score: FloatArray,
) -> tuple[tuple[float, ...], tuple[Alpha, ...], tuple[Theta, ...], tuple[Beta, ...]]:
    """Extract non-overlapping Alpha, Theta, and tight Beta boxes from a smoothed trajectory."""
    tau = trajectory.tau
    dtheta = trajectory.d2u / (1.0 + trajectory.du * trajectory.du)
    z_eff = _effective_z(trajectory)

    cuts, alphas = _slice_alphas(trajectory, bend_score)
    thetas: list[Theta] = []
    betas: list[Beta] = []

    for alpha in alphas:
        i0 = int(np.searchsorted(tau, alpha.tau_start, side="left"))
        i1 = int(np.searchsorted(tau, alpha.tau_end, side="right")) - 1
        i1 = max(i1, i0)

        beta_spans = _find_beta_spans_in_alpha(dtheta, z_eff, i0, i1)
        if not beta_spans:
            beta_spans = _gentle_curve_fallback(trajectory, dtheta, i0, i1)
        theta_groups = _build_thetas_in_alpha(trajectory, dtheta, beta_spans, i0, i1)

        for tl, tr, local_b_indices in theta_groups:
            theta_idx = len(thetas)
            global_b_indices = tuple(len(betas) + k for k in range(len(local_b_indices)))

            u_theta = trajectory.u[tl : tr + 1]
            n_extrema = _count_slope_extrema(trajectory.du[tl : tr + 1])
            is_periodic = (
                len(local_b_indices) >= _PERIODIC_MIN_BETAS and n_extrema >= _PERIODIC_MIN_EXTREMA
            )
            cycles = max(2, (n_extrema + 1) // 2) if is_periodic else 1
            thetas.append(
                Theta(
                    index=theta_idx,
                    tau_start=float(tau[tl]),
                    tau_end=float(tau[tr]),
                    u_min=float(np.min(u_theta)),
                    u_max=float(np.max(u_theta)),
                    alpha_index=alpha.index,
                    beta_indices=global_b_indices,
                    is_periodic=is_periodic,
                    cycle_count=cycles,
                )
            )

            for local_b_idx in local_b_indices:
                b_l, b_r, b_p, sign_val = beta_spans[local_b_idx]
                u_beta = trajectory.u[b_l : b_r + 1]
                betas.append(
                    Beta(
                        index=len(betas),
                        tau_start=float(tau[b_l]),
                        tau_end=float(tau[b_r]),
                        u_min=float(np.min(u_beta)),
                        u_max=float(np.max(u_beta)),
                        alpha_index=alpha.index,
                        theta_index=theta_idx,
                        u_start=float(trajectory.u[b_l]),
                        u_end=float(trajectory.u[b_r]),
                        tau_peak=float(tau[b_p]),
                        u_peak=float(trajectory.u[b_p]),
                        theta_in=float(np.arctan(trajectory.du[b_l])),
                        theta_out=float(np.arctan(trajectory.du[b_r])),
                        curvature_sign=sign_val,
                        max_z_lin=float(np.max(trajectory.z_lin[b_l : b_r + 1])),
                        max_z_log=float(np.max(trajectory.z_log[b_l : b_r + 1])),
                    )
                )

    return cuts, alphas, tuple(thetas), tuple(betas)
