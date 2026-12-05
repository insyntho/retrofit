"""Two-axis ghost-fleet stability verification (data ghosts + multi-family pen/driver ghosts)."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from retrofit.curve.geometry import (
    compute_frenet,
    compute_log_lens,
    resample_arc_length,
    run_tracer,
)
from retrofit.curve.pen import PenKind, build_pen_path, check_flank_ceiling, estimate_noise
from retrofit.types import FloatArray, TraceData

_PEN_SPECS: tuple[tuple[PenKind, int, int, float], ...] = (
    (PenKind.BSPLINE, 3, 0, 0.35),
    (PenKind.BSPLINE, 3, 1, 0.35),
    (PenKind.BSPLINE, 3, 2, 0.35),
    (PenKind.BSPLINE, 4, 1, 0.35),
    (PenKind.BSPLINE, 4, 2, 0.35),
    (PenKind.FILLET, 2, 0, 0.25),
    (PenKind.FILLET, 2, 0, 0.42),
    (PenKind.PCHIP, 3, 0, 0.35),
)
_SIDE_FORCE_LEVELS: tuple[float, ...] = (2.5, 3.5, 4.5)


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """Two-axis stability consensus across data ghosts (noise + LOO) and pen/driver ghosts."""

    noise: float
    n_data_ghosts: int
    n_pen_ghosts: int
    all_monotonic: bool
    max_ceiling_violation: float
    height_spread: FloatArray
    height_low: FloatArray
    height_high: FloatArray
    bend_mean: FloatArray
    bend_data_spread: FloatArray
    bend_pen_spread: FloatArray
    bend_snr: FloatArray
    bend_agreement: FloatArray
    bend_gate: FloatArray
    bend_gated: FloatArray
    side_jerk_agreement: FloatArray
    side_jerk_gate: FloatArray
    side_jerk_gated: FloatArray
    log_bend_gate: FloatArray
    log_bend_gated: FloatArray
    loo_shocks: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize compact stability summary using plain-English / thing-hyphen keys."""
        max_bend_idx = int(np.argmax(np.abs(self.bend_gated)))
        return {
            "noise": round(self.noise, 5),
            "data-ghosts": self.n_data_ghosts,
            "pen-ghosts": self.n_pen_ghosts,
            "monotonic": self.all_monotonic,
            "ceiling-violation": round(self.max_ceiling_violation, 6),
            "data-spread": round(float(np.mean(self.height_spread)), 5),
            "pen-spread": round(float(np.mean(self.bend_pen_spread)), 4),
            "agreement": round(float(self.bend_agreement[max_bend_idx]), 4),
            "gate": round(float(self.bend_gate[max_bend_idx]), 4),
            "peak-bend-snr": round(float(np.max(self.bend_snr)), 4),
            "peak-bend-gated": round(float(self.bend_gated[max_bend_idx]), 4),
            "max-loo-shock": (
                round(max((item["bend-shock"] for item in self.loo_shocks), default=0.0), 4)
            ),
        }


def _sagitta_relief_weight(
    tau: FloatArray,
    u: FloatArray,
    noise: float,
) -> FloatArray:
    """Downweight microscopic sub-noise curvature blips while keeping real turns near 1."""
    n = tau.size
    sig = max(float(noise), 0.004)
    sag_max = np.zeros(n, dtype=np.float64)
    for frac_w in (0.10, 0.25, 0.50):
        hw = max(3, round(frac_w * n))
        for i in range(n):
            j0 = max(0, i - hw)
            j1 = min(n - 1, i + hw)
            if j1 <= j0 + 1:
                continue
            frac = float(tau[i] - tau[j0]) / max(float(tau[j1] - tau[j0]), 1e-12)
            u_chord = float(u[j0]) + frac * float(u[j1] - u[j0])
            deflect = abs(float(u[i]) - u_chord)
            if deflect > sag_max[i]:
                sag_max[i] = deflect

    sag_snr = sag_max / sig
    w_sag = (sag_snr * sag_snr) / (sag_snr * sag_snr + 2.5 * 2.5)
    relief_snr = float(np.ptp(u)) / sig
    w_rel = (relief_snr**4) / (relief_snr**4 + 7.5**4)
    return w_sag * w_rel


def _axis_gate(
    data_arr: np.ndarray,
    pen_arr: np.ndarray | None,
    *,
    amplitude_weight: FloatArray | None = None,
    snr0: float = 1.5,
) -> dict[str, FloatArray]:
    mu = np.mean(data_arr, axis=0)
    sd_data = np.std(data_arr, axis=0)
    snr = np.abs(mu) / (sd_data + 1e-6)

    agree_data = np.maximum(np.mean(data_arr > 0.0, axis=0), np.mean(data_arr < 0.0, axis=0))
    w_data = np.clip((agree_data - 0.70) / 0.20, 0.0, 1.0) ** 2
    w_snr = (snr * snr) / (snr * snr + snr0 * snr0)

    if pen_arr is not None and pen_arr.shape[0] > 0:
        agree_pen = np.maximum(np.mean(pen_arr > 0.0, axis=0), np.mean(pen_arr < 0.0, axis=0))
        w_pen = np.clip((agree_pen - 0.70) / 0.20, 0.0, 1.0) ** 2
        agree = np.minimum(agree_data, agree_pen)
    else:
        w_pen = np.ones_like(w_data)
        agree = agree_data

    gate = w_data * w_snr * w_pen
    if amplitude_weight is not None:
        gate = gate * amplitude_weight

    return {
        "mean": mu,
        "std": sd_data,
        "snr": snr,
        "agree": agree,
        "gate": gate,
        "gated": gate * mu,
    }


def _eval_ghost_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    tau_ref: FloatArray,
    *,
    pen: PenKind,
    degree: int,
    refine: int,
    radius_frac: float = 0.35,
    n_fine: int,
    n_arc: int,
    cruise_speed: float,
    max_side_force: float,
    max_accel: float,
    max_brake: float,
) -> dict[str, Any]:
    tf, uf = build_pen_path(
        tau_obs,
        u_obs,
        pen=pen,
        degree=degree,
        refine=refine,
        radius_frac=radius_frac,
        n_fine=n_fine,
    )
    ceiling_viol = check_flank_ceiling(tau_obs, u_obs, tf, uf)
    _, ds, dist, ts, us = resample_arc_length(tf, uf, n_arc=n_arc)
    mono = bool(np.all(np.diff(ts) > 0.0))
    fren = compute_frenet(ts, us, ds)
    tr = run_tracer(
        dist,
        fren["bend"],
        cruise_speed=cruise_speed,
        max_side_force=max_side_force,
        max_accel=max_accel,
        max_brake=max_brake,
    )
    lg = compute_log_lens(ts, us, fren["slope"])
    return {
        "monotonic": mono,
        "ceiling_violation": ceiling_viol,
        "u": np.interp(tau_ref, ts, us),
        "speed": np.interp(tau_ref, ts, tr["speed"]),
        "bend": np.interp(tau_ref, ts, fren["bend"]),
        "side_jerk": np.interp(tau_ref, ts, tr["side_jerk"]),
        "log_bend": np.interp(tau_ref, ts, lg["log_bend"]),
    }


def run_ghost_fleet(
    trace: TraceData,
    base_tau: FloatArray,
    base_u: FloatArray,
    base_speed: FloatArray,
    base_bend: FloatArray,
    *,
    pen: PenKind,
    bspline_degree: int,
    bspline_refine: int,
    n_fine: int,
    n_arc: int,
    cruise_speed: float,
    max_side_force: float,
    max_accel: float,
    max_brake: float,
    n_data_ghosts: int,
    include_pen_ghosts: bool,
    ghost_seed: int,
) -> StabilityReport:
    """Evaluate data-noise, leave-one-out, and multi-family pen/driver ghost ensembles."""
    noise = estimate_noise(trace.tau, trace.u_mean, replicate_var=trace.replicate_var)
    rng = np.random.default_rng(ghost_seed)

    all_mono = True
    max_ceil = float(check_flank_ceiling(trace.tau, trace.u_mean, base_tau, base_u))

    data_u: list[FloatArray] = []
    data_bend: list[FloatArray] = []
    data_jerk: list[FloatArray] = []
    data_lbend: list[FloatArray] = []

    n_run = max(4, int(n_data_ghosts))
    for _ in range(n_run):
        u_jit = np.maximum(trace.u_mean + rng.normal(0.0, noise, size=trace.u_mean.size), 1e-3)
        res = _eval_ghost_path(
            trace.tau,
            u_jit,
            base_tau,
            pen=pen,
            degree=bspline_degree,
            refine=bspline_refine,
            n_fine=n_fine,
            n_arc=n_arc,
            cruise_speed=cruise_speed,
            max_side_force=max_side_force,
            max_accel=max_accel,
            max_brake=max_brake,
        )
        all_mono = all_mono and res["monotonic"]
        data_u.append(res["u"])
        data_bend.append(res["bend"])
        data_jerk.append(res["side_jerk"])
        data_lbend.append(res["log_bend"])

    data_u_arr = np.asarray(data_u, dtype=np.float64)
    data_bend_arr = np.asarray(data_bend, dtype=np.float64)
    data_jerk_arr = np.asarray(data_jerk, dtype=np.float64)
    data_lbend_arr = np.asarray(data_lbend, dtype=np.float64)

    pen_bend_list: list[FloatArray] = []
    pen_jerk_list: list[FloatArray] = []
    pen_lbend_list: list[FloatArray] = []

    if include_pen_ghosts:
        for p_kind, p_deg, p_ref, p_rad in _PEN_SPECS:
            for sf_lim in _SIDE_FORCE_LEVELS:
                res = _eval_ghost_path(
                    trace.tau,
                    trace.u_mean,
                    base_tau,
                    pen=p_kind,
                    degree=p_deg,
                    refine=p_ref,
                    radius_frac=p_rad,
                    n_fine=n_fine,
                    n_arc=n_arc,
                    cruise_speed=cruise_speed,
                    max_side_force=sf_lim,
                    max_accel=max_accel,
                    max_brake=max_brake,
                )
                if not (res["monotonic"] and float(res["ceiling_violation"]) <= 1e-6):
                    continue
                all_mono = all_mono and res["monotonic"]
                max_ceil = max(max_ceil, float(res["ceiling_violation"]))
                pen_bend_list.append(res["bend"])
                pen_jerk_list.append(res["side_jerk"])
                pen_lbend_list.append(res["log_bend"])

    pen_bend_arr = np.asarray(pen_bend_list, dtype=np.float64) if pen_bend_list else None
    pen_jerk_arr = np.asarray(pen_jerk_list, dtype=np.float64) if pen_jerk_list else None
    pen_lbend_arr = np.asarray(pen_lbend_list, dtype=np.float64) if pen_lbend_list else None

    amp_weight = _sagitta_relief_weight(base_tau, base_u, noise)
    bend_gate = _axis_gate(data_bend_arr, pen_bend_arr, amplitude_weight=amp_weight)
    jerk_gate = _axis_gate(data_jerk_arr, pen_jerk_arr, amplitude_weight=amp_weight)
    lbend_gate = _axis_gate(data_lbend_arr, pen_lbend_arr, amplitude_weight=amp_weight)

    pen_spread = (
        np.std(pen_bend_arr, axis=0) if pen_bend_arr is not None else np.zeros_like(base_tau)
    )

    loo_shocks: list[dict[str, float]] = []
    if trace.tau.size >= 5:
        for i in range(1, trace.tau.size - 1):
            keep = np.ones(trace.tau.size, dtype=bool)
            keep[i] = False
            res_loo = _eval_ghost_path(
                trace.tau[keep],
                trace.u_mean[keep],
                base_tau,
                pen=pen,
                degree=bspline_degree,
                refine=bspline_refine,
                n_fine=n_fine,
                n_arc=n_arc,
                cruise_speed=cruise_speed,
                max_side_force=max_side_force,
                max_accel=max_accel,
                max_brake=max_brake,
            )
            all_mono = all_mono and res_loo["monotonic"]
            loo_shocks.append(
                {
                    "index": float(i),
                    "time": float(trace.tau[i]),
                    "height": float(trace.u_mean[i]),
                    "height-shift": float(np.max(np.abs(base_u - res_loo["u"]))),
                    "speed-shift": float(np.max(np.abs(base_speed - res_loo["speed"]))),
                    "bend-shock": float(np.max(np.abs(base_bend - res_loo["bend"]))),
                }
            )

    return StabilityReport(
        noise=noise,
        n_data_ghosts=n_run,
        n_pen_ghosts=len(pen_bend_list),
        all_monotonic=all_mono,
        max_ceiling_violation=max_ceil,
        height_spread=np.std(data_u_arr, axis=0),
        height_low=np.percentile(data_u_arr, 5.0, axis=0),
        height_high=np.percentile(data_u_arr, 95.0, axis=0),
        bend_mean=bend_gate["mean"],
        bend_data_spread=bend_gate["std"],
        bend_pen_spread=pen_spread,
        bend_snr=bend_gate["snr"],
        bend_agreement=bend_gate["agree"],
        bend_gate=bend_gate["gate"],
        bend_gated=bend_gate["gated"],
        side_jerk_agreement=jerk_gate["agree"],
        side_jerk_gate=jerk_gate["gate"],
        side_jerk_gated=jerk_gate["gated"],
        log_bend_gate=lbend_gate["gate"],
        log_bend_gated=lbend_gate["gated"],
        loo_shocks=tuple(loo_shocks),
    )
