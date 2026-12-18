"""Fixed 6-Test Honest Gauntlet comparing Hadron vs Cubic Spline, PCHIP, and Helium.

Tests the exact pathologies where classical splines struggle or overfit:
1. ``exp_boundary``     — ``exp(-3t)`` on 6 sparse dots (natural spline ``f''(0)=0`` bias)
2. ``zero_cliff``       — ``(0,1), (1,0), (2,0), (3,0)`` (Gibbs ringing & ``y < 0`` crash)
3. ``unseen_peak``      — Real ``03_biexp_pk.csv`` with peak ``(1.5, 7.69)`` masked (PCHIP chops it)
4. ``noisy_line``       — 14 noisy dots along a straight line (prevents slalom overfitting)
5. ``damped_wave``      — Real ``04_decay_wave.csv`` with crest & trough masked! (smooth inertia)
6. ``remifentanil``     — Real ``Remifentanil.csv`` Subject 1 around infusion stop (C0 switch)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hadron.baselines import BaselineCurve, evaluate_baselines
from hadron.gauge import GaugeSlice, make_gauge
from hadron.ode_tree import Trajectory

_REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_DATA_DIR: Path = _REPO_ROOT / "data"
GAUNTLET_GRID: np.ndarray = np.linspace(0.0, 1.0, 160, dtype=np.float64)


@dataclass(frozen=True)
class GauntletCase:
    """Single canonical benchmark curve with optional ground truth & hidden checkpoints."""

    id: str
    title: str
    subtitle: str
    gauge: GaugeSlice
    grid: np.ndarray
    y_true: np.ndarray | None  # exact clean curve on ``grid`` if known analytically
    hidden_tau: np.ndarray  # masked validation checkpoints in [0, 1]
    hidden_y: np.ndarray  # normalized true heights at ``hidden_tau``
    expected_hinges: int
    zero_mask: np.ndarray  # True where true curve is flat y == 0
    kink_tau: float | None = None


def _load_xy_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts: list[float] = []
    ys: list[float] = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals = list(row.values())
            if len(vals) >= 2 and vals[0] != "" and vals[1] != "":
                ts.append(float(vals[0]))
                ys.append(float(vals[1]))
    return np.array(ts, dtype=np.float64), np.array(ys, dtype=np.float64)


def _load_remifentanil_s1() -> tuple[np.ndarray, np.ndarray]:
    path = _DATA_DIR / "real" / "Remifentanil.csv"
    ts: list[float] = []
    ys: list[float] = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("Subject") == "1" and row.get("conc", "") != "":
                ts.append(float(row["Time"]))
                ys.append(float(row["conc"]))
    return np.array(ts, dtype=np.float64), np.array(ys, dtype=np.float64)


def build_gauntlet() -> list[GauntletCase]:
    """Construct the deterministic 6-curve Gauntlet benchmark suite."""
    grid = GAUNTLET_GRID
    cases: list[GauntletCase] = []

    # 1. exp(-3t) boundary curvature test
    t_exp = np.array([0.0, 0.15, 0.35, 0.65, 1.1, 1.8], dtype=np.float64)
    y_exp = np.exp(-3.0 * t_exp)
    g_exp = make_gauge(t_exp, y_exp, infer_origin=False, name="exp_boundary")
    y_true_exp = np.exp(-3.0 * (grid * g_exp.t_max)) / g_exp.y_max
    hid_t_exp = np.array([0.075, 0.25, 0.50], dtype=np.float64)
    cases.append(
        GauntletCase(
            id="exp_boundary",
            title="exp(-3t) Boundary",
            subtitle="Tests natural-spline f''(0)=0 flattening at t=0",
            gauge=g_exp,
            grid=grid,
            y_true=y_true_exp,
            hidden_tau=hid_t_exp / g_exp.t_max,
            hidden_y=np.exp(-3.0 * hid_t_exp) / g_exp.y_max,
            expected_hinges=0,
            zero_mask=np.zeros_like(grid, dtype=bool),
        )
    )

    # 2. Zero-cliff (0,1), (1,0), (2,0), (3,0)
    t_zc = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    y_zc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    g_zc = make_gauge(t_zc, y_zc, infer_origin=False, name="zero_cliff")
    y_true_zc = np.where(grid <= 1.0 / 3.0, 1.0 - 3.0 * grid, 0.0)
    cases.append(
        GauntletCase(
            id="zero_cliff",
            title="Zero-Floor Cliff",
            subtitle="(0,1),(1,0),(2,0),(3,0) — tests y>=0 wall & anti-ringing",
            gauge=g_zc,
            grid=grid,
            y_true=y_true_zc,
            hidden_tau=np.array([0.5, 0.8333333333], dtype=np.float64),
            hidden_y=np.array([0.0, 0.0], dtype=np.float64),
            expected_hinges=1,
            zero_mask=grid >= (1.0 / 3.0),
            kink_tau=1.0 / 3.0,
        )
    )

    # 3. Unseen Peak — real 03_biexp_pk.csv with the true peak (1.5, 7.69) & (2.0, 7.64) hidden!
    t_pk_all, y_pk_all = _load_xy_csv(_DATA_DIR / "examples" / "03_biexp_pk.csv")
    # Keep sparse visible subset straddling the peak (drop t=1.5 peak and t=6.0 mid-tail)
    hide_pk = np.array([3, 7], dtype=np.int64)  # t=1.5 (peak 7.69!) and t=6.0 (4.07)
    vis_pk = np.ones(len(t_pk_all), dtype=bool)
    vis_pk[hide_pk] = False
    g_pk = make_gauge(t_pk_all[vis_pk], y_pk_all[vis_pk], infer_origin=True, name="unseen_peak")
    cases.append(
        GauntletCase(
            id="unseen_peak",
            title="Unseen PK Peak",
            subtitle="03_biexp_pk with peak (t=1.5) hidden — PCHIP chops it flat",
            gauge=g_pk,
            grid=grid,
            y_true=None,
            hidden_tau=t_pk_all[hide_pk] / g_pk.t_max,
            hidden_y=y_pk_all[hide_pk] / g_pk.y_max,
            expected_hinges=0,
            zero_mask=np.zeros_like(grid, dtype=bool),
        )
    )

    # 4. Noisy straight line (deterministic seed, 14 dots)
    rng_nl = np.random.default_rng(2026)
    t_nl = np.linspace(0.0, 10.0, 14, dtype=np.float64)
    y_nl_clean = 2.0 + 0.65 * t_nl
    y_nl_obs = np.maximum(y_nl_clean + rng_nl.normal(0.0, 0.38, size=len(t_nl)), 0.05)
    g_nl = make_gauge(t_nl, y_nl_obs, infer_origin=False, name="noisy_line")
    y_true_nl = (2.0 + 0.65 * (grid * g_nl.t_max)) / g_nl.y_max
    cases.append(
        GauntletCase(
            id="noisy_line",
            title="Noisy Straight Line",
            subtitle="14 jittery dots — tests noise damping vs overfitting slalom",
            gauge=g_nl,
            grid=grid,
            y_true=y_true_nl,
            hidden_tau=np.linspace(0.1, 0.9, 9, dtype=np.float64),
            hidden_y=(2.0 + 0.65 * (np.linspace(0.1, 0.9, 9) * g_nl.t_max)) / g_nl.y_max,
            expected_hinges=0,
            zero_mask=np.zeros_like(grid, dtype=bool),
        )
    )

    # 5. Sparse damped wave — real 04_decay_wave.csv with crest (t=5.1) & trough (t=8.4) hidden!
    t_wv_all, y_wv_all = _load_xy_csv(_DATA_DIR / "examples" / "04_decay_wave.csv")
    hide_wv = np.array([6, 10], dtype=np.int64)  # t=5.1 (crest 3.30) and t=8.4 (trough 1.15)
    vis_wv = np.ones(len(t_wv_all), dtype=bool)
    vis_wv[hide_wv] = False
    g_wv = make_gauge(t_wv_all[vis_wv], y_wv_all[vis_wv], infer_origin=False, name="damped_wave")
    cases.append(
        GauntletCase(
            id="damped_wave",
            title="Damped Wave (Masked)",
            subtitle="04_decay_wave with crest & trough hidden — smooth inertia",
            gauge=g_wv,
            grid=grid,
            y_true=None,
            hidden_tau=t_wv_all[hide_wv] / g_wv.t_max,
            hidden_y=y_wv_all[hide_wv] / g_wv.y_max,
            expected_hinges=0,
            zero_mask=np.zeros_like(grid, dtype=bool),
        )
    )

    # 6. Remifentanil Subject 1 — real C0 infusion stop at t = 20 min!
    t_rm_all, y_rm_all = _load_remifentanil_s1()
    # Select sparse realistic subset (12 dots) preserving t=20.05 infusion stop, hold out rest!
    keep_idx = np.array([0, 3, 6, 11, 15, 16, 18, 22, 27, 33, 39, 46], dtype=np.int64)
    keep_idx = keep_idx[keep_idx < len(t_rm_all)]
    vis_rm = np.zeros(len(t_rm_all), dtype=bool)
    vis_rm[keep_idx] = True
    g_rm = make_gauge(t_rm_all[vis_rm], y_rm_all[vis_rm], infer_origin=True, name="remifentanil")
    hid_rm_mask = ~vis_rm
    cases.append(
        GauntletCase(
            id="remifentanil",
            title="Remifentanil C0 Switch",
            subtitle="Real PK infusion stop at t=20 min (35 held-out dots!)",
            gauge=g_rm,
            grid=grid,
            y_true=None,
            hidden_tau=t_rm_all[hid_rm_mask] / g_rm.t_max,
            hidden_y=y_rm_all[hid_rm_mask] / g_rm.y_max,
            expected_hinges=1,
            zero_mask=np.zeros_like(grid, dtype=bool),
            kink_tau=float(t_rm_all[16] / g_rm.t_max),
        )
    )

    return cases


def _curve_inflections(grid: np.ndarray, f: np.ndarray) -> int:
    d1 = np.gradient(f, grid)
    d2 = np.gradient(d1, grid)
    scale = max(float(np.max(np.abs(d2))), 1.0)
    thresh = 0.03 * scale
    signs = np.where(d2 > thresh, 1, np.where(d2 < -thresh, -1, 0))
    nz = signs[signs != 0]
    return int(np.sum(nz[1:] != nz[:-1])) if nz.size > 1 else 0


@dataclass
class CaseMetrics:
    """Quantitative comparison metrics for one curve on one Gauntlet case."""

    method: str
    hidden_rmse: float
    true_rmse: float | None
    min_val: float
    zero_ring: float  # max |f| on flat zero_mask stretches
    inflections: int


def score_curve_on_case(
    case: GauntletCase,
    method: str,
    f_grid: np.ndarray,
    f_hidden: np.ndarray,
    *,
    min_raw: float | None = None,
) -> CaseMetrics:
    """Compute honest metrics for any curve evaluated on ``case.grid`` & ``case.hidden_tau``."""
    hid_rmse = (
        float(np.sqrt(np.mean((f_hidden - case.hidden_y) ** 2)))
        if case.hidden_tau.size > 0
        else 0.0
    )
    true_rmse = (
        float(np.sqrt(np.mean((f_grid - case.y_true) ** 2)))
        if case.y_true is not None
        else None
    )
    zero_ring = (
        float(np.max(np.abs(f_grid[case.zero_mask]))) if np.any(case.zero_mask) else 0.0
    )
    m_val = float(np.min(f_grid)) if min_raw is None else float(min_raw)
    return CaseMetrics(
        method=method,
        hidden_rmse=hid_rmse,
        true_rmse=true_rmse,
        min_val=m_val,
        zero_ring=zero_ring,
        inflections=_curve_inflections(case.grid, f_grid),
    )


def score_baselines_on_case(
    case: GauntletCase,
) -> tuple[dict[str, BaselineCurve], dict[str, CaseMetrics]]:
    """Evaluate and score Cubic Spline, PCHIP, and Helium Tension Spline on ``case``."""
    bases = evaluate_baselines(case.gauge, case.grid)
    metrics: dict[str, CaseMetrics] = {}
    for key, bc in bases.items():
        f_hid = (
            np.interp(case.hidden_tau, case.grid, bc.f)
            if case.hidden_tau.size > 0
            else np.zeros(0)
        )
        metrics[key] = score_curve_on_case(
            case, bc.name, bc.f, f_hid, min_raw=bc.min_raw
        )
    return bases, metrics


def score_trajectory_on_case(
    case: GauntletCase,
    traj: Trajectory,
    method: str = "Hadron ODE",
) -> CaseMetrics:
    """Score a single symbolic ODE ``Trajectory`` on ``case``."""
    f_grid = np.maximum(traj.eval(case.grid), 0.0)
    f_hid = (
        np.maximum(traj.eval(case.hidden_tau), 0.0)
        if case.hidden_tau.size > 0
        else np.zeros(0)
    )
    return score_curve_on_case(case, method, f_grid, f_hid, min_raw=traj.y_min)
