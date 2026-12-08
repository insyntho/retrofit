"""Monte-Carlo separability matrix for compositional ``Rune(y, x, m, osc)`` over the frontier.

Measures full-frontier 3-way verdicts (``rune`` / ``underdetermined`` / ``invalid``),
per-factor identifiability (``y``, ``x``, ``m``, ``osc``, ``chart``) from AICc confidence sets,
and pairwise separation at sparse sample counts (default ``n = 7, 10, 15, 25``) and realistic
observation noise (default 4.5% of amplitude).

Usage:
    uv run python eval/rune_separability.py --curves-per-case 40 --noise 0.045
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from lib.io.contract import build_trace
from src.gen.labeler.families import build_form, frontier_runes
from src.gen.labeler.label import (
    WindowLabel,
    factor_confidence_sets,
    fit_rune,
    observations,
    required_margin,
    verdict_from_margins,
)
from src.gen.recipes import sample_truth_recipe
from src.gen.sampling import _strictly_increasing_tau, add_observation_noise
from src.gen.types import Chart, Rune, XAxis, YAxis

DEFAULT_N_LIST: tuple[int, ...] = (7, 10, 15, 25)


@dataclass(frozen=True, slots=True)
class EvalCaseSpec:
    """One synthetic benchmark case mapped to its true compositional ``Rune(y, x, m, osc)``."""

    name: str
    rune: Rune
    variant: str | None = None


def benchmark_cases() -> tuple[EvalCaseSpec, ...]:
    """All frontier runes, splitting ``log:plain:m2`` into ``biexp`` and ``pulse`` sub-cases."""
    two_exp = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    out: list[EvalCaseSpec] = []
    for r in frontier_runes():
        if r == two_exp:
            out.append(EvalCaseSpec("log:plain:m2(biexp)", r, variant="biexp"))
            out.append(EvalCaseSpec("log:plain:m2(pulse)", r, variant="pulse"))
        else:
            out.append(EvalCaseSpec(r.key, r, variant=None))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class CurveOutcome:
    """Fits, verdicts, and factor-level identifiability for one synthetic curve."""

    case_name: str
    true_rune: Rune
    verdict: WindowLabel
    reason: str
    pair_status: dict[Rune, str]
    chart_separated: bool
    plausible_set: tuple[Rune, ...]
    y_identified: bool
    x_identified: bool
    m_identified: bool
    osc_identified: bool
    sign_correct: bool | None = None


def _sample_n_timestamps(rng: np.random.Generator, n_pts: int) -> np.ndarray:
    """Sample n_pts strictly increasing timestamps (50% uniform-jitter, 50% front-loaded)."""
    t0 = float(rng.uniform(0.0, 5.0))
    span = float(10.0 ** rng.uniform(0.6, 2.2))
    if rng.random() < 0.5:
        grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        jitter = rng.uniform(-0.28 / n_pts, 0.28 / n_pts, size=n_pts)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        tau = _strictly_increasing_tau(grid + jitter)
    else:
        r0 = float(rng.uniform(0.010, 0.035))
        geom = np.geomspace(r0, 1.0, n_pts - 1, dtype=np.float64)
        tau = np.concatenate([[0.0], geom])
        jitter = rng.normal(0.0, 0.05, size=n_pts) * tau
        jitter[0] = 0.0
        jitter[-1] = 0.0
        tau = _strictly_increasing_tau(tau + jitter)
    return t0 + tau * span


def _eval_one_curve(args: tuple[EvalCaseSpec, int, float, float, int]) -> CurveOutcome:
    spec, n_pts, noise_frac, delta, seed = args
    true_rune = spec.rune
    rng = np.random.default_rng(seed)
    frontier = frontier_runes()

    for _ in range(25):
        t_obs = _sample_n_timestamps(rng, n_pts)
        t_dense = np.linspace(float(t_obs[0]), float(t_obs[-1]), 128, dtype=np.float64)
        rec = sample_truth_recipe(true_rune, rng, t_obs, t_dense, variant=spec.variant)
        y_clean = np.asarray(rec["y_obs"], dtype=np.float64)
        if not np.all(np.isfinite(y_clean)) or float(np.max(y_clean)) <= 1e-6:
            continue
        y_noisy = add_observation_noise(rng, y_clean, noise_frac=noise_frac, n_replicates=1)
        if not np.all(np.isfinite(y_noisy)) or float(np.max(y_noisy)) <= 1e-6:
            continue
        trace = build_trace(t_obs, y_noisy, output_name="Y")
        amp = max(float(np.ptp(y_clean)), 0.1 * float(np.max(y_clean)), 1e-6)
        sigma_u = float(noise_frac * amp / max(trace.scale.y_scale, 1e-9))
        break
    else:
        raise RuntimeError(f"Failed to sample valid trace for {spec.name}")

    tau_obs, u_obs = observations(trace)
    sigma2 = max(sigma_u * sigma_u, 1e-8)
    var_floor = 0.1 * sigma2

    def _evaluable(r: Rune) -> bool:
        return n_pts - (build_form(r).n_params + 1) - 1 > 0

    fits = {r: fit_rune(r, tau_obs, u_obs, var_floor) for r in frontier if _evaluable(r)}
    t_fit = fits.get(true_rune)

    pair_status: dict[Rune, str] = {}
    margins: dict[Rune, float] = {}
    for rival in frontier:
        if rival == true_rune:
            continue
        r_fit = fits.get(rival)
        if (
            t_fit is None
            or r_fit is None
            or not np.isfinite(t_fit.aicc)
            or not np.isfinite(r_fit.aicc)
        ):
            margins[rival] = float("nan")
            pair_status[rival] = "undef"
            continue
        m = float(r_fit.aicc - t_fit.aicc)
        margins[rival] = m
        req = required_margin(true_rune, rival, delta)
        if m >= req:
            pair_status[rival] = "pass"
        elif m <= -delta:
            pair_status[rival] = "rival-wins"
        else:
            pair_status[rival] = "tie"

    if t_fit is None or not np.isfinite(t_fit.aicc):
        verdict = WindowLabel.UNDERDETERMINED
        reason = "target-not-evaluable"
    elif any(not np.isfinite(m) for m in margins.values()):
        verdict = WindowLabel.UNDERDETERMINED
        reason = "rival-not-evaluable"
    elif t_fit.rss / (max(n_pts - t_fit.n_params, 1) * sigma2) > 3.0:
        verdict = WindowLabel.INVALID
        reason = "target-misfit"
    else:
        verdict = verdict_from_margins(true_rune, margins, delta)
        reason = {
            WindowLabel.RUNE: "target-wins",
            WindowLabel.INVALID: "rival-wins",
            WindowLabel.UNDERDETERMINED: "too-close",
        }[verdict]

    conf = factor_confidence_sets(tuple(fits.values()), delta=delta)
    finite_fits = {r: f.aicc for r, f in fits.items() if np.isfinite(f.aicc)}
    same_chart = [sc for r, sc in finite_fits.items() if r.chart is true_rune.chart]
    other_chart = [sc for r, sc in finite_fits.items() if r.chart is not true_rune.chart]
    if same_chart and other_chart:
        req_chart = 0.0 if true_rune.chart is Chart.PLAIN else delta
        chart_sep = (min(other_chart) - min(same_chart)) >= req_chart
    else:
        chart_sep = False

    sign_ok: bool | None = None
    if spec.variant in ("biexp", "pulse") and t_fit is not None and t_fit.size_params.size >= 2:
        same_sign = float(t_fit.size_params[0]) * float(t_fit.size_params[1]) > 0.0
        sign_ok = same_sign == (spec.variant == "biexp")

    return CurveOutcome(
        case_name=spec.name,
        true_rune=true_rune,
        verdict=verdict,
        reason=reason,
        pair_status=pair_status,
        chart_separated=chart_sep,
        plausible_set=conf.runes,
        y_identified=conf.y_axes == {true_rune.y},
        x_identified=conf.x_axes == {true_rune.x},
        m_identified=conf.m_values == {true_rune.m},
        osc_identified=conf.osc_values == {true_rune.osc},
        sign_correct=sign_ok,
    )


def run_separability_study(
    *,
    n_list: tuple[int, ...] = DEFAULT_N_LIST,
    curves_per_case: int = 40,
    noise_frac: float = 0.045,
    delta: float = 4.0,
    seed: int = 2026,
    n_jobs: int | None = None,
) -> dict[int, list[CurveOutcome]]:
    """Run Monte-Carlo separability matrix across all n in n_list."""
    workers = n_jobs if n_jobs is not None else max(1, os.cpu_count() or 2)
    cases = benchmark_cases()
    results: dict[int, list[CurveOutcome]] = {}
    root_ss = np.random.SeedSequence(seed)

    for n_pts in n_list:
        child_seeds = root_ss.spawn(len(cases) * curves_per_case)
        tasks: list[tuple[EvalCaseSpec, int, float, float, int]] = []
        idx = 0
        for spec in cases:
            for _ in range(curves_per_case):
                s = int(child_seeds[idx].generate_state(1)[0])
                tasks.append((spec, n_pts, noise_frac, delta, s))
                idx += 1
        if workers == 1:
            outcomes = [_eval_one_curve(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_eval_one_curve, tasks))
        results[n_pts] = outcomes
    return results


def _short(r: Rune) -> str:
    return {
        "plain:plain:m1": "p:p:1",
        "plain:log:m1": "p:l:1",
        "log:plain:m1": "l:p:1",
        "log:log:m1": "l:l:1",
        "logit:plain:m1": "s:p:1",
        "logit:log:m1": "s:l:1",
        "log:plain:m2": "l:p:2",
        "plain:plain:m1:osc": "p:osc",
        "log:plain:m1:osc": "l:osc",
    }.get(r.key, r.key)


def format_report(
    results: dict[int, list[CurveOutcome]],
    *,
    noise_frac: float,
    delta: float,
) -> str:
    """Format a compact markdown report with verdicts, factor ID, and pairwise separation."""
    frontier = frontier_runes()
    cases = benchmark_cases()
    lines: list[str] = [
        f"# Compositional Rune(y, x, m, osc) Separability "
        f"(noise={noise_frac * 100:.1f}%, delta={delta:g})",
        "",
    ]
    for n_pts, outcomes in results.items():
        by_case: dict[str, list[CurveOutcome]] = {c.name: [] for c in cases}
        for o in outcomes:
            by_case[o.case_name].append(o)

        lines.append(f"## n = {n_pts} dots ({len(outcomes) // len(cases)} curves/case)")
        lines.append("")
        lines.append("### Full-frontier verdicts & factor-level identifiability")
        lines.append(
            "| case | %RUNE | %UNDET | %INV | `y` ID | `x` ID | "
            "`m` ID | `osc` ID | %chart | avg |S| | c1*c2 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for spec in cases:
            rows = by_case[spec.name]
            cnt = len(rows)
            p_rune = 100.0 * sum(o.verdict is WindowLabel.RUNE for o in rows) / cnt
            p_und = 100.0 * sum(o.verdict is WindowLabel.UNDERDETERMINED for o in rows) / cnt
            p_inv = 100.0 * sum(o.verdict is WindowLabel.INVALID for o in rows) / cnt
            p_y = 100.0 * sum(o.y_identified for o in rows) / cnt
            p_x = 100.0 * sum(o.x_identified for o in rows) / cnt
            p_m = 100.0 * sum(o.m_identified for o in rows) / cnt
            p_osc = 100.0 * sum(o.osc_identified for o in rows) / cnt
            p_ch = 100.0 * sum(o.chart_separated for o in rows) / cnt
            avg_s = float(np.mean([len(o.plausible_set) for o in rows]))
            signs = [o.sign_correct for o in rows if o.sign_correct is not None]
            s_col = f"{100.0 * sum(signs) / len(signs):5.1f}%" if signs else "  —  "
            lines.append(
                f"| `{spec.name}` | {p_rune:5.1f}% | {p_und:5.1f}% | {p_inv:5.1f}% | "
                f"{p_y:5.1f}% | {p_x:5.1f}% | {p_m:5.1f}% | {p_osc:5.1f}% | "
                f"{p_ch:5.1f}% | {avg_s:4.2f} | {s_col} |"
            )

        lines.append("")
        lines.append("### Pairwise % separation P(row beats col by required margin)")
        hdr = "| true \\\\ rival | " + " | ".join(_short(r) for r in frontier) + " |"
        sep = "|---|" + "|".join("---:" for _ in frontier) + "|"
        lines.extend([hdr, sep])
        for spec in cases:
            rows = by_case[spec.name]
            cells: list[str] = []
            for rival in frontier:
                if rival == spec.rune:
                    cells.append("—")
                else:
                    statuses = [o.pair_status[rival] for o in rows]
                    n_undef = sum(s == "undef" for s in statuses)
                    if n_undef == len(statuses):
                        cells.append("undef")
                    else:
                        p_pass = 100.0 * sum(s == "pass" for s in statuses) / len(statuses)
                        cells.append(f"{p_pass:4.0f}%")
            lines.append(f"| `{spec.name}` | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Compositional Rune(y, x, m, osc) separability")
    parser.add_argument("--curves-per-case", type=int, default=40)
    parser.add_argument("--noise", type=float, default=0.045)
    parser.add_argument("--delta", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--n-csv", type=str, default="7,10,15,25")
    args = parser.parse_args(argv)

    n_list = tuple(int(x.strip()) for x in args.n_csv.split(",") if x.strip())
    results = run_separability_study(
        n_list=n_list,
        curves_per_case=args.curves_per_case,
        noise_frac=args.noise,
        delta=args.delta,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    print(format_report(results, noise_frac=args.noise, delta=args.delta))
    return {"n_list": n_list, "curves_per_case": args.curves_per_case}


if __name__ == "__main__":
    main()
