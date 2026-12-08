"""Monte-Carlo separability matrix across the conference rune set.

Measures pairwise AICc separation, full-catalog 3-way verdicts (type / underdetermined /
invalid), and nucleus-level separability at sparse sample counts (n = 6, 10, 15, 25) and
realistic observation noise (default 4.5% of amplitude).

Usage:
    uv run python eval/rune_separability.py --curves-per-rune 40 --noise 0.045
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from lib.io.contract import build_trace
from src.gen.labeler.label import (
    WindowLabel,
    fit_rune,
    observations,
    required_margin,
    verdict_from_margins,
)
from src.gen.recipes import sample_truth_recipe
from src.gen.sampling import _strictly_increasing_tau, add_observation_noise
from src.gen.types import CONFERENCE_RUNES, Nucleus, RuneSpec

DEFAULT_N_LIST: tuple[int, ...] = (6, 10, 15, 25)


@dataclass(frozen=True, slots=True)
class CurveOutcome:
    """Fits and verdicts for one synthetic curve evaluated against all conference runes."""

    true_rune: RuneSpec
    verdict: WindowLabel
    reason: str
    # rival -> "pass" | "tie" | "rival-wins" | "undef"
    pair_status: dict[RuneSpec, str]
    # True if every rune from a *different* nucleus is beaten (ignoring within-nucleus rivals)
    nucleus_separated: bool
    # Set of runes within delta of the best finite AICc (confidence set proxy)
    plausible_set: tuple[RuneSpec, ...]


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


def _eval_one_curve(args: tuple[RuneSpec, int, float, float, int]) -> CurveOutcome:
    true_rune, n_pts, noise_frac, delta, seed = args
    rng = np.random.default_rng(seed)

    for _ in range(25):
        t_obs = _sample_n_timestamps(rng, n_pts)
        t_dense = np.linspace(float(t_obs[0]), float(t_obs[-1]), 128, dtype=np.float64)
        rec = sample_truth_recipe(true_rune, rng, t_obs, t_dense)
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
        raise RuntimeError(f"Failed to sample valid trace for {true_rune}")

    from src.gen.labeler.families import FAMILIES

    tau_obs, u_obs = observations(trace)
    sigma2 = max(sigma_u * sigma_u, 1e-8)
    var_floor = 0.1 * sigma2

    def _evaluable(r: RuneSpec) -> bool:
        return any(n_pts - (f.n_params + 1) - 1 > 0 for f in FAMILIES[r])

    fits = {r: fit_rune(r, tau_obs, u_obs, var_floor) for r in CONFERENCE_RUNES if _evaluable(r)}
    t_fit = fits.get(true_rune)

    pair_status: dict[RuneSpec, str] = {}
    margins: dict[RuneSpec, float] = {}
    for rival in CONFERENCE_RUNES:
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

    # Full-catalog verdict
    if t_fit is None or not np.isfinite(t_fit.aicc):
        verdict = WindowLabel.UNDERDETERMINED
        reason = "target-not-evaluable"
    elif t_fit.rss / (max(n_pts - t_fit.n_params, 1) * sigma2) > 3.0:
        verdict = WindowLabel.INVALID
        reason = "target-misfit"
    elif any(not np.isfinite(m) for m in margins.values()):
        verdict = WindowLabel.UNDERDETERMINED
        reason = "rival-not-evaluable"
    else:
        verdict = verdict_from_margins(true_rune, margins, delta)
        reason = {
            WindowLabel.TYPE: "target-wins",
            WindowLabel.INVALID: "rival-wins",
            WindowLabel.UNDERDETERMINED: "too-close",
        }[verdict]

    # Nucleus separation: best finite fit in true nucleus beats best foreign-nucleus fit.
    finite_fits = {r: f.aicc for r, f in fits.items() if np.isfinite(f.aicc)}
    if finite_fits:
        best_aicc = min(finite_fits.values())
        plausible = tuple(r for r, sc in finite_fits.items() if sc - best_aicc <= delta)
    else:
        plausible = ()

    same_nuc = [sc for r, sc in finite_fits.items() if r.nucleus is true_rune.nucleus]
    other_nuc = [sc for r, sc in finite_fits.items() if r.nucleus is not true_rune.nucleus]
    if same_nuc and other_nuc:
        # True nucleus wins when its best AICc beats every foreign nucleus by delta
        # (or >= 0 for PLAIN, which nests inside the others).
        req_nuc = 0.0 if true_rune.nucleus is Nucleus.PLAIN else delta
        nucleus_sep = (min(other_nuc) - min(same_nuc)) >= req_nuc
    else:
        nucleus_sep = False

    return CurveOutcome(
        true_rune=true_rune,
        verdict=verdict,
        reason=reason,
        pair_status=pair_status,
        nucleus_separated=nucleus_sep,
        plausible_set=plausible,
    )


def run_separability_study(
    *,
    n_list: tuple[int, ...] = DEFAULT_N_LIST,
    curves_per_rune: int = 40,
    noise_frac: float = 0.045,
    delta: float = 4.0,
    seed: int = 2026,
    n_jobs: int | None = None,
) -> dict[int, list[CurveOutcome]]:
    """Run Monte-Carlo separability matrix across all n in n_list."""
    workers = n_jobs if n_jobs is not None else max(1, os.cpu_count() or 2)
    results: dict[int, list[CurveOutcome]] = {}
    root_ss = np.random.SeedSequence(seed)

    for n_pts in n_list:
        child_seeds = root_ss.spawn(len(CONFERENCE_RUNES) * curves_per_rune)
        tasks: list[tuple[RuneSpec, int, float, float, int]] = []
        idx = 0
        for rune in CONFERENCE_RUNES:
            for _ in range(curves_per_rune):
                s = int(child_seeds[idx].generate_state(1)[0])
                tasks.append((rune, n_pts, noise_frac, delta, s))
                idx += 1
        if workers == 1:
            outcomes = [_eval_one_curve(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_eval_one_curve, tasks))
        results[n_pts] = outcomes
    return results


def _short(r: RuneSpec) -> str:
    return {
        "plain": "plain",
        "plain-log-x": "p-logx",
        "log-height": "lh-1",
        "log-height-log-x": "lh-logx",
        "log-height-2-pos": "lh-2+",
        "log-height-2-neg": "lh-2-",
        "logit": "logit",
        "logit-log-x": "lgt-lx",
    }[r.key]


def format_report(
    results: dict[int, list[CurveOutcome]],
    *,
    noise_frac: float,
    delta: float,
) -> str:
    """Format a compact markdown-friendly separability report."""
    lines: list[str] = [
        f"# Rune Separability Matrix (noise={noise_frac * 100:.1f}%, delta={delta:g})",
        "",
    ]
    for n_pts, outcomes in results.items():
        by_rune: dict[RuneSpec, list[CurveOutcome]] = {r: [] for r in CONFERENCE_RUNES}
        for o in outcomes:
            by_rune[o.true_rune].append(o)

        lines.append(f"## n = {n_pts} dots ({len(outcomes) // len(CONFERENCE_RUNES)} curves/rune)")
        lines.append("")
        lines.append("### Full-catalog verdicts & nucleus separation")
        lines.append(
            "| true rune | %TYPE | %UNDET | %INV | %undef-rival | %nucleus-sep | avg |set| |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in CONFERENCE_RUNES:
            rows = by_rune[r]
            m = len(rows)
            p_type = 100.0 * sum(o.verdict is WindowLabel.TYPE for o in rows) / m
            p_und = 100.0 * sum(o.verdict is WindowLabel.UNDERDETERMINED for o in rows) / m
            p_inv = 100.0 * sum(o.verdict is WindowLabel.INVALID for o in rows) / m
            p_undef = (
                100.0
                * sum(o.reason in ("target-not-evaluable", "rival-not-evaluable") for o in rows)
                / m
            )
            p_nuc = 100.0 * sum(o.nucleus_separated for o in rows) / m
            avg_set = float(np.mean([len(o.plausible_set) for o in rows]))
            lines.append(
                f"| `{r.key}` | {p_type:5.1f}% | {p_und:5.1f}% | {p_inv:5.1f}% | "
                f"{p_undef:5.1f}% | {p_nuc:5.1f}% | {avg_set:4.2f} |"
            )

        lines.append("")
        lines.append("### Pairwise % separation P(row beats col by required margin)")
        hdr = "| true \\\\ rival | " + " | ".join(_short(r) for r in CONFERENCE_RUNES) + " |"
        sep = "|---|" + "|".join("---:" for _ in CONFERENCE_RUNES) + "|"
        lines.append(hdr)
        lines.append(sep)
        for r_true in CONFERENCE_RUNES:
            rows = by_rune[r_true]
            m = len(rows)
            cells: list[str] = []
            for r_riv in CONFERENCE_RUNES:
                if r_riv == r_true:
                    cells.append("—")
                else:
                    n_undef = sum(o.pair_status[r_riv] == "undef" for o in rows)
                    if n_undef == m:
                        cells.append("undef")
                    else:
                        pct = 100.0 * sum(o.pair_status[r_riv] == "pass" for o in rows) / m
                        cells.append(f"{pct:4.0f}%")
            lines.append(f"| `{_short(r_true)}` | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves-per-rune", type=int, default=40)
    parser.add_argument("--noise", type=float, default=0.045)
    parser.add_argument("--delta", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_LIST),
        help="Dot counts to evaluate (default: 6 10 15 25)",
    )
    args = parser.parse_args(argv)
    results = run_separability_study(
        n_list=tuple(args.n),
        curves_per_rune=args.curves_per_rune,
        noise_frac=args.noise,
        delta=args.delta,
        seed=args.seed,
        n_jobs=args.jobs,
    )
    report = format_report(results, noise_frac=args.noise, delta=args.delta)
    print(report)
    return {"report": report, "results": results}


if __name__ == "__main__":
    main()
