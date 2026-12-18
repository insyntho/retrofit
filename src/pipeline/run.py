"""Retrofit Helium pipeline CLI: CSV -> Stage I symbolic estimate -> Stage II verification.

Usage:
    python -m src.pipeline.run data.csv --out out/ [--checkpoint models/helium.pt]
        [--symbolic-only] [--time-col ...] [--value-col ...] [--no-infer-origin]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lib.gauge import GaugeSlice
from src.flow.stage import report
from src.flow.stage.numeric import antimony, score
from src.flow.stage.symbolic.handoff import SymbolicEstimate, build_handoff
from src.flow.stage.symbolic.infer import infer_symbolic
from src.flow.stage.symbolic.ingest import load_csv
from src.flow.stage.symbolic.object import build as build_object
from src.flow.stage.symbolic.perceive import perceive as perceive_saliency
from src.flow.stage.symbolic.plan import plan_next_samples
from src.flow.stage.symbolic.verify_algebra import verify_symbolic


def run_stage1(
    gauge: GaugeSlice,
    checkpoint: str | Path | None = None,
    beam_size: int = 12,
) -> dict[str, Any]:
    """Execute Stage I strictly parameter-free symbolic inference, verification, and planning."""
    obj = build_object(gauge)
    saliency = perceive_saliency(gauge, obj)
    inference = infer_symbolic(obj, saliency, checkpoint=checkpoint, beam_size=beam_size)
    verified = verify_symbolic(obj, saliency, inference)
    geom_plan = plan_next_samples(gauge, obj, verified)
    estimate = build_handoff(gauge, obj, saliency, inference, verified, geom_plan)
    return {
        "gauge": gauge,
        "obj": obj,
        "saliency": saliency,
        "inference": inference,
        "verified": verified,
        "plan": geom_plan,
        "handoff": estimate,
    }


def run_full(
    gauge: GaugeSlice,
    out: str | Path | None = None,
    checkpoint: str | Path | None = None,
    beam_size: int = 12,
    verify: bool = True,
) -> dict[str, Any]:
    """Execute Stage I symbolic estimation, optional Stage II verification, and reporting."""
    stage1 = run_stage1(gauge, checkpoint=checkpoint, beam_size=beam_size)
    verification: score.VerificationResult | None = None
    antimony_str: str | None = None

    if verify:
        verification = score.verify_candidates(gauge, stage1["handoff"])
        antimony_str = antimony.export_antimony(gauge, verification.best)

    report_summary: dict[str, Any] | None = None
    if out is not None:
        report_summary = report.write_report(
            out,
            gauge,
            stage1["obj"],
            stage1["saliency"],
            stage1["handoff"],
            verification=verification,
        )

    return {
        **stage1,
        "verification": verification,
        "antimony": antimony_str,
        "report": report_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running Retrofit Helium on a CSV time series."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Input time-series CSV file.")
    parser.add_argument("--out", default="out", help="Output directory for generated artifacts.")
    parser.add_argument("--checkpoint", default=None, help="Path to trained Helium .pt checkpoint.")
    parser.add_argument(
        "--symbolic-only",
        action="store_true",
        help="Run Stage I symbolic estimation only (skip Stage II numerical fitting).",
    )
    parser.add_argument("--time-col", default=None, help="Explicit time column name.")
    parser.add_argument("--value-col", default=None, help="Explicit value column name.")
    parser.add_argument(
        "--no-infer-origin",
        action="store_true",
        help="Disable Axiom A4 automatic (0, 0) origin-anchor inference when t[0] > 0.",
    )
    parser.add_argument("--beam-size", type=int, default=12, help="Stage I beam width.")
    args = parser.parse_args(argv)

    gauge = load_csv(
        args.csv,
        time_col=args.time_col,
        value_col=args.value_col,
        infer_origin=not args.no_infer_origin,
    )
    result = run_full(
        gauge,
        out=Path(args.out),
        checkpoint=args.checkpoint,
        beam_size=args.beam_size,
        verify=not args.symbolic_only,
    )

    est: SymbolicEstimate = result["handoff"]
    top_trees = (
        ", ".join(m["tree"] for m in est.equivalence_classes[0]["members"][:4])
        if est.equivalence_classes
        else "none"
    )
    next_t = (
        est.plan["t_next_candidates"][0]["t"]
        if est.plan["t_next_candidates"]
        else float("nan")
    )
    print(
        f"{gauge.name} (n={gauge.n_raw}, source={est.inference_source}): "
        f"Stage I Eq0=[{top_trees}]  switched={est.is_switched}  "
        f"next_t={next_t:.4g}  extra_n={est.plan['est_extra_n']}"
    )
    ver: score.VerificationResult | None = result["verification"]
    if ver is not None:
        print(
            f"  Stage II best: {ver.best.fit.tree} ({ver.best.fit.autonomy})  "
            f"raw_nrmse={ver.best.raw_nrmse:.4f}  aicc={ver.best.aicc:.2f}  "
            f"eq_verified={ver.equivalence_verified}"
        )
    if result["report"] is not None:
        written = ", ".join(Path(p).name for p in result["report"]["files"].values())
        print(f"  -> {result['report']['out_dir']}/  {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
