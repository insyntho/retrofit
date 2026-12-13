"""End-to-end Krypton pipeline: CSV/dots -> S4D Charged-Rune Wrapper -> Beam(8) -> Stage II -> .ant."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from krypton.export.antimony import export_antimony
from krypton.stage2.fitting.fitter import FitResult, fit_ast, fit_ast_dots
from krypton.stage2.optimisation.judge import JudgeScore, select_best, select_best_loo
from krypton.stage2.fitting.periodic import fit_periodic_candidates
from krypton.grammar.ast import Binary, Leaf, Node, Unary, Wave
from krypton.legacy_v4.model.beam import beam_search
from krypton.legacy_v4.model.folder import KryptonModel
from krypton.stage1.preprocess.rail import Rail
from krypton.stage1.preprocess.t2l import Trace, dots_to_tensor
from krypton.legacy_v4.word import CHARGED_RUNE_NAMES, diagnostic_word


def _has_wave(n: Node) -> bool:
    if isinstance(n, Wave):
        return True
    if isinstance(n, Unary):
        return _has_wave(n.child)
    if isinstance(n, Binary):
        return _has_wave(n.left) or _has_wave(n.right)
    return False


@dataclass
class PipelineOutput:
    best: JudgeScore
    ranked: list[JudgeScore]
    antimony: str
    rail: Rail
    trace: Trace
    predicted_charged_runes: list[str]
    diagnostic_word: str


def run_krypton(
    t,
    y,
    model: KryptonModel,
    *,
    beam_width: int = 8,
    n_starts: int = 48,
    extra_candidates: list[Node] | None = None,
    stage2: str = "v4",
) -> PipelineOutput:
    """Run full Stage I + Stage II + Antimony export on exact dots (t, y)."""
    x_np, rail, trace = dots_to_tensor(t, y, n=256)
    x_t = torch.from_numpy(x_np).unsqueeze(0)

    # Read Stage 1A's learned 17-class charged runes for interpretability!
    was_training = model.training
    model.eval()
    with torch.no_grad():
        _, _, rune_logits = model.encoder(x_t.to(next(model.parameters()).device))
        rune_ids = rune_logits[0].argmax(dim=-1).cpu().tolist()
    model.train(was_training)

    # Compress consecutive identical charged-rune predictions for readable summary
    runes_compact: list[str] = []
    for rid in rune_ids:
        name = CHARGED_RUNE_NAMES[rid]
        if not runes_compact or runes_compact[-1] != name:
            runes_compact.append(name)

    # Masked beam search -> top-K distinct canonical ASTs (+ model-predicted CONCAT knot hints)
    beams = beam_search(model, x_t, beam_width=beam_width, max_steps=24)
    cand_map: dict[Node, list[float] | None] = {b.ast: (b.pred_knots or None) for b in beams}
    if extra_candidates:
        for c in extra_candidates:
            cand_map.setdefault(c, None)
    cand_map.setdefault(Leaf(), None)

    # Fit each candidate with vectorized VarPro + rank with closed-form Hat-Matrix LOO CV judge
    if stage2 == "v4":
        fits: list[FitResult] = [
            fit_ast(ast, rail, n_starts=n_starts, hint_knots=knots) for ast, knots in cand_map.items()
        ]
        ranked = select_best(fits, rail, trace)
    else:  # "dots": dots-only Stage II + weight-free leave-one-out-refit judge
        fits = [fit_ast_dots(ast, rail, hint_knots=knots) for ast, knots in cand_map.items()]
        # The net proposed a wave -> also offer the repeat operator (its K>=1 generalization) to the judge.
        if any(_has_wave(a) for a in cand_map):
            fits += fit_periodic_candidates(rail)
        ranked = select_best_loo(fits, rail, trace)
    best = ranked[0]
    try:
        ant = export_antimony(best.fit, rail)
    except Exception as e:  # rep_K has no Antimony exporter yet
        ant = f"// no Antimony export for {best.fit.ast.pretty()}: {e}"


    return PipelineOutput(
        best=best,
        ranked=ranked,
        antimony=ant,
        rail=rail,
        trace=trace,
        predicted_charged_runes=runes_compact,
        diagnostic_word=diagnostic_word(rail),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Krypton on a 2-column (t, y) CSV.")
    parser.add_argument("csv", type=Path, help="Input CSV with columns t,y")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained KryptonModel .pt checkpoint")
    parser.add_argument("--out", type=Path, default=Path("out/krypton_run"), help="Output directory")
    parser.add_argument("--beam", type=int, default=8)
    args = parser.parse_args()

    data = np.loadtxt(args.csv, delimiter=",", skiprows=1)
    t, y = data[:, 0], data[:, 1]

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = KryptonModel()
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)

    out = run_krypton(t, y, model, beam_width=args.beam)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model.ant").write_text(out.antimony)
    summary = {
        "best_ast": out.best.fit.ast.pretty(),
        "score": out.best.score,
        "e_obs_ride": out.best.e_obs_ride,
        "e_dense_rail": out.best.e_dense_rail,
        "dot_rmse": out.best.fit.dot_rmse,
        "k_honest": out.best.k_honest,
        "diagnostic_word": out.diagnostic_word,
        "charged_runes": out.predicted_charged_runes,
        "top_candidates": [
            {"ast": s.fit.ast.pretty(), "score": s.score, "dot_rmse": s.fit.dot_rmse, "k": s.k_honest}
            for s in out.ranked[:5]
        ],
    }
    (args.out / "result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
