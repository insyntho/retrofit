"""Krypton, two levels (Edy's spec). One function, one step per line.

  Stage I  - symbolic
    1 preprocess    dots -> rail -> T2L trace (1024 samples)              stage1/preprocess
    2 model         keeper (L1) + builder (L2) networks                   stage1/model
    3 inference     L1: growing window -> charged runes, ε, refine        stage1/inference/level1.py
                    L2: shift-reduce with the laws over the runes ONLY    stage1/inference/level2.py
    4 postprocess   dedupe, knot hints, + ε, + rep_K if a wave showed up  stage1/postprocess
  Stage II - numeric
    1 fitting       each candidate fit to the dots                        stage2/fitting
    2 optimisation  leave-one-out pick                                    stage2/optimisation

python -m krypton.pipeline data.csv --checkpoint models/krypton_two_level.pt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from krypton.stage1.inference.level1 import Level1, word
from krypton.stage1.inference.level2 import beam_search
from krypton.stage1.model.builder import Builder
from krypton.stage1.model.keeper import Keeper
from krypton.stage1.postprocess import Candidate, candidates
from krypton.stage1.preprocess import Rail, Trace, preprocess
from krypton.stage1.runes import Rune
from krypton.stage1.tokens import token_features, token_heads
from krypton.stage2.fitting.fitter import fit_ast_dots
from krypton.stage2.fitting.periodic import fit_periodic_candidates
from krypton.stage2.optimisation.judge import JudgeScore, select_best_loo


@dataclass
class Models:
    keeper: Keeper | None
    builder: Builder

    @classmethod
    def load(cls, path) -> Models:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        k = Keeper()
        k.load_state_dict(ck["keeper"])
        b = Builder(ck.get("config", {}).get("width", 128))
        b.load_state_dict(ck["builder"])
        return cls(k.eval(), b.eval())


@dataclass
class Result:
    rail: Rail
    trace: Trace
    runes: list[Rune]
    word: str
    candidates: list[Candidate]
    ranked: list[JudgeScore]

    @property
    def best(self) -> JudgeScore:
        return self.ranked[0]


def run(t, y, models: Models, *, beam_width: int = 8, start: str = "zero") -> Result:
    # Stage I (start: what to put at t = 0 when the data has no dot there; see preprocess.with_origin)
    rail, trace = preprocess(t, y, start=start)
    runes = Level1(models.keeper)(rail, trace)
    beam = beam_search(models.builder, token_features(runes), token_heads(runes), width=beam_width)
    cands, wave = candidates(beam)
    # Stage II
    fits = [fit_ast_dots(c.tree, rail, hint_knots=c.knots or None) for c in cands]
    if wave:
        fits += fit_periodic_candidates(rail)
    ranked = select_best_loo(fits, rail, trace)
    return Result(rail, trace, runes, word(runes), cands, ranked)


def predict(res: Result, t_query) -> np.ndarray:
    """Evaluate the winning formula at real times (undoes the unit-box normalization)."""
    from krypton.grammar.eval_ast import eval_basis_columns

    f, rail = res.best.fit, res.rail
    tau = (np.asarray(t_query, float) - rail.t_min) / rail.t_span
    with np.errstate(all="ignore"):
        phi, _ = eval_basis_columns(f.ast, f.theta, tau, t_dense=f.t_dense)
    return rail.y_min + rail.y_span * (phi @ f.coefs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run two-level Krypton on a 2-column (t, y) CSV.")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--beam", type=int, default=8)
    a = ap.parse_args()
    d = np.loadtxt(a.csv, delimiter=",", skiprows=1)
    res = run(d[:, 0], d[:, 1], Models.load(a.checkpoint), beam_width=a.beam)
    print(json.dumps({
        "runes": res.word,
        "best": res.best.fit.ast.pretty(),
        "top": [{"tree": s.fit.ast.pretty(), "loo": s.score, "k": s.k_honest} for s in res.ranked[:5]],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
