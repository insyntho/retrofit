"""Run spline / neon / krypton on sparse_bench cases; record every beam candidate's dense error.

python -m krypton.eval.sparse_run CASES.json OUT.jsonl CKPT [--part i --nparts k] [--no-neon] [--dense-refit]

Per case row:
  err_spline, err_neon, err_krypton (picked), beam[{tree, score, err}], beam_oracle (truth-peeking, diagnostic only)
  with --dense-refit: each beam tree refit on 400 TRUE dense points -> err_dense_refit (= what that tree can
  spell at all; separates "fit on sparse dots went wrong" from "tree can't draw it").
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from krypton.eval.sparse_bench import score
from krypton.stage2.fitting.fitter import fit_ast
from krypton.grammar.eval_ast import eval_basis_columns
from krypton.legacy_v4.model import KryptonModel
from krypton.legacy_v4.pipeline import run_krypton
from krypton.stage1.preprocess.rail import build_rail

warnings.filterwarnings("ignore")


def predict_fit(fit, rail, tq):
    tau = (np.asarray(tq) - rail.t_min) / rail.t_span
    with np.errstate(all="ignore"):
        phi, _ = eval_basis_columns(fit.ast, fit.theta, tau, t_dense=fit.t_dense)
    return rail.y_min + rail.y_span * (phi @ fit.coefs)


def spline_pred(c):
    return CubicSpline(c["t"], c["y"], bc_type="natural")(c["tg"])


def neon_pred(c, root):
    from src.flow.stage.symbolic.preprocess import from_arrays
    from src.pipeline.run import run

    s = from_arrays(np.array(c["t"]), np.array(c["y"]), c["id"])
    r = run(s, None, str(Path(root) / "models" / "reader_neon.pt"))
    fit = r["choice"].best.fit
    return s.to_y(fit((np.asarray(c["tg"]) - s.t0) / s.T)), str(r["choice"].best.candidate.template.tree)


def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = KryptonModel(dropout=0.0, **ck["config"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def dense_refit_err(ast, c):
    """Fit the tree to the TRUE curve on the scoring window (400 dense pts) -> best it can draw."""
    if c["axis"] != "interp":
        return float("nan")
    tg, yg = np.asarray(c["tg"]), np.asarray(c["yg"])
    rail = build_rail(tg, yg, n=256)
    f = fit_ast(ast, rail, n_starts=64)
    return score(predict_fit(f, rail, tg), c)


def run_case(c, model, neon_root=None, dense_refit=False, stage2="v4"):
    row = {k: c[k] for k in ("id", "cls", "lvl", "kind", "axis")}
    row["n"] = len(c["t"])
    row["err_spline"] = score(spline_pred(c), c)
    if neon_root:
        t0 = time.perf_counter()
        try:
            p, tree = neon_pred(c, neon_root)
            row.update(err_neon=score(p, c), neon_tree=tree)
        except Exception as e:  # report, never hide
            row.update(err_neon=float("nan"), neon_tree=f"error: {e}")
        row["neon_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    o = run_krypton(np.array(c["t"]), np.array(c["y"]), model, beam_width=8, n_starts=48, stage2=stage2)
    row["krypton_s"] = time.perf_counter() - t0
    beam = []
    for s in o.ranked:
        b = {"tree": s.fit.ast.pretty(), "score": s.score, "dot_rmse": s.fit.dot_rmse, "k": s.k_honest,
             "err": score(predict_fit(s.fit, o.rail, c["tg"]), c), **getattr(s.fit, "loo", {})}
        if dense_refit:
            b["err_dense_refit"] = dense_refit_err(s.fit.ast, c)
        beam.append(b)
    row["beam"] = beam
    row["err_krypton"] = beam[0]["err"]
    errs = [b["err"] for b in beam if b["err"] == b["err"]]
    row["beam_oracle"] = min(errs) if errs else float("nan")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("ckpt")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--neon-root", default=None)
    ap.add_argument("--dense-refit", action="store_true")
    ap.add_argument("--stage2", default="v4")
    a = ap.parse_args()
    torch.set_num_threads(1)
    m = load_model(a.ckpt)
    cs = json.load(open(a.cases))
    with open(a.out, "w") as f:
        for i, c in enumerate(cs):
            if i % a.nparts != a.part:
                continue
            f.write(json.dumps(run_case(c, m, a.neon_root, a.dense_refit, a.stage2)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
