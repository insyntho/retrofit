"""Bench the two-level krypton against v4 + PR #12 (same Stage II, old net) on the same cases.

  sparse  PR #12's sparse bench (eval split, seed 20261213): dense error vs the true ODE / range
  pk      real PK hidden-dot protocol (Theoph, Indometh, Remifentanil; hide the 25/50/75% dot, predict it)

python -m krypton.eval.two_level_bench sparse CASES.json OUT.jsonl --engine two_level --ckpt models/krypton_two_level.pt
python -m krypton.eval.two_level_bench pk     -        OUT.jsonl --engine v4pr12    --ckpt models/krypton_v4.pt
Add --part i --nparts k to split across processes.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")


def pk_cases() -> list[dict]:
    from krypton.eval.boss_fight import PK_SETS, _load_pk

    out = []
    for name in PK_SETS:
        for sid, t, y in _load_pk(name):
            n = len(t)
            if n < 6:
                continue
            for q, tag in ((0.25, "h1"), (0.50, "h2"), (0.75, "h3")):
                hide = int(np.clip(round(q * (n - 1)), 1, n - 2))
                m = np.ones(n, bool)
                m[hide] = False
                out.append({"id": f"{sid}-{tag}", "set": name, "t": t[m].tolist(), "y": y[m].tolist(),
                            "t_hide": float(t[hide]), "y_hide": float(y[hide])})
    return out


def _engine(name: str, ckpt: str):
    if name == "two_level":
        from krypton.pipeline import Models, predict, run

        models = Models.load(ckpt)

        def go(t, y):
            import os
            r = run(t, y, models, start=os.environ.get("KR_START", "zero"), stage2=os.environ.get("KR_STAGE2", "rail"))
            return r, (lambda tq, fit=None: predict(r, tq) if fit is None else _pred_fit(fit, r.rail, tq)), r.word
        return go

    from krypton.eval.sparse_run import load_model
    from krypton.legacy_v4.pipeline import run_krypton

    model = load_model(ckpt)

    def go(t, y):
        r = run_krypton(t, y, model, beam_width=8, n_starts=48, stage2="dots")
        return r, (lambda tq, fit=None: _pred_fit(fit or r.best.fit, r.rail, tq)), " ".join(r.predicted_charged_runes)
    return go


def _pred_fit(fit, rail, tq):
    from krypton.grammar.eval_ast import eval_basis_columns

    tau = (np.asarray(tq, float) - rail.t_min) / rail.t_span
    with np.errstate(all="ignore"):
        phi, _ = eval_basis_columns(fit.ast, fit.theta, tau, t_dense=fit.t_dense)
    return rail.y_min + rail.y_span * (phi @ fit.coefs)


def run_case(c: dict, go, kind: str) -> dict:
    from krypton.eval.sparse_bench import score

    t, y = np.asarray(c["t"], float), np.asarray(c["y"], float)
    t0 = time.perf_counter()
    r, pred, word = go(t, y)
    row = {k: c[k] for k in ("id", "cls", "lvl", "kind", "axis", "set") if k in c}
    row["n"] = len(t)
    row["s"] = time.perf_counter() - t0
    row["word"] = word
    if kind == "sparse":
        err = lambda fit: score(pred(c["tg"], fit), c)  # noqa: E731
    else:
        span = max(float(np.ptp(y)), 1e-12)
        err = lambda fit: float(abs(pred([c["t_hide"]], fit)[0] - c["y_hide"]) / span)  # noqa: E731
    row["beam"] = [{"tree": s.fit.ast.pretty(), "loo": s.score, "k": s.k_honest, "err": err(s.fit),
                    "word": getattr(s, "word", None), "word_ok": getattr(s, "word_ok", None),
                    "gap": getattr(s, "gap", float(s.fit.rail_rmse)), "excess": getattr(s, "excess", None)} for s in r.ranked]
    if hasattr(r, "rail_word") and r.rail_word:
        rl = r.rail
        row["rail_word"] = r.rail_word
        row["n_rail"] = len(rl.t_dots)
        row["word_ok"] = row["beam"][0]["word_ok"]
        row["gap"] = row["beam"][0]["gap"]
        row["k"] = row["beam"][0]["k"]
        row["use_rail"] = bool(r.use_rail)
        row["in_band"] = [bool(getattr(sc, "in_band", False)) for sc in r.ranked]
        if r.ranked_word:
            w0 = r.ranked_word[0]
            row["word_judge"] = {"tree": w0.fit.ast.pretty(), "k": w0.k_honest, "word_ok": w0.word_ok,
                                 "gap": w0.gap, "err": err(w0.fit)}
        spl = lambda tq: rl.y_min + rl.y_span * rl.spline((np.asarray(tq, float) - rl.t_min) / rl.t_span)  # noqa: E731
        if kind == "sparse":
            row["spline_err"] = score(spl(c["tg"]), c)
        else:
            row["spline_err"] = float(abs(spl([c["t_hide"]])[0] - c["y_hide"]) / max(float(np.ptp(y)), 1e-12))
    row["err"] = row["beam"][0]["err"]
    row["tree"] = row["beam"][0]["tree"]
    if row.get("use_rail"):
        row["err"], row["tree"] = row["spline_err"], "rail"
    if getattr(r, "rail_word", ""):
        # Edy 12-15: one shape, the ML reads it; Stage II fits the numbers on the dots. So also record
        #   top1       the builder's own first tree (no judge at all), fit to the rail
        #   top1_dots  that same tree, numbers fit on the dots
        #   pick_dots  the band judge's tree, numbers fit on the dots (rail if the judge fell back to the rail)
        from krypton.stage2.fitting.fitter import fit_ast_dots

        c0 = r.candidates[0]
        f0 = next((sc.fit for sc in r.ranked if sc.fit.ast == c0.tree), None)
        row["top1_tree"] = c0.tree.pretty()
        row["top1"] = err(f0) if f0 is not None else float("nan")
        row["top1_dots"] = err(fit_ast_dots(c0.tree, r.rail, hint_knots=c0.knots or None))
        if row.get("use_rail"):
            row["pick_dots"] = row["spline_err"]
        else:
            row["pick_dots"] = err(fit_ast_dots(r.best.fit.ast, r.rail))
    errs = [b["err"] for b in row["beam"] if b["err"] == b["err"]]
    row["beam_oracle"] = min(errs) if errs else float("nan")  # truth-peeking, diagnostic only
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["sparse", "pk"])
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("--engine", choices=["two_level", "v4pr12"], default="two_level")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cases = pk_cases() if a.kind == "pk" else json.load(open(a.cases))
    go = _engine(a.engine, a.ckpt)
    with open(a.out, "w") as f:
        for i, c in enumerate(cases):
            if i % a.nparts != a.part:
                continue
            try:
                row = run_case(c, go, a.kind)
            except Exception as e:  # report, never hide
                row = {"id": c["id"], "error": repr(e)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
