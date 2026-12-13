"""Hidden-dot test: argon and the plain spline predict a dot they never saw.

    python -m eval.holdout --local 5                 # first 5 cases, here
    modal run eval/holdout.py                        # all cases, fanned out on Modal

Per case: argon runs the whole pipeline on the seen dots (search budget SECONDS) and predicts
the hidden time with its answer (the rail when the literal word stands); the spline is the
natural cubic through the seen dots (argon's own rail). Error = |prediction - truth| / value
range of the seen dots. Results: one JSON line per case.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

SECONDS = 120.0


def run_case(case: dict, seconds: float = SECONDS, suggest: bool = True) -> dict:
    from argon.pipeline import PER_COST, run
    from argon.series import from_arrays

    t, y, k = np.array(case["t"]), np.array(case["y"]), case["hide"]
    seen = from_arrays(np.delete(t, k), np.delete(y, k), case["series"])
    net = None
    if suggest:
        from argon.suggest.model import CHECKPOINT, load

        net = load() if CHECKPOINT.exists() else None
    t0 = time.perf_counter()
    r = run(seen, seconds, suggester=net, per_cost=PER_COST if net else None)
    tau = (t[k] - seen.t0) / seen.T
    argon = float(seen.value(r.curve(np.array([tau])))[0])
    spline = float(seen.value(r.judge.rail.spline(tau)))
    summ = r.summary()
    return {
        "id": case["id"],
        "group": case["group"],
        "series": case["series"],
        "n_seen": seen.n,
        "truth": float(y[k]),
        "range": seen.Y,
        "argon": argon,
        "spline": spline,
        "err_argon": abs(argon - y[k]) / seen.Y,
        "err_spline": abs(spline - y[k]) / seen.Y,
        "answer": summ["answer"],
        "cost": summ["cost"],
        "literal_cost": summ["literal_cost"],
        "literal_word": summ["literal_word"],
        "search_finished": summ["search_finished"],
        "suggester": net is not None,
        "seconds": time.perf_counter() - t0,
    }


try:
    import modal
except ImportError:  # local runs do not need Modal
    modal = None

if modal is not None:
    image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "numpy>=2.0", "scipy>=1.14", "sympy>=1.13", "torch>=2.4", "matplotlib>=3.9"
    )
    if modal.is_local():
        ROOT = pathlib.Path(__file__).resolve().parents[1]
        image = image.add_local_dir(ROOT / "argon", "/root/argon", ignore=["**/__pycache__"])
        if (ROOT / "models" / "suggester.pt").exists():
            image = image.add_local_file(
                ROOT / "models" / "suggester.pt", "/root/models/suggester.pt"
            )
    app = modal.App("argon-holdout")

    @app.function(image=image, cpu=1, timeout=900, max_containers=100)
    def remote_case(case: dict, seconds: float, suggest: bool) -> dict:
        try:
            return run_case(case, seconds, suggest)
        except Exception as e:  # one broken case must not stop the run; it is reported
            return {"id": case["id"], "group": case["group"], "error": repr(e)}

    @app.local_entrypoint()
    def modal_main(
        cases: str = "eval/cases.json",
        out: str = "eval/results/argon.jsonl",
        seconds: float = SECONDS,
        suggest: bool = True,
    ):
        todo = json.loads(pathlib.Path(cases).read_text())
        dest = pathlib.Path(out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if dest.exists():  # resume: only the cases not written yet
            done = {json.loads(x)["id"] for x in dest.read_text().splitlines() if x.strip()}
        todo = [c for c in todo if c["id"] not in done]
        with dest.open("a") as f:
            for case, row in zip(
                todo,
                remote_case.map(
                    todo,
                    kwargs={"seconds": seconds, "suggest": suggest},
                    return_exceptions=True,
                ),
                strict=True,
            ):
                if isinstance(row, BaseException):  # e.g. the 900 s container timeout
                    row = {"id": case["id"], "group": case["group"], "error": repr(row)}
                f.write(json.dumps(row) + "\n")
                f.flush()
        print(f"{len(todo)} cases -> {dest}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="eval/cases.json")
    ap.add_argument("--local", type=int, default=3, help="run the first N cases here")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    args = ap.parse_args(argv)
    for case in json.loads(pathlib.Path(args.cases).read_text())[: args.local]:
        print(json.dumps(run_case(case, args.seconds), ensure_ascii=False))


if __name__ == "__main__":
    main()
