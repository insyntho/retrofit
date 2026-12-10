"""End-to-end, honest: dots -> string -> rune reader (Stage I) -> rune fit (Stage II) -> trajectory.

Graded by predictive equivalence: does the fitted equation draw the true trajectory?
  * interp: NRMSE over the observed window (dense truth, not the pins);
  * extrap: observe only the first 70% of time, predict the last 30% (where an equation has to
    earn its keep: a spline through the pins can't).
NRMSE = RMSE / range of the true trajectory (whole span). No noise: dots are exact.

Nothing knows the answer: the reader sees the string only, Stage II fits the reader's top-k runes
to the pins and picks by BIC. (The old eval/modal_odebench.py appended the true family to the
shortlist at line ~196: an oracle leak. Not here.)

Methods per series:
  reader@1   fit the reader's top rune only (1 fit)
  reader@3   fit its top 3, pick by BIC (3 fits)
  all24      fit all 24 runes to the dots, pick by BIC (no reader; dots-only baseline, 24 fits)
  spline     natural cubic spline through the pins (no equation at all)

Data: ODEBench (63 systems, every constant set x initial condition x state variable, t in
[0, 10]), plus synthetic rune curves with known rune (rune accuracy end-to-end).

Usage:
  modal run eval/rune_odebench.py --ckpt /mnt/project-files/models/rune_reader_r500k.pt --out e2e.json
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import modal

from eval.modal_odebench import _compile_rhs, _load_equations
from src.reader.modal_train import IMAGE

app = modal.App("retrofit-rune-e2e")
N_PINS = 15
WINDOWS = (1.0, 0.7)


def _reader(ckpt: bytes, width: int):  # noqa: ANN202
    import io

    import torch

    from src.reader.model import RuneReader

    sd = torch.load(io.BytesIO(ckpt), map_location="cpu")
    m = RuneReader(n_ch=sd["ch_mean"].shape[1], width=width)
    m.load_state_dict(sd)
    m.n_ch = sd["ch_mean"].shape[1]
    return m.eval()


def _rune_probs(model, t, y):  # noqa: ANN001, ANN202
    import numpy as np
    import torch

    from lib import build_curve, build_trace
    from src.reader.data import features_from_curve
    from src.reader.rune_fit import RUNES

    curve = build_curve(build_trace(t, y, output_name="y"))
    ch, ctx, _, _ = features_from_curve(curve)
    ch = ch[: model.n_ch]
    with torch.no_grad():
        o = model(torch.from_numpy(ch[None]), torch.from_numpy(ctx[None]))
    py = torch.softmax(o["y"], -1)[0].numpy()
    px = torch.softmax(o["x"], -1)[0].numpy()
    pm = torch.softmax(o["m"], -1)[0].numpy()
    po = float(torch.sigmoid(o["osc"])[0])
    yi = {"plain": 0, "log": 1, "logit": 2}
    xi = {"plain": 0, "log": 1}
    p = np.array([py[yi[a]] * px[xi[b]] * pm[c - 1] * (po if d else 1 - po) for a, b, c, d in RUNES])
    return p, float(torch.sigmoid(o["mixed"])[0])


def _piece(model, t, y, k: int = 3):  # noqa: ANN001, ANN202
    """Read + fit one piece on its own axes; return (predict(t_global), loo_sq_errors)."""
    import numpy as np

    from src.reader.rune_fit import RUNES, fit_rune, loo_rmse

    a, b = float(t[0]), float(t[-1])
    lo, sc = float(y.min()), max(float(np.ptp(y)), 1e-12)
    tn, yn = (t - a) / (b - a), (y - lo) / sc
    probs, _ = _rune_probs(model, tn, yn)
    cands = [fit_rune(RUNES[int(i)], tn, yn, starts=8) for i in np.argsort(-probs)[:k]]
    loos = [loo_rmse(f, tn, yn) for f in cands]
    j = int(np.argmin(loos))
    if not np.isfinite(loos[j]):
        raise ValueError("no identifiable rune for this piece")
    f = cands[j]
    return (lambda tt, f=f: lo + sc * f((tt - a) / (b - a))), loos[j] * sc, f.rune


def composite(model, tpn, ypn):  # noqa: ANN001, ANN202
    """Two runes in sequence (Edy: hot regions in sequence = composition). The cut sits on a pin
    both pieces share; chosen by leave-one-out like everything else."""
    import numpy as np

    n = tpn.size
    best = None
    for c in range(5, n - 5):
        try:
            fa, la, ra = _piece(model, tpn[: c + 1], ypn[: c + 1])
            fb, lb, rb = _piece(model, tpn[c:], ypn[c:])
        except Exception:  # noqa: BLE001
            continue
        loo = float(np.sqrt((la**2 * (c + 1) + lb**2 * (n - c)) / (n + 1)))
        if best is None or loo < best[0]:
            cut = float(tpn[c])
            g = (lambda tt, fa=fa, fb=fb, cut=cut: np.where(tt <= cut, fa(tt), fb(tt)))
            best = (loo, g, f"{ra} | {rb} @ {cut:.2f}")
    return best


def run_series(task: dict[str, Any], ckpt: bytes, width: int) -> dict[str, Any]:
    import numpy as np
    from scipy.interpolate import CubicSpline

    from src.reader.rune_fit import RUNES, fit_rune, loo_rmse, pick, rune_key

    torch_threads()
    t_all, y_all = np.asarray(task["t"], float), np.asarray(task["y"], float)
    out = {k: v for k, v in task.items() if k not in ("t", "y")}
    T = float(t_all[-1] - t_all[0])
    t_n = (t_all - t_all[0]) / T
    rng_true = max(float(np.ptp(y_all)), 1e-12)
    model = _reader(ckpt, width)
    for w in WINDOWS:
        tp = np.linspace(0.0, w, N_PINS)
        yp = np.interp(tp, t_n, y_all)
        lo, sc = float(yp.min()), max(float(np.ptp(yp)), 1e-12)
        ypn = (yp - lo) / sc
        tpn = tp / w
        tdn = t_n / w
        inside = tdn <= 1.0 + 1e-9
        outside = ~inside
        ytrue = (y_all - lo) / sc
        rng_n = rng_true / sc

        def score(f, inside=inside, outside=outside, tdn=tdn, ytrue=ytrue, rng_n=rng_n):  # noqa: ANN001, ANN202
            pr = f(tdn)
            r = {"interp": float(np.sqrt(np.mean((pr[inside] - ytrue[inside]) ** 2)) / rng_n)}
            if outside.any():
                r["extrap"] = float(min(np.sqrt(np.mean((pr[outside] - ytrue[outside]) ** 2)) / rng_n, 10.0))
            return r

        res: dict[str, Any] = {}
        t0 = time.time()
        try:
            probs, p_mixed = _rune_probs(model, tpn, ypn)
        except Exception as exc:  # noqa: BLE001
            out[f"w{w}"] = {"error": f"reader: {exc}"}
            continue
        order = np.argsort(-probs)
        res["reader_top3"] = [rune_key(RUNES[i]) for i in order[:3]]
        res["reader_p1"] = float(probs[order[0]])
        res["p_mixed"] = p_mixed
        t_read = time.time() - t0
        fits = {}
        t0 = time.time()
        for i in range(len(RUNES)):
            fits[i] = fit_rune(RUNES[i], tpn, ypn)
        t_fit = time.time() - t0
        n = tpn.size
        f1 = fits[int(order[0])]
        f3 = pick([fits[int(i)] for i in order[:3]], n)
        f24 = pick(list(fits.values()), n)
        res["reader@1"] = {**score(f1), "rune": rune_key(f1.rune)}
        res["reader@3"] = {**score(f3), "rune": rune_key(f3.rune)}
        res["all24"] = {**score(f24), "rune": rune_key(f24.rune)}
        # Leave-one-out choice: the family that predicts each held-out dot best = the one that
        # matches f between the dots, not just at them.
        loo = {i: loo_rmse(fits[i], tpn, ypn) for i in range(len(RUNES))}
        r5 = [int(i) for i in order[:5]]
        f5 = fits[min(r5, key=lambda i: loo[i])]
        fl = fits[min(loo, key=loo.get)]
        if not np.isfinite(loo[min(r5, key=lambda i: loo[i])]):
            r5 = [int(i) for i in order]  # reader's top 5 all too flexible for 15 dots: go down its list
        f5 = fits[min(r5, key=lambda i: loo[i])]
        res["reader@5 loo"] = {**score(f5), "rune": rune_key(f5.rune)}
        res["all24 loo"] = {**score(fl), "rune": rune_key(fl.rune)}
        # Composite: two runes in sequence, kept only if it predicts held-out dots better.
        comp = composite(model, tpn, ypn)
        if comp is not None and comp[0] < loo[min(r5, key=lambda i: loo[i])]:
            res["reader composite loo"] = {**score(comp[1]), "rune": comp[2]}
        else:
            res["reader composite loo"] = dict(res["reader@5 loo"])
        # diagnosis only (uses the truth to choose): could ANY rune draw f? = is f in rune space
        dense = {i: score(fits[i]) for i in range(len(RUNES))}
        bi = min(dense, key=lambda i: dense[i]["interp"])
        res["oracle best of 24 (diagnostic)"] = {**dense[bi], "rune": rune_key(fits[bi].rune)}
        sp = CubicSpline(tpn, ypn, bc_type="natural", extrapolate=True)
        res["spline"] = score(sp)
        res["secs"] = {"reader": round(t_read, 3), "fit_per_rune": round(t_fit / len(RUNES), 3)}
        if "rune" in task:
            res["true_rune_fit"] = score(fits[RUNES.index(tuple(task["rune"]))])
        out[f"w{w}"] = res
    return out


def torch_threads() -> None:
    import torch

    torch.set_num_threads(1)


@app.function(image=IMAGE, cpu=1.0, memory=2048, timeout=900, max_containers=100)
def run_remote(task: dict[str, Any], ckpt: bytes, width: int) -> dict[str, Any]:
    try:
        return run_series(task, ckpt, width)
    except Exception as exc:  # noqa: BLE001
        return {k: v for k, v in task.items() if k not in ("t", "y")} | {"error": repr(exc)}


def odebench_tasks() -> list[dict[str, Any]]:
    import numpy as np
    from scipy.integrate import solve_ivp

    tasks = []
    for eq in _load_equations():
        for ci, consts in enumerate(eq["consts"]):
            rhs = _compile_rhs(eq["eq"], consts)
            for ii, y0 in enumerate(eq["init"]):
                t = np.linspace(0.0, 10.0, 300)
                try:
                    sol = solve_ivp(lambda _t, xv: rhs(xv), (0.0, 10.0), np.asarray(y0, float), method="LSODA",
                                    t_eval=t, rtol=1e-8, atol=1e-10)
                except Exception:  # noqa: BLE001
                    continue
                if not sol.success or sol.y.shape[1] != t.size:
                    continue
                for sp in range(eq["dim"]):
                    y = sol.y[sp]
                    if not np.all(np.isfinite(y)) or np.ptp(y) < 1e-9 * max(1.0, float(np.abs(y).max())):
                        continue
                    tasks.append({"src": "odebench", "system": eq["id"], "dim": eq["dim"], "desc": eq["eq_description"],
                                  "const": ci, "init": ii, "species": sp, "t": t.tolist(), "y": y.tolist()})
    return tasks


def synthetic_tasks(per_rune: int, seed: int) -> list[dict[str, Any]]:
    import numpy as np

    from eval.human_battery import OBJECTS, make_one, rune_spec

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, 400)
    tasks = []
    for r in OBJECTS:
        for _ in range(per_rune):
            # make_one = the generator's own quality checks (clearly bent, waves resolvable)
            spec, *_ = make_one(rng, lambda k, r=r: rune_spec(rng, *r, k), (N_PINS, N_PINS))
            y = spec.fn(t)
            if not np.all(np.isfinite(y)) or np.ptp(y) < 1e-9:
                continue
            tasks.append({"src": "synthetic", "rune": list(r), "t": t.tolist(), "y": y.tolist()})
    return tasks


@app.local_entrypoint()
def main(ckpt: str = "/mnt/project-files/models/rune_reader_r500k.pt", width: int = 128, per_rune: int = 10,
         out: str = "e2e.json", limit: int = 0) -> None:
    tasks = odebench_tasks() + synthetic_tasks(per_rune, 7)
    if limit:
        tasks = tasks[:limit]
    print(f"{len(tasks)} series", flush=True)
    blob = open(ckpt, "rb").read()
    t0 = time.time()
    rows = list(run_remote.map(tasks, kwargs={"ckpt": blob, "width": width}, order_outputs=False))
    print(f"done in {time.time() - t0:.0f}s")
    json.dump(rows, open(out, "w"))
    print(json.dumps(summarize(rows), indent=1))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    summ: dict[str, Any] = {}
    for src in ("odebench", "synthetic"):
        for w in WINDOWS:
            rs = [r[f"w{w}"] for r in rows if r.get("src") == src and isinstance(r.get(f"w{w}"), dict)
                  and "reader@1" in r[f"w{w}"]]
            if not rs:
                continue
            d: dict[str, Any] = {"n": len(rs)}
            for meth in ("reader@1", "reader@3", "reader@5 loo", "reader composite loo", "all24", "all24 loo", "spline",
                         "oracle best of 24 (diagnostic)", "true_rune_fit"):
                for k in ("interp", "extrap"):
                    v = [x[meth][k] for x in rs if meth in x and k in x[meth]]
                    if v:
                        v = np.asarray(v)
                        d[f"{meth} {k} median"] = round(float(np.median(v)), 4)
                        d[f"{meth} {k} <5%"] = round(float(np.mean(v < 0.05)), 3)
            ins = [x for x in rs if x["oracle best of 24 (diagnostic)"]["interp"] < 0.02] if "oracle best of 24 (diagnostic)" in rs[0] else []
            if ins:
                d["n in rune space (some rune draws f within 2%)"] = len(ins)
                outs = [x for x in rs if x["oracle best of 24 (diagnostic)"]["interp"] >= 0.02]
                for lab, grp in (("in-space", ins), ("out-of-space", outs)):
                    for meth in ("reader@3", "reader@5 loo", "reader composite loo", "all24 loo", "spline"):
                        v = np.asarray([x[meth]["interp"] for x in grp if meth in x])
                        if v.size:
                            d[f"{lab} {meth} interp <5%"] = round(float(np.mean(v < 0.05)), 3)
                            d[f"{lab} {meth} interp median"] = round(float(np.median(v)), 4)
            d["fit secs per rune"] = round(float(np.mean([x["secs"]["fit_per_rune"] for x in rs])), 3)
            if src == "synthetic":
                tr = [rune_key_list(r["rune"]) for r in rows if r.get("src") == src and isinstance(r.get(f"w{w}"), dict)
                      and "reader@1" in r[f"w{w}"]]
                for meth in ("reader@1", "reader@3", "reader@5 loo", "all24", "all24 loo"):
                    d[f"{meth} rune right"] = round(float(np.mean([x[meth]["rune"] == k for x, k in zip(rs, tr, strict=True)])), 3)
                d["reader top1 right"] = round(float(np.mean([x["reader_top3"][0] == k for x, k in zip(rs, tr, strict=True)])), 3)
                d["reader top3 has it"] = round(float(np.mean([k in x["reader_top3"] for x, k in zip(rs, tr, strict=True)])), 3)
            summ[f"{src} window {w}"] = d
    return summ


def rune_key_list(r) -> str:  # noqa: ANN001
    y, x, m, o = r
    return f"{y}-{x}-m{m}{'-osc' if o else ''}"


_ = math
