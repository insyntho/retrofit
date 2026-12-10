"""Pick the rune from the STRING, never the dots: does the candidate ride like the string rides?

Edy's rule: dots never judge shape. The dots only build the string; after that the string is the
data. So each candidate rune is fitted to the string (dense samples of it), rendered, ridden
through the same machinery (build_curve -> ride), and its moment strip (signed curvature, the
reader's channel) is compared with the string's own strip.

Which candidate wins: minimum description length (Rissanen 1978). Two curves whose strips differ
by less than the pins can vouch for are the same shape as far as the data knows, so the floor is
the strip disagreement between two honest strings through the same pins (the project's string and
a natural cubic through the same pins). Among runes whose strip sits under that floor, take the
one with the fewest parameters; if none does, take the closest strip ("none found" territory).

Compared at several dot counts against: BIC on the pins (the old dots-only rule) and the natural
spline. Graded on the dense true trajectory inside the window (observational equivalence).

Usage:
  modal run eval/rune_strip_pick.py --out /tmp/rm/strip_pick.json
"""

from __future__ import annotations

import json
import time
from typing import Any

import modal
import numpy as np

from src.reader.modal_train import IMAGE

DOTS = (8, 12, 15, 20, 30)
N_STR = 200  # samples of the string a rune is fitted to and rendered at
N_STRIP = 101


def _strip(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Moment strip of a curve given densely: ride it, signed curvature on a common time grid."""
    from lib import build_curve, build_trace

    y = (y - y.min()) / max(float(np.ptp(y)), 1e-12)  # same [0, 1] frame the string was built in
    r = build_curve(build_trace(t, y, output_name="y")).ride
    tq = np.linspace(0.0, 1.0, N_STRIP)
    return np.arcsinh(np.interp(tq, r.time, r.bend) / 4.0)  # same squash as the reader's bend channel


def run_one(task: dict[str, Any], n_dots: int) -> dict[str, Any]:
    from scipy.interpolate import CubicSpline

    from eval.runesmaxx import bic, families, fit, key, tags
    from lib import build_curve, build_trace

    fams = [f for f in families() if not tags(f)]  # today's 24 runes
    t_all, y_all = np.asarray(task["t"], float), np.asarray(task["y"], float)
    t_n = (t_all - t_all[0]) / float(t_all[-1] - t_all[0])
    tp = np.linspace(0.0, 1.0, n_dots)
    yp = np.interp(tp, t_n, y_all)
    lo, sc = float(yp.min()), max(float(np.ptp(yp)), 1e-12)
    ypn = (yp - lo) / sc
    ytrue, rng_n = (y_all - lo) / sc, max(float(np.ptp(y_all)), 1e-12) / sc

    def err(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - ytrue) ** 2)) / rng_n)

    # the string (the only thing that judges shape from here on)
    ride = build_curve(build_trace(tp, ypn, output_name="y")).ride
    ts = np.linspace(0.0, 1.0, N_STR)
    ys = np.interp(ts, ride.time, ride.height)
    tq = np.linspace(0.0, 1.0, N_STRIP)
    strip_s = np.arcsinh(np.interp(tq, ride.time, ride.bend) / 4.0)
    nat = CubicSpline(tp, ypn, bc_type="natural")
    floor = float(np.sqrt(np.mean((_strip(ts, nat(ts)) - strip_s) ** 2)))

    out = {k: v for k, v in task.items() if k not in ("t", "y")} | {"dots": n_dots, "floor": floor,
                                                                    "spline": err(nat(t_n))}
    rows = {}
    for f in fams:
        t0 = time.time()
        try:
            g, rss_s, k = fit(f, ts, ys)  # fitted to the string
            pred_s = g(ts)
            d = float(np.sqrt(np.mean((_strip(ts, pred_s) - strip_s) ** 2)))
            h, rss_p, _ = fit(f, tp, ypn)  # old rule: fitted to the pins, judged by BIC on them
            rows[key(f)] = {"k": k, "strip_d": d, "err_string_fit": err(g(t_n)),
                            "bic_pins": bic(rss_p, n_dots, k), "err_pin_fit": err(h(t_n)),
                            "secs": round(time.time() - t0, 2)}
        except Exception as exc:  # noqa: BLE001
            rows[key(f)] = {"error": repr(exc)[:80]}
    out["fams"] = rows
    return out


app = modal.App("retrofit-rune-strip-pick")


@app.function(image=IMAGE, cpu=1.0, memory=2048, timeout=3600, max_containers=40)
def run_remote(task: dict[str, Any], n_dots: int) -> dict[str, Any]:
    try:
        return run_one(task, n_dots)
    except Exception as exc:  # noqa: BLE001
        return {k: v for k, v in task.items() if k not in ("t", "y")} | {"dots": n_dots, "error": repr(exc)}


@app.local_entrypoint()
def main(tasks: str = "/tmp/rm/ode_tasks.json", out: str = "/tmp/rm/strip_pick.json", limit: int = 0) -> None:
    ts = json.load(open(tasks))
    if limit:
        ts = ts[:limit]
    jobs = [(t, n) for t in ts for n in DOTS]
    print(f"{len(ts)} series x {len(DOTS)} dot counts", flush=True)
    t0, res = time.time(), []
    for i, r in enumerate(run_remote.starmap(jobs, order_outputs=False), 1):
        res.append(r)
        if i % 100 == 0 or i == len(jobs):  # checkpoint
            json.dump(res, open(out, "w"))
            print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
