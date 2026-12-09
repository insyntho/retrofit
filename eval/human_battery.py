"""Human battery: curves for teammates to label by hand (blue = bend, red = straight).

Same look as the "draw your boxes" sheets Edy labelled on 12-09: the string through the pins,
the straight lines between pins (dreptele), the pins, a 0.05 time grid. No heat, no boxes, no
family name on the plot, so the labeller isn't primed.

Objects are the rune space ``Rune(y, x, m, osc)``: y in {plain, log, logit}, x in {plain, log},
m in {1, 2}, osc in {False, True} -> 24 objects, 20 curves each, plus 40 mixed compositions.

How a rune is turned into a curve (one reading of the grammar, written down so labels can be
matched to truth later; every sidecar JSON repeats the formula and the drawn parameters):

* x = time axis.  plain: u = t.  log: u = log(1 + t/t0) / log(1 + 1/t0), i.e. the shape lives
  in log time, so it is squashed toward the start (t0 small = strong squash).
* y = link.  The curve is "straight" in its own link space: plain -> y = z, log -> y = exp(z),
  logit -> y = sigmoid(z), where z is the linear term in u.
* m = number of components.  m=1: one linear term.  m=2: two of them added in y space
  (plain: a quadratic in u; log: two exponentials, same sign = bi-exponential, opposite =
  pulse; logit: two sigmoids, same sign = two-step, opposite = rise-then-fall).
* osc = an oscillation riding on that base, with an envelope in the same link: plain ->
  constant amplitude, log -> exponentially damped (or growing), logit -> switches on/off.

Dots are exact (no noise).  Pins: 8-25, uniform or jittered.  Curves that come out mushy are
redrawn: a non-line object must bend away from a straight line by >= 8% of its height, every
oscillation needs >= 4 pins per cycle, and the string must stay within 8% of the truth,
and an oscillating object must show at least two clear turn-arounds.

Run:  uv run python -m eval.human_battery  (writes human-battery/, ~1-2 min)
"""

from __future__ import annotations

import io
import json
import math
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from PIL import Image
from scipy.signal import find_peaks

from lib import build_curve, build_trace

OUT = Path(__file__).resolve().parents[1] / "human-battery"
PER_OBJECT = 20
N_MIXED = 40
SEED = 20261209
T_DENSE = np.linspace(0.0, 1.0, 801)
APP_SAMPLES = 301  # string samples per curve shipped to the web app

Fn = Callable[[np.ndarray], np.ndarray]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


@dataclass
class Spec:
    """One generated shape: a function of normalized time plus everything used to make it."""

    fn: Fn
    params: dict[str, Any]
    formula: str
    is_line: bool = False
    cycles_fn: Fn | None = None  # local oscillation frequency (cycles per unit t), if any
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------- rune -> curve


def _time_warp(rng: np.random.Generator, x: str, osc: bool = False) -> tuple[Fn, Fn, dict[str, Any]]:
    """Return u(t), du/dt(t) and the warp params."""
    if x == "plain":
        return (lambda t: t), (lambda t: np.ones_like(t)), {"x": "plain"}
    # a wave in log time crowds the start; keep the squash mild enough for the pins to see it
    t0 = float(10 ** (rng.uniform(-1.2, -0.3) if osc else rng.uniform(-2.5, -0.7)))
    den = math.log1p(1.0 / t0)
    return (
        (lambda t: np.log1p(t / t0) / den),
        (lambda t: 1.0 / ((t0 + t) * den)),
        {"x": "log", "t0": t0},
    )


def _base(rng: np.random.Generator, y: str, m: int) -> tuple[Callable[[np.ndarray], np.ndarray], dict, str]:
    """Base shape as a function of warped time u in [0, 1]."""
    if y == "plain":
        if m == 1:
            s = float(rng.choice([-1.0, 1.0]))
            return (lambda u: s * u), {"slope_sign": s}, "y = s*u"
        v = float(rng.uniform(0.15, 0.85))
        s = float(rng.choice([-1.0, 1.0]))
        return (lambda u: s * (u - v) ** 2), {"vertex_u": v, "sign": s}, "y = s*(u - v)^2"
    if y == "log":
        if m == 1:
            k = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 6.0))
            return (lambda u: np.exp(k * u)), {"k": k}, "y = exp(k*u)"
        k1 = float(rng.uniform(1.0, 3.5))
        k2 = float(k1 * rng.uniform(3.0, 8.0))
        pulse = bool(rng.random() < 0.5)
        if pulse:
            return (
                (lambda u: np.exp(-k1 * u) - np.exp(-k2 * u)),
                {"k1": k1, "k2": k2, "kind": "pulse (opposite signs)"},
                "y = exp(-k1*u) - exp(-k2*u)",
            )
        a = float(rng.uniform(0.3, 0.75))
        return (
            (lambda u: a * np.exp(-k2 * u) + (1 - a) * np.exp(-k1 * u)),
            {"k1": k1, "k2": k2, "a_fast": a, "kind": "bi-exponential (same sign)"},
            "y = a*exp(-k2*u) + (1-a)*exp(-k1*u)",
        )
    # logit
    if m == 1:
        r = float(rng.choice([-1.0, 1.0]) * rng.uniform(7.0, 28.0))
        mid = float(rng.uniform(0.25, 0.75))
        return (lambda u: sigmoid(r * (u - mid))), {"r": r, "mid": mid}, "y = sigmoid(r*(u - mid))"
    m1 = float(rng.uniform(0.15, 0.45))
    m2 = float(rng.uniform(m1 + 0.22, 0.88))
    r1, r2 = (float(rng.uniform(9.0, 30.0)) for _ in range(2))
    opp = bool(rng.random() < 0.5)
    a2 = -1.0 if opp else float(rng.uniform(0.4, 1.4))
    if opp:
        a2 = -float(rng.uniform(0.5, 1.0))
    return (
        (lambda u: sigmoid(r1 * (u - m1)) + a2 * sigmoid(r2 * (u - m2))),
        {"r1": r1, "mid1": m1, "r2": r2, "mid2": m2, "a2": a2,
         "kind": "rise-then-fall (opposite)" if opp else "two-step (same sign)"},
        "y = sigmoid(r1*(u-mid1)) + a2*sigmoid(r2*(u-mid2))",
    )


def _osc(rng: np.random.Generator, y: str, n_pins: int, du: Fn) -> tuple[Callable, dict, str, Fn]:
    """Oscillation term as a function of u, plus local cycles-per-unit-t."""
    # budget: >= ~4.5 pins per cycle where the wave is fastest (start of a log-time axis)
    max_cyc = (n_pins - 1) / (4.5 * float(du(np.array([0.0]))[0]))
    cyc = float(rng.uniform(1.0, max(1.05, min(6.0, max_cyc))))
    phi = float(rng.uniform(0, 2 * math.pi))
    amp = float(rng.uniform(0.25, 0.7) if y != "log" else rng.uniform(0.5, 1.1))
    if y == "plain":
        env, ep, es = (lambda u: np.ones_like(u)), {}, "1"
    elif y == "log":
        lam = float(rng.choice([1.0, 1.0, -1.0]) * rng.uniform(0.8, 3.0))
        env, ep, es = (lambda u: np.exp(-lam * (u - (0.0 if lam > 0 else 1.0)))), {"lam": lam}, "exp(-lam*u) (normalized)"
    else:
        rr = float(rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 25.0))
        mm = float(rng.uniform(0.25, 0.7))
        env, ep, es = (lambda u: sigmoid(rr * (u - mm))), {"r_env": rr, "mid_env": mm}, "sigmoid(r_env*(u-mid_env))"
    term = lambda u: amp * env(u) * np.sin(2 * math.pi * cyc * u + phi)  # noqa: E731
    return term, {"cycles_in_u": cyc, "phase": phi, "amp": amp, **ep}, f"amp * {es} * sin(2*pi*cycles*u + phase)", (lambda t: cyc * du(t))


def rune_spec(rng: np.random.Generator, y: str, x: str, m: int, osc: bool, n_pins: int) -> Spec:
    u_of, du_of, wp = _time_warp(rng, x, osc)
    base, bp, bf = _base(rng, y, m)
    params: dict[str, Any] = {**wp, "base": bp}
    formula = bf
    if osc:
        term, op, of, cyc_t = _osc(rng, y, n_pins, du_of)
        # scale the oscillation to the base's own range so neither swamps the other
        bu = base(np.linspace(0, 1, 401))
        rng_b = float(np.ptp(bu)) or 1.0
        if y == "plain" and m == 1 and rng.random() < 0.35:
            rng_b *= 0.0  # sometimes a level line with the wave on it
            base_used: Callable = lambda u: np.zeros_like(u)  # noqa: E731
            params["base"] = {"flat": True}
            formula = "y = 0"
        else:
            base_used = base
        scale = rng_b if rng_b > 0 else 1.0
        fn = lambda t: base_used(u_of(t)) + scale * term(u_of(t))  # noqa: E731
        params["osc"] = op
        formula = f"{formula} + range(base) * {of}"
        return Spec(fn, params, f"{formula}; {wp_str(x)}", cycles_fn=cyc_t)
    fn = lambda t: base(u_of(t))  # noqa: E731
    return Spec(fn, params, f"{formula}; {wp_str(x)}", is_line=(y == "plain" and m == 1 and x == "plain"))


def wp_str(x: str) -> str:
    return "u = t" if x == "plain" else "u = log(1 + t/t0) / log(1 + 1/t0)"


# ---------------------------------------------------------------------------- mixed


OBJECTS = [
    (y, x, m, osc)
    for y in ("plain", "log", "logit")
    for x in ("plain", "log")
    for m in (1, 2)
    for osc in (False, True)
]


def obj_key(y: str, x: str, m: int, osc: bool) -> str:
    return f"{y}-{x}-m{m}" + ("-osc" if osc else "")


def _norm01(v: np.ndarray) -> np.ndarray:
    p = float(np.ptp(v))
    return (v - v.min()) / p if p > 0 else np.zeros_like(v)


def mixed_spec(rng: np.random.Generator, n_pins: int) -> Spec:
    """Sequential (rise / hold / fall style) or additive composition of rune pieces."""
    if rng.random() < 0.72:
        k = int(rng.choice([2, 3, 3, 4]))
        cuts = np.sort(rng.uniform(0.12, 0.88, k - 1))
        while np.any(np.diff(np.concatenate([[0], cuts, [1]])) < 0.14):
            cuts = np.sort(rng.uniform(0.12, 0.88, k - 1))
        edges = np.concatenate([[0.0], cuts, [1.0]])
        pieces, level = [], float(rng.uniform(0.0, 1.0))
        hold_used = False
        for i in range(k):
            if not hold_used and i > 0 and rng.random() < 0.35:
                obj = ("hold",)
                hold_used = True
                pieces.append({"t0": float(edges[i]), "t1": float(edges[i + 1]), "object": "hold",
                               "start": level, "delta": 0.0})
                continue
            y, x, m, osc = OBJECTS[rng.integers(len(OBJECTS))]
            if osc:
                osc = bool(rng.random() < 0.5)  # waves inside a mix: allowed, not dominant
            # pins inside this piece for the oscillation budget
            seg_pins = max(4, int(round(n_pins * (edges[i + 1] - edges[i]))))
            sub = rune_spec(rng, y, x, m, osc, seg_pins)
            delta = float(rng.choice([-1, 1]) * rng.uniform(0.4, 1.0))
            pieces.append({"t0": float(edges[i]), "t1": float(edges[i + 1]), "object": obj_key(y, x, m, osc),
                           "rune_params": sub.params, "formula": sub.formula, "start": level, "delta": delta,
                           "_fn": sub.fn})
            level += delta
        def fn(t: np.ndarray, pieces=pieces) -> np.ndarray:
            out = np.empty_like(t)
            for p in pieces:
                sel = (t >= p["t0"]) & (t <= p["t1"]) if p is pieces[-1] else (t >= p["t0"]) & (t < p["t1"])
                if p["object"] == "hold":
                    out[sel] = p["start"]
                    continue
                s = (t[sel] - p["t0"]) / (p["t1"] - p["t0"])
                g = p["_fn"](np.linspace(0, 1, 401))
                # map piece so it starts at `start` and ends at `start + delta`
                g0, g1 = float(g[0]), float(g[-1])
                gs = p["_fn"](s)
                if abs(g1 - g0) > 1e-3 * (float(np.ptp(g)) or 1):
                    out[sel] = p["start"] + p["delta"] * (gs - g0) / (g1 - g0)
                else:  # closed shape (pulse, wave): scale by its range instead
                    out[sel] = p["start"] + abs(p["delta"]) * (gs - g0) / (float(np.ptp(g)) or 1.0)
            return out
        # pieces ending where they started (pulse) shift the running level; recompute starts
        lv = pieces[0]["start"]
        for p in pieces:
            p["start"] = lv
            if p["object"] == "hold":
                continue
            g = p["_fn"](np.linspace(0, 1, 401))
            g0, g1 = float(g[0]), float(g[-1])
            if abs(g1 - g0) > 1e-3 * (float(np.ptp(g)) or 1):
                lv = p["start"] + p["delta"]
            else:
                lv = p["start"]
        clean = [{k: v for k, v in p.items() if k != "_fn"} for p in pieces]
        return Spec(fn, {"kind": "sequence", "pieces": clean},
                    "piecewise: each piece = its rune's curve, affinely mapped to [start, start+delta] on [t0, t1]",
                    cycles_fn=None, extra={"cuts": [float(c) for c in cuts]})
    # additive: two different runes, comparable weight
    picks = rng.choice(len(OBJECTS), size=2, replace=False)
    subs, comps = [], []
    for j in picks:
        y, x, m, osc = OBJECTS[j]
        sub = rune_spec(rng, y, x, m, osc, n_pins)
        w = float(rng.uniform(0.4, 1.0) * rng.choice([-1, 1]))
        subs.append((sub, w))
        comps.append({"object": obj_key(y, x, m, osc), "weight": w, "rune_params": sub.params, "formula": sub.formula})
    def fn_add(t: np.ndarray, subs=subs) -> np.ndarray:
        tt = np.linspace(0, 1, 401)
        out = np.zeros_like(t)
        for sub, w in subs:
            g = sub.fn(tt)
            out += w * (sub.fn(t) - g.min()) / (float(np.ptp(g)) or 1.0)
        return out
    cyc = [s.cycles_fn for s, _ in subs if s.cycles_fn is not None]
    return Spec(fn_add, {"kind": "sum", "components": comps},
                "y = sum_i weight_i * normalize01(component_i(t))",
                cycles_fn=(lambda t: sum(c(t) for c in cyc)) if cyc else None)


# ---------------------------------------------------------------------------- pins, checks, plot


def draw_pins(rng: np.random.Generator, n: int) -> tuple[np.ndarray, str]:
    t = np.linspace(0.0, 1.0, n)
    if rng.random() < 0.35:
        h = 1.0 / (n - 1)
        t[1:-1] += rng.uniform(-0.35, 0.35, n - 2) * h
        return t, "jittered"
    return t, "uniform"


def _line_dev(t: np.ndarray, y: np.ndarray) -> float:
    a = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return float(np.max(np.abs(y - a @ coef)))


def check(spec: Spec, t_pins: np.ndarray) -> tuple[bool, str, Any]:
    y_dense = spec.fn(T_DENSE)
    if not np.all(np.isfinite(y_dense)):
        return False, "nonfinite", None
    p = float(np.ptp(y_dense))
    if p <= 0:
        return False, "flat", None
    yn = (y_dense - y_dense.min()) / p
    if not spec.is_line and _line_dev(T_DENSE, yn) < 0.08:
        return False, "too straight", None
    if spec.cycles_fn is not None and spec.params.get("osc") is not None:
        # the wave has to show: at least two visible turn-arounds (5% of the height)
        n_ext = len(find_peaks(yn, prominence=0.05)[0]) + len(find_peaks(-yn, prominence=0.05)[0])
        if n_ext < 2:
            return False, "wave invisible", None
    if spec.cycles_fn is not None:
        gap = np.diff(t_pins)
        mid = 0.5 * (t_pins[1:] + t_pins[:-1])
        if np.any(gap * spec.cycles_fn(mid) > 1.0 / 4.0):
            return False, "aliased", None
    lo = 0.06
    y_pins = lo + (1 - lo) * (spec.fn(t_pins) - y_dense.min()) / p
    try:
        curve = build_curve(build_trace(t_pins, y_pins, output_name="y"))
    except Exception as exc:  # noqa: BLE001
        return False, f"build failed: {exc}", None
    ys = float(curve.trace.scale.y_scale)
    truth = (lo + (1 - lo) * yn) / ys
    err = np.max(np.abs(np.interp(curve.time, T_DENSE, truth) - curve.height)) / float(np.ptp(truth))
    if err > 0.08:
        return False, f"string strays {err:.2f}", None
    return True, "ok", (curve, y_pins, truth)


def render(curve: Any, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.45))
    ax.plot(curve.trace.tau, curve.trace.u_mean, color="#e07b39", lw=1.0, label="dreptele", zorder=2)
    ax.plot(curve.time, curve.height, color="black", lw=2.2, label="string", zorder=3)
    ax.plot(curve.trace.tau, curve.trace.u_mean, "o", color="#777777", ms=5, label="pins", zorder=4)
    ax.set_xlim(0, 1)
    lo, hi = float(np.min(curve.height)), float(np.max(curve.height))
    pad = 0.06 * (hi - lo or 1.0)
    ax.set_ylim(lo - pad, hi + 3 * pad)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.grid(which="major", axis="x", color="#cccccc", lw=1.0)
    ax.grid(which="minor", axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.set_xlabel("normalized time")
    ax.set_title(title, loc="left", fontsize=13)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, dpi=110)
    plt.close(fig)
    buf.seek(0)
    # palette PNG: same look, ~4x smaller files for the zip
    Image.open(buf).convert("RGB").quantize(colors=48, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def make_one(rng: np.random.Generator, make: Callable[[int], Spec], pin_range: tuple[int, int]):
    for attempt in range(400):
        n = int(rng.integers(pin_range[0], pin_range[1] + 1))
        t_pins, layout = draw_pins(rng, n)
        spec = make(n)
        ok, why, res = check(spec, t_pins)
        if ok:
            return spec, t_pins, layout, res, attempt
    raise RuntimeError("could not draw a clean curve")


def main() -> None:
    rng = np.random.default_rng(SEED)
    if OUT.exists():
        for p in OUT.iterdir():
            if p.name != "app":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    OUT.mkdir(exist_ok=True)
    bundle: list[dict[str, Any]] = []
    jobs: list[tuple[str, str, Callable[[int], Spec], tuple[int, int], dict]] = []
    for y, x, m, osc in OBJECTS:
        key = obj_key(y, x, m, osc)
        rune = {"y": y, "x": x, "m": m, "osc": osc}
        for i in range(PER_OBJECT):
            jobs.append((key, f"{key}_{i + 1:02d}",
                         (lambda n, y=y, x=x, m=m, osc=osc: rune_spec(rng, y, x, m, osc, n)), (8, 25), rune))
    for i in range(N_MIXED):
        jobs.append(("mixed", f"mixed_{i + 1:02d}", (lambda n: mixed_spec(rng, n)), (12, 25), None))

    order = rng.permutation(len(jobs))  # shuffled index for the app / blind labelling
    blind = {int(j): int(k) + 1 for k, j in enumerate(order)}
    for j, (folder, cid, make, pr, rune) in enumerate(jobs):
        spec, t_pins, layout, (curve, y_pins, truth), tries = make_one(rng, make, pr)
        d = OUT / folder
        d.mkdir(exist_ok=True)
        render(curve, f"#{blind[j]:03d}", d / f"{cid}.png")
        ys = float(curve.trace.scale.y_scale)
        side = {
            "id": cid,
            "blind_no": blind[j],
            "object": folder,
            "rune": rune,
            "formula": spec.formula,
            "params": spec.params,
            "n_pins": int(t_pins.size),
            "pin_layout": layout,
            "pins_t": t_pins,
            "pins_y": y_pins / ys,
            "note": "pins_y and the plot share the same normalized units; x axis = normalized time in [0, 1]",
        }
        (d / f"{cid}.json").write_text(json.dumps(_jsonable(side), indent=1))
        ts = np.linspace(0, 1, APP_SAMPLES)
        bundle.append({
            "id": cid, "no": blind[j], "object": folder,
            "pins": [[round(float(a), 5), round(float(b), 5)] for a, b in zip(curve.trace.tau, curve.trace.u_mean)],
            "string": [round(float(v), 5) for v in np.interp(ts, curve.time, curve.height)],
        })
        if (j + 1) % 40 == 0:
            print(f"{j + 1}/{len(jobs)}")
    bundle.sort(key=lambda b: b["no"])
    app = OUT / "app"
    app.mkdir(exist_ok=True)
    (app / "curves.js").write_text("window.BATTERY = " + json.dumps(bundle, separators=(",", ":")) + ";\n")
    page = app / "index.html"
    if page.exists():  # one-file copy (data inlined) for sharing / hosting without the folder
        html = page.read_text().replace('<script src="curves.js"></script>',
                                        "<script>" + (app / "curves.js").read_text() + "</script>")
        (app / "labeller_standalone.html").write_text(html)
    (OUT / "index.json").write_text(json.dumps(
        [{"no": b["no"], "id": b["id"], "object": b["object"]} for b in bundle], indent=0))
    zpath = OUT / "human-battery.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p != zpath:
                z.write(p, Path("human-battery") / p.relative_to(OUT))
    print("wrote", len(bundle), "curves ->", OUT)


if __name__ == "__main__":
    main()
