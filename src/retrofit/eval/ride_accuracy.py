"""Accuracy of the Tracer's hot strip against ground truth (training-design stages 1-3).

For each case: draw a true curve from the generator's recipes, then ride

* ``truth``: the true curve itself (dense truth samples through the builder),
* ``clean``: 5-25 dots sampled from it, rebuilt with the app's builder, no noise (stage 2),
* ``noise-<f>``: the same dots with observation noise f of the amplitude (stage 3),

and compare each ride with the truth ride (hot strip, readings, banking) and with the
recipe's true feature boxes (coverage, landmark hits, precision). The hot strip is the corners
(|bend| > 1). Each version's corners are also run through the noise test
(``retrofit.curve.significance``, global ERL envelope against a straight-line null) at several
levels alpha, and the surviving strip is compared with the truth's corners the same way.
Everything is in normalized time tau, so the comparisons don't depend on units.

Heavy: meant to run on Colab via ``notebooks/ride_accuracy_colab.ipynb``.
"""

import json
import math
import statistics
import time
from collections import defaultdict
from typing import Any

import numpy as np

from retrofit.curve import CurveConfig, build_curve
from retrofit.generator.engine import GeneratorConfig
from retrofit.generator.recipes import sample_truth_recipe
from retrofit.generator.sampling import add_observation_noise, sample_timestamps
from retrofit.generator.types import VALID_SHAPE_TYPES, SamplingStyle, ShapeType
from retrofit.io import build_trace
from retrofit.io.contract import _MIN_POINTS

# Stage 2 sparsity: 5-25 dots per curve (docs/training_design_notes.md section 1), but the
# app's trace contract refuses fewer than its own minimum, so the range starts there.
N_DOTS = (max(5, _MIN_POINTS), 25)
# Stage 3 noise: the generator's own noise range (GeneratorConfig.noise_range) ends and middle.
_NR = GeneratorConfig().noise_range
NOISE_LEVELS = tuple(round(v, 12) for v in (_NR[0], 0.5 * (_NR[0] + _NR[1]), _NR[1]))
# Dense truth samples fed to the builder to stand in for the exact true curve (the
# generator's own truth resolution). The truth is built without midpoint refinement: on dense
# samples refinement only adds a curvature ripple at the sample spacing (a midpoint between
# every pair), which the Tracer then reads as dozens of spurious hot segments.
N_TRUTH = GeneratorConfig().n_truth
TRUTH_CONFIG = CurveConfig(bspline_refine=0, denoise=False)
# Comparison grid on normalized time.
_GRID = np.linspace(0.0, 1.0, 1001)
READINGS = ("speed", "braking", "side_force", "swing", "ruler", "heat")
_STYLES = (
    SamplingStyle.UNIFORM_JITTER,
    SamplingStyle.FRONT_LOADED,
    SamplingStyle.CLUSTERED_GAP,
    SamplingStyle.REPLICATES,
)


def _mask(windows: Any) -> np.ndarray:
    """The comparison grid's points that lie inside any of the time windows."""
    hot = np.zeros(_GRID.size, dtype=bool)
    for a, b in windows:
        hot |= (_GRID >= a) & (_GRID <= b)
    return hot


def _ride_of(t: np.ndarray, y: np.ndarray, config: CurveConfig) -> dict[str, Any]:
    """Build and ride one curve; return its strip and readings on the comparison grid."""
    t0 = time.perf_counter()
    curve = build_curve(build_trace(t, y, output_name="Y"), config=config)
    ride = curve.ride
    if ride is None:
        raise RuntimeError("no ride on the default B-spline path")
    out: dict[str, Any] = {
        "seconds": time.perf_counter() - t0,
        "banking": curve.banking,
        "crumbs": int(ride.param.size),
        "rejected": int(ride.rejected_steps),
        "windows": [list(w) for w in ride.hot_windows()],
        "hot": _mask(ride.hot_windows()),
        # Inputs of the noise test, run later in batched GPU chunks in the main process.
        "test": {
            "trace": curve.trace,
            "ride": ride,
            "sigma": curve.noise,
            "degree": config.bspline_degree,
            "refine": config.bspline_refine,
            "denoise": config.denoise,
            "banking": curve.banking,
        },
    }
    for name in READINGS:
        vals = getattr(ride, name)
        if name == "heat":
            vals = np.log(vals)
        out[name] = np.interp(_GRID, ride.time, vals)
    return out


def _box_scores(hot: np.ndarray, boxes: list[tuple[str, float, float, float | None]]) -> dict:
    """Coverage of each true box by the hot strip, landmark hits, and hot-strip precision."""
    inside_any = np.zeros(np.shape(hot), dtype=bool)
    cover, hits = [], []
    for _, b0, b1, land in boxes:
        m = (_GRID >= b0) & (_GRID <= b1)
        inside_any |= m
        if np.any(m):
            cover.append(float(np.mean(hot[m])))
        if land is not None and 0.0 <= land <= 1.0:
            j = int(np.argmin(np.abs(_GRID - land)))
            hits.append(bool(hot[j]))
    n_hot = int(np.sum(hot))
    # When the true boxes cover the whole curve every hot point is "inside a box", so
    # precision says nothing there and is left out.
    gaps = not bool(np.all(inside_any))
    hot_frac = float(np.mean(hot))
    box_share = float(np.mean(inside_any))
    cover = float(np.mean(cover)) if cover else None
    hit = float(np.mean(hits)) if hits else None
    prec = float(np.sum(hot & inside_any)) / n_hot if n_hot and gaps else None
    # Lift over a random strip of the same width: a random hot set covers a box with
    # probability = its width, and lands on a landmark with probability hot_frac.
    return {
        "box_coverage": cover,
        "landmark_hit": hit,
        "hot_precision": prec,
        "hot_fraction": hot_frac,
        "box_share": box_share,
        "box_coverage_lift": (cover - hot_frac) if cover is not None else None,
        "landmark_hit_lift": (hit - hot_frac) if hit is not None else None,
        "hot_precision_lift": (prec - box_share) if prec is not None else None,
        "boxes_cover_all": bool(np.all(inside_any)),
    }


def _vs_truth(ride: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    hot, hot_t = ride["hot"], truth["hot"]
    union = int(np.sum(hot | hot_t))
    out: dict[str, Any] = {
        "strip_disagree": float(np.mean(hot != hot_t)),
        "hot_iou": float(np.sum(hot & hot_t)) / union if union else 1.0,
        "log_banking_ratio": math.log(ride["banking"] / truth["banking"]),
    }
    for name in READINGS:
        a, b = ride[name], truth[name]
        out[f"{name}_maxdiff"] = float(np.max(np.abs(a - b)))
        out[f"{name}_corr"] = (
            float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None
        )
    return out


def draw_case(seed: int, shape_type: str) -> dict[str, Any] | None:
    """The true curve, its sparse dots, the noisy versions, and the true boxes of one case."""
    rng = np.random.default_rng(seed)
    stype = ShapeType(shape_type)
    weights = np.asarray(GeneratorConfig().sampling_weights, dtype=np.float64)
    rec = None
    for _ in range(25):
        style = _STYLES[int(rng.choice(len(_STYLES), p=weights / weights.sum()))]
        t_obs, n_rep = sample_timestamps(rng, style)
        t_dense = np.linspace(float(t_obs[0]), float(t_obs[-1]), N_TRUTH)
        try:
            rec = sample_truth_recipe(stype, rng, t_obs, t_dense)
        except (RuntimeError, ValueError):
            continue
        y_obs = np.asarray(rec["y_obs"], dtype=np.float64)
        y_den = np.asarray(rec["y_dense"], dtype=np.float64)
        if np.all(np.isfinite(y_obs)) and np.all(np.isfinite(y_den)) and y_obs.max() > 1e-6:
            break
        rec = None
    if rec is None:
        return None

    # Stage 2 sparsity: keep the first and last dots (same time span) and a random subset.
    n_dots = int(rng.integers(N_DOTS[0], N_DOTS[1] + 1))
    if t_obs.size > n_dots:
        mid = np.sort(rng.choice(np.arange(1, t_obs.size - 1), size=n_dots - 2, replace=False))
        keep = np.concatenate([[0], mid, [t_obs.size - 1]])
    else:
        keep = np.arange(t_obs.size)
    t_sub, y_sub = t_obs[keep], y_obs[keep]
    boxes = [
        (str(b[0]), float(b[1]), float(b[2]), None if b[3] is None else float(b[3]))
        for b in rec["raw_boxes"]
        if str(b[0]) != str(ShapeType.INVALID)
    ]
    versions: list[tuple[str, float | None, np.ndarray, np.ndarray]] = [
        ("truth", None, t_dense, y_den),
        ("clean", 0.0, t_sub, y_sub),
    ]
    for f in NOISE_LEVELS:
        y_n = add_observation_noise(rng, y_sub, noise_frac=f, n_replicates=n_rep)
        versions.append((f"noise-{f:g}", f, t_sub, y_n))
    return {
        "variant": rec["variant"],
        "style": str(style),
        "dots": int(t_sub.size),
        "replicates": int(n_rep),
        "boxes": boxes,
        "versions": versions,
    }


def run_case(seed: int, shape_type: str) -> list[dict[str, Any]]:
    """One true curve, ridden as truth, clean dots, and noisy dots. One row per version."""
    base: dict[str, Any] = {"seed": seed, "type": shape_type}
    case = draw_case(seed, shape_type)
    if case is None:
        return [{**base, "version": "truth", "ok": False, "error": "no valid recipe"}]
    boxes = case["boxes"]
    base.update(
        {
            "variant": case["variant"],
            "style": case["style"],
            "dots": case["dots"],
            "replicates": case["replicates"],
            "boxes": json.dumps(boxes),
        }
    )
    versions = case["versions"]

    rows: list[dict[str, Any]] = []
    truth_ride: dict[str, Any] | None = None
    for name, noise, t, y in versions:
        row = {**base, "version": name, "noise": noise}
        try:
            ride = _ride_of(t, y, TRUTH_CONFIG if name == "truth" else CurveConfig())
        except Exception as exc:  # noqa: BLE001 - every failure is a result to report
            rows.append({**row, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            if name == "truth":
                return rows
            continue
        if name == "truth":
            truth_ride = ride
        row.update(
            {
                "_test": ride["test"],
                "_truth_hot": (truth_ride if truth_ride is not None else ride)["hot"],
                "ok": True,
                "sigma_hat": ride["test"]["sigma"],
                "error": None,
                "seconds": ride["seconds"],
                "banking": ride["banking"],
                "crumbs": ride["crumbs"],
                "rejected": ride["rejected"],
                "segments": len(ride["windows"]),
                "windows": json.dumps([[round(a, 5), round(b, 5)] for a, b in ride["windows"]]),
            }
        )
        row.update(_box_scores(ride["hot"], boxes))
        if truth_ride is not None and name != "truth":
            row.update(_vs_truth(ride, truth_ride))
        rows.append(row)
    return rows


def _alpha_key(alpha: float) -> str:
    return f"a{alpha:g}"


def add_corner_tests(
    rows: list[dict[str, Any]],
    *,
    alphas: tuple[float, ...],
    n_sim: int,
    device: Any = None,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Run the batched GPU ruler noise test on ridden rows and score surviving strips vs truth."""
    from retrofit.curve.significance import corner_test_many

    pending: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []
    for row in rows:
        inp = row.pop("_test", None)
        truth_hot = row.pop("_truth_hot", None)
        if inp is None or truth_hot is None:
            continue
        pending.append((row, truth_hot, {**inp, "seed": int(row["seed"])}))

    if not pending:
        return rows

    t0 = time.perf_counter()
    tests = corner_test_many(
        [p[2] for p in pending],
        alphas=alphas,
        n_sim=n_sim,
        device=device,
        batch_size=batch_size,
    )
    per_row_sec = (time.perf_counter() - t0) / len(pending)

    for (row, truth_hot, _), test in zip(pending, tests, strict=True):
        row["test_seconds"] = per_row_sec
        row["p_value"] = test.p_value
        row["min_strength"] = min(test.strength) if test.strength else None
        row["strengths"] = json.dumps([round(v, 4) for v in test.strength])
        boxes = json.loads(row["boxes"]) if "boxes" in row else []
        for alpha in alphas:
            key = _alpha_key(alpha)
            hot = _mask(test.windows[alpha])
            union = int(np.sum(hot | truth_hot))
            b_sc = _box_scores(hot, boxes) if boxes else {}
            row[f"{key}_strip_disagree"] = float(np.mean(hot != truth_hot))
            row[f"{key}_hot_iou"] = float(np.sum(hot & truth_hot)) / union if union else 1.0
            row[f"{key}_hot_fraction"] = float(np.mean(hot))
            row[f"{key}_box_coverage"] = b_sc.get("box_coverage")
            row[f"{key}_landmark_hit"] = b_sc.get("landmark_hit")
            row[f"{key}_segments"] = len(test.windows[alpha])
            row[f"{key}_any"] = bool(test.windows[alpha])
            row[f"{key}_reject"] = bool(test.p_value <= alpha)
            row[f"{key}_windows"] = json.dumps(
                [[round(a, 5), round(b, 5)] for a, b in test.windows[alpha]]
            )
    return rows


def strip_private(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the noise-test inputs (when the test is not run)."""
    for row in rows:
        row.pop("_test", None)
        row.pop("_truth_hot", None)
    return rows


def _q(vals: list[float]) -> dict[str, float] | None:
    v = sorted(x for x in vals if x is not None and math.isfinite(x))
    if not v:
        return None
    qs = statistics.quantiles(v, n=10, method="inclusive") if len(v) > 1 else [v[0]] * 9
    return {
        "n": len(v),
        "p10": qs[0],
        "median": statistics.median(v),
        "mean": statistics.fmean(v),
        "p90": qs[8],
    }


_SUMMARY_KEYS = (
    "strip_disagree",
    "hot_iou",
    "box_coverage",
    "landmark_hit",
    "hot_precision",
    "hot_fraction",
    "segments",
    "log_banking_ratio",
    *(f"{r}_corr" for r in READINGS),
    *(f"{r}_maxdiff" for r in READINGS),
    "seconds",
    "test_seconds",
    "p_value",
    "min_strength",
    "sigma_hat",
)


def _alpha_keys(rows: list[dict[str, Any]]) -> list[str]:
    keys = sorted({k for r in rows for k in r if k.startswith("a") and k.endswith("_any")})
    return [k[: -len("_any")] for k in keys]


def _share(flags: list[Any]) -> float | None:
    v = [bool(f) for f in flags if f is not None]
    return sum(v) / len(v) if v else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantiles of every score by version, by version x type, and by version x dot count."""
    by_version: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_version[r["version"]].append(r)
    out: dict[str, Any] = {"cases": len({(r["seed"], r["type"]) for r in rows}), "versions": {}}
    for ver, rs in sorted(by_version.items()):
        ok = [r for r in rs if r.get("ok")]
        nonlin = [r for r in ok if r.get("type") != "linear"]
        pure_lin = [
            r for r in ok if r.get("type") == "linear" and r.get("variant") != "delayed-ramp"
        ]
        ramp_lin = [
            r for r in ok if r.get("type") == "linear" and r.get("variant") == "delayed-ramp"
        ]
        errors: dict[str, int] = defaultdict(int)
        for r in rs:
            if not r.get("ok"):
                errors[str(r.get("error"))[:120]] += 1
        block: dict[str, Any] = {
            "rows": len(rs),
            "failed": len(rs) - len(ok),
            "boxes_cover_all_share": (
                sum(bool(r.get("boxes_cover_all")) for r in ok) / len(ok) if ok else None
            ),
            "errors": dict(errors),
            "overall": {k: _q([r.get(k) for r in ok]) for k in _SUMMARY_KEYS},
            "nonlinear": {
                k: _q([r.get(k) for r in nonlin])
                for k in (
                    "strip_disagree",
                    "hot_iou",
                    "box_coverage",
                    "landmark_hit",
                    "hot_precision",
                    "hot_fraction",
                    "box_coverage_lift",
                    "landmark_hit_lift",
                    "hot_precision_lift",
                )
            },
            "by_type": {},
            "linear_variants": {},
            "by_dots": {},
        }
        akeys = _alpha_keys(ok)
        block["alpha"] = {
            a: {
                "strip_disagree": _q([r.get(f"{a}_strip_disagree") for r in ok]),
                "hot_iou": _q([r.get(f"{a}_hot_iou") for r in ok]),
                "hot_fraction": _q([r.get(f"{a}_hot_fraction") for r in ok]),
                "nonlin_box_coverage": _q([r.get(f"{a}_box_coverage") for r in nonlin]),
                "nonlin_landmark_hit": _q([r.get(f"{a}_landmark_hit") for r in nonlin]),
                "segments": _q([r.get(f"{a}_segments") for r in ok]),
                "any_share": _share([r.get(f"{a}_any") for r in ok]),
                "reject_share": _share([r.get(f"{a}_reject") for r in ok]),
            }
            for a in akeys
        }
        for label, sub_lin in (("pure_linear", pure_lin), ("delayed_ramp", ramp_lin)):
            block["linear_variants"][label] = {
                "n": len(sub_lin),
                "raw_any_share": _share([bool(json.loads(r["windows"])) for r in sub_lin]),
                **{
                    a: {
                        "any_share": _share([r.get(f"{a}_any") for r in sub_lin]),
                        "reject_share": _share([r.get(f"{a}_reject") for r in sub_lin]),
                    }
                    for a in akeys
                },
            }
        for typ in sorted({r["type"] for r in ok}):
            sub = [r for r in ok if r["type"] == typ]
            block["by_type"][typ] = {
                k: _q([r.get(k) for r in sub])
                for k in (
                    "strip_disagree",
                    "hot_iou",
                    "hot_fraction",
                    "box_coverage",
                    "landmark_hit",
                )
            }
            for a in akeys:
                block["by_type"][typ][a] = {
                    "strip_disagree": _q([r.get(f"{a}_strip_disagree") for r in sub]),
                    "box_coverage": _q([r.get(f"{a}_box_coverage") for r in sub]),
                    "landmark_hit": _q([r.get(f"{a}_landmark_hit") for r in sub]),
                    "any_share": _share([r.get(f"{a}_any") for r in sub]),
                    "reject_share": _share([r.get(f"{a}_reject") for r in sub]),
                }
        for lo, hi in ((5, 9), (10, 14), (15, 19), (20, 25)):
            sub = [r for r in ok if lo <= r.get("dots", 0) <= hi]
            block["by_dots"][f"{lo}-{hi}"] = {
                k: _q([r.get(k) for r in sub])
                for k in ("strip_disagree", "hot_iou", "box_coverage")
            }
            for a in akeys:
                block["by_dots"][f"{lo}-{hi}"][a] = _q([r.get(f"{a}_strip_disagree") for r in sub])
        out["versions"][ver] = block
    return out


def all_case_args(per_type: int, seed: int = 0) -> list[tuple[int, str]]:
    """(seed, type) for every case: ``per_type`` curves of each valid shape type."""
    return [
        (seed * 1_000_003 + i * len(VALID_SHAPE_TYPES) + k, str(t))
        for i in range(per_type)
        for k, t in enumerate(VALID_SHAPE_TYPES)
    ]
