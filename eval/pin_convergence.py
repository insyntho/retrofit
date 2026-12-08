"""Pin-by-pin convergence & real-data (Theoph, Indometh) benchmark for string-first Retrofit.

Tests the core corkboard-and-string thesis directly:
1. Sparse pins -> build the cubic B-spline string -> read Shape (Charts & Runes) on the string ->
   fit ODE parameters guided by the string & anchored by the pins -> suggest next pin ``t*``.
2. Adding pins (6 -> 8 -> 10 -> 15 -> 25) converges both the string and the proposed ODE, and
   placing each new pin at the active ``t*`` beats random pin placement.
3. Works on real sparse biomedical PK data (``Theoph`` oral Bateman pulse, Boeckmann et al. 1994;
   ``Indometh`` IV bi-exponential decay, Kwan et al. 1976) at both 6 pins and full 11 pins.

Usage:
    uv run python eval/pin_convergence.py
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lib import build_trace, discover
from lib.objects import default_objects
from lib.types import FloatArray

# Real sparse biomedical datasets (evidence log E-008):
# Theoph Subject 1 (Boeckmann, Sheiner & Beal 1994; oral theophylline, expected: Pulse).
THEOPH_S1_T = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
THEOPH_S1_Y = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])

# Indometh Subjects 1-6 (Kwan et al. 1976; IV indomethacin, expected: BiExponential).
INDOMETH_T = np.array([0.25, 0.50, 0.75, 1.00, 1.25, 2.00, 3.00, 4.00, 5.00, 6.00, 8.00])
INDOMETH_SUBJECTS: dict[str, FloatArray] = {
    "Indometh-S1": np.array([1.50, 0.94, 0.78, 0.48, 0.37, 0.19, 0.12, 0.11, 0.08, 0.07, 0.05]),
    "Indometh-S2": np.array([2.03, 1.63, 0.71, 0.70, 0.64, 0.36, 0.32, 0.20, 0.25, 0.12, 0.08]),
    "Indometh-S3": np.array([2.72, 1.49, 1.16, 0.80, 0.80, 0.39, 0.22, 0.12, 0.11, 0.08, 0.08]),
    "Indometh-S4": np.array([1.85, 1.39, 1.02, 0.89, 0.59, 0.40, 0.16, 0.11, 0.10, 0.07, 0.07]),
    "Indometh-S5": np.array([2.05, 1.04, 0.81, 0.39, 0.30, 0.23, 0.13, 0.11, 0.08, 0.10, 0.06]),
    "Indometh-S6": np.array([2.31, 1.44, 1.03, 0.84, 0.64, 0.42, 0.24, 0.17, 0.13, 0.10, 0.09]),
}


@dataclass(frozen=True, slots=True)
class GroundTruthSystem:
    name: str
    true_object: str
    t_end: float
    fn: Callable[[FloatArray], FloatArray]


def synthetic_systems() -> tuple[GroundTruthSystem, ...]:
    """Six canonical dynamical systems spanning Linear, Exp, BiExp, Logistic, Sqrt, and Pulse."""
    return (
        GroundTruthSystem("Linear", "Linear", 100.0, lambda t: 0.4 + 0.02 * t),
        GroundTruthSystem("Exponential", "Exponential", 100.0, lambda t: 4.0 * np.exp(-0.035 * t)),
        GroundTruthSystem(
            "BiExponential",
            "BiExponential",
            100.0,
            lambda t: 7.0 * np.exp(-0.18 * t) + 3.0 * np.exp(-0.015 * t),
        ),
        GroundTruthSystem(
            "Logistic",
            "Logistic",
            100.0,
            lambda t: 10.0 / (1.0 + 24.0 * np.exp(-0.08 * t)),
        ),
        GroundTruthSystem(
            "Sqrt",
            "Sqrt",
            100.0,
            lambda t: np.sqrt(0.15**2 + 0.04 * t) - 0.05,
        ),
        GroundTruthSystem(
            "Pulse",
            "Pulse",
            120.0,
            lambda t: 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t) - np.exp(-0.11 * t)),
        ),
    )


def _eval_real_pk() -> list[str]:
    lines = [
        "## Real Sparse Biomedical PK Data (Theoph & Indometh)",
        "",
        "| Dataset | Pins | Expected | Stage-1 String Rune | Stage-1 Obj | "
        "Stage-2 Top1 | Stage-2 Top2 | Pin NRMSE | Str NRMSE | Next t* |",
        "|---|---:|---|---|---|---|---|---:|---:|---:|",
    ]
    objects = default_objects()
    idx6 = [0, 1, 3, 5, 8, 10]

    cases: list[tuple[str, FloatArray, FloatArray, str]] = [
        ("Theoph-S1", THEOPH_S1_T, THEOPH_S1_Y, "Pulse"),
    ]
    for name, y_vals in INDOMETH_SUBJECTS.items():
        cases.append((name, INDOMETH_T, y_vals, "BiExponential"))

    for label, t_full, y_full, expected in cases:
        for n_tag, sel in (("6", idx6), ("11", list(range(t_full.size)))):
            t_sub = t_full[sel]
            y_sub = y_full[sel]
            res = discover(
                build_trace(t_sub, y_sub, output_name="Conc"), objects=objects, top_k=4
            )
            shape = res.string_shape
            top1 = res.candidates[0].object_name if res.candidates else "-"
            top2 = res.candidates[1].object_name if len(res.candidates) > 1 else "-"
            pin_err = f"{res.candidates[0].nrmse:.1%}" if res.candidates else "-"
            str_err = f"{res.candidates[0].string_nrmse:.1%}" if res.candidates else "-"
            t_star = f"{res.next_sample_t:.2f}" if res.next_sample_t is not None else "-"
            lines.append(
                f"| `{label}` | {n_tag} | `{expected}` | `{shape.primary_rune.key}` | "
                f"`{shape.primary_object}` | `{top1}` | `{top2}` | {pin_err} | "
                f"{str_err} | {t_star} |"
            )
    return lines


def _run_pin_convergence(noise_frac: float = 0.025, seed: int = 2026) -> list[str]:
    """Compare active t* pin placement vs uniform/random pin refinement from 6 -> 15 pins."""
    objects = default_objects()
    systems = synthetic_systems()
    pin_counts = (6, 8, 10, 15)
    lines = [
        f"## Pin-by-Pin Convergence (noise={noise_frac:.1%}, 6 -> 15 pins)",
        "",
        "| Mode | Pins | String Err | Stage-1 Top1 | Stage-1 Top2 | "
        "Stage-2 Top1 | Stage-2 Top2 | Reality NRMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mode in ("active-t*", "random"):
        rng = np.random.default_rng(seed)
        stats: dict[int, list[tuple[float, bool, bool, bool, bool, float]]] = {
            n: [] for n in pin_counts
        }
        for sys_spec in systems:
            t_dense = np.linspace(0.0, sys_spec.t_end, 200)
            y_dense = sys_spec.fn(t_dense)
            y_peak = max(float(np.max(y_dense)), 1e-6)
            sigma = noise_frac * max(float(np.ptp(y_dense)), 0.1 * y_peak)

            t_pins = np.linspace(0.0, sys_spec.t_end, 6)
            y_pins = np.maximum(
                sys_spec.fn(t_pins) + rng.normal(0.0, sigma, size=t_pins.size), 0.0
            )

            while t_pins.size <= pin_counts[-1]:
                trace = build_trace(t_pins, y_pins, output_name="Y")
                res = discover(trace, objects=objects, top_k=3)
                if t_pins.size in stats:
                    c_t = trace.scale.to_t(res.curve.time)
                    c_y = trace.scale.to_y(res.curve.height)
                    str_err = float(
                        np.sqrt(np.mean((np.interp(t_dense, c_t, c_y) - y_dense) ** 2)) / y_peak
                    )
                    s1_top1 = res.string_shape.primary_object == sys_spec.true_object
                    s1_top2 = sys_spec.true_object in res.string_shape.ranked_objects[:2]
                    cand_names = [c.object_name for c in res.candidates]
                    s2_top1 = bool(cand_names) and cand_names[0] == sys_spec.true_object
                    s2_top2 = sys_spec.true_object in cand_names[:2]
                    if res.candidates:
                        top_c = res.candidates[0]
                        y_pred = np.interp(t_dense, top_c.t_sim, top_c.y_sim)
                        real_err = float(np.sqrt(np.mean((y_pred - y_dense) ** 2)) / y_peak)
                    else:
                        real_err = 1.0
                    stats[t_pins.size].append(
                        (str_err, s1_top1, s1_top2, s2_top1, s2_top2, real_err)
                    )

                if t_pins.size == pin_counts[-1]:
                    break

                # Pick the next pin inside [0, t_end]
                if (
                    mode == "active-t*"
                    and res.next_sample_t is not None
                    and 0.0 < res.next_sample_t < sys_spec.t_end
                    and float(np.min(np.abs(t_pins - res.next_sample_t))) > 0.01 * sys_spec.t_end
                ):
                    t_new = float(res.next_sample_t)
                else:
                    for _ in range(20):
                        cand_t = float(rng.uniform(0.02 * sys_spec.t_end, 0.98 * sys_spec.t_end))
                        if float(np.min(np.abs(t_pins - cand_t))) > 0.01 * sys_spec.t_end:
                            t_new = cand_t
                            break
                    else:
                        gaps = np.diff(t_pins)
                        k = int(np.argmax(gaps))
                        t_new = 0.5 * float(t_pins[k] + t_pins[k + 1])

                y_new = float(
                    max(sys_spec.fn(np.array([t_new]))[0] + rng.normal(0.0, sigma), 0.0)
                )
                order = np.argsort(np.append(t_pins, t_new))
                t_pins = np.append(t_pins, t_new)[order]
                y_pins = np.append(y_pins, y_new)[order]

        for n_p in pin_counts:
            rows = stats[n_p]
            m_str = 100.0 * float(np.mean([r[0] for r in rows]))
            s1_1 = 100.0 * float(np.mean([r[1] for r in rows]))
            s1_2 = 100.0 * float(np.mean([r[2] for r in rows]))
            s2_1 = 100.0 * float(np.mean([r[3] for r in rows]))
            s2_2 = 100.0 * float(np.mean([r[4] for r in rows]))
            m_real = 100.0 * float(np.mean([r[5] for r in rows]))
            lines.append(
                f"| `{mode}` | {n_p} | {m_str:5.2f}% | {s1_1:5.1f}% | {s1_2:5.1f}% | "
                f"{s2_1:5.1f}% | {s2_2:5.1f}% | {m_real:5.2f}% |"
            )
    return lines


def main() -> None:
    print("# String-First Retrofit: Pin Convergence & Real Lab PK Evaluation\n", flush=True)
    print("\n".join(_eval_real_pk()), flush=True)
    print("", flush=True)
    print("\n".join(_run_pin_convergence()), flush=True)


if __name__ == "__main__":
    main()
