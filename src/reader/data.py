"""Training data for the rune reader: rune-gen curves (same grammar the labellers see) read
through the string -> ride pipeline. Dots are exact; nothing downstream sees them.

Per sample:
  channels (C, N): the Stage-I string/ride channels on a uniform arc-length grid, plus the
                   normalized time at each grid point (so log-time warps are visible) and the
                   bend (signed turn per length).
  context  (12,):  window context from ``extract_curve_features``.
  y, x, m, osc:    rune factors (-1 for mixed compositions: those heads are masked).
  mixed:           1 for a mixed composition.
  bends (N,):      1 inside the code's bend boxes (weak target for the interesting head).
"""

from __future__ import annotations

import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from eval.human_battery import OBJECTS, make_one, mixed_spec, rune_spec
from src.model.features import N_SAMPLES, extract_curve_features

Y_AXES = ("plain", "log", "logit")
X_AXES = ("plain", "log")
N_CH = 14  # 10 Stage-I channels + time + asinh(bend) (= signed moment) + short/long steady cabin
MIXED_FRAC = 0.15


@dataclass
class ReaderData:
    channels: np.ndarray  # (B, N_CH, N) float32
    context: np.ndarray  # (B, 12) float32
    y: np.ndarray  # (B,) int64, -1 = n/a
    x: np.ndarray
    m: np.ndarray  # 0 -> m=1, 1 -> m=2
    osc: np.ndarray
    mixed: np.ndarray  # (B,) float32
    bends: np.ndarray  # (B, N) float32
    tgrid: np.ndarray  # (B, N) float32, normalized time at each grid point
    boxes: np.ndarray | None = None  # (B, len(boxes.VARIANTS), N_BOX) uint8, optional

    def __len__(self) -> int:
        return int(self.y.size)

    def save(self, path: str) -> None:
        np.savez_compressed(path, **{k: v for k, v in self.__dict__.items() if v is not None})

    @classmethod
    def load(cls, path: str) -> ReaderData:
        z = np.load(path)
        return cls(**{k: z[k] for k in z.files})


def steady_cabins(s: np.ndarray, bend: np.ndarray, normalize: bool = True) -> list[np.ndarray]:
    """Two gondola cabins on a steady-speed trolley (no gravity: height can't leak in).

    short: tuned to the tightest bend (omega = 2 pi max|bend|), rings briefly = the drawn width.
    long:  tuned to the average turning (omega = 2 pi mean|bend|), rings long = a memory of
           "a bend happened back there and it's still settling" (math thread, 12-09: moment +
           both cabins beat moment alone on composites).
    Returned as log(amplitude / max + 1e-3), causal.
    """
    from lib.curve import ride as R

    L = float(s[-1]) or 1.0
    om_s = R._cabin_omega_geom(bend, L)
    om_l = 2.0 * math.pi * max(float(np.trapezoid(np.abs(bend), s)) / L, 1e-9)
    out = []
    for om in (om_s, om_l):
        _, _, E, _ = R._gondola(s, bend, None, om)
        h = np.sqrt(np.maximum(R._ring_follow(s, E, 2.0 * R._CABIN_DAMPING * om), 0.0))
        out.append(np.log(h / (h.max() + 1e-12) + 1e-3) if normalize else h)
    return out


def features_from_curve(curve) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # noqa: ANN001
    """(channels, context, bend-box mask, time grid) on the uniform arc-length grid."""
    ch, ctx = extract_curve_features(curve)
    ride = curve.ride
    s_all = ride.distance
    sq = np.linspace(float(s_all[0]), float(s_all[-1]), N_SAMPLES)
    tq = np.interp(sq, s_all, ride.time)
    bend = np.arcsinh(np.interp(sq, s_all, ride.bend) / 4.0)
    mask = np.zeros(N_SAMPLES, dtype=np.float32)
    for a, b in ride.hot_segments():
        mask[(sq >= a) & (sq <= b)] = 1.0
    cab = steady_cabins(ride.distance, ride.bend)
    cabins = np.stack([np.interp(sq, s_all, c) for c in cab])
    full = np.concatenate([ch, tq[None].astype(np.float32), bend[None].astype(np.float32), cabins.astype(np.float32)], axis=0)
    return full.astype(np.float32), ctx.astype(np.float32), mask, tq.astype(np.float32)


def _chunk(args: tuple[int, int] | tuple[int, int, bool]) -> dict[str, np.ndarray]:
    n, seed, *rest = args
    with_boxes = bool(rest and rest[0])
    rng = np.random.default_rng(seed)
    keys = ("channels", "context", "y", "x", "m", "osc", "mixed", "bends", "tgrid") + (("boxes",) if with_boxes else ())
    out: dict[str, list] = {k: [] for k in keys}
    while len(out["y"]) < n:
        try:
            if rng.random() < MIXED_FRAC:
                *_, (curve, _, _), _ = make_one(rng, lambda k: mixed_spec(rng, k), (12, 25))
                lab = (-1, -1, -1, -1, 1.0)
            else:
                y, x, m, osc = OBJECTS[int(rng.integers(len(OBJECTS)))]
                *_, (curve, _, _), _ = make_one(
                    rng, lambda k, y=y, x=x, m=m, osc=osc: rune_spec(rng, y, x, m, osc, k), (8, 25)
                )
                lab = (Y_AXES.index(y), X_AXES.index(x), m - 1, int(osc), 0.0)
            ch, ctx, mask, tq = features_from_curve(curve)
        except Exception:  # noqa: BLE001
            continue
        if not (np.all(np.isfinite(ch)) and np.all(np.isfinite(ctx))):
            continue
        out["channels"].append(ch)
        out["context"].append(ctx)
        out["bends"].append(mask)
        out["tgrid"].append(tq)
        if with_boxes:
            from src.reader.boxes import all_masks, string_on_time

            out["boxes"].append(all_masks(string_on_time(curve.time, curve.height)).astype(np.uint8))
        for k, v in zip(("y", "x", "m", "osc", "mixed"), lab, strict=True):
            out[k].append(v)
    return {k: np.asarray(v) for k, v in out.items()}


def generate(n: int, seed: int = 0, workers: int = 1, with_boxes: bool = False) -> ReaderData:
    chunks = max(1, workers * 4)
    sizes = np.diff(np.linspace(0, n, chunks + 1).round().astype(int))
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(chunks)]
    tasks = [(int(a), b, with_boxes) for a, b in zip(sizes, seeds, strict=True) if a > 0]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            parts = list(pool.map(_chunk, tasks))
    else:
        parts = [_chunk(t) for t in tasks]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return ReaderData(
        channels=cat["channels"].astype(np.float32),
        context=cat["context"].astype(np.float32),
        y=cat["y"].astype(np.int64),
        x=cat["x"].astype(np.int64),
        m=cat["m"].astype(np.int64),
        osc=cat["osc"].astype(np.int64),
        mixed=cat["mixed"].astype(np.float32),
        bends=cat["bends"].astype(np.float32),
        tgrid=cat["tgrid"].astype(np.float32),
        boxes=cat.get("boxes"),
    )


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = generate(a.n, a.seed, a.workers)
    d.save(a.out)
    print(f"{len(d)} samples in {time.time() - t0:.0f}s -> {a.out}; blue frac {d.bends.mean():.2f}; "
          f"mixed {d.mixed.mean():.2f}; ~{math.ceil(d.channels.nbytes / 1e6)} MB")
