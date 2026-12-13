"""The argon pipeline, one stage per step, CSV in, folder out.

    1. dots      load the series, put it in the unit box (series.py)
    2. rail      natural cubic C2 rail through every dot (rail.py)
    3. ride      the T2L rides the rail and measures four channels (t2l.py)
    4. read      letters read on the T2L trace -> the literal word (letters.py)
    5. compress  the literal word rewritten bottom-up into the shortest tree that rides like the
                 data, judged by the T2L (compress.py, judge.py, grammar/)
    6. values    the tree's numbers on the dots (fit.py; done inside compress)
    7. export    Antimony file, checked by simulating it (export.py)

    python -m argon.pipeline data/examples/01_exp_decay.csv --out out/

Writes out/<name>/: result.json, model.ant (when a tree was found), curve.csv, ride.png.

Origin rule: an output is taken to start at 0 at time 0. If the first dot is later than 0 and
--origin is on (default), an exact dot (0, 0) is added. Data that gives a value at time 0 is
left alone.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compress import Compression, compress
from .export import antimony, check
from .judge import Judge, make_judge
from .letters import Reading, read
from .series import Series, from_arrays, load_csv

PER_COST = 10  # with the suggester: its top 10 pieces of each cost per span are tried


@dataclass
class Result:
    series: Series
    judge: Judge
    reading: Reading
    compression: Compression
    ant: str | None
    ant_gap: float | None
    seconds: float

    def summary(self) -> dict:
        c, a = self.compression, self.compression.answer
        return {
            "name": self.series.name,
            "dots": self.series.n,
            "literal_word": c.literal_word,
            "literal_cost": c.literal_cost,
            "floor": self.judge.floor,
            "answer": str(a) if a else None,
            "cost": c.cost,
            "gap": a.verdict.gap if a else 0.0,
            "answer_word": a.verdict.word if a else c.literal_word,
            "params": a.fit.params.tolist() if a else None,
            "rewrites_tried": len(c.rewrites),
            "assemblies_tried": len(c.assemblies),
            "search_finished": c.exhausted,
            "ant_max_gap": self.ant_gap,
            "seconds": round(self.seconds, 2),
        }

    def curve(self, tau) -> np.ndarray:
        """The answer in box units; the rail when the literal word stands."""
        a = self.compression.answer
        return a.fit(tau) if a else self.judge.rail.spline(tau)


def with_origin(s: Series) -> Series:
    if s.t[0] > 0:
        return from_arrays(np.r_[0.0, s.t], np.r_[0.0, s.y], s.name, s.columns)
    return s


def run(
    series: Series,
    seconds: float = 300.0,
    seed: int = 0,
    suggester=None,
    per_cost: int | None = None,
) -> Result:
    """The whole pipeline on one series. `suggester` (a loaded net, see argon.suggest) only
    orders the pieces tried within each cost."""
    t0 = time.perf_counter()
    judge = make_judge(series.tau, series.v)  # stages 2-3 (rail, ride) live in the judge
    reading = read(judge.trace)  # stage 4
    rank = None
    if suggester is not None:
        from .suggest.model import Ranker

        rank = Ranker(suggester, series.tau, series.v)
    comp = compress(judge, reading, rank, per_cost, max_seconds=seconds, seed=seed)  # 5-6
    ant = gap = None
    if comp.answer is not None:  # stage 7
        ant = antimony(series, comp.answer.fit, series.name)
        try:
            gap = check(ant, series, comp.answer.fit)
        except ImportError:  # libRoadRunner not installed: the file is written, not checked
            gap = None
        except RuntimeError:  # the simulator failed: reported as an infinite gap, never hidden
            gap = float("inf")
    return Result(series, judge, reading, comp, ant, gap, time.perf_counter() - t0)


def write(result: Result, out: Path) -> Path:
    folder = out / result.series.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result.summary(), indent=2, ensure_ascii=False))
    if result.ant:
        (folder / "model.ant").write_text(result.ant)
    s = result.series
    tau = np.linspace(0, 1, 401)
    rows = np.c_[s.time(tau), s.value(result.curve(tau))]
    np.savetxt(folder / "curve.csv", rows, delimiter=",", header="time,value", comments="")
    figure(result, folder / "ride.png")
    return folder


def figure(result: Result, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .t2l import CHANNELS

    s, j, a = result.series, result.judge, result.compression.answer
    tau = np.linspace(0, 1, 801)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), gridspec_kw={"height_ratios": [3, 2]})
    ax[0].plot(s.time(tau), s.value(j.rail.spline(tau)), color="0.6", lw=1, label="rail")
    if a is not None:
        ax[0].plot(s.time(tau), s.value(a.fit(tau)), color="C3", lw=1.8, label=str(a))
        for k in a.fit.model.split(a.fit.params)[2]:
            ax[0].axvline(s.time(k), color="C3", ls=":", lw=1)
    ax[0].plot(s.t, s.y, "o", color="k", ms=4, label="dots")
    ax[0].set_xlabel(s.columns[0])
    ax[0].set_ylabel(s.columns[1])
    cost = result.compression.cost
    ax[0].set_title(f"{s.name}: {cost} numbers (literal {s.n})", loc="left", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    tr = j.trace
    for c, name in enumerate(CHANNELS):
        x = tr.stack()[c]
        ax[1].plot(tr.s, x / max(np.abs(x).max(), 1e-12), lw=1, label=name)
    bent = [r for r in result.reading.runs if r.letter != "ε"]
    for i, r in enumerate(bent):
        ax[1].axvspan(r.s0, r.s1, color=("0.86", "0.94")[i % 2], zorder=0, lw=0)
        ax[1].text((r.s0 + r.s1) / 2, 1.05, r.letter, ha="center", fontsize=9)
    ax[1].set_xlabel("arc length on the rail (box frame)")
    ax[1].set_ylim(-1.15, 1.2)
    ax[1].set_title(
        f"T2L trace, literal word {result.compression.literal_word}", loc="left", fontsize=10
    )
    ax[1].legend(fontsize=8, frameon=False, ncol=4, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--time-col")
    ap.add_argument("--value-col")
    ap.add_argument("--seconds", type=float, default=300.0, help="search budget")
    ap.add_argument("--no-origin", action="store_true", help="do not add the (0, 0) dot")
    ap.add_argument("--no-suggester", action="store_true", help="try pieces in library order")
    args = ap.parse_args(argv)
    s = load_csv(args.csv, args.time_col, args.value_col)
    if not args.no_origin:
        s = with_origin(s)
    net = None
    if not args.no_suggester:
        from .suggest.model import CHECKPOINT, load

        net = load() if CHECKPOINT.exists() else None
    result = run(s, args.seconds, suggester=net, per_cost=PER_COST if net else None)
    folder = write(result, args.out)
    print(json.dumps(result.summary(), indent=2, ensure_ascii=False))
    print(f"-> {folder}")


if __name__ == "__main__":
    main()
