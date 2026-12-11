"""Retrofit pipeline: CSV time series -> one output folder per run.

Writes rail.png, t2l.png, model.ant, curve.csv and result.json.

python -m src.pipeline.run data.csv --out out/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.flow.stage import result  # noqa: E402
from src.flow.stage.numeric import optimisation  # noqa: E402
from src.flow.stage.symbolic import inference, model, postprocess, preprocess  # noqa: E402


def run(series: preprocess.Series, out: Path | None, checkpoint: str | None = None, k: int = 6):
    rail = model.build(series)
    trace = inference.t2l(rail)
    reading = inference.read(trace, checkpoint)
    cands = postprocess.candidates(reading, k)
    choice = optimisation.choose(cands, series.tn, series.yn, rail, trace, reading.word)
    choice.word = reading.word
    summary = result.write(out, series, rail, trace, reading, choice) if out else None
    return dict(
        series=series, rail=rail, trace=trace, reading=reading, choice=choice, summary=summary
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--out", default="out", help="destination folder; one sub-folder per run")
    ap.add_argument("--time-col")
    ap.add_argument("--value-col")
    ap.add_argument("--checkpoint")
    a = ap.parse_args(argv)
    series = preprocess.load_csv(a.csv, a.time_col, a.value_col)
    dest = Path(a.out) / series.name
    r = run(series, dest, a.checkpoint)
    s = r["summary"]
    print(
        f"{series.name}: word [{s['word']}]  ->  {s['tree']}   {s['expr']}   ({s['form'].upper()})"
    )
    print(f"  -> {dest}/  rail.png  t2l.png  model.ant  result.json")


if __name__ == "__main__":
    main()
