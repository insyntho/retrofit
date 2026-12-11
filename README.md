# Retrofit

**Mechanistic ODE structure discovery from sparse time-series data.**

Dots -> C2 interpolating rail -> T2L ride (signed 1D trace) -> Stage I reader (rune word, no numbers) -> Stage II fit -> Antimony model.

## Quickstart

```bash
uv sync
uv run pytest -v
uv run python -m src.pipeline.run data/examples/01_exp_decay.csv --out out/
```

## Pipeline (neon)

```
python -m src.pipeline.run your_series.csv --out out/
```

One folder per run in `out/<csv name>/`: `rail.png` (dots, straight segments, C² rail, inflated shape),
`t2l.png` (the signed 1D T2L trace Stage I reads, with the literal rune word), `model.ant` (Antimony),
`curve.csv`, `result.json`.

```
src/flow/stage/symbolic/  preprocess -> model (rail) -> inference (T2L + Stage I reader) -> postprocess
src/flow/stage/numeric/   optimisation (pick by ride match, compress, ODE / switch / PCLIP) -> fitting
src/flow/stage/result.py  Stage 3: figures + .ant
src/model/reader/         grammar-v5 generator, reader net, training (modal run src/model/reader/modal_app.py)
lib/                      rail.py, t2l.py, grammar.py
eval/real_data.py         Theoph, Indometh, Remifentanil (geometric fit)
eval/human_labels.py      friends' red/blue labels vs T2L zones and the reader
```

`scripts/retrofit_demo.py` is the untouched 4-step backup demo.
