# Retrofit · argon

**Exact sparse dots → the shortest formula that rides like them, written in a grammar with one
atom and five laws, exported as an ODE.**

```
dots ─► rail ─► T2L ride ─► letters ─► literal word ─► compress (grammar + T2L judge) ─► values ─► .ant
```

| step | module | what it does |
|---|---|---|
| dots | `argon/series.py` | load a CSV, put it in the unit box; dots are exact (repeated times are rejected) |
| rail | `argon/rail.py` | natural cubic C² spline through every dot, sampled by arc length in a fixed frame |
| ride | `argon/t2l.py` | the T2L (trolley, steel cable, load) rides the rail: moment, sway, tension, motor |
| read | `argon/letters.py`, `argon/word.py` | letters A B C D / ε read on the trace (sign y', sign y''); the literal word |
| grammar | `argon/grammar/` | trees (`tree.py`), normal form (`normal.py`), honest cost (`cost.py`), word side of each law (`language.py`), piece library (`library.py`) |
| values | `argon/fit.py` | Stage II: any tree's numbers, warm-started on the rail, refined on the dots |
| judge | `argon/judge.py` | does a candidate ride like the data? observation-model gap, per-dot rule, word check |
| compress | `argon/compress.py` | literal word first, then span rewrites and a best-first assembly of the cheapest tree |
| export | `argon/export.py` | Antimony with chain-rule rate rules (switched system for concatenations), checked in libRoadRunner |
| suggest | `argon/suggest/` | learned ranking of library pieces per span (trained on Modal); only reorders, never invents |
| pipeline | `argon/pipeline.py` | the steps above as one CLI |

## Run

```bash
uv sync --extra eval
uv run pytest
uv run python -m argon.pipeline data/examples/04_decay_wave.csv --out out/
```

`out/<name>/`: `result.json`, `model.ant`, `curve.csv`, `ride.png`.

## Grammar

One atom, the line `ε = a + b·t`. Five laws: concatenation `⧺`, power `u^r` (a looping block is
a wave `wave∘ε = sin(a + b·t)`), sum `+`, product `×`, composition with `exp` and `ln`.
Subtraction is a sum with a negative weight, division a product with a power −1, the logistic
is `(w·exp∘ε + c)^-1`. Every law has a word side (what it does to letters), proved in
`argon/grammar/language.py` and tested in `tests/test_language.py`.

## Eval

```bash
python -m eval.biomodels        # dense BioModels truth curves -> data/biomodels/
python -m eval.cases            # 339 hidden-dot cases -> eval/cases.json
modal run eval/holdout.py       # argon on every case (Modal fan-out)
```

## Suggester

```bash
modal run argon/suggest/modal_app.py --n 400000 --epochs 12   # -> models/suggester.pt
```
