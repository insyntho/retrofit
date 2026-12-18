# Retrofit (`helium`)

**Symbolic-first, ML-native mechanistic curve & ODE structure discovery from sparse positive-quadrant time series ($N \in [5, 50]$).**

Retrofit separates discovery into two strictly decoupled stages:
- **Stage I (`src/flow/stage/symbolic/`) — Purely Symbolic & Parameter-Free:** lifts sparse dots $(t_i, y_i) \in \mathbb{R}_{\ge 0}^2$ via exact $G = \mathbb{R}_+ \times \mathbb{R}_+$ moving-frame normalization into an adaptive positive $C^2$ **Analog Object** $f^*(\tau) \ge 0$ with an honest Wahba Bayesian **Valley of Uncertainty** $\sigma(\tau)$, computes exact depth-3 Lyndon Hall-bracket **Log-Signatures**, detects *a contrario* nulls and $C^0$ regime switches (`NOT`), decodes over the 387 canonical affine-quotiented ASTs of $G_{\text{norm}}$ via **Helium** (continuous-time `Bi-SLiCE` Log-NCDE + GPU DFA grammar-masked CFG decoder, with an algebraic weak-form fallback), verifies survivors via zero-derivative weak-form annihilators into **Equivalence Classes**, and plans the next measurement $t_{\text{next}}^*$ purely geometrically. Zero fitters, integrators, or parameter values ever enter Stage I.
- **Stage II (`src/flow/stage/numeric/`) — External Raw-Dot Verification:** consumes only the read-only `handoff.json`, fits Stage I candidates strictly on untouched raw dots $(t_{\text{raw}}, y_{\text{raw}})$ via VarPro + trust-region least squares, ranks by finite-sample AICc/BIC + positivity, and exports valid Antimony (`.ant`) ODE or switched models.

---

## Folder Layout

```text
lib/                              Pure math & symbolic invariants (zero fitters)
  gauge.py                        Axioms A1-A4, moving frame Phi, 4-orbit strata
  object_field.py                 3-pass adaptive positive C^2 Analog Object + Valley
  logsig.py                       Exact depth-3 Chen signature & 14D Lyndon log-signature
  saliency.py                     Multi-null A Contrario, Exhaustive NOT C^0 kinks, LOO NFA
  grammar.py                      Canonical G_norm prefix CFG (387 unique ASTs, 6 autonomy tags)
  weak_form.py                    24-window C_c^4 Gregory weak-form annihilators + Weyl tube

src/model/helium/                 ML-native continuous-time Log-NCDE + GPU training
  gpu_object.py                   Exact batched PyTorch (FP64) twin of object_field + logsig
  gpu_synth.py                    100% GPU vectorized synthetic generator across all 387 ASTs
  encoder.py                      Bi-SLiCE block-diagonal Log-NCDE (O(log K) parallel scan)
  decoder.py                      GPU 514-state GrammarAutomaton + GRU cross-query beam decoder
  net.py                          HeliumConfig / HeliumModel (small 2.4M, standard 10.8M, large 23.3M)
  train.py                        A100-optimized trainer (TF32, BF16, torch.compile, fused AdamW, EMA)

src/flow/stage/
  symbolic/                       Stage I (AST-verified zero scipy.optimize / numeric imports)
    ingest.py                     CSV / array ingestion -> GaugeSlice
    object.py                     Global + per-regime AnalogObject builder
    perceive.py                   Saliency, null tests, NOT kinks, outliers
    infer.py                      HeliumModel beam search (+ algebraic weak-form fallback)
    verify_algebra.py             Weak-form pruning, equivalence classes, bifurcation flags
    plan.py                       Fitter-free geometric next-sample & Nyquist planner
    handoff.py                    Read-only SymbolicEstimate -> handoff.json
  numeric/                        Stage II (fits strictly on raw untouched dots)
    fit.py                        VarPro + TRF fitter across all 387 ASTs & C^0 switches
    score.py                      Raw-dot RMSE/NRMSE, finite-sample AICc/BIC, positivity check
    antimony.py                   Autonomous ODE & piecewise Antimony (.ant) exporter
  report.py                       object_valley.png, verification.png, curve.csv, JSON/antimony

src/pipeline/run.py               CLI entrypoint (Stage I only or Stage I + Stage II)
eval/verify_helium.py             Benchmark over data/examples/ & real PK (Theoph/Indometh/Remifentanil)
colab/                            Self-contained Google Colab Pro A100 training deliverables
  train_helium_a100.py            Standalone single-file script (zero repo imports)
  train_helium_a100.ipynb         Self-contained Colab Pro A100 notebook
  build_bundle.py                 Rebuilds both Colab artifacts verbatim from repo sources
test/                             Symbolic axioms, CPU/GPU parity, and end-to-end pipeline tests
```

---

## Quickstart

```bash
uv sync
uv run ruff check lib src eval colab test
uv run pytest -v

# Stage I only (strictly parameter-free -> handoff.json + object_valley.png)
uv run python -m src.pipeline.run data/examples/01_exp_decay.csv --out out/exp --symbolic-only

# Full Stage I + Stage II verification (-> + verification.json, verification.png, model.ant, curve.csv)
uv run python -m src.pipeline.run data/examples/03_biexp_pk.csv --out out/biexp

# Benchmark across examples and real PK datasets
uv run python -m eval.verify_helium --max-per-set 3
```

Drop a trained checkpoint into `models/helium_standard.pt` (or `models/helium_max.pt` / `models/helium_fast.pt`) and Stage I loads it automatically, or pass `--checkpoint path/to/helium.pt`.

---

## Training Helium on Google Colab Pro (A100)

`colab/train_helium_a100.py` and `colab/train_helium_a100.ipynb` are **100% self-contained** (no `git clone`, no `pip install` — only preinstalled `torch` and `numpy`). Everything runs on GPU (synthetic curve generation, FP64 Cholesky Object + depth-3 LogSig, BF16 autocast, TF32, `torch.compile`, fused `AdamW`, EMA, and cached GPU validation with beam@1 / beam@5 metrics).

| Preset | Model | Params | Steps × Batch | Total Curves | Est. A100 Time |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `fast` | `small` (`d=192, L=4`) | 2.40M | `15,000 × 256` | 3.84M | ~15 min |
| `standard` | `standard` (`d=384, L=6`) | 10.80M | `40,000 × 256` | 10.24M | ~50 min |
| `max` | `large` (`d=512, L=8`) | 23.29M | `70,000 × 384` | 26.88M | ~2.3 hr |

### Run via Colab CLI or Terminal on Colab A100

```bash
python -u colab/train_helium_a100.py \
  --preset standard \
  --out /content/drive/MyDrive/retrofit_helium/helium_standard.pt
```

To resume cleanly after any Colab disconnect:

```bash
python -u colab/train_helium_a100.py \
  --preset standard \
  --out /content/drive/MyDrive/retrofit_helium/helium_standard.pt \
  --resume /content/drive/MyDrive/retrofit_helium/helium_standard_latest.pt
```

Or open `colab/train_helium_a100.ipynb` directly in Colab Pro (`Runtime -> A100 GPU`) and run all cells.
