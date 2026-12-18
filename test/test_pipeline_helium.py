"""End-to-end Stage I symbolic and Stage II numerical verification pipeline tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval import verify_helium
from src.flow.stage.symbolic import ingest
from src.model.helium.net import HeliumConfig, HeliumModel
from src.pipeline.run import main as pipeline_main
from src.pipeline.run import run_full

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "data" / "examples"

_FORBIDDEN_STAGE1_KEYS = {"params", "params_dict", "fitted_equation", "raw_rmse", "aicc", "bic"}


def _assert_no_forbidden_keys(obj: object, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in _FORBIDDEN_STAGE1_KEYS, (
                f"Stage I handoff leaked numeric fitting key {k!r} at {path}.{k}"
            )
            _assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{path}[{idx}]")


def test_stage1_symbolic_only_cli_and_zero_parameter_contract(tmp_path: Path) -> None:
    """--symbolic-only runs Stage I strictly parameter-free and writes handoff.json + plot."""
    out_dir = tmp_path / "exp_s1"
    rc = pipeline_main(
        [
            str(EXAMPLES_DIR / "01_exp_decay.csv"),
            "--out",
            str(out_dir),
            "--symbolic-only",
        ]
    )
    assert rc == 0
    handoff_path = out_dir / "handoff.json"
    valley_png = out_dir / "object_valley.png"
    assert handoff_path.exists()
    assert valley_png.exists() and valley_png.stat().st_size > 1000
    assert not (out_dir / "verification.json").exists()
    assert not (out_dir / "model.ant").exists()

    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    assert payload["stage"] == "stage1_symbolic"
    _assert_no_forbidden_keys(payload)
    assert len(payload["equivalence_classes"]) >= 1
    assert len(payload["plan"]["t_next_candidates"]) >= 1
    for cand in payload["plan"]["t_next_candidates"]:
        assert 0.0 <= cand["t"] <= payload["t_max"] + 1e-9


@pytest.mark.parametrize(
    "csv_name",
    [
        "01_exp_decay.csv",
        "02_logistic.csv",
        "03_biexp_pk.csv",
        "04_decay_wave.csv",
    ],
)
def test_full_pipeline_on_examples_and_raw_dot_anti_leakage(
    csv_name: str,
    tmp_path: Path,
) -> None:
    """Full Stage I -> Stage II pipeline fits raw dots accurately and emits all artifacts."""
    gauge = ingest.load_csv(EXAMPLES_DIR / csv_name)
    out_dir = tmp_path / gauge.name
    res = run_full(gauge, out=out_dir, verify=True)

    ver = res["verification"]
    assert ver is not None
    assert ver.best.raw_nrmse < 0.12

    # Anti-leakage check: Stage II RMSE must match raw (t_raw, y_raw) exactly
    y_pred_raw = ver.best.fit.eval_fn(gauge.t_raw)
    exact_raw_rmse = float(np.sqrt(np.mean((y_pred_raw - gauge.y_raw) ** 2)))
    assert abs(ver.best.raw_rmse - exact_raw_rmse) < 1e-10

    # Artifacts written cleanly
    for fname in (
        "handoff.json",
        "object_valley.png",
        "verification.json",
        "verification.png",
        "model.ant",
        "curve.csv",
    ):
        fpath = out_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0

    ant_txt = (out_dir / "model.ant").read_text(encoding="utf-8")
    assert "model " in ant_txt and ant_txt.strip().endswith("end")


def test_switched_regime_end_to_end_and_piecewise_antimony(tmp_path: Path) -> None:
    """Sharp C^0 switch triggers Stage I regime splitting and Stage II piecewise Antimony."""
    t = np.linspace(0.0, 10.0, 35)
    y = np.where(t <= 4.0, 0.5 + 2.0 * t, 8.5 * np.exp(-0.55 * (t - 4.0)))
    gauge = ingest.from_arrays(t, y, name="infusion_switch")

    res = run_full(gauge, out=tmp_path / "sw", verify=True)
    handoff = res["handoff"]
    ver = res["verification"]
    assert handoff.is_switched is True
    assert len(handoff.kink_taus) >= 1
    assert ver is not None
    assert ver.best.raw_nrmse < 0.08
    assert "piecewise(" in (res["antimony"] or "")


def test_pipeline_with_helium_ml_checkpoint(tmp_path: Path) -> None:
    """Stage I loads a HeliumModel checkpoint and emits helium_ml candidates + autonomy probs."""
    ckpt = tmp_path / "tiny_helium.pt"
    model = HeliumModel(HeliumConfig.from_preset("small"))
    model.save_checkpoint(ckpt, extra={"step": 0})

    gauge = ingest.load_csv(EXAMPLES_DIR / "01_exp_decay.csv")
    res = run_full(gauge, out=tmp_path / "ml_run", checkpoint=ckpt, verify=True)

    handoff = res["handoff"]
    assert handoff.inference_source == "helium_ml"
    assert handoff.checkpoint_used == str(ckpt.resolve())
    assert handoff.autonomy_probs is not None
    assert abs(sum(handoff.autonomy_probs.values()) - 1.0) < 1e-4
    assert res["verification"] is not None


def test_verify_helium_benchmark_smoke() -> None:
    """eval.verify_helium runs cleanly across examples + 1 subject per real PK dataset."""
    rc = verify_helium.main(["--max-per-set", "1"])
    assert rc == 0
