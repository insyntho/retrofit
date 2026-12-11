import numpy as np
import pytest
import torch

from lib.grammar import TEMPLATES
from lib.rail import build_rail
from lib.t2l import ride
from src.model.reader.net import Reader
from src.model.reader.synth import make_batch
from src.pipeline.run import main


@pytest.fixture(scope="module")
def dummy(tmp_path_factory):
    p = tmp_path_factory.mktemp("ck") / "reader.pt"
    torch.manual_seed(0)
    torch.save({"state": Reader().state_dict()}, p)
    return str(p)


def test_ride_is_causal():
    t = np.linspace(0, 1, 12)
    y = np.where(t < 0.6, 0.0, (t - 0.6) ** 2)
    r = build_rail(t, y + 1e-3 * t)
    tr = ride(r.s, r.theta, r.kappa)
    before = r.t_of_s < 0.4
    assert np.abs(tr.sway[before] - tr.sway[0]).max() < 1e-3


def test_generator_labels():
    b = make_batch(0, 8)
    assert b["X"].shape == (8, 4, 256) and b["L"].shape == (8, 256)
    assert b["y"].max() < len(TEMPLATES)


def test_pipeline_end_to_end(tmp_path, dummy):
    csv = tmp_path / "pk.csv"
    csv.write_text("time,conc\n0.25,1.5\n0.5,0.94\n1,0.48\n2,0.19\n3,0.12\n5,0.08\n8,0.05\n")
    main([str(csv), "--out", str(tmp_path / "out"), "--checkpoint", dummy])
    run = tmp_path / "out" / "pk"
    for f in ("rail.png", "t2l.png", "model.ant", "result.json"):
        assert (run / f).exists()
    antimony = pytest.importorskip("antimony")
    assert antimony.loadAntimonyString((run / "model.ant").read_text()) >= 0
