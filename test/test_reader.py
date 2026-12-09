"""Rune reader smoke test: rune-gen data -> features -> factorized heads, shapes and masks."""

import numpy as np
import torch

from src.reader.data import N_CH, generate
from src.reader.model import RuneReader
from src.reader.train import loss_fn


def test_reader_data_and_heads() -> None:
    d = generate(24, seed=3)
    assert d.channels.shape == (24, N_CH, 64)
    assert np.all(np.isfinite(d.channels))
    # mixed compositions have no rune factors; runes have all four
    mixed = d.mixed > 0.5
    assert np.all(d.y[mixed] == -1) and np.all(d.y[~mixed] >= 0)
    m = RuneReader()
    out = m(torch.from_numpy(d.channels), torch.from_numpy(d.context))
    assert out["y"].shape == (24, 3) and out["x"].shape == (24, 2) and out["m"].shape == (24, 2)
    assert out["seg"].shape == (24, 64)
    b = {k: torch.from_numpy(getattr(d, k)) for k in ("y", "x", "m", "osc", "mixed", "bends")}
    assert torch.isfinite(loss_fn(out, b))
