import numpy as np

from argon.rail import build_rail
from argon.t2l import CHANNELS, ride


def test_rail_passes_through_every_dot():
    t = np.sort(np.random.default_rng(0).uniform(0, 1, 9))
    y = np.sin(7 * t)
    r = build_rail(t, y)
    assert np.allclose(r.spline(t), y)
    assert np.allclose(r.spline(t[[0, -1]], 2), 0, atol=1e-9)  # natural ends


def test_heading_is_running_sum_of_cell_curvature():
    t = np.linspace(0, 1, 7)
    r = build_rail(t, np.array([0, 1, -1, 1, -1, 1, 0.0]))
    mid = 0.5 * (r.s[1:] + r.s[:-1])
    edges = np.concatenate([[0], mid, [r.s[-1]]])
    summed = np.concatenate([[0], np.cumsum(r.kappa * np.diff(edges))])
    theta_edges = np.interp(edges, r.s, r.theta)
    assert np.abs(summed - (theta_edges - theta_edges[0])).max() < 0.05


def test_ride_is_causal():
    t = np.linspace(0, 1, 12)
    y = np.where(t < 0.6, 0.0, (t - 0.6) ** 2) + 1e-3 * t
    r = build_rail(t, y)
    tr = ride(r)
    before = r.t_of_s < 0.4
    assert np.abs(tr.sway[before] - tr.sway[0]).max() < 1e-3
    assert tr.stack().shape == (len(CHANNELS), len(r.s))
