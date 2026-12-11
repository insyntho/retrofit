#!/usr/bin/env python3
"""Retrofit: the 4-step pipeline, end to end, on 4 sparse irregular lab curves.

    1. dots  -> analog rail      natural C2 cubic spline through every dot (minimum bending energy)
    2. rail  -> T2L ride         one motorized trolley locked on the rail, one steel cable, one heavy
                                 load. Recorded as signed 1D traces over arc length s:
                                   bending moment  M(s) ~ EI*kappa(s)   (rail bending under the trolley)
                                   load sway       phi(s)               (rings after a bend, settles)
                                   cable tension   T(s) - m g           (inextensible cable, read-out only)
                                   motor effort    F(s)                 (works harder uphill, brakes downhill)
    3. Stage 1                   reads ONLY those 1D arrays (no t, no y, no dots, no 2D) and returns
                                 the deflated symbolic shape: rune word + formula with ZERO numbers.
    4. Stage 2                   brings the dots back as anchors and inflates the shape (scipy curve_fit).

Runs in a few seconds:  python scripts/retrofit_demo.py  [--out figures/retrofit_demo]
"""
from __future__ import annotations

import argparse
import math
import os
import textwrap
import time
from dataclasses import dataclass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

# --------------------------------------------------------------------------------------------
# Lab records (irregular sampling, the dots are the only truth)
# --------------------------------------------------------------------------------------------
CURVES = [
    dict(key="01_exp_decay", title="Protein degradation after translation block",
         xlab="time (h)", ylab="protein (ng/mL)",
         t=[0, 0.5, 1.25, 2, 3.1, 4.5, 6, 8.25, 11, 15],
         y=[100.0, 87.6, 71.9, 59.3, 44.9, 31.9, 22.7, 14.4, 9.37, 6.42]),
    dict(key="02_logistic", title="Bacterial growth in glucose medium",
         xlab="time (h)", ylab="OD600",
         t=[0, 2, 3.5, 6, 7, 9, 10.5, 12, 13, 15.5, 18, 21, 24],
         y=[0.0573, 0.0718, 0.0991, 0.23, 0.34, 0.709, 1.07, 1.4, 1.56, 1.77, 1.83, 1.85, 1.85]),
    dict(key="03_biexp_pk", title="Oral dose: plasma concentration (PK)",
         xlab="time (h)", ylab="plasma conc. (mg/L)",
         t=[0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 24],
         y=[3.02, 5.01, 7.06, 7.69, 7.64, 6.81, 5.8, 4.07, 2.84, 1.98, 1.38, 0.674, 0.16]),
    dict(key="04_decay_wave", title="Reporter signal: damped oscillation",
         xlab="time (h)", ylab="reporter (a.u.)",
         t=[0, 0.6, 1.3, 1.9, 2.8, 3.4, 4.3, 5.1, 5.8, 6.9, 7.6, 8.4, 9.5, 10.6, 11.8, 13.5],
         y=[4.87, 3.57, 1.61, 0.352, 0.0846, 0.878, 2.49, 3.3, 3.16, 1.96, 1.31, 1.15, 1.82, 2.5,
            2.39, 1.66]),
]

# palette (matches the hand drawing: red = taut rail, blue = amplitude stems, green = guide)
RED, BLUE, GREEN = "#d62828", "#1f77d4", "#2ca02c"
INK, GREY, ZONE, FIT = "#1d2433", "#8a93a6", "#ffb347", "#6a1b9a"

FRAME_W = 2.0          # the rail lives in a 2:1 drawing frame (as plotted), height 1
EDY_MIN_TURN = math.pi / 8   # bends turning < 22.5 deg are "straight" (Edy's box calibration)


# --------------------------------------------------------------------------------------------
# Step 1: the analog rail
# --------------------------------------------------------------------------------------------
@dataclass
class Rail:
    t: np.ndarray
    y: np.ndarray
    spline: CubicSpline           # y(t), for plotting
    s: np.ndarray                 # uniform arc-length grid
    theta: np.ndarray             # heading of the rail at s
    kappa: np.ndarray             # signed curvature at s
    t_of_s: np.ndarray            # plotting only (maps zones back onto the time axis)


def build_rail(t, y, n=4000) -> Rail:
    t, y = np.asarray(t, float), np.asarray(y, float)
    spline = CubicSpline(t, y, bc_type="natural")       # minimum bending energy interpolant
    t0, t1 = t[0], t[-1]
    ymin, yspan = y.min(), max(np.ptp(y), 1e-12)
    sx = FRAME_W / (t1 - t0)
    sy = 1.0 / yspan
    tt = np.linspace(t0, t1, 20000)
    d1 = spline(tt, 1) * sy / sx                         # dY/dX in the drawing frame
    d2 = spline(tt, 2) * sy / sx ** 2
    ds = np.sqrt(1 + d1 ** 2)
    sc = np.concatenate([[0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(tt) * sx)])
    s = np.linspace(0, sc[-1], n)
    theta = np.interp(s, sc, np.arctan(d1))
    kappa = np.interp(s, sc, d2 / ds ** 3)
    return Rail(t, y, spline, s, theta, kappa, np.interp(s, sc, tt))


# --------------------------------------------------------------------------------------------
# Step 2: T2L ride (trolley + steel cable + load), recorded as signed 1D traces
# --------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """Everything Stage 1 is allowed to see: 1D arrays over arc length."""
    s: np.ndarray
    moment: np.ndarray    # EI*kappa, signed (+ sagging / - hogging)
    sway: np.ndarray      # load angle from vertical, deg
    tension: np.ndarray   # (T - m g)/(m g)
    motor: np.ndarray     # motor force / (m g), + pulling uphill, - braking downhill


def ride_t2l(rail: Rail, zeta=0.2, sway_wavelength=0.08) -> Trace:
    """Trolley at constant speed v=1 along s, locked to the rail.

    Load = point mass on an inextensible cable of length L (pendulum in the plane of the rail).
    In the trolley frame the load feels G = g_vec - a_trolley, with a_trolley = v^2 kappa N.
        L phi'' = G . e_phi - 2 zeta w0 L phi'        (sway, viscous damping -> rings then settles)
        T/m     = G . e_r + L phi'^2                  (cable tension, a read-out of the same ride)
    Motor holds speed constant: F = m_t g sin(theta) - T e_r . tau  (m_t = m).
    g is set so the cable never goes slack (peak centripetal load = g/2).
    """
    s, th, k = rail.s, rail.theta, rail.kappa
    S = s[-1]
    g = 2.0 * max(np.abs(k).max(), 1e-6)
    w0 = 2 * np.pi / (sway_wavelength * S)
    L = g / w0 ** 2

    def G(si):
        thi, ki = np.interp(si, s, th), np.interp(si, s, k)
        return ki * np.sin(thi), -g - ki * np.cos(thi)

    def rhs(si, z):
        phi, dphi = z
        gx, gy = G(si)
        return [dphi, (gx * np.cos(phi) + gy * np.sin(phi)) / L - 2 * zeta * w0 * dphi]

    gx0, gy0 = G(0.0)
    phi0 = math.atan2(gx0, -gy0)                         # start hanging at rest in equilibrium
    sol = solve_ivp(rhs, (0, S), [phi0, 0.0], t_eval=s, max_step=S / 1500, rtol=1e-7, atol=1e-9)
    phi, dphi = sol.y
    gx, gy = G(s)
    er_x, er_y = np.sin(phi), -np.cos(phi)
    T = gx * er_x + gy * er_y + L * dphi ** 2           # per unit load mass
    motor = np.sin(th) - (T / g) * (er_x * np.cos(th) + er_y * np.sin(th))
    return Trace(s=s, moment=k.copy(), sway=np.degrees(phi), tension=T / g - 1.0, motor=motor)


# --------------------------------------------------------------------------------------------
# Step 3: Stage 1 -- symbolic shape from the 1D trace ONLY
# --------------------------------------------------------------------------------------------
SHAPES = {
    "exp": dict(name="exponential", formula=r"$y = a + b\,e^{c\,t}$"),
    "logistic": dict(name="logistic saturation", formula=r"$y = a + \frac{b}{1 + e^{-c\,(t-d)}}$"),
    "biexp": dict(name="bi-exponential", formula=r"$y = a\,e^{-b\,t} + c\,e^{-d\,t}$"),
    "wave": dict(name="decay $\\times$ wave",
                 formula=r"$y = a + b\,e^{-\lambda t}\cos(\omega t + \varphi)$"),
}
LETTER = {(1, 1): "A", (1, -1): "B", (-1, -1): "C", (-1, 1): "D"}   # (climb, bend)


def _runs(mask):
    """[start, end) index runs where mask is True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def activity(tr: Trace):
    chans = [tr.moment, tr.sway, tr.tension]
    return sum(np.abs(c) / max(np.abs(c).max(), 1e-12) for c in chans) / 3


def active_zones(tr: Trace):
    """Loud stretches of the ride: activity above its own mean (no tuned threshold)."""
    h = activity(tr)
    S = tr.s[-1]
    runs = _runs(h > h.mean())
    merged = []
    for a, b in runs:                                    # close gaps shorter than 3% of the ride
        if merged and tr.s[a] - tr.s[merged[-1][1] - 1] < 0.03 * S:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(tr.s[a], tr.s[b - 1]) for a, b in merged if tr.s[b - 1] - tr.s[a] > 0.01 * S]


def stage1(tr: Trace) -> dict:
    s, M, F = tr.s, tr.moment, tr.motor
    ds = s[1] - s[0]
    # -- moment lobes (between sign changes of the bending moment), measured by turning angle
    sg = np.sign(M)
    lobes = []
    for sign in (1, -1):
        for a, b in _runs(sg == sign):
            lobes.append(dict(sign=sign, a=a, b=b, turn=np.abs(M[a:b]).sum() * ds))
    lobes.sort(key=lambda L: L["a"])
    lobes = [L for L in lobes if L["turn"] >= EDY_MIN_TURN]
    merged = []
    for L in lobes:
        if merged and merged[-1]["sign"] == L["sign"]:
            P = merged[-1]
            merged[-1] = dict(sign=P["sign"], a=P["a"], b=L["b"], turn=P["turn"] + L["turn"])
        else:
            merged.append(dict(L))
    lobes = merged

    # -- climb sign from the motor (dead-band 8% of its peak; filled from neighbours)
    dead = 0.08 * np.abs(F).max()
    raw = np.where(np.abs(F) > dead, np.sign(F), 0.0)
    idx = np.flatnonzero(raw)
    if len(idx):                                         # nearest loud sample decides
        j = np.clip(np.searchsorted(idx, np.arange(len(F))), 1, len(idx) - 1)
        near = np.where(np.arange(len(F)) - idx[j - 1] <= idx[j] - np.arange(len(F)),
                        idx[j - 1], idx[j]) if len(idx) > 1 else np.full(len(F), idx[0])
        climb = raw[near]
    else:
        climb = np.ones_like(F)
    seq = [v for i, v in enumerate(raw[idx]) if i == 0 or v != raw[idx][i - 1]]
    n_turn = max(len(seq) - 1, 0)

    # -- rune word: letters (climb, bend) inside each lobe core (middle 90% of its turning),
    #    epsilon where the rail rides straight between cores
    word, cores = [], []
    for L in lobes:
        c = np.cumsum(np.abs(M[L["a"]:L["b"]])) * ds
        a = L["a"] + int(np.searchsorted(c, 0.05 * c[-1]))
        b = L["a"] + int(np.searchsorted(c, 0.95 * c[-1]))
        cores.append((a, b))
        letters = [LETTER[(int(v), L["sign"])] for v in climb[a:b + 1]]
        letters = [x for i, x in enumerate(letters) if i == 0 or x != letters[i - 1]]
        if word and cores[-1] and len(cores) > 1:
            pa, pb = cores[-2]
            gap = a - pb
            if gap > 0.5 * min(b - a, pb - pa):
                word.append("ε")
        word.extend(letters)
    if cores and cores[0][0] > 0.1 * len(s):
        word.insert(0, "ε")
    if cores and cores[-1][1] < 0.9 * len(s):
        word.append("ε")

    signs = [L["sign"] for L in lobes]
    alternating = all(signs[i] != signs[i + 1] for i in range(len(signs) - 1))
    peaks = [np.abs(M[L["a"]:L["b"]]).max() for L in lobes]
    decaying = len(peaks) >= 3 and np.polyfit(np.arange(len(peaks)), np.log(peaks), 1)[0] < 0

    # -- transparent rule table on the trace features
    if n_turn >= 2 and len(lobes) >= 3 and alternating:
        key, why = "wave", "≥3 alternating bends, ≥2 climb/brake flips, ringing " + (
            "decays" if decaying else "persists")
    elif n_turn == 1 and 1 <= len(lobes) <= 2:
        key, why = "biexp", "one crest (motor flips once), bend then counter-bend"
    elif n_turn == 0 and len(lobes) == 2 and signs[0] != signs[1]:
        key, why = "logistic", "monotone ride, two opposite bends with a quiet run between"
    elif n_turn == 0 and len(lobes) <= 1:
        key, why = "exp", "monotone ride, one bend that fades out"
    else:   # fall back on the crest count
        key = "exp" if n_turn == 0 and len(lobes) < 2 else (
            "logistic" if n_turn == 0 else "biexp" if n_turn == 1 else "wave")
        why = "closest rule by crest count"
    return dict(key=key, why=why, word=" ".join(word), lobes=lobes, cores=cores,
                lobe_signs="".join("+" if x > 0 else "−" for x in signs),
                n_turn=n_turn, zones=active_zones(tr), climb_first=int(climb[0]))


# --------------------------------------------------------------------------------------------
# Step 4: Stage 2 -- inflate the shape on the dots
# --------------------------------------------------------------------------------------------
def _f_exp(t, a, b, c):
    return a + b * np.exp(c * t)


def _f_log(t, a, b, c, d):
    return a + b / (1 + np.exp(np.clip(-c * (t - d), -60, 60)))


def _f_biexp(t, a, b, c, d):
    return a * np.exp(-b * t) + c * np.exp(-d * t)


def _f_wave(t, a, b, lam, w, ph):
    return a + b * np.exp(-lam * t) * np.cos(w * t + ph)


def _lin(basis, y):
    A = np.column_stack(basis)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, float(np.sum((A @ coef - y) ** 2))


def stage2(key, t, y):
    """Coarse grid on the nonlinear constants (linear ones solved exactly), then curve_fit."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    T = t[-1] - t[0]
    best = (np.inf, None)
    if key == "exp":
        f = _f_exp
        for c in np.concatenate([-np.logspace(-2, 1.5, 80), np.logspace(-2, 1.5, 80)]) / T:
            (a, b), r = _lin([np.ones_like(t), np.exp(c * t)], y)
            best = min(best, (r, [a, b, c]), key=lambda z: z[0])
    elif key == "logistic":
        f = _f_log
        for c in np.concatenate([np.logspace(0, 2, 40), -np.logspace(0, 2, 40)]) / T:
            for d in np.linspace(t[0], t[-1], 40):
                (a, b), r = _lin([np.ones_like(t), 1 / (1 + np.exp(np.clip(-c * (t - d), -60, 60)))], y)
                best = min(best, (r, [a, b, c, d]), key=lambda z: z[0])
    elif key == "biexp":
        f = _f_biexp
        rates = np.logspace(-1.5, 2, 45) / T
        for i, b in enumerate(rates):
            for d in rates[i + 1:]:
                (a, c), r = _lin([np.exp(-b * t), np.exp(-d * t)], y)
                best = min(best, (r, [a, b, c, d]), key=lambda z: z[0])
    else:
        f = _f_wave
        for lam in np.linspace(0, 4, 25) / T:
            for w in np.linspace(0.5, len(t) / 2, 160) * 2 * np.pi / T:
                e = np.exp(-lam * t)
                (a, p, q), r = _lin([np.ones_like(t), e * np.cos(w * t), e * np.sin(w * t)], y)
                best = min(best, (r, [a, math.hypot(p, q), lam, w, math.atan2(-q, p)]),
                           key=lambda z: z[0])
    p0 = best[1]
    try:
        p, _ = curve_fit(f, t, y, p0=p0, maxfev=20000)
        if np.sum((f(t, *p) - y) ** 2) > best[0]:
            p = np.asarray(p0)
    except Exception:
        p = np.asarray(p0)
    if key == "biexp" and p[1] > p[3]:                   # order rates slow -> fast
        p = np.array([p[2], p[3], p[0], p[1]])
    if key == "wave" and p[1] < 0:
        p[1], p[4] = -p[1], p[4] + math.pi
    if key == "wave":
        p[4] = (p[4] + math.pi) % (2 * math.pi) - math.pi
    return f, np.asarray(p)


def _n(v):
    return f"{v:.3g}"


def _sgn(v):
    return ("+ " if v >= 0 else "− ") + _n(abs(v))


def equation(key, p):
    if key == "exp":
        a, b, c = p
        return rf"$y = {_n(a)} {_sgn(b)}\,e^{{{_n(c)}\,t}}$"
    if key == "logistic":
        a, b, c, d = p
        return rf"$y = {_n(a)} {_sgn(b)} / (1 + e^{{-{_n(c)}\,(t - {_n(d)})}})$"
    if key == "biexp":
        a, b, c, d = p
        return rf"$y = {_n(a)}\,e^{{-{_n(b)}\,t}} {_sgn(c)}\,e^{{-{_n(d)}\,t}}$"
    a, b, lam, w, ph = p
    return rf"$y = {_n(a)} {_sgn(b)}\,e^{{-{_n(lam)}\,t}}\cos({_n(w)}\,t {_sgn(ph)})$"


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#5b6475",
    "axes.labelcolor": INK, "xtick.color": "#5b6475", "ytick.color": "#5b6475",
})


def breadcrumbs(tr: Trace, n=110):
    """Stem positions: denser where the ride is loud (density follows the dynamics)."""
    rho = 0.35 + activity(tr) / max(activity(tr).max(), 1e-12)
    c = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(tr.s))])
    return np.interp(np.linspace(0, c[-1], n), c, tr.s)


def zone_t(rail, zones):
    return [(np.interp(a, rail.s, rail.t_of_s), np.interp(b, rail.s, rail.t_of_s)) for a, b in zones]


def panel1(ax, cv, rail, s1, small=False):
    tt = np.linspace(rail.t[0], rail.t[-1], 800)
    for i, (a, b) in enumerate(zone_t(rail, s1["zones"])):
        ax.axvspan(a, b, color=ZONE, alpha=0.18, lw=0, label="active zone (sample here)" if i == 0 else None)
    ax.plot(rail.t, rail.y, "--", color=GREY, lw=1, label="straight segments")
    ax.plot(tt, rail.spline(tt), color=RED, lw=2.4, label="rail: C² cubic spline")
    ax.plot(rail.t, rail.y, "o", ms=6 if small else 7, mfc="white", mec=INK, mew=1.6,
            label=f"{len(rail.t)} lab dots", zorder=5)
    ax.set_title("1 · dots → analog rail")
    ax.set_xlabel(cv["xlab"])
    ax.set_ylabel(cv["ylab"])
    ax.legend(frameon=False, fontsize=8 if small else 9, loc="best")


def panel2(fig, cell, tr: Trace, s1, small=False):
    rows = [("bending moment\nM ∝ EI·κ", tr.moment), ("load sway\nφ", tr.sway),
            ("cable tension\nT − mg", tr.tension), ("motor effort\nclimb + / brake −", tr.motor)]
    sub = GridSpecFromSubplotSpec(len(rows), 1, subplot_spec=cell, hspace=0.12)
    crumbs = breadcrumbs(tr, 70 if small else 110)
    axes = []
    for i, (lab, v) in enumerate(rows):
        ax = fig.add_subplot(sub[i], sharex=axes[0] if axes else None)
        axes.append(ax)
        vmax = max(np.abs(v).max(), 1e-12)
        u = np.sign(v) * np.sqrt(np.abs(v) / vmax)      # signed sqrt: quiet bends stay visible
        for a, b in s1["zones"]:
            ax.axvspan(a, b, color=ZONE, alpha=0.18, lw=0)
        ui = np.interp(crumbs, tr.s, u)
        stem_col = BLUE if i < 3 else GREY
        ax.vlines(crumbs, 0, ui, color=stem_col, lw=1.1 if small else 1.3)
        ax.plot(crumbs, ui, "o", ms=2.2, color=stem_col)
        ax.plot(tr.s, u, "--", color=GREEN, lw=0.9, alpha=0.85)
        ax.axhline(0, color=RED, lw=2.6, zorder=4)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8 if small else 9.5,
                      labelpad=4)
        if i < len(rows) - 1:
            ax.tick_params(labelbottom=False)
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(bottom=False)
    axes[0].set_title("2 · T2L ride → signed 1D trace (Stage 1's only input)",
                      pad=8 if small else 30)
    axes[-1].set_xlabel("arc length along the taut rail  s    (stem = signed √amplitude)")
    if not small:
        h = [plt.Line2D([], [], color=RED, lw=2.6), plt.Line2D([], [], color=BLUE, lw=1.3),
             plt.Line2D([], [], color=GREEN, lw=0.9, ls="--"),
             plt.Rectangle((0, 0), 1, 1, color=ZONE, alpha=0.3)]
        axes[0].legend(h, ["taut rail (constant stroke)", "signed amplitude", "envelope (guide)",
                           "active zone"], ncol=4, frameon=False, fontsize=8.5,
                       loc="lower center", bbox_to_anchor=(0.5, 1.02))
    return axes


def _sketch(ax, key, s1):
    x = np.linspace(0, 1, 300)
    up = s1["climb_first"] > 0
    if key == "exp":
        bend_up = s1["lobe_signs"][:1] != "−"
        y = np.exp(3 * x) if (up and bend_up) else -np.exp(-3 * x) if up else \
            np.exp(-3 * x) if bend_up else -np.exp(3 * x)
    elif key == "logistic":
        y = 1 / (1 + np.exp(-12 * (x - 0.5)))
        y = y if up else -y
    elif key == "biexp":
        y = np.exp(-3 * x) - np.exp(-25 * x)
    else:
        y = np.exp(-2.5 * x) * np.cos(16 * x)
    ax.plot(x, y, color=INK, lw=2.2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#c6ccd8")
    ax.set_title("deflated: no values", fontsize=9, color=GREY, fontweight="normal")


def panel3(fig, cell, s1, small=False):
    ax = fig.add_subplot(cell)
    ax.axis("off")
    ax.set_title("3 · Stage 1 → deflated symbolic shape")
    sh = SHAPES[s1["key"]]
    fs = 1.0 if not small else 0.8
    ax.text(0.0, 0.93, "rune word", fontsize=10 * fs, color=GREY, transform=ax.transAxes)
    ax.text(0.0, 0.80, s1["word"], fontsize=24 * fs, family="DejaVu Sans Mono", color=BLUE,
            fontweight="bold", transform=ax.transAxes)
    lines = [f"moment lobes:  {s1['lobe_signs'] or '—'}",
             f"crests (motor flips):  {s1['n_turn']}",
             f"active zones:  {len(s1['zones'])}",
             "rule:  " + ("\n           ".join(textwrap.wrap(s1["why"], 34)) if small
                          else s1["why"])]
    for i, l in enumerate(lines):
        ax.text(0.0, 0.64 - i * 0.075, l, va="top", fontsize=9.5 * fs, color=INK, transform=ax.transAxes,
                wrap=True)
    ax.text(0.0, 0.25, sh["name"], fontsize=13 * fs, color=INK, fontweight="bold",
            transform=ax.transAxes)
    ax.text(0.0, 0.08, sh["formula"], fontsize=17 * fs, color=INK, transform=ax.transAxes)
    ins = ax.inset_axes([0.66, 0.0, 0.32, 0.3] if small else [0.66, 0.0, 0.32, 0.36])
    _sketch(ins, s1["key"], s1)


def panel4(ax, cv, rail, key, f, p, small=False):
    tt = np.linspace(rail.t[0], rail.t[-1], 800)
    ax.plot(tt, rail.spline(tt), color=RED, lw=5, alpha=0.18, label="rail")
    ax.plot(tt, f(tt, *p), color=FIT, lw=2.4, label="inflated shape")
    ax.plot(rail.t, rail.y, "o", ms=6 if small else 7, mfc="white", mec=INK, mew=1.6,
            label="anchor dots", zorder=5)
    miss = np.abs(f(rail.t, *p) - rail.y).max() / np.ptp(rail.y) * 100
    ax.set_title("4 · Stage 2 → inflate on the anchor dots")
    ax.text(0.5, -0.24 if not small else -0.3, equation(key, p), transform=ax.transAxes,
            ha="center", fontsize=13 if not small else 10.5, color=FIT)
    ax.text(0.5, -0.33 if not small else -0.42, f"max dot miss {miss:.2g}% of the data range",
            transform=ax.transAxes, ha="center", fontsize=9, color=GREY)
    ax.set_xlabel(cv["xlab"])
    ax.set_ylabel(cv["ylab"])
    ax.legend(frameon=False, fontsize=8 if small else 9, loc="best")
    return miss


def figure_one(cv, rail, tr, s1, f, p, path):
    fig = plt.figure(figsize=(17, 10), dpi=200)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.25], hspace=0.42, wspace=0.28,
                  left=0.06, right=0.98, top=0.88, bottom=0.12)
    panel1(fig.add_subplot(gs[0, 0]), cv, rail, s1)
    panel2(fig, gs[0, 1], tr, s1)
    panel3(fig, gs[1, 0], s1)
    miss = panel4(fig.add_subplot(gs[1, 1]), cv, rail, s1["key"], f, p)
    fig.suptitle(f"{cv['title']}  ·  {len(rail.t)} irregular lab dots", fontsize=17,
                 fontweight="bold", color=INK, x=0.06, ha="left")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return miss


def figure_overview(items, path):
    fig = plt.figure(figsize=(26, 22), dpi=150)
    gs = GridSpec(len(items), 4, figure=fig, width_ratios=[1, 1.35, 0.9, 1], hspace=0.6,
                  wspace=0.33, left=0.05, right=0.99, top=0.94, bottom=0.075)
    for r, (cv, rail, tr, s1, f, p) in enumerate(items):
        a1 = fig.add_subplot(gs[r, 0])
        panel1(a1, cv, rail, s1, small=True)
        a1.set_title(f"{cv['title']}\n1 · dots → rail", fontsize=11.5)
        panel2(fig, gs[r, 1], tr, s1, small=True)
        panel3(fig, gs[r, 2], s1, small=True)
        panel4(fig.add_subplot(gs[r, 3]), cv, rail, s1["key"], f, p, small=True)
    fig.suptitle("Retrofit · dots → rail → T2L 1D trace → Stage 1 shape → Stage 2 values",
                 fontsize=20, fontweight="bold", color=INK, y=0.985)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "figures",
                                                  "retrofit_demo"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    items = []
    for cv in CURVES:
        rail = build_rail(cv["t"], cv["y"])                  # step 1
        tr = ride_t2l(rail)                                  # step 2
        s1 = stage1(tr)                                      # step 3 (sees only the Trace)
        f, p = stage2(s1["key"], cv["t"], cv["y"])           # step 4 (dots come back)
        miss = figure_one(cv, rail, tr, s1, f, p, os.path.join(args.out, f"{cv['key']}.png"))
        items.append((cv, rail, tr, s1, f, p))
        print(f"{cv['key']:15s} word [{s1['word']}]  -> {s1['key']:8s}  "
              f"{equation(s1['key'], p)}  max miss {miss:.2g}%")
    figure_overview(items, os.path.join(args.out, "00_overview.png"))
    print(f"done in {time.time() - t_start:.1f}s -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
