"""Stage 3: the answer (Antimony model) plus the visual feedback (rail figure, T2L trace figure)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lib.grammar import LETTERS, resolved_args  # noqa: E402
from lib.t2l import Trace  # noqa: E402

RED, BLUE, GREEN, INK, GREY, ZONE, FIT = (
    "#d62828",
    "#1f77d4",
    "#2ca02c",
    "#1d2433",
    "#8a93a6",
    "#ffb347",
    "#6a1b9a",
)
LETTER_COL = {"ε": "#e9ecf2", "A": "#4c9be8", "B": "#f28e2b", "C": "#e15759", "D": "#59a14f"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#5b6475",
    }
)


FORMS = {
    "ode": "ODE (rate rules)",
    "switch": "ODE whose rate switches once at tswitch (concatenation of two exponential phases)",
    "pclip": "PCLIP: piecewise closed form inside the observed interval; measure outside it before extrapolating",
}


def _col_expr(kind, a):
    f = [f"{v:.6g}" for v in a]
    return {
        "one": "1",
        "t": "tau",
        "exp": f"exp({f[0]}*tau)" if a else "",
        "sin": f"sin({f[0]}*tau)" if a else "",
        "cos": f"cos({f[0]}*tau)" if a else "",
        "dsin": f"exp(-{f[0]}*tau)*sin({f[1]}*tau)" if len(a) > 1 else "",
        "dcos": f"exp(-{f[0]}*tau)*cos({f[1]}*tau)" if len(a) > 1 else "",
        "sig": f"1/(1 + exp(-{f[0]}*(tau - {f[1]})))" if len(a) > 1 else "",
        "pow": f"(tau + {f[1]})^{f[0]}" if len(a) > 1 else "",
        "log": f"ln(tau + {f[0]})" if a else "",
        "gam": f"piecewise(tau^{f[0]}*exp(-{f[1]}*tau), tau > 0, 0)" if len(a) > 1 else "",
        "bump": f"exp(-0.5*((tau - {f[0]})/{f[1]})^2)" if len(a) > 1 else "",
        "hill": f"piecewise(tau^{f[0]}/({f[1]}^{f[0]} + tau^{f[0]}), tau > 0, 0)"
        if len(a) > 1
        else "",
        "hinge": f"piecewise(tau - {f[0]}, tau > {f[0]}, 0)" if a else "",
        "sat": f"piecewise(1 - exp(-{f[1]}*(tau - {f[0]})), tau > {f[0]}, 0)" if len(a) > 1 else "",
        "pre": f"piecewise(1 - exp(-{f[1]}*tau), tau < {f[0]}, 1 - exp(-{f[1]}*{f[0]}))"
        if len(a) > 1
        else "",
    }[kind]


def antimony(series, choice) -> str:
    f = choice.best.fit
    T = f.template
    name = "".join(ch if ch.isalnum() else "_" for ch in series.name) or "series"
    t1 = series.t0 + series.T
    lines = [
        f"// Retrofit model for {series.name}",
        f"// shape (Stage I, deflated): {T.tree}    {T.expr}",
        f"// literal word read from the T2L trace: {choice.word}",
        f"// form: {FORMS[choice.kind]}",
        f"// observed interval: {series.t0:.6g} <= time <= {t1:.6g}",
        f"model retrofit_{name}()",
        f"  t0 = {series.t0:.6g}; T = {series.T:.6g}; y0 = {series.y0:.6g}; Y = {series.Y:.6g}",
        "  tau := (time - t0)/T",
    ]
    c0 = f.c[0]
    yname = series.columns[1]
    if choice.kind == "ode" and len(choice.states) == 1:
        st = choice.states[0]
        x = f"(({yname} - y0)/Y - ({c0:.6g}))/({st['weight']:.6g})"
        rate = st["rate"].replace(st["name"], x)
        lines.append(f"  {yname}' = Y*({st['weight']:.6g})*({rate})/T")
        lines.append(f"  {yname} = {series.to_y(f(-series.t0 / series.T)).item():.6g}")
    elif choice.kind == "switch":
        q = dict(zip(T.q, f.q, strict=False))
        c, k2 = q["c"], q["k2"] if "k2" in q else q["k"]
        k1 = q.get("k1", 0.0)
        a, b = f.c[0], f.c[1]
        d = f.c[2] if len(f.c) > 2 else 0.0
        before = a + b if T.name == "exp⧺exp" else a
        plateau = a + b * (1 - np.exp(-k1 * c)) if T.name == "exp⧺exp" else a
        after = plateau + (d if T.name == "exp⧺exp" else b)
        lines.append(f"  tswitch = t0 + T*{c:.6g}")
        lines.append(
            f"  {yname}' = piecewise({k1:.6g}/T*((y0 + Y*{before:.6g}) - {yname}), time < tswitch, "
            f"{k2:.6g}/T*((y0 + Y*{after:.6g}) - {yname}))"
        )
        lines.append(f"  {yname} = {series.to_y(f(-series.t0 / series.T)).item():.6g}")
    elif choice.kind == "ode":
        tau0 = -series.t0 / series.T
        terms = [f"{c0:.6g}"]
        for st in choice.states:
            lines.append(f"  {st['name']}' = ({st['rate']})/T")
            lines.append(f"  {st['name']} = {float(st['value'](tau0)):.6g}")
            terms.append(f"({st['weight']:.6g})*{st['name']}")
        lines.append(f"  {yname} := y0 + Y*({' + '.join(terms)})")
    else:
        terms = [
            f"({c:.6g})*{_col_expr(k, a)}" if k != "one" else f"{c:.6g}"
            for (k, a), c in zip(resolved_args(T, f.q), f.c, strict=False)
        ]
        lines.append(f"  {yname} := y0 + Y*({' + '.join(terms)})")
    lines.append("end")
    return "\n".join(lines) + "\n"


def _short(w, n=16):
    return w if len(w) <= n else w[: n - 1] + "…"


def _crumbs(tr: Trace, n=110):
    from lib.t2l import activity

    rho = 0.35 + activity(tr) / max(activity(tr).max(), 1e-12)
    c = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(tr.s))])
    return np.interp(np.linspace(0, c[-1], n), c, tr.s)


def _zones_t(rail, zones):
    return [
        (np.interp(a, rail.s, rail.t_of_s), np.interp(b, rail.s, rail.t_of_s)) for a, b in zones
    ]


def rail_figure(series, rail, reading, choice, path):
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
    tn = np.linspace(0, 1, 800)
    for i, (a, b) in enumerate(_zones_t(rail, reading.zones)):
        ax.axvspan(
            series.to_t(a),
            series.to_t(b),
            color=ZONE,
            alpha=0.18,
            lw=0,
            label="T2L active zone" if i == 0 else None,
        )
    ax.plot(series.t, series.y, "--", color=GREY, lw=1, label="straight segments")
    ax.plot(
        series.to_t(tn),
        series.to_y(rail.spline(tn)),
        color=RED,
        lw=2.4,
        label="rail (C² cubic through every dot)",
    )
    ax.plot(
        series.to_t(tn),
        series.to_y(choice.best.fit(tn)),
        color=FIT,
        lw=1.6,
        ls=(0, (4, 2)),
        label=f"fitted {choice.best.candidate.name} ({choice.kind.upper()})",
    )
    ax.plot(
        series.t,
        series.y,
        "o",
        ms=6.5,
        mfc="white",
        mec=INK,
        mew=1.5,
        label=f"{len(series.t)} dots",
        zorder=5,
    )
    ax.set_xlabel(series.columns[0])
    ax.set_ylabel(series.columns[1])
    T = choice.best.candidate.template
    ax.set_title(
        f"{series.name}:  {T.tree}    ({T.expr})", fontsize=11.5, fontweight="bold", loc="left"
    )
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def t2l_figure(series, trace: Trace, reading, choice, path):
    rows = [
        ("bending moment", trace.moment),
        ("load sway", trace.sway),
        ("cable tension", trace.tension),
        ("motor effort", trace.motor),
    ]
    fig = plt.figure(figsize=(12, 7.2), dpi=160)
    gs = fig.add_gridspec(
        len(rows) + 1,
        2,
        width_ratios=[3.2, 1],
        height_ratios=[0.45] + [1] * len(rows),
        hspace=0.12,
        wspace=0.05,
        left=0.12,
        right=0.98,
        top=0.9,
        bottom=0.08,
    )
    S = trace.s[-1]
    ax0 = fig.add_subplot(gs[0, 0])
    ids = reading.letter_p.argmax(0)
    g = reading.grid
    edges = np.flatnonzero(np.concatenate([[True], ids[1:] != ids[:-1], [True]]))
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        L = LETTERS[ids[a]]
        ax0.axvspan(g[a], g[min(b, len(g) - 1)], color=LETTER_COL[L], lw=0)
        if (g[min(b, len(g) - 1)] - g[a]) > 0.025 * S:
            ax0.text(
                0.5 * (g[a] + g[min(b, len(g) - 1)]),
                0.5,
                L,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=INK,
            )
    ax0.set_xlim(0, S)
    ax0.set_yticks([])
    ax0.set_xticks([])
    ax0.set_ylabel("literal\nword", rotation=0, ha="right", va="center", fontsize=9)
    for sp in ax0.spines.values():
        sp.set_visible(False)
    ax0.set_title(
        f"T2L ride over arc length · Stage I reads only these 1D traces   word: {reading.word}",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
    )
    crumbs = _crumbs(trace)
    ax = None
    for i, (lab, v) in enumerate(rows):
        ax = fig.add_subplot(gs[i + 1, 0], sharex=ax0)
        u = np.sign(v) * np.sqrt(np.abs(v) / max(np.abs(v).max(), 1e-12))
        for a, b in reading.zones:
            ax.axvspan(a, b, color=ZONE, alpha=0.18, lw=0)
        ui = np.interp(crumbs, trace.s, u)
        col = BLUE if i < 3 else GREY
        ax.vlines(crumbs, 0, ui, color=col, lw=1.2)
        ax.plot(crumbs, ui, "o", ms=2.2, color=col)
        ax.plot(trace.s, u, "--", color=GREEN, lw=0.8, alpha=0.8)
        ax.axhline(0, color=RED, lw=2.4, zorder=4)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=9)
        if i < len(rows) - 1:
            ax.tick_params(labelbottom=False, bottom=False)
            ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("arc length s along the rail   (stems: signed √amplitude)")
    side = fig.add_subplot(gs[1:, 1])
    side.axis("off")
    side.text(0, 1.0, "Stage I candidates", fontsize=11, fontweight="bold", va="top")
    y = 0.92
    for sc in choice.ranked[:5]:
        star = "▶ " if sc is choice.best else "   "
        side.text(
            0,
            y,
            f"{star}{sc.candidate.template.tree}",
            fontsize=10,
            va="top",
            color=FIT if sc is choice.best else INK,
            fontweight="bold" if sc is choice.best else "normal",
        )
        side.text(
            0,
            y - 0.045,
            f"     p={sc.candidate.p:.2f}  trace gap={sc.trace_gap:.2f}  word {_short(sc.word)}",
            fontsize=7.5,
            va="top",
            color=GREY,
        )
        y -= 0.12
    side.text(
        0,
        y - 0.02,
        f"chosen → {choice.kind.upper()}",
        fontsize=11,
        fontweight="bold",
        va="top",
        color=FIT,
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write(out: Path, series, rail, trace, reading, choice) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rail_figure(series, rail, reading, choice, out / "rail.png")
    t2l_figure(series, trace, reading, choice, out / "t2l.png")
    (out / "model.ant").write_text(antimony(series, choice))
    tn = np.linspace(0, 1, 401)
    np.savetxt(
        out / "curve.csv",
        np.column_stack(
            [series.to_t(tn), series.to_y(choice.best.fit(tn)), series.to_y(rail.spline(tn))]
        ),
        delimiter=",",
        header=f"{series.columns[0]},{series.columns[1]}_model,{series.columns[1]}_rail",
        comments="",
        fmt="%.8g",
    )
    b = choice.best
    summary = dict(
        name=series.name,
        n_dots=int(len(series.t)),
        interval=[series.t0, series.t0 + series.T],
        word=reading.word,
        tree=b.candidate.template.tree,
        expr=b.candidate.template.expr,
        form=choice.kind,
        reader_p=round(b.candidate.p, 4),
        trace_gap=round(b.trace_gap, 4),
        candidate_word=b.word,
        rail_gap=round(b.rail_gap, 4),
        zones=[
            [float(series.to_t(a)), float(series.to_t(c))] for a, c in _zones_t(rail, reading.zones)
        ],
        candidates=[
            dict(
                tree=s.candidate.template.tree,
                name=s.candidate.name,
                p=round(s.candidate.p, 4),
                trace_gap=round(s.trace_gap, 4),
                word=s.word,
                score=round(s.score, 4),
            )
            for s in choice.ranked
        ],
    )
    (out / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
