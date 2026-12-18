"""Hadron Two-Story Symbolic ODE Evolution Studio (v4).

Single continuous living symbolic ODE morphing live in place — NEVER restarting
from zero, ZERO swarm, ZERO unexplained holdout dots, ZERO neural networks:

1. Watch Symbolic ODE Morph Live:
   - Embeds the exact Python-evolved symbolic GP ODE ASTs (compact S-expressions)
     and integrates every generation LIVE via exact RK4 in the browser!
   - Auto-plays ONE continuous living symbolic ODE curve across Story 1 (causal
     dot-by-dot growth with Unseen Future Veil, golden 1D reference vector T_k,
     dashed red inertial overshoot ghost, and smooth continuous whole-past
     bending of [P_0 .. P_k]) -> Story 2 (whole-curve optimization & Occam
     symbolic pruning until convergence).
   - Live Symbolic ODE equation card, live growing GP Expression Tree (AST)
     canvas, loss/complexity sparkline, and final Pareto-ranked pure symbolic
     ODE list ready for Stage II fitting.
2. Interactive Sandbox (Evolve Live in Browser):
   - Drop your own dots or pick a preset and run a faithful pure-JS Two-Story
     Symbolic ODE Morphogenesis engine right in the browser!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Hadron — Two-Story Symbolic ODE Morphogenesis Studio</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  canvas { display: block; touch-action: none; }
  .tab-btn[data-active="true"] {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: transparent;
  }
  .pill-btn[data-active="true"] {
    border-color: var(--primary);
    color: var(--foreground);
    background: color-mix(in srgb, var(--primary) 16%, transparent);
  }
  .story1-badge {
    background: color-mix(in srgb, #0ea5e9 18%, transparent);
    border-color: color-mix(in srgb, #0ea5e9 55%, var(--border));
    color: var(--foreground);
  }
  .story2-badge {
    background: color-mix(in srgb, #10b981 20%, transparent);
    border-color: color-mix(in srgb, #10b981 60%, var(--border));
    color: var(--foreground);
  }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 sm:p-4">
<div class="max-w-7xl mx-auto space-y-3 min-w-0">

  <!-- HEADER -->
  <header class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div class="min-w-0">
      <div class="flex items-center gap-2 flex-wrap">
        <h1 class="text-base sm:text-lg font-semibold tracking-tight">Hadron — Two-Story Symbolic ODE Morphogenesis</h1>
        <span class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)]">Pure Symbolic Evolution · 0 Neural Nets · 0 Swarm</span>
      </div>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
        Story 1 grows dot-by-dot from P0 along T_k, bending the entire past [P0..Pk] continuously without redrawing &rarr; Story 2 optimizes &amp; prunes the full symbolic ODE for Stage II fitting.
      </p>
    </div>
    <div class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap max-w-full">
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="evolve" data-active="true">1. Watch Symbolic ODE Morph</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="sandbox" data-active="false">2. Interactive Sandbox (Live JS)</button>
    </div>
  </header>

  <!-- TAB 1: WATCH CONTINUOUS TWO-STORY MORPHOGENESIS -->
  <section id="panel-evolve" class="space-y-3">
    <div id="caseBar" class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap pb-1"></div>

    <!-- PLAYBACK CONTROLS -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-2.5 text-xs">
      <button id="playBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Pause</button>
      <button id="restartBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Restart Gen 0</button>
      <button id="prevGenBtn" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer" aria-label="Previous generation">&lt; Gen</button>
      <button id="nextGenBtn" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer" aria-label="Next generation">Gen &gt;</button>
      <label class="flex items-center gap-2 flex-1 min-w-[155px]">
        <span class="font-mono whitespace-nowrap tabular-nums" id="genLabel">Gen 0 / 0</span>
        <input id="genSlider" type="range" min="0" max="1" value="0" class="w-full accent-[var(--primary)]" />
      </label>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">Speed</span>
        <select id="speedSel" class="bg-[var(--background)] border border-[var(--border)] rounded px-1.5 py-1 text-xs">
          <option value="0.5">0.5x</option>
          <option value="1.0" selected>1x</option>
          <option value="2.0">2x</option>
          <option value="4.0">4x</option>
        </select>
      </label>
      <div class="flex items-center gap-3 flex-wrap">
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkVeil" type="checkbox" checked class="accent-[var(--primary)]" />Unseen Future Veil</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkOvershoot" type="checkbox" checked class="accent-[var(--primary)]" />Inertial Overshoot</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkCubic" type="checkbox" class="accent-[var(--primary)]" />Cubic Ref</label>
      </div>
    </div>

    <!-- MAIN WORKSPACE GRID -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <!-- LEFT: CONTINUOUS MORPHING CANVAS -->
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div class="min-w-0">
            <div class="flex items-center gap-2 flex-wrap">
              <span id="storyBadge" class="text-xs font-mono font-semibold px-2 py-0.5 rounded border story1-badge">STORY 1 · CAUSAL GROWTH</span>
              <span id="caseTitle" class="text-sm font-semibold"></span>
            </div>
            <div id="liveCaption" class="text-xs text-[var(--muted-foreground)] mt-0.5"></div>
          </div>
          <div id="liveMetricsBadge" class="text-xs font-mono tabular-nums px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)]"></div>
        </div>

        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="mainCanvas" class="w-full" style="height:385px"></canvas>
        </div>

        <!-- LIVE SYMBOLIC ODE FORMULA CARD -->
        <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-3 py-2.5 space-y-1">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <span class="text-xs font-medium text-[var(--muted-foreground)]">Living Pure Symbolic ODE (constants stripped for Stage II)</span>
            <span id="odeMeta" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div id="odeSymbolic" class="text-sm sm:text-base font-mono font-semibold tracking-tight break-all"></div>
          <div id="odeConcrete" class="text-xs font-mono text-[var(--muted-foreground)] break-all"></div>
        </div>

        <!-- LEGEND -->
        <div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[var(--muted-foreground)]">
          <span><span class="inline-block w-3 h-0.5 align-middle mr-1" style="background:#0ea5e9"></span>Story 1 Living ODE</span>
          <span><span class="inline-block w-3 h-0.5 align-middle mr-1" style="background:#10b981"></span>Story 2 Whole-Curve Polish</span>
          <span><span class="inline-block w-3 h-0.5 align-middle mr-1" style="background:#f59e0b"></span>1D Target Vector T_k</span>
          <span><span class="inline-block w-3 h-0.5 align-middle mr-1 border-t border-dashed" style="border-color:#ef4444"></span>Inertial Overshoot</span>
          <span><span class="inline-block w-2.5 h-2.5 rotate-45 align-middle mr-1" style="background:#f97316"></span>C0 Switch</span>
        </div>
      </div>

      <!-- RIGHT: LIVE AST TREE + SPARKLINE + PARETO SYMBOLIC ODES -->
      <div class="lg:col-span-5 flex flex-col gap-3 min-w-0">
        <!-- GROWING EXPRESSION TREE (AST) -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold">Live Symbolic Expression Tree (GP AST)</span>
            <span id="astBadge" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="astCanvas" class="w-full" style="height:175px"></canvas>
          </div>
        </div>

        <!-- EVOLUTION TRAJECTORY SPARKLINE -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold">Continuous Evolution (Dot RMSE &amp; Complexity)</span>
            <span id="sparkBadge" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="sparkCanvas" class="w-full" style="height:105px"></canvas>
          </div>
        </div>

        <!-- FINAL RANKED PARETO SYMBOLIC ODES -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 flex-1 min-w-0">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <span class="text-xs font-semibold">Ranked Symbolic ODEs (Stage II Handoff)</span>
            <span id="benchSummary" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-left">
                  <th class="py-1 pr-2 font-medium">#</th>
                  <th class="py-1 pr-2 font-medium">Pure Symbolic ODE</th>
                  <th class="py-1 px-1.5 font-medium text-right">Comp</th>
                  <th class="py-1 pl-1.5 font-medium text-right">RMSE</th>
                </tr>
              </thead>
              <tbody id="paretoBody" class="font-mono tabular-nums"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: INTERACTIVE LIVE-IN-BROWSER SYMBOLIC ODE SANDBOX -->
  <section id="panel-sandbox" class="hidden space-y-3">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-2 text-xs">
      <button id="sbEvolveBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Evolve Live (Story 1 &rarr; Story 2)</button>
      <button id="sbStopBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Stop</button>
      <button id="sbClearBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Clear Dots</button>
      <span class="text-[var(--muted-foreground)] ml-1">Presets:</span>
      <div id="sbPresets" class="flex items-center gap-1.5 flex-wrap"></div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div class="flex items-center gap-2">
            <span id="sbStoryBadge" class="text-xs font-mono font-semibold px-2 py-0.5 rounded border story1-badge">SANDBOX READY</span>
            <span class="text-xs text-[var(--muted-foreground)]">Click canvas to drop dots (strictly forward in t, y &ge; 0)</span>
          </div>
          <span id="sbStats" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]"></span>
        </div>
        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="sbCanvas" class="w-full cursor-crosshair" style="height:390px"></canvas>
        </div>
        <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-3 py-2 space-y-1">
          <div class="text-xs text-[var(--muted-foreground)]">Live Discovered Symbolic ODE (Browser JS Engine)</div>
          <div id="sbOdeSym" class="text-sm font-mono font-semibold break-all">Drop at least 3 dots and click Evolve Live.</div>
          <div id="sbOdeCon" class="text-xs font-mono text-[var(--muted-foreground)] break-all"></div>
        </div>
      </div>

      <div class="lg:col-span-5 flex flex-col gap-3 min-w-0">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold">Live Sandbox Expression Tree</span>
            <span id="sbAstMeta" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="sbAstCanvas" class="w-full" style="height:185px"></canvas>
          </div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 flex-1">
          <div class="text-xs font-semibold">Sandbox Ranked Symbolic ODEs</div>
          <div id="sbLog" class="text-xs text-[var(--muted-foreground)]"></div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-left">
                  <th class="py-1 pr-2 font-medium">#</th>
                  <th class="py-1 pr-2 font-medium">Pure Symbolic ODE</th>
                  <th class="py-1 px-1.5 font-medium text-right">Comp</th>
                  <th class="py-1 pl-1.5 font-medium text-right">RMSE</th>
                </tr>
              </thead>
              <tbody id="sbParetoBody" class="font-mono tabular-nums"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </section>

</div>

<script>
const COMPACT_REPLAY = __REPLAY_JSON__;

// =========================================================================
// THEME, MATH, AND GP SYMBOLIC ODE ENGINE (SHARED BY TAB 1 & TAB 2!)
// =========================================================================
function getTheme() {
  const st = getComputedStyle(document.documentElement);
  const g = (v, fb) => (st.getPropertyValue(v) || "").trim() || fb;
  return {
    bg: g("--background", "#0b1120"),
    card: g("--card", "#111827"),
    fg: g("--foreground", "#f1f5f9"),
    muted: g("--muted-foreground", "#94a3b8"),
    border: g("--border", "#334155"),
    primary: g("--primary", "#0ea5e9"),
  };
}

function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function setupHiDPI(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width));
  const h = Math.max(80, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function interpArray(xs, ys, tQuery) {
  const n = xs.length;
  if (n === 0) return 0;
  if (tQuery <= xs[0]) return ys[0];
  if (tQuery >= xs[n - 1]) return ys[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= tQuery) lo = mid; else hi = mid;
  }
  const denom = xs[hi] - xs[lo];
  const u = denom > 1e-12 ? (tQuery - xs[lo]) / denom : 0;
  return ys[lo] + u * (ys[hi] - ys[lo]);
}

function easeInOut(u) {
  const c = Math.max(0, Math.min(1, u));
  return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
}

function unpackAst(x) {
  if (typeof x === "number") return { op: "const", val: x, l: null, r: null };
  if (typeof x === "string") return { op: "var", var: x, l: null, r: null };
  if (x.length === 2) return { op: x[0], l: unpackAst(x[1]), r: null };
  return { op: x[0], l: unpackAst(x[1]), r: unpackAst(x[2]) };
}

function jsClone(nd) {
  return nd ? { op: nd.op, val: nd.val, var: nd.var, l: jsClone(nd.l), r: jsClone(nd.r) } : null;
}

function jsEval(nd, t, y, dy) {
  switch (nd.op) {
    case "const": return nd.val;
    case "var": return nd.var === "y" ? y : (nd.var === "dy" ? dy : t);
    case "neg": return -jsEval(nd.l, t, y, dy);
    case "exp": return Math.exp(Math.max(-18, Math.min(18, jsEval(nd.l, t, y, dy))));
    case "+": return jsEval(nd.l, t, y, dy) + jsEval(nd.r, t, y, dy);
    case "-": return jsEval(nd.l, t, y, dy) - jsEval(nd.r, t, y, dy);
    case "*": return jsEval(nd.l, t, y, dy) * jsEval(nd.r, t, y, dy);
    case "/": {
      const b = jsEval(nd.r, t, y, dy);
      return jsEval(nd.l, t, y, dy) / (Math.abs(b) < 1e-4 ? (b >= 0 ? 1e-4 : -1e-4) : b);
    }
    case "pow": {
      const a = Math.max(1e-5, Math.abs(jsEval(nd.l, t, y, dy)));
      const b = Math.max(-2.5, Math.min(3.0, jsEval(nd.r, t, y, dy)));
      return Math.pow(a, b);
    }
    default: return 0;
  }
}

function jsCollectConsts(nd, out) {
  if (!nd) return out;
  if (nd.op === "const") out.push(nd);
  jsCollectConsts(nd.l, out);
  jsCollectConsts(nd.r, out);
  return out;
}

function jsTreeSize(nd) {
  return nd ? 1 + jsTreeSize(nd.l) + jsTreeSize(nd.r) : 0;
}

function jsFmt(nd, symbolic, counter) {
  if (nd.op === "const") {
    if (symbolic) {
      counter.k += 1;
      return nd.val < 0 ? `-k${counter.k}` : `k${counter.k}`;
    }
    return Number(nd.val).toPrecision(3);
  }
  if (nd.op === "var") return nd.var === "dy" ? "y'" : nd.var;
  if (nd.op === "neg") return `-${jsFmt(nd.l, symbolic, counter)}`;
  if (nd.op === "exp") return `exp(${jsFmt(nd.l, symbolic, counter)})`;
  if (nd.op === "pow") {
    const ls = jsFmt(nd.l, symbolic, counter);
    const rs = (symbolic && nd.r.op === "const" && Math.abs(nd.r.val - Math.round(nd.r.val)) < 1e-4 && Math.abs(nd.r.val) <= 4)
      ? String(Math.round(nd.r.val))
      : jsFmt(nd.r, symbolic, counter);
    return `${ls}^${rs}`;
  }
  const ls = jsFmt(nd.l, symbolic, counter);
  const rs = jsFmt(nd.r, symbolic, counter);
  if (nd.op === "+") return rs.startsWith("-") ? `${ls} - ${rs.slice(1)}` : `${ls} + ${rs}`;
  if (nd.op === "-") return `${ls} - ${rs}`;
  if (nd.op === "*") {
    const lWrap = (nd.l.op === "+" || nd.l.op === "-") ? `(${ls})` : ls;
    const rWrap = (nd.r.op === "+" || nd.r.op === "-") ? `(${rs})` : rs;
    return `${lWrap}*${rWrap}`;
  }
  const lWrap = (nd.l.op === "+" || nd.l.op === "-") ? `(${ls})` : ls;
  const rWrap = (nd.r.op === "+" || nd.r.op === "-" || nd.r.op === "*" || nd.r.op === "/") ? `(${rs})` : rs;
  return `${lWrap}/${rWrap}`;
}

function jsOrgStr(org, symbolic) {
  if (org.regimes.length === 1) {
    const r = org.regimes[0];
    const c = { k: 0 };
    return `${r.order === 2 ? "y''" : "y'"} = ${jsFmt(r.tree, symbolic, c)}`;
  }
  const sw = org.switch_taus[0].toFixed(2);
  const c0 = { k: 0 }, c1 = { k: 0 };
  const r0 = org.regimes[0], r1 = org.regimes[1];
  return `[t <= ${sw}]: ${r0.order === 2 ? "y''" : "y'"} = ${jsFmt(r0.tree, symbolic, c0)} | [t > ${sw}]: ${r1.order === 2 ? "y''" : "y'"} = ${jsFmt(r1.tree, symbolic, c1)}`;
}

function jsCloneOrg(org) {
  return {
    regimes: org.regimes.map((r) => ({ order: r.order, tree: jsClone(r.tree), v0: r.v0 || 0 })),
    switch_taus: [...org.switch_taus],
  };
}

function jsOrgComp(org) {
  let c = 0;
  for (const r of org.regimes) c += jsTreeSize(r.tree) + (r.order === 2 ? 1.5 : 0);
  return c + 3.0 * org.switch_taus.length;
}

function jsIntegrate(org, t0, y0, tEnd) {
  const ts = [t0], ys = [y0];
  let y = y0;
  let yMin = y0, floorSq = 0;
  const sws = org.switch_taus || [];
  const segs = [];
  let cur = t0;
  for (const s of sws) {
    if (s > cur + 1e-7 && s < tEnd - 1e-7) { segs.push([cur, s]); cur = s; }
  }
  segs.push([cur, tEnd]);

  for (let si = 0; si < segs.length; si++) {
    const [ta, tb] = segs[si];
    const reg = org.regimes[Math.min(si, org.regimes.length - 1)];
    let v = reg.order === 2 ? (reg.v0 || 0) : 0;
    const tLoc0 = ta;
    const nSteps = Math.max(8, Math.ceil((tb - ta) / 0.012));
    const dt = (tb - ta) / nSteps;
    let t = ta;
    for (let i = 0; i < nSteps; i++) {
      const tl = t - tLoc0;
      const yPrev = y;
      if (reg.order === 1) {
        const k1 = jsEval(reg.tree, tl, y, 0);
        const k2 = jsEval(reg.tree, tl + 0.5 * dt, y + 0.5 * dt * k1, 0);
        const k3 = jsEval(reg.tree, tl + 0.5 * dt, y + 0.5 * dt * k2, 0);
        const k4 = jsEval(reg.tree, tl + dt, y + dt * k3, 0);
        const dy = (k1 + 2 * k2 + 2 * k3 + k4) / 6;
        if (!Number.isFinite(dy) || Math.abs(dy) > 240) return null;
        y += dt * dy;
      } else {
        const a1 = jsEval(reg.tree, tl, y, v);
        const v2 = v + 0.5 * dt * a1;
        const a2 = jsEval(reg.tree, tl + 0.5 * dt, y + 0.5 * dt * v, v2);
        const v3 = v + 0.5 * dt * a2;
        const a3 = jsEval(reg.tree, tl + 0.5 * dt, y + 0.5 * dt * v2, v3);
        const v4 = v + dt * a3;
        const a4 = jsEval(reg.tree, tl + dt, y + dt * v3, v4);
        y += (dt / 6) * (v + 2 * v2 + 2 * v3 + v4);
        v += (dt / 6) * (a1 + 2 * a2 + 2 * a3 + a4);
        if (!Number.isFinite(v) || Math.abs(v) > 240) return null;
      }
      t += dt;
      if (!Number.isFinite(y) || y > 4.5 || y < -4.5) return null;
      if (y < yMin) yMin = y;
      if (y < 0 || yPrev < 0) {
        const neg = -0.5 * (yPrev + y);
        if (neg > 0) floorSq += neg * neg * dt;
      }
      ts.push(t);
      ys.push(y);
    }
  }
  return { ts, ys, yMin, floorL2: Math.sqrt(floorSq) };
}

function hydrateReplay(compact) {
  return {
    grid: compact.grid,
    cases: compact.cases.map((c) => {
      let lastOvershoot = null;
      const frames = c.frames.map((raw) => {
        const [gen, story, k, ev, comp, rmse, swTaus, regsRaw] = raw;
        const org = {
          switch_taus: swTaus || [],
          regimes: regsRaw.map((r) => ({ order: r[0], v0: r[1], tree: unpackAst(r[2]) })),
        };
        const tEnd = c.tau[Math.min(k, c.tau.length - 1)];
        const traj = jsIntegrate(org, c.tau[0], c.yn[0], tEnd) || { ts: [c.tau[0], tEnd], ys: [c.yn[0], c.yn[0]] };
        if (ev === "overshoot") lastOvershoot = traj;
        else if (ev === "glide_hit" || story === 2 || ev === "big_bang") lastOvershoot = null;

        const sym = jsOrgStr(org, true);
        const con = jsOrgStr(org, false);
        const ord = Math.max(...org.regimes.map((r) => r.order));
        const sw = org.switch_taus.length;
        let note = "";
        if (ev === "big_bang") note = "Big Bang at P0: minimal 1-node ODE y' = 0 senses target P1 along T0.";
        else if (ev === "glide_hit") note = `Current ODE carries inertia straight through P${k} — zero bending needed!`;
        else if (ev === "overshoot") note = `P${k} revealed at angle != 180 deg: current ODE overshoots -> bending ENTIRE past [P0..P${k - 1}]!`;
        else if (ev === "switch") note = story === 1 ? `Sprouted C0 regime switch to reach P${k} without tearing past.` : `Story 2 located sharp C0 regime switch -> RMSE ${rmse.toFixed(4)}.`;
        else if (ev === "prune") note = `Story 2 pruned redundant symbolic term -> ${sym} (RMSE ${rmse.toFixed(4)}).`;
        else if (ev === "done") note = `Converged! Final symbolic ODE: ${sym} (ready for Stage II fitting).`;
        else if (story === 2) note = `Story 2 refined whole-curve symbolic ODE -> RMSE ${rmse.toFixed(4)}.`;
        else if (k === 1) note = "By induction, simplest ODE y' = k1 bends straight onto 1D trajectory T0 and hits P1!";
        else note = `Evolved symbolic ODE & bent entire past [P0..P${k - 1}] -> RMSE ${rmse.toFixed(4)}.`;

        return {
          gen, story, k, ev, note, sym, con, ord, sw, comp, rmse,
          sw_taus: org.switch_taus,
          trees: org.regimes,
          ts: traj.ts,
          ys: traj.ys,
          ots: lastOvershoot ? lastOvershoot.ts : [],
          oys: lastOvershoot ? lastOvershoot.ys : [],
        };
      });
      return {
        id: c.id,
        title: c.title,
        tau: c.tau,
        yn: c.yn,
        cubic: c.cubic,
        m: c.m,
        s1: c.s1,
        s2: c.s2,
        pareto: c.pareto.map((p) => ({ symbolic: p[0], complexity: p[1], dot_rmse: p[2] })),
        frames,
      };
    }),
  };
}

const REPLAY = hydrateReplay(COMPACT_REPLAY);

// =========================================================================
// SHARED AST EXPRESSION TREE RENDERER
// =========================================================================
function drawAstCanvas(canvas, treeDicts, swTaus) {
  const { ctx, w, h } = setupHiDPI(canvas);
  const T = getTheme();
  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);
  if (!treeDicts || treeDicts.length === 0) return;

  const nReg = treeDicts.length;
  const colW = w / nReg;
  const padTop = nReg > 1 ? 30 : 24;
  const padBot = 16;

  function treeDepth(nd) {
    return nd ? 1 + Math.max(treeDepth(nd.l), treeDepth(nd.r)) : 0;
  }

  function layoutNode(nd, xMin, xMax, depth, maxD, outNodes, outEdges, parentPos) {
    if (!nd) return;
    const x = 0.5 * (xMin + xMax);
    const y = padTop + ((h - padTop - padBot) * depth) / Math.max(1, maxD - 1);
    if (parentPos) outEdges.push([parentPos.x, parentPos.y, x, y]);
    outNodes.push({ nd, x, y });
    if (nd.l && nd.r) {
      const mid = 0.5 * (xMin + xMax);
      layoutNode(nd.l, xMin, mid, depth + 1, maxD, outNodes, outEdges, { x, y });
      layoutNode(nd.r, mid, xMax, depth + 1, maxD, outNodes, outEdges, { x, y });
    } else if (nd.l) {
      layoutNode(nd.l, xMin, xMax, depth + 1, maxD, outNodes, outEdges, { x, y });
    }
  }

  for (let r = 0; r < nReg; r++) {
    const reg = treeDicts[r];
    const x0 = r * colW + 8;
    const x1 = (r + 1) * colW - 8;
    if (r > 0) {
      ctx.strokeStyle = T.border;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(r * colW, 8); ctx.lineTo(r * colW, h - 8); ctx.stroke();
      ctx.setLineDash([]);
    }
    const lhs = reg.order === 2 ? "y'' =" : "y' =";
    let hdr = lhs;
    if (nReg > 1) {
      const sw = (swTaus && swTaus[0] !== undefined) ? swTaus[0].toFixed(2) : "?";
      hdr = r === 0 ? `t <= ${sw}: ${lhs}` : `t > ${sw}: ${lhs}`;
    }
    ctx.fillStyle = T.muted;
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(hdr, 0.5 * (x0 + x1), 13);

    const nodes = [], edges = [];
    const dMax = Math.max(2, treeDepth(reg.tree));
    layoutNode(reg.tree, x0, x1, 0, dMax, nodes, edges, null);

    ctx.strokeStyle = T.border;
    ctx.lineWidth = 1.6;
    for (const [ax, ay, bx, by] of edges) {
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.bezierCurveTo(ax, 0.5 * (ay + by), bx, 0.5 * (ay + by), bx, by);
      ctx.stroke();
    }

    let kCounter = 0;
    for (const item of nodes) {
      const nd = item.nd;
      let label = nd.op;
      let fill = "#0ea5e9";
      if (nd.op === "const") {
        kCounter += 1;
        label = `k${kCounter}`;
        fill = "#f59e0b";
      } else if (nd.op === "var") {
        label = nd.var === "dy" ? "y'" : nd.var;
        fill = "#10b981";
      } else if (nd.op === "exp" || nd.op === "pow") {
        fill = "#8b5cf6";
      } else if (nd.op === "neg") {
        label = "-";
      }
      const rx = Math.max(14, label.length * 4.8 + 8);
      const ry = 11;
      ctx.beginPath();
      ctx.roundRect(item.x - rx, item.y - ry, rx * 2, ry * 2, 6);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.fillStyle = "#090e1a";
      ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, item.x, item.y + 0.5);
    }
  }
}

// =========================================================================
// SHARED CURVE CANVAS RENDERER (Continuous Morphing + Unseen Veil + T_k)
// =========================================================================
function drawMorphCanvas(canvas, opts) {
  const {
    tau, yn, frameA, frameB, blend,
    showVeil, showOvershoot, showCubic, cubicGrid, cubicY,
    interactiveHint,
  } = opts;

  const { ctx, w, h } = setupHiDPI(canvas);
  const T = getTheme();
  const pad = { l: 44, r: 16, t: 18, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const yMinPlot = -0.14;
  const yMaxPlot = 1.16;
  const toX = (t) => pad.l + t * pw;
  const toY = (y) => pad.t + ((yMaxPlot - y) / (yMaxPlot - yMinPlot)) * ph;

  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = T.border;
  ctx.globalAlpha = 0.28;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const gx = toX(i / 5);
    ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
    const gy = toY(i / 5);
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  const y0Px = toY(0);
  ctx.fillStyle = "rgba(239, 68, 68, 0.11)";
  ctx.fillRect(pad.l, y0Px, pw, pad.t + ph - y0Px);
  ctx.strokeStyle = "rgba(239, 68, 68, 0.72)";
  ctx.lineWidth = 1.3;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(pad.l, y0Px); ctx.lineTo(pad.l + pw, y0Px); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = T.muted;
  ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of [0, 0.25, 0.5, 0.75, 1.0]) ctx.fillText(v.toFixed(2), pad.l - 6, toY(v));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of [0, 0.25, 0.5, 0.75, 1.0]) ctx.fillText(v.toFixed(2), toX(v), pad.t + ph + 7);

  if (!frameB || tau.length < 2) {
    for (let i = 0; i < tau.length; i++) {
      ctx.beginPath();
      ctx.arc(toX(tau[i]), toY(yn[i]), 5, 0, Math.PI * 2);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = T.bg;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    if (interactiveHint && tau.length < 3) {
      ctx.fillStyle = T.muted;
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click to drop dots in [0, 1]^2 (or pick a preset above)", w * 0.5, h * 0.48);
    }
    return;
  }

  const headK = frameB.k;
  const isStory1 = frameB.story === 1;
  const u = easeInOut(blend);

  if (showCubic && cubicGrid && cubicY && cubicGrid.length === cubicY.length) {
    ctx.strokeStyle = T.muted;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (let i = 0; i < cubicGrid.length; i++) {
      const px = toX(cubicGrid[i]);
      const py = toY(Math.max(yMinPlot, Math.min(yMaxPlot, cubicY[i])));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1.0;
  }

  if (showVeil && isStory1 && headK < tau.length - 1) {
    const veilX = Math.min(pad.l + pw, toX(tau[headK]) + 10);
    ctx.fillStyle = "rgba(15, 23, 42, 0.58)";
    ctx.fillRect(veilX, pad.t, pad.l + pw - veilX, ph);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(veilX, pad.t); ctx.lineTo(veilX, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    if (pad.l + pw - veilX > 96) {
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("UNSEEN FUTURE", 0.5 * (veilX + pad.l + pw), pad.t + 20);
    }
  }

  if (isStory1 && headK >= 1) {
    const ax = toX(tau[headK - 1]), ay = toY(yn[headK - 1]);
    const bx = toX(tau[headK]), by = toY(yn[headK]);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
    ctx.lineWidth = 2.0;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    const ang = Math.atan2(by - ay, bx - ax);
    const al = 9;
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(bx - al * Math.cos(ang - 0.38), by - al * Math.sin(ang - 0.38));
    ctx.lineTo(bx - al * Math.cos(ang + 0.38), by - al * Math.sin(ang + 0.38));
    ctx.closePath();
    ctx.fill();
  }

  if (showOvershoot && frameB.ots && frameB.ots.length >= 2) {
    ctx.strokeStyle = "rgba(239, 68, 68, 0.65)";
    ctx.lineWidth = 1.9;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let i = 0; i < frameB.ots.length; i++) {
      const px = toX(frameB.ots[i]);
      const py = toY(Math.max(yMinPlot, Math.min(yMaxPlot, frameB.oys[i])));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const tsB = frameB.ts || [];
  const ysB = frameB.ys || [];
  const tsA = (frameA && frameA.ts && frameA.ts.length >= 2) ? frameA.ts : tsB;
  const ysA = (frameA && frameA.ys && frameA.ys.length >= 2) ? frameA.ys : ysB;

  const tMaxA = tsA.length ? tsA[tsA.length - 1] : 0;
  const tMaxB = tsB.length ? tsB[tsB.length - 1] : 0;
  const growingForward = frameA && frameB.k > frameA.k && tMaxB > tMaxA + 1e-6;
  const curMaxT = growingForward ? (tMaxA + u * (tMaxB - tMaxA)) : tMaxB;

  const nSamples = 110;
  const morphedT = [], morphedY = [];
  if (tsB.length >= 2) {
    const t0 = tsB[0];
    for (let i = 0; i <= nSamples; i++) {
      const tq = t0 + (curMaxT - t0) * (i / nSamples);
      const yB = interpArray(tsB, ysB, tq);
      let yDraw = yB;
      if (!growingForward && frameA && frameA !== frameB) {
        const yA = interpArray(tsA, ysA, tq);
        yDraw = yA + u * (yB - yA);
      }
      morphedT.push(tq);
      morphedY.push(yDraw);
    }
  }

  if (morphedT.length >= 2) {
    const curveCol = isStory1 ? "#0ea5e9" : "#10b981";
    ctx.save();
    ctx.strokeStyle = isStory1 ? "rgba(14, 165, 233, 0.25)" : "rgba(16, 185, 129, 0.28)";
    ctx.lineWidth = 7.0;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < morphedT.length; i++) {
      const px = toX(morphedT[i]);
      const py = toY(Math.max(yMinPlot, Math.min(yMaxPlot, morphedY[i])));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.strokeStyle = curveCol;
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.restore();

    if (isStory1) {
      const last = morphedT.length - 1;
      const hx = toX(morphedT[last]);
      const hy = toY(Math.max(yMinPlot, Math.min(yMaxPlot, morphedY[last])));
      const pxPrev = toX(morphedT[Math.max(0, last - 3)]);
      const pyPrev = toY(Math.max(yMinPlot, Math.min(yMaxPlot, morphedY[Math.max(0, last - 3)])));
      const vx = hx - pxPrev, vy = hy - pyPrev;
      const vn = Math.hypot(vx, vy);
      if (vn > 1e-3) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(hx + (vx / vn) * 24, hy + (vy / vn) * 24); ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "#38bdf8";
      ctx.fill();
      ctx.strokeStyle = T.bg;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  if (frameB.sw_taus && frameB.sw_taus.length > 0 && morphedT.length >= 2) {
    for (const swT of frameB.sw_taus) {
      if (swT <= curMaxT + 1e-4) {
        const sx = toX(swT), sy = toY(interpArray(morphedT, morphedY, swT));
        ctx.save();
        ctx.translate(sx, sy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = "#f97316";
        ctx.fillRect(-5.5, -5.5, 11, 11);
        ctx.strokeStyle = T.bg;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(-5.5, -5.5, 11, 11);
        ctx.restore();
      }
    }
  }

  for (let i = 0; i < tau.length; i++) {
    if (showVeil && isStory1 && i > headK) continue;
    const dx = toX(tau[i]), dy = toY(yn[i]);
    const isTarget = isStory1 && i === headK;
    ctx.beginPath();
    ctx.arc(dx, dy, isTarget ? 6.2 : 4.4, 0, Math.PI * 2);
    ctx.fillStyle = isTarget ? "#f59e0b" : T.fg;
    ctx.fill();
    ctx.strokeStyle = T.bg;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    if (isTarget) {
      ctx.beginPath();
      ctx.arc(dx, dy, 10.5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }
}

function drawSparkline(canvas, frames, activeIdx) {
  const { ctx, w, h } = setupHiDPI(canvas);
  const T = getTheme();
  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);
  if (!frames || frames.length < 2) return;

  const pad = { l: 38, r: 10, t: 10, b: 18 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const n = frames.length;

  const rmses = frames.map((f) => Math.min(0.6, f.rmse || 0));
  const comps = frames.map((f) => f.comp || 1);
  const maxR = Math.max(0.08, ...rmses);
  const maxC = Math.max(6, ...comps);

  const xAt = (i) => pad.l + (i / Math.max(1, n - 1)) * pw;
  const yR = (v) => pad.t + (1 - v / maxR) * ph;
  const yC = (v) => pad.t + (1 - v / maxC) * ph;

  const s2Idx = frames.findIndex((f) => f.story === 2);
  if (s2Idx > 0) {
    const dx = xAt(s2Idx);
    ctx.fillStyle = "rgba(16, 185, 129, 0.08)";
    ctx.fillRect(dx, pad.t, pad.l + pw - dx, ph);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
    ctx.lineWidth = 1.1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(dx, pad.t); ctx.lineTo(dx, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#10b981";
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.fillText("S2", dx + 4, pad.t + 12);
  }

  ctx.strokeStyle = "rgba(245, 158, 11, 0.72)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xAt(i), y = yC(comps[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
  ctx.stroke();

  ctx.strokeStyle = "#0ea5e9";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const x = xAt(i), y = yR(rmses[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
  ctx.stroke();

  const cx = xAt(Math.min(n - 1, activeIdx));
  ctx.strokeStyle = T.fg;
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, yR(rmses[Math.min(n - 1, activeIdx)]), 3.8, 0, Math.PI * 2);
  ctx.fillStyle = "#0ea5e9";
  ctx.fill();

  ctx.fillStyle = T.muted;
  ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(maxR.toFixed(2), pad.l - 4, pad.t + 5);
  ctx.fillText("0.00", pad.l - 4, pad.t + ph);
}

// =========================================================================
// TAB 1 CONTROLLER
// =========================================================================
const state = {
  caseIdx: Math.max(0, REPLAY.cases.findIndex((c) => c.id === "damped_wave")),
  frameIdx: 0,
  blend: 1.0,
  playing: true,
  speed: 1.0,
  lastTs: 0,
  holdTimer: 0,
};

function currentCase() { return REPLAY.cases[state.caseIdx] || REPLAY.cases[0]; }

function renderCasePills() {
  const bar = document.getElementById("caseBar");
  bar.innerHTML = "";
  REPLAY.cases.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.className = "pill-btn text-xs font-medium px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition";
    btn.dataset.active = String(idx === state.caseIdx);
    btn.textContent = c.title;
    btn.onclick = () => selectCase(idx);
    bar.appendChild(btn);
  });
}

function renderParetoTable(cs) {
  const tbody = document.getElementById("paretoBody");
  tbody.innerHTML = "";
  (cs.pareto || []).forEach((p, idx) => {
    const tr = document.createElement("tr");
    tr.className = "border-b border-[var(--border)] " + (idx === 0 ? "font-semibold" : "text-[var(--muted-foreground)]");
    tr.innerHTML = `
      <td class="py-1.5 pr-2">${idx === 0 ? "★" : idx + 1}</td>
      <td class="py-1.5 pr-2 break-all">${escHtml(p.symbolic)}</td>
      <td class="py-1.5 px-1.5 text-right">${Number(p.complexity).toFixed(1)}</td>
      <td class="py-1.5 pl-1.5 text-right">${Number(p.dot_rmse).toFixed(4)}</td>
    `;
    tbody.appendChild(tr);
  });
  if (cs.m && cs.m.length === 3) {
    document.getElementById("benchSummary").textContent =
      `hidRMSE: Had ${cs.m[0].toFixed(4)} vs Cub ${cs.m[1].toFixed(4)} · PCHIP ${cs.m[2].toFixed(4)}`;
  }
}

function updateTab1UI() {
  const cs = currentCase();
  const frames = cs.frames || [];
  const idx = Math.max(0, Math.min(frames.length - 1, state.frameIdx));
  const frB = frames[idx];
  const frA = frames[Math.max(0, idx - 1)];

  const slider = document.getElementById("genSlider");
  slider.max = String(Math.max(0, frames.length - 1));
  slider.value = String(idx);
  document.getElementById("genLabel").textContent = `Gen ${frB.gen} / ${frames[frames.length - 1].gen}`;

  const sb = document.getElementById("storyBadge");
  if (frB.story === 1) {
    sb.textContent = `STORY 1 · DOT P${frB.k} / P${cs.tau.length - 1}`;
    sb.className = "text-xs font-mono font-semibold px-2 py-0.5 rounded border story1-badge";
  } else {
    sb.textContent = frB.ev === "done" ? "STORY 2 · CONVERGED" : "STORY 2 · WHOLE-CURVE POLISH";
    sb.className = "text-xs font-mono font-semibold px-2 py-0.5 rounded border story2-badge";
  }

  document.getElementById("caseTitle").textContent = cs.title;
  document.getElementById("liveCaption").textContent = frB.note;
  document.getElementById("liveMetricsBadge").textContent = `RMSE ${frB.rmse.toFixed(4)} · Comp ${frB.comp.toFixed(1)}`;
  document.getElementById("odeSymbolic").textContent = frB.sym;
  document.getElementById("odeConcrete").textContent = `Dimensionless shape: ${frB.con}`;
  document.getElementById("odeMeta").textContent = `Order ${frB.ord} · Switches ${frB.sw}`;
  document.getElementById("astBadge").textContent = `Complexity ${frB.comp.toFixed(1)}`;
  document.getElementById("sparkBadge").textContent = `S1: ${cs.s1}g · S2: ${cs.s2}g`;

  drawMorphCanvas(document.getElementById("mainCanvas"), {
    tau: cs.tau,
    yn: cs.yn,
    frameA: frA,
    frameB: frB,
    blend: state.blend,
    showVeil: document.getElementById("chkVeil").checked,
    showOvershoot: document.getElementById("chkOvershoot").checked,
    showCubic: document.getElementById("chkCubic").checked,
    cubicGrid: REPLAY.grid,
    cubicY: cs.cubic,
  });

  drawAstCanvas(document.getElementById("astCanvas"), frB.trees, frB.sw_taus);
  drawSparkline(document.getElementById("sparkCanvas"), frames, idx);
}

function selectCase(idx) {
  state.caseIdx = idx;
  state.frameIdx = 0;
  state.blend = 1.0;
  state.holdTimer = 0;
  state.playing = true;
  document.getElementById("playBtn").textContent = "Pause";
  renderCasePills();
  renderParetoTable(currentCase());
  updateTab1UI();
}

function animLoop(ts) {
  if (!state.lastTs) state.lastTs = ts;
  const dt = Math.min(0.08, (ts - state.lastTs) / 1000);
  state.lastTs = ts;
  const panelActive = !document.getElementById("panel-evolve").classList.contains("hidden");
  if (panelActive && state.playing) {
    const frames = currentCase().frames || [];
    if (frames.length > 1) {
      if (state.blend < 1.0) {
        state.blend = Math.min(1.0, state.blend + dt / (0.55 / state.speed));
        updateTab1UI();
      } else {
        const isLast = state.frameIdx >= frames.length - 1;
        const holdDur = (isLast ? 2.6 : (frames[state.frameIdx].ev === "overshoot" ? 0.55 : 0.25)) / state.speed;
        state.holdTimer += dt;
        if (state.holdTimer >= holdDur) {
          state.holdTimer = 0;
          if (isLast) { state.frameIdx = 0; state.blend = 1.0; }
          else { state.frameIdx += 1; state.blend = 0.0; }
          updateTab1UI();
        }
      }
    }
  }
  requestAnimationFrame(animLoop);
}

// =========================================================================
// TAB 2: INTERACTIVE PURE-JS TWO-STORY SYMBOLIC ODE SANDBOX
// =========================================================================
const SB_PRESETS = {
  "exp(-3t)": [[0, 1.0], [0.083, 0.638], [0.194, 0.350], [0.361, 0.142], [0.611, 0.037], [1.0, 0.0045]],
  "Zero Cliff": [[0, 1.0], [0.333, 0.0], [0.667, 0.0], [1.0, 0.0]],
  "PK Peak": [[0, 0.0], [0.028, 0.52], [0.068, 0.96], [0.13, 0.90], [0.24, 0.56], [0.42, 0.27], [0.70, 0.08], [1.0, 0.02]],
  "Damped Wave": [[0, 1.0], [0.05, 0.72], [0.11, 0.26], [0.18, 0.02], [0.27, 0.24], [0.38, 0.68], [0.50, 0.45], [0.62, 0.23], [0.78, 0.52], [0.90, 0.46], [1.0, 0.34]],
  "C0 Switch": [[0, 0.0], [0.04, 0.55], [0.10, 0.85], [0.18, 0.94], [0.25, 0.98], [0.30, 0.52], [0.42, 0.22], [0.65, 0.07], [1.0, 0.01]],
  "Logistic": [[0, 0.04], [0.15, 0.09], [0.30, 0.23], [0.45, 0.48], [0.60, 0.76], [0.75, 0.92], [0.90, 0.98], [1.0, 0.99]],
};

function jsEvalPrefix(org, taus, yn, compW, headW) {
  const traj = jsIntegrate(org, taus[0], yn[0], taus[taus.length - 1]);
  if (!traj) return { loss: 1e6, rmse: 1e3, headErr: 1e3, maxErr: 1e3, traj: null };
  let sq = 0, maxE = 0, headE = 0;
  for (let i = 0; i < taus.length; i++) {
    const e = Math.abs(interpArray(traj.ts, traj.ys, taus[i]) - yn[i]);
    sq += e * e;
    if (e > maxE) maxE = e;
    headE = e;
  }
  const rmse = Math.sqrt(sq / taus.length);
  const floorPen = traj.yMin < -1e-4 ? (6 * traj.floorL2 + 3.5 * Math.max(0, -traj.yMin)) : 0;
  const loss = rmse + headW * headE + 0.25 * maxE + floorPen + compW * jsOrgComp(org);
  return { loss, rmse, headErr: headE, maxErr: maxE, traj };
}

function jsBend(org, taus, yn, compW, headW, nSteps = 12, stepScale = 1.0) {
  const cand = jsCloneOrg(org);
  const refs = [];
  for (const r of cand.regimes) {
    for (const c of jsCollectConsts(r.tree, [])) refs.push({ get: () => c.val, set: (v) => { c.val = v; } });
    if (r.order === 2) refs.push({ get: () => r.v0, set: (v) => { r.v0 = v; } });
  }
  let best = jsEvalPrefix(cand, taus, yn, compW, headW);
  let sigma = stepScale;
  for (let s = 0; s < nSteps; s++) {
    let imp = false;
    for (const ref of refs) {
      const orig = ref.get();
      const delta = sigma * Math.max(0.3, Math.abs(orig) * 0.4);
      for (const sgn of [1, -1]) {
        ref.set(Math.max(-420, Math.min(420, orig + sgn * delta)));
        const m = jsEvalPrefix(cand, taus, yn, compW, headW);
        if (m.loss + 1e-6 < best.loss) { best = m; imp = true; break; }
        ref.set(orig);
      }
    }
    sigma = imp ? Math.min(12.0, sigma * 1.32) : sigma * 0.56;
    if (sigma < 0.01) break;
  }
  return { org: cand, m: best };
}

function jsMutateCandidates(org, taus, yn, k, allowSwitch) {
  const out = [];
  const rIdx = org.regimes.length - 1;
  const cur = org.regimes[rIdx];
  const initSl = (yn[1] - yn[0]) / Math.max(taus[1] - taus[0], 1e-3);
  const yMid = yn.reduce((a, b) => a + b, 0) / yn.length;
  const terms = [
    { op: "var", var: "y" },
    { op: "pow", l: { op: "var", var: "y" }, r: { op: "const", val: 2 } },
    { op: "/", l: { op: "var", var: "y" }, r: { op: "+", l: { op: "const", val: 0.2 }, r: { op: "var", var: "y" } } },
    { op: "var", var: "t" },
    { op: "exp", l: { op: "*", l: { op: "const", val: -2.0 }, r: { op: "var", var: "t" } } },
  ];
  if (jsTreeSize(cur.tree) <= 8) {
    for (const tm of terms) {
      const c = jsCloneOrg(org);
      c.regimes[rIdx].tree = { op: "+", l: c.regimes[rIdx].tree, r: { op: "*", l: { op: "const", val: -0.5 }, r: jsClone(tm) } };
      out.push({ org: c, ev: "mutate" });
    }
    const cExp = jsCloneOrg(org);
    cExp.regimes[rIdx].tree = { op: "*", l: { op: "const", val: -3.0 }, r: { op: "var", var: "y" } };
    out.push({ org: cExp, ev: "mutate" });
    const cPow = jsCloneOrg(org);
    cPow.regimes[rIdx].tree = { op: "*", l: { op: "const", val: -4.0 }, r: { op: "pow", l: { op: "var", var: "y" }, r: { op: "const", val: 2.0 } } };
    out.push({ org: cPow, ev: "mutate" });
    const cMM = jsCloneOrg(org);
    cMM.regimes[rIdx].tree = {
      op: "/",
      l: { op: "*", l: { op: "const", val: -5.0 }, r: { op: "var", var: "y" } },
      r: { op: "+", l: { op: "const", val: 0.15 }, r: { op: "var", var: "y" } },
    };
    out.push({ org: cMM, ev: "mutate" });
  }
  if (taus.length >= 3) {
    for (const wSq of [16, 85, 225]) {
      const c2a = jsCloneOrg(org);
      c2a.regimes[rIdx] = {
        order: 2, v0: Math.max(-90, Math.min(90, initSl)),
        tree: { op: "+", l: { op: "+", l: { op: "*", l: { op: "const", val: -3.5 }, r: { op: "var", var: "dy" } }, r: { op: "*", l: { op: "const", val: -wSq }, r: { op: "var", var: "y" } } }, r: { op: "const", val: wSq * yMid } },
      };
      out.push({ org: c2a, ev: "mutate" });
      const c2b = jsCloneOrg(org);
      c2b.regimes[rIdx] = {
        order: 2, v0: Math.max(-90, Math.min(90, initSl)),
        tree: { op: "+", l: { op: "*", l: { op: "const", val: -18.0 }, r: { op: "var", var: "dy" } }, r: { op: "*", l: { op: "const", val: -wSq }, r: { op: "var", var: "y" } } },
      };
      out.push({ org: c2b, ev: "mutate" });
    }
  }
  if (allowSwitch && org.switch_taus.length === 0 && k >= 2) {
    const sw = jsCloneOrg(org);
    const segSl = Math.max(-100, Math.min(100, (yn[k + 1] - yn[k]) / Math.max(taus[k + 1] - taus[k], 1e-3)));
    sw.switch_taus.push(taus[k]);
    sw.regimes.push({ order: 1, tree: { op: "*", l: { op: "const", val: segSl }, r: { op: "var", var: "y" } }, v0: 0 });
    out.push({ org: sw, ev: "switch" });
  }
  return out;
}

const sbState = {
  dots: SB_PRESETS["PK Peak"].map((p) => [p[0], p[1]]),
  running: false, timer: null, framePrev: null, frameCur: null,
};

function sbDraw() {
  const sorted = [...sbState.dots].sort((a, b) => a[0] - b[0]);
  drawMorphCanvas(document.getElementById("sbCanvas"), {
    tau: sorted.map((p) => p[0]), yn: sorted.map((p) => p[1]),
    frameA: sbState.framePrev, frameB: sbState.frameCur, blend: 1.0,
    showVeil: sbState.frameCur ? sbState.frameCur.story === 1 : false,
    showOvershoot: true, showCubic: false, interactiveHint: true,
  });
  if (sbState.frameCur) drawAstCanvas(document.getElementById("sbAstCanvas"), sbState.frameCur.trees, sbState.frameCur.sw_taus);
  else { const { ctx, w, h } = setupHiDPI(document.getElementById("sbAstCanvas")); ctx.fillStyle = getTheme().bg; ctx.fillRect(0, 0, w, h); }
}

function sbStop() { sbState.running = false; if (sbState.timer) { clearTimeout(sbState.timer); sbState.timer = null; } }

function sbStartEvolution() {
  sbStop();
  if (sbState.dots.length < 3) { document.getElementById("sbLog").textContent = "Please place at least 3 dots first."; return; }
  const sorted = [...sbState.dots].sort((a, b) => a[0] - b[0]);
  const tMin = sorted[0][0], tMax = sorted[sorted.length - 1][0];
  const yMax = Math.max(1e-4, ...sorted.map((p) => p[1]));
  const tau = sorted.map((p) => (p[0] - tMin) / Math.max(1e-4, tMax - tMin));
  const yn = sorted.map((p) => Math.max(0, p[1] / yMax));
  sbState.dots = tau.map((t, i) => [t, yn[i]]);

  let living = { regimes: [{ order: 1, tree: { op: "const", val: 0.0 }, v0: 0 }], switch_taus: [] };
  let gen = 0, stepK = 0, s2Step = 0;
  const archive = new Map();

  function recordArchive(org, m) {
    if (!m.traj) return;
    const sym = jsOrgStr(org, true);
    const prev = archive.get(sym);
    if (!prev || m.loss < prev.loss) archive.set(sym, { sym, comp: jsOrgComp(org), rmse: m.rmse, loss: m.loss });
  }

  function pushSbFrame(story, k, ev, note, org, m, overshootTraj) {
    sbState.framePrev = sbState.frameCur;
    sbState.frameCur = {
      gen, story, k, ev, note,
      ts: m.traj ? m.traj.ts : [], ys: m.traj ? m.traj.ys : [],
      ots: overshootTraj ? overshootTraj.ts : [], oys: overshootTraj ? overshootTraj.ys : [],
      sw_taus: [...org.switch_taus], trees: org.regimes,
    };
    const badge = document.getElementById("sbStoryBadge");
    badge.textContent = story === 1 ? `STORY 1 · DOT P${k}/${tau.length - 1} · GEN ${gen}` : `STORY 2 · POLISH · GEN ${gen}`;
    badge.className = "text-xs font-mono font-semibold px-2 py-0.5 rounded border " + (story === 1 ? "story1-badge" : "story2-badge");
    document.getElementById("sbStats").textContent = `RMSE ${m.rmse.toFixed(4)} · Comp ${jsOrgComp(org).toFixed(1)}`;
    document.getElementById("sbOdeSym").textContent = jsOrgStr(org, true);
    document.getElementById("sbOdeCon").textContent = `Dimensionless: ${jsOrgStr(org, false)}`;
    document.getElementById("sbAstMeta").textContent = `Complexity ${jsOrgComp(org).toFixed(1)}`;
    document.getElementById("sbLog").textContent = note;
    const ranked = [...archive.values()].sort((a, b) => a.loss - b.loss).slice(0, 5);
    document.getElementById("sbParetoBody").innerHTML = ranked.map((p, idx) => `
      <tr class="border-b border-[var(--border)] ${idx === 0 ? "font-semibold" : "text-[var(--muted-foreground)]"}">
        <td class="py-1 pr-2">${idx === 0 ? "★" : idx + 1}</td>
        <td class="py-1 pr-2 break-all">${escHtml(p.sym)}</td>
        <td class="py-1 px-1.5 text-right">${p.comp.toFixed(1)}</td>
        <td class="py-1 pl-1.5 text-right">${p.rmse.toFixed(4)}</td>
      </tr>
    `).join("");
    sbDraw();
  }

  sbState.running = true;
  function tick() {
    if (!sbState.running) return;
    if (stepK === 0) {
      const m0 = jsEvalPrefix(living, tau.slice(0, 2), yn.slice(0, 2), 0.003, 0.8);
      pushSbFrame(1, 1, "big_bang", "Big Bang at P0: y'=0 senses T0 -> P1.", living, m0, null);
      const b1 = jsBend(living, tau.slice(0, 2), yn.slice(0, 2), 0.003, 0.8, 16, 1.5);
      living = b1.org; gen += 1; stepK = 1;
      sbState.timer = setTimeout(() => {
        pushSbFrame(1, 1, "bend", "By induction, y' = k1 aligns directly onto 1D vector T0!", living, b1.m, null);
        sbState.timer = setTimeout(tick, 420);
      }, 360);
      return;
    }
    if (stepK < tau.length - 1) {
      const targetIdx = stepK + 1;
      const tSub = tau.slice(0, targetIdx + 1), ySub = yn.slice(0, targetIdx + 1);
      const mRoll = jsEvalPrefix(living, tSub, ySub, 0.003, 0.5);
      if (mRoll.traj && mRoll.headErr <= 0.028 && mRoll.maxErr <= 0.042) {
        gen += 1;
        pushSbFrame(1, targetIdx, "glide_hit", `Inertia glides straight through P${targetIdx}!`, living, mRoll, null);
        stepK += 1;
        sbState.timer = setTimeout(tick, 320);
        return;
      }
      gen += 1;
      pushSbFrame(1, targetIdx, "overshoot", `P${targetIdx} revealed: overshoots by ${mRoll.headErr.toFixed(3)} -> bending entire past!`, living, mRoll, mRoll.traj);
      let best = jsBend(living, tSub, ySub, 0.003, 0.5, 14, 0.9);
      if (best.m.headErr > 0.028 || best.m.maxErr > 0.045) {
        for (const item of jsMutateCandidates(best.org, tSub, ySub, stepK, best.m.maxErr > 0.065)) {
          const res = jsBend(item.org, tSub, ySub, 0.003, 0.5, 12, 0.9);
          if (res.m.loss + 1e-4 < best.m.loss) best = res;
        }
      }
      living = best.org; gen += 1; stepK += 1;
      sbState.timer = setTimeout(() => {
        pushSbFrame(1, targetIdx, "bend", `Bent living symbolic ODE across [P0..P${targetIdx}] -> RMSE ${best.m.rmse.toFixed(4)}`, living, best.m, mRoll.traj);
        sbState.timer = setTimeout(tick, 380);
      }, 360);
      return;
    }
    if (s2Step < 6) {
      const mFull = jsEvalPrefix(living, tau, yn, 0.0045, 0.15);
      recordArchive(living, mFull);
      let best = jsBend(living, tau, yn, 0.0045, 0.15, 18, 0.5);
      recordArchive(best.org, best.m);
      if (s2Step < 3) {
        for (const item of jsMutateCandidates(best.org, tau, yn, Math.floor(tau.length / 2), best.m.rmse > 0.05)) {
          const res = jsBend(item.org, tau, yn, 0.0045, 0.15, 14, 0.7);
          recordArchive(res.org, res.m);
          if (res.m.loss + 1e-4 < best.m.loss) best = res;
        }
      }
      living = best.org; gen += 1; s2Step += 1;
      pushSbFrame(2, tau.length - 1, s2Step === 6 ? "done" : "polish",
        s2Step === 6 ? `Converged! Final pure symbolic ODE: ${jsOrgStr(living, true)}` : `Story 2 whole-curve symbolic polish (${s2Step}/6) -> RMSE ${best.m.rmse.toFixed(4)}`,
        living, best.m, null);
      sbState.timer = setTimeout(tick, 420);
      return;
    }
    sbState.running = false;
  }
  tick();
}

function initSandbox() {
  const bar = document.getElementById("sbPresets");
  bar.innerHTML = "";
  Object.entries(SB_PRESETS).forEach(([name, pts]) => {
    const b = document.createElement("button");
    b.className = "px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] cursor-pointer hover:border-[var(--primary)]";
    b.textContent = name;
    b.onclick = () => { sbStop(); sbState.dots = pts.map((p) => [p[0], p[1]]); sbState.framePrev = null; sbState.frameCur = null; sbStartEvolution(); };
    bar.appendChild(b);
  });
  const canvas = document.getElementById("sbCanvas");
  canvas.addEventListener("pointerdown", (ev) => {
    sbStop();
    const rect = canvas.getBoundingClientRect();
    const pad = { l: 44, r: 16, t: 18, b: 30 };
    const t = Math.max(0, Math.min(1, (ev.clientX - rect.left - pad.l) / (rect.width - pad.l - pad.r)));
    const y = Math.max(0, Math.min(1.05, 1.16 - ((ev.clientY - rect.top - pad.t) / (rect.height - pad.t - pad.b)) * 1.30));
    sbState.dots.push([t, y]); sbState.framePrev = null; sbState.frameCur = null; sbDraw();
  });
  document.getElementById("sbEvolveBtn").onclick = sbStartEvolution;
  document.getElementById("sbStopBtn").onclick = sbStop;
  document.getElementById("sbClearBtn").onclick = () => {
    sbStop(); sbState.dots = []; sbState.framePrev = null; sbState.frameCur = null;
    document.getElementById("sbOdeSym").textContent = "Drop at least 3 dots and click Evolve Live.";
    document.getElementById("sbOdeCon").textContent = ""; document.getElementById("sbParetoBody").innerHTML = "";
    sbDraw();
  };
}

// WIRING CONTROLS
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.onclick = () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => { b.dataset.active = String(b === btn); });
    document.getElementById("panel-evolve").classList.toggle("hidden", target !== "evolve");
    document.getElementById("panel-sandbox").classList.toggle("hidden", target !== "sandbox");
    if (target === "evolve") updateTab1UI(); else sbDraw();
  };
});
document.getElementById("playBtn").onclick = () => {
  state.playing = !state.playing;
  document.getElementById("playBtn").textContent = state.playing ? "Pause" : "Play";
};
document.getElementById("restartBtn").onclick = () => {
  state.frameIdx = 0; state.blend = 1.0; state.holdTimer = 0; state.playing = true;
  document.getElementById("playBtn").textContent = "Pause"; updateTab1UI();
};
document.getElementById("prevGenBtn").onclick = () => {
  state.playing = false; document.getElementById("playBtn").textContent = "Play";
  state.frameIdx = Math.max(0, state.frameIdx - 1); state.blend = 1.0; updateTab1UI();
};
document.getElementById("nextGenBtn").onclick = () => {
  state.playing = false; document.getElementById("playBtn").textContent = "Play";
  state.frameIdx = Math.min(currentCase().frames.length - 1, state.frameIdx + 1); state.blend = 1.0; updateTab1UI();
};
document.getElementById("genSlider").oninput = (ev) => {
  state.playing = false; document.getElementById("playBtn").textContent = "Play";
  state.frameIdx = Number(ev.target.value); state.blend = 1.0; updateTab1UI();
};
document.getElementById("speedSel").onchange = (ev) => { state.speed = Number(ev.target.value); };
["chkVeil", "chkOvershoot", "chkCubic"].forEach((id) => { document.getElementById(id).onchange = () => updateTab1UI(); });
window.addEventListener("resize", () => { updateTab1UI(); sbDraw(); });
window.addEventListener("themechange", () => { updateTab1UI(); sbDraw(); });

initSandbox();
selectCase(state.caseIdx);
requestAnimationFrame(animLoop);
</script>
</body>
</html>
"""


def _pack_ast_node(nd: dict[str, Any]) -> Any:
    if nd["op"] == "const":
        return round(float(nd["val"]), 4)
    if nd["op"] == "var":
        return nd["var"]
    if nd.get("r") is None:
        return [nd["op"], _pack_ast_node(nd["l"])]
    return [nd["op"], _pack_ast_node(nd["l"]), _pack_ast_node(nd["r"])]


def pack_replay_compact(replay: dict[str, Any]) -> dict[str, Any]:
    """Pack full ``morph_replay.json`` into compact live-integrating AST S-expressions."""
    compact_cases: list[dict[str, Any]] = []
    for c in replay["cases"]:
        kept: list[list[Any]] = []
        prev_k = -1
        prev_sym: str | None = None
        frames = c["frames"]
        for idx, fr in enumerate(frames):
            is_edge = idx == 0 or idx == len(frames) - 1
            is_story_flip = idx > 0 and fr["story"] != frames[idx - 1]["story"]
            is_dot_ev = fr["k"] != prev_k or fr["ev"] in (
                "big_bang",
                "overshoot",
                "glide_hit",
                "switch",
                "prune",
                "done",
            )
            is_sym_chg = fr["sym"] != prev_sym
            is_last_of_k = idx + 1 < len(frames) and frames[idx + 1]["k"] != fr["k"]
            if is_edge or is_story_flip or is_dot_ev or is_sym_chg or is_last_of_k:
                regs_packed = [
                    [r["order"], round(float(r.get("v0", 0.0)), 4), _pack_ast_node(r["tree"])]
                    for r in fr["trees"]
                ]
                kept.append(
                    [
                        fr["gen"],
                        fr["story"],
                        fr["k"],
                        fr["ev"],
                        round(float(fr["comp"]), 1),
                        round(float(fr["rmse"]), 4),
                        fr.get("sw_taus", []),
                        regs_packed,
                    ]
                )
                prev_k = fr["k"]
                prev_sym = fr["sym"]

        met = c.get("metrics", {})
        m_triple = (
            [
                round(float(met["hadron"]["hidden_rmse"]), 4),
                round(float(met["cubic"]["hidden_rmse"]), 4),
                round(float(met["pchip"]["hidden_rmse"]), 4),
            ]
            if "hadron" in met and "cubic" in met and "pchip" in met
            else []
        )
        cub_arr = c.get("baselines", {}).get("cubic", [])
        compact_cases.append(
            {
                "id": c["id"],
                "title": c["title"],
                "tau": [round(float(x), 4) for x in c["tau"]],
                "yn": [round(float(x), 4) for x in c["yn"]],
                "cubic": [round(float(x), 3) for x in cub_arr[::2]],
                "m": m_triple,
                "s1": c.get("story1_gens", 0),
                "s2": c.get("story2_gens", 0),
                "pareto": [
                    [p["symbolic"], round(float(p["complexity"]), 1), round(float(p["dot_rmse"]), 4)]
                    for p in c.get("pareto", [])[:5]
                ],
                "frames": kept,
            }
        )
    return {
        "grid": [round(float(x), 3) for x in replay.get("grid", [])[::2]],
        "cases": compact_cases,
    }


def build_evolution_studio_html(replay: dict[str, Any]) -> str:
    """Build standalone HTML5 Hadron Two-Story Symbolic ODE Evolution Studio."""
    compact = pack_replay_compact(replay)
    payload = json.dumps(compact, separators=(",", ":")).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__REPLAY_JSON__", payload)


def render_evolution_studio(replay_path: Path, out_html: Path) -> Path:
    """Read ``morph_replay.json`` and write standalone Evolution Studio HTML."""
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    html = build_evolution_studio_html(data)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
