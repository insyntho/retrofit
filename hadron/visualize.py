"""Hadron Evolution Studio: Self-Contained Interactive HTML5 Canvas Visualizer.

Generates a single standalone HTML file with three interactive modes:
1. Evolution Timelapse (Gen 0 -> Gen N): simultaneous glowing swarm of organisms,
   y=0 floor crash markers, live growing NEAT brain wiring diagram (Head + IK),
   fitness/complexity history, and honest Cubic / PCHIP / Helium baseline toggles.
2. Causal FK/IK Growth Replay: slow-motion dot-by-dot playback showing strict
   causality (unseen future veil), head sprouting, elastic Bezier handle flex,
   backward IK torque ripples down the tail, and C0 hinge-break isolation.
3. Live Interactive Sandbox: exact JavaScript port of the evolved NEAT ecosystem
   + causal FK/IK spine so you can click to drop dots and watch it grow live!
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
<title>Hadron Evolution Studio</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  canvas { display: block; touch-action: none; }
  .tab-btn[data-active="true"] {
    background: var(--primary, #38bdf8);
    color: var(--primary-foreground, #090d16);
    border-color: transparent;
  }
  .pill-btn[data-active="true"] {
    border-color: var(--primary, #38bdf8);
    color: var(--foreground, #f1f5f9);
    background: color-mix(in srgb, var(--primary, #38bdf8) 18%, transparent);
  }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 sm:p-4">
<div class="max-w-7xl mx-auto space-y-3 min-w-0">

  <!-- Header & Mode Tabs -->
  <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div class="min-w-0">
      <div class="flex items-center gap-2 flex-wrap">
        <h1 class="text-base sm:text-lg font-semibold tracking-tight">Hadron Evolution Studio</h1>
        <span id="metaBadge" class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)]">NEAT Causal FK/IK</span>
      </div>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
        Strict causal head-growth + backward IK tail bending + NEAT structural brain growth + slime-mold ecosystem
      </p>
    </div>
    <div class="flex items-center gap-1.5 flex-wrap">
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="evolve" data-active="true">1. Evolution Timelapse</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="growth" data-active="false">2. Causal FK/IK Growth</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="sandbox" data-active="false">3. Live Dot Sandbox</button>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- TAB 1: EVOLUTION TIMELAPSE                                         -->
  <!-- ================================================================== -->
  <section id="panel-evolve" class="space-y-3">
    <!-- Case selector pills -->
    <div id="evolveCaseBar" class="flex items-center gap-1.5 overflow-x-auto pb-1"></div>

    <!-- Playback controls -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <button id="evPlayBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Play</button>
      <button id="evStepBack" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer">&lt;</button>
      <button id="evStepFwd" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer">&gt;</button>
      <label class="flex items-center gap-2 flex-1 min-w-[160px]">
        <span class="font-mono whitespace-nowrap" id="evGenLabel">Gen 0</span>
        <input id="evSlider" type="range" min="0" max="1" value="0" class="w-full accent-[var(--primary)]" />
      </label>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">Speed</span>
        <select id="evSpeed" class="bg-[var(--background)] border border-[var(--border)] rounded px-1.5 py-1 text-xs">
          <option value="1100">0.5x</option>
          <option value="550" selected>1x</option>
          <option value="220">2.5x</option>
        </select>
      </label>
      <div class="flex items-center gap-2.5 flex-wrap">
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkSwarm" type="checkbox" checked class="accent-[var(--primary)]" />Swarm</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkValley" type="checkbox" checked class="accent-[var(--primary)]" />Valley</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkCubic" type="checkbox" checked class="accent-[var(--primary)]" />Cubic</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkPchip" type="checkbox" class="accent-[var(--primary)]" />PCHIP</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkHelium" type="checkbox" class="accent-[var(--primary)]" />Helium</label>
      </div>
    </div>

    <!-- Main grid: Curve canvas + NEAT Brain & Telemetry -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div>
            <div id="evCaseTitle" class="text-sm font-semibold"></div>
            <div id="evCaseSub" class="text-xs text-[var(--muted-foreground)]"></div>
          </div>
          <div id="evCrashStat" class="text-xs font-mono"></div>
        </div>
        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="evCanvas" class="w-full" style="height:360px"></canvas>
        </div>
        <!-- Honest Gauntlet Scoreboard for selected case -->
        <div id="evScoreboard" class="overflow-x-auto text-xs font-mono pt-1"></div>
      </div>

      <div class="lg:col-span-5 flex flex-col gap-3 min-w-0">
        <!-- Growing NEAT Brain Canvas -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Champion NEAT Brain (Growing Topology)</span>
            <span id="brainStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="brainCanvas" class="w-full" style="height:230px"></canvas>
          </div>
          <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)]">
            <span>Left: Head Steering Cortex</span>
            <span>Right: Tail IK Reflex</span>
          </div>
        </div>

        <!-- Fitness & Complexity Sparkline -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Evolution Progress (Fitness &amp; Hidden Neurons)</span>
            <span id="histStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="histCanvas" class="w-full" style="height:145px"></canvas>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- TAB 2: CAUSAL FK/IK GROWTH REPLAY                                  -->
  <!-- ================================================================== -->
  <section id="panel-growth" class="hidden space-y-3">
    <div id="growthCaseBar" class="flex items-center gap-1.5 overflow-x-auto pb-1"></div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <button id="grPlayBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Play Growth</button>
      <button id="grResetBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Reset to Dot 0</button>
      <label class="flex items-center gap-2 flex-1 min-w-[160px]">
        <span class="font-mono whitespace-nowrap" id="grStepLabel">Dot 1 / 1</span>
        <input id="grSlider" type="range" min="0" max="100" value="0" class="w-full accent-[var(--primary)]" />
      </label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkHandles" type="checkbox" checked class="accent-[var(--primary)]" />Bezier Handles</label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkVeil" type="checkbox" checked class="accent-[var(--primary)]" />Future Veil</label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkGrBase" type="checkbox" class="accent-[var(--primary)]" />Show Baselines</label>
    </div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between flex-wrap gap-2">
        <div>
          <div id="grTitle" class="text-sm font-semibold"></div>
          <div id="grExplain" class="text-xs text-[var(--muted-foreground)]"></div>
        </div>
        <div id="grIkReadout" class="text-xs font-mono"></div>
      </div>
      <div class="w-full overflow-hidden rounded border border-[var(--border)]">
        <canvas id="grCanvas" class="w-full" style="height:410px"></canvas>
      </div>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- TAB 3: LIVE INTERACTIVE SANDBOX                                    -->
  <!-- ================================================================== -->
  <section id="panel-sandbox" class="hidden space-y-3">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
      <div class="flex items-center gap-1.5 flex-wrap">
        <span class="text-[var(--muted-foreground)] mr-1">Presets:</span>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="pk">PK Peak</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="cliff">Zero Cliff</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="switch">C0 Switch</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="noisy">Noisy Line</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="wave">Wave</button>
      </div>
      <div class="flex items-center gap-2 flex-wrap">
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkSbSpecies" type="checkbox" checked class="accent-[var(--primary)]" />All Species</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkSbValley" type="checkbox" checked class="accent-[var(--primary)]" />Valley</label>
        <button id="sbUndoBtn" class="px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer">Undo Dot</button>
        <button id="sbClearBtn" class="px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer">Clear</button>
      </div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between flex-wrap gap-2 text-xs">
        <span class="font-semibold">Click anywhere inside [0, 1] x [0, 1] to add dots — watch the evolved NEAT ecosystem grow &amp; bend its tail live!</span>
        <span id="sbStats" class="font-mono text-[var(--muted-foreground)]"></span>
      </div>
      <div class="w-full overflow-hidden rounded border border-[var(--border)]">
        <canvas id="sbCanvas" class="w-full cursor-crosshair" style="height:420px"></canvas>
      </div>
    </div>
  </section>

</div>

<script>
const DATA = __HADRON_REPLAY_JSON__;

// =========================================================================
// Theme-aware color palette (syncs live with light/dark themechange)
// =========================================================================
function getPalette() {
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue('--background').trim() || '#0b101b';
  const card = cs.getPropertyValue('--card').trim() || '#111827';
  const fg = cs.getPropertyValue('--foreground').trim() || '#f1f5f9';
  const muted = cs.getPropertyValue('--muted-foreground').trim() || '#94a3b8';
  const border = cs.getPropertyValue('--border').trim() || '#1e293b';
  const isLight = document.documentElement.classList.contains('light');
  return {
    bg, card, fg, muted, border, isLight,
    canvasBg: isLight ? '#f8fafc' : '#090e1a',
    gridLine: isLight ? 'rgba(15,23,42,0.09)' : 'rgba(148,163,184,0.12)',
    floorBg: isLight ? 'rgba(239,68,68,0.09)' : 'rgba(239,68,68,0.12)',
    floorLine: '#ef4444',
    hadron: isLight ? '#0284c7' : '#38bdf8',
    valleyFill: isLight ? 'rgba(2,132,199,0.16)' : 'rgba(56,189,248,0.18)',
    valleyEdge: isLight ? 'rgba(2,132,199,0.45)' : 'rgba(56,189,248,0.45)',
    champ: isLight ? '#d97706' : '#fbbf24',
    cubic: '#f43f5e',
    pchip: '#a855f7',
    helium: '#10b981',
    truth: isLight ? 'rgba(15,23,42,0.45)' : 'rgba(226,232,240,0.45)',
    hinge: '#f97316',
    ikPulse: '#22d3ee',
    swarmColors: ['#38bdf8','#34d399','#a78bfa','#f472b6','#fbbf24','#60a5fa','#2dd4bf','#fb923c'],
  };
}

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.round(rect.width));
  const h = Math.max(120, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// Coordinate projection with visible negative danger zone below y = 0!
function makePlotBox(w, h) {
  const padL = 44, padR = 18, padT = 18, padB = 30;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const yMin = -0.22, yMax = 1.22;
  const toX = (tau) => padL + tau * pw;
  const toY = (val) => padT + (1.0 - (val - yMin) / (yMax - yMin)) * ph;
  const fromXY = (px, py) => ({
    tau: Math.max(0.0, Math.min(1.0, (px - padL) / pw)),
    y: Math.max(0.0, Math.min(1.0, yMin + (1.0 - (py - padT) / ph) * (yMax - yMin))),
  });
  return { padL, padR, padT, padB, pw, ph, yMin, yMax, toX, toY, fromXY };
}

function drawAxesAndFloor(ctx, box, pal) {
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, box.padL + box.pw + box.padR, box.padT + box.ph + box.padB);

  // Red forbidden negative zone (y < 0)
  const y0 = box.toY(0);
  const yBot = box.toY(box.yMin);
  ctx.fillStyle = pal.floorBg;
  ctx.fillRect(box.padL, y0, box.pw, yBot - y0);

  // Subtle grid
  ctx.strokeStyle = pal.gridLine;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const t = i * 0.25;
    const x = box.toX(t);
    ctx.moveTo(x, box.padT); ctx.lineTo(x, yBot);
  }
  for (const yv of [0.25, 0.5, 0.75, 1.0]) {
    const y = box.toY(yv);
    ctx.moveTo(box.padL, y); ctx.lineTo(box.padL + box.pw, y);
  }
  ctx.stroke();

  // Hard y = 0 floor line
  ctx.strokeStyle = pal.floorLine;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(box.padL, y0);
  ctx.lineTo(box.padL + box.pw, y0);
  ctx.stroke();
  ctx.setLineDash([]);

  // Axis labels
  ctx.fillStyle = pal.muted;
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const yv of [0, 0.5, 1.0]) {
    ctx.fillText(yv.toFixed(1), box.padL - 6, box.toY(yv));
  }
  ctx.fillStyle = pal.floorLine;
  ctx.fillText('y<0', box.padL - 6, box.toY(-0.11));

  ctx.fillStyle = pal.muted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const tv of [0, 0.25, 0.5, 0.75, 1.0]) {
    ctx.fillText(tv.toFixed(2), box.toX(tv), yBot + 6);
  }
}

function strokePolyline(ctx, xs, ys, box, color, lw, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.setLineDash(dash);
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    const px = box.toX(xs[i]);
    const py = box.toY(Math.max(box.yMin, Math.min(box.yMax, ys[i])));
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();
}

// =========================================================================
// Exact JS Port of Hadron Spine + NEAT Network (for Growth & Live Sandbox!)
// =========================================================================
const THETA_MAX = Math.PI * 0.5 - 0.004;
const HANDLE_X_CAP = 0.48;
const SOCKET_MAX = 0.12;
const IK_EPS = 1e-3;

function clip(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }

function evalNeatJS(net, inputs) {
  const vals = new Map();
  for (let i = 0; i < net.n_in; i++) vals.set(i, inputs[i]);
  const incoming = new Map();
  for (const nd of net.nodes) incoming.set(nd.id, []);
  for (const c of net.conns) {
    if (c.en && incoming.has(c.out)) incoming.get(c.out).push(c);
  }
  for (const nd of net.nodes) {
    if (nd.kind === 'input') continue;
    let s = nd.bias;
    for (const c of incoming.get(nd.id)) {
      s += (vals.get(c.in) || 0) * c.w;
    }
    vals.set(nd.id, Math.tanh(s));
  }
  const out = [];
  for (let o = 0; o < net.n_out; o++) out.push(vals.get(net.n_in + o) || 0);
  return out;
}

function boneCP(x0, y0, x1, y1, th0, th1, a0, a1) {
  const dx = x1 - x0, dy = y1 - y0;
  const chord = Math.hypot(dx, dy);
  const t0 = clip(th0, -THETA_MAX, THETA_MAX);
  const t1 = clip(th1, -THETA_MAX, THETA_MAX);
  const c0 = Math.cos(t0), s0 = Math.sin(t0);
  const c1 = Math.cos(t1), s1 = Math.sin(t1);
  const r0 = Math.min(a0 * chord, (HANDLE_X_CAP * dx) / Math.max(c0, 1e-6));
  const r1 = Math.min(a1 * chord, (HANDLE_X_CAP * dx) / Math.max(c1, 1e-6));
  return [x0, y0, x0 + r0 * c0, y0 + r0 * s0, x1 - r1 * c1, y1 - r1 * s1, x1, y1];
}

function evalSpineOnGrid(sp, grid, clampNonneg = false) {
  const n = sp.taus.length;
  const out = new Array(grid.length);
  for (let qi = 0; qi < grid.length; qi++) {
    const xq = clip(grid[qi], sp.taus[0], sp.taus[n - 1]);
    let seg = 0;
    while (seg < n - 2 && xq > sp.taus[seg + 1]) seg++;
    const [x0, y0, cx1, cy1, cx2, cy2, x1, y1] = boneCP(
      sp.taus[seg], sp.ys[seg], sp.taus[seg + 1], sp.ys[seg + 1],
      sp.theta_out[seg], sp.theta_in[seg + 1], sp.alpha_out[seg], sp.alpha_in[seg]
    );
    let u = xq <= x0 + 1e-14 ? 0 : (xq >= x1 - 1e-14 ? 1 : clip((xq - x0) / Math.max(x1 - x0, 1e-12), 0, 1));
    let lo = 0, hi = 1;
    for (let it = 0; it < 7; it++) {
      const o = 1 - u;
      const bx = o*o*o*x0 + 3*o*o*u*cx1 + 3*o*u*u*cx2 + u*u*u*x1;
      const err = bx - xq;
      if (Math.abs(err) <= 1e-13) break;
      if (err < 0) lo = u; else hi = u;
      const dbx = 3*o*o*(cx1 - x0) + 6*o*u*(cx2 - cx1) + 3*u*u*(x1 - cx2);
      const un = u - err / Math.max(dbx, 1e-12);
      u = (un > lo && un < hi) ? un : 0.5 * (lo + hi);
    }
    const o = 1 - u;
    let by = o*o*o*y0 + 3*o*o*u*cy1 + 3*o*u*u*cy2 + u*u*u*y1;
    if (clampNonneg && by < 0) by = 0;
    out[qi] = by;
  }
  return out;
}

function growSpineJS(taus, yDots, org) {
  const n = taus.length;
  const ys = yDots.slice();
  const thIn = new Array(n).fill(0);
  const thOut = new Array(n).fill(0);
  const aOut = new Array(n - 1).fill(0.33);
  const aIn = new Array(n - 1).fill(0.33);
  const hinged = new Array(n).fill(false);
  const phis = new Array(n - 1).fill(0);
  const lens = new Array(n - 1).fill(0);
  const dts = new Array(n - 1).fill(0);

  const dt0 = taus[1] - taus[0], dy0 = ys[1] - ys[0];
  const phi0 = Math.atan2(dy0, dt0);
  phis[0] = phi0; lens[0] = Math.hypot(dt0, dy0); dts[0] = dt0;
  thIn[0] = thOut[0] = thIn[1] = thOut[1] = phi0;

  for (let k = 1; k < n - 1; k++) {
    let dtK = taus[k + 1] - taus[k], dyK = ys[k + 1] - ys[k];
    let phiK = Math.atan2(dyK, dtK), lenK = Math.hypot(dtK, dyK);
    phis[k] = phiK; lens[k] = lenK; dts[k] = dtK;

    const phiPrev = phis[k - 1], lenPrev = lens[k - 1], dtPrev = dts[k - 1];
    const fracK = (taus[k] - taus[k - 1]) / Math.max(taus[k + 1] - taus[k - 1], 1e-12);
    const yLinK = ys[k - 1] + fracK * (ys[k + 1] - ys[k - 1]);
    const bridgeErr = clip((yLinK - yDots[k]) * 2.5, -1, 1);

    const dphiTurn = (phiK - thIn[k]) / Math.PI;
    const chordTurn = (phiK - phiPrev) / Math.PI;
    const prevTurn = k >= 2 ? (phiPrev - phis[k - 2]) / Math.PI : 0.0;
    const zigzag = k >= 2 ? Math.tanh(8.0 * chordTurn * prevTurn) : 0.0;
    const tailBend = (thIn[k] - phiPrev) / Math.PI;
    const logLen = clip(Math.log((lenK + 1e-4) / (lenPrev + 1e-4)) / 3.0, -1, 1);
    const logDt = clip(Math.log((dtK + 1e-4) / (dtPrev + 1e-4)) / 3.0, -1, 1);

    const hOut = evalNeatJS(org.head, [
      1.0, dphiTurn, chordTurn, prevTurn, zigzag, bridgeErr, tailBend,
      logLen, logDt, ys[k], ys[k + 1], phiK / (Math.PI * 0.5)
    ]);
    const [oNeck, oArr, oHinge, oTaut, oSock] = hOut;

    if (oSock > 0.20 && yDots[k] > 1e-6) {
      const slack = (oSock - 0.20) / 0.80;
      const dy = clip(0.85 * slack * (yLinK - yDots[k]), -SOCKET_MAX, SOCKET_MAX);
      ys[k] = Math.max(0, yDots[k] + dy);
      phis[k - 1] = Math.atan2(ys[k] - ys[k - 1], taus[k] - taus[k - 1]);
      lens[k - 1] = Math.hypot(taus[k] - taus[k - 1], ys[k] - ys[k - 1]);
      dyK = ys[k + 1] - ys[k]; phiK = Math.atan2(dyK, dtK); lenK = Math.hypot(dtK, dyK);
      phis[k] = phiK; lens[k] = lenK;
    }

    const aNew = clip(0.30 + 0.15 * oTaut, 0.10, 0.46);
    aOut[k] = aIn[k] = aNew;
    const oldThK = thIn[k];
    let torque = 0;

    if (oHinge > 0.40) {
      hinged[k] = true;
      const bh = 0.75 + 0.25 * oNeck;
      thOut[k] = clip(oldThK + bh * (phiK - oldThK), -THETA_MAX, THETA_MAX);
    } else {
      hinged[k] = false;
      const bl = 0.50 + 0.75 * oNeck;
      const thNew = clip(oldThK + bl * (phiK - oldThK), -THETA_MAX, THETA_MAX);
      thIn[k] = thOut[k] = thNew;
      torque = thNew - oldThK;
    }

    const arrGain = 0.55 + 0.75 * oArr;
    const thArr = clip(phiK + arrGain * (phiK - thOut[k]), -THETA_MAX, THETA_MAX);
    thIn[k + 1] = thOut[k + 1] = thArr;

    let j = k - 1;
    while (j >= 0 && Math.abs(torque) > IK_EPS) {
      const phiJ = phis[j];
      const cp = boneCP(taus[j], ys[j], taus[j + 1], ys[j + 1], thOut[j], thIn[j + 1], aOut[j], aIn[j]);
      const bYMin = Math.min(ys[j], ys[j + 1], cp[3], cp[5]);
      const ikOut = evalNeatJS(org.ik, [
        1.0, clip(torque / Math.PI, -1, 1),
        (thOut[j] - phiJ) / Math.PI, (thIn[j + 1] - phiJ) / Math.PI,
        clip(Math.log((lens[j] + 1e-4) / (lens[j + 1] + 1e-4)) / 3.0, -1, 1),
        ys[j], clip(bYMin, -0.5, 1.0), j === 0 ? 1.0 : 0.0
      ]);
      const cJ = 0.45 + 0.60 * ikOut[0];
      const deltaJ = -cJ * torque;
      const aAdj = clip(aOut[j] + 0.06 * ikOut[1], 0.10, 0.46);
      aOut[j] = aIn[j] = aAdj;
      const oldOut = thOut[j];
      const newOut = clip(oldOut + deltaJ, -THETA_MAX, THETA_MAX);
      const act = newOut - oldOut;
      thOut[j] = newOut;
      if (j === 0) { thIn[0] = newOut; break; }
      if (hinged[j] || ikOut[2] > 0.65) { hinged[j] = true; break; }
      thIn[j] = newOut;
      torque = act;
      j--;
    }
  }

  // Lightweight self-energy for live slime-mold pruning
  const grid96 = DATA.grid;
  const rawY = evalSpineOnGrid({ taus, ys, theta_in: thIn, theta_out: thOut, alpha_out: aOut, alpha_in: aIn }, grid96, false);
  let yMin = Infinity, crashSq = 0, infl = 0;
  for (let i = 0; i < rawY.length; i++) {
    if (rawY[i] < yMin) yMin = rawY[i];
    if (rawY[i] < 0) crashSq += rawY[i] * rawY[i] / rawY.length;
  }
  let prevSign = 0;
  for (let i = 1; i < rawY.length - 1; i++) {
    const d2 = rawY[i + 1] - 2 * rawY[i] + rawY[i - 1];
    const s = Math.abs(d2) > 0.002 ? (d2 > 0 ? 1 : -1) : 0;
    if (s !== 0 && prevSign !== 0 && s !== prevSign) infl++;
    if (s !== 0) prevSign = s;
  }
  let sockSq = 0;
  for (let i = 0; i < n; i++) sockSq += (ys[i] - yDots[i]) ** 2 / n;
  const nH = hinged.filter(Boolean).length;
  const energy = (yMin < -1e-4 ? 16 * Math.sqrt(crashSq) + 7.5 * (-yMin) : 0) + 0.03 * infl + 0.065 * nH + 0.45 * Math.sqrt(sockSq);
  return { taus, ys, theta_in: thIn, theta_out: thOut, alpha_out: aOut, alpha_in: aIn, hinged, rawY, energy, yMin };
}

// =========================================================================
// State & Tabs
// =========================================================================
let activeTab = 'evolve';
let evCaseIdx = 0;
let evSnapIdx = 0;
let evTimer = null;

let grCaseIdx = 0;
let grPos = 0; // continuous progress in [0, nFrames - 1]
let grPlaying = false;
let grRaf = null;
let grLastTs = 0;

let sbDots = [];

const lastHist = DATA.history[DATA.history.length - 1];
document.getElementById('metaBadge').textContent =
  `${DATA.history.length} gens | ${lastHist.n_species} species | ${lastHist.champ_hidden} hidden neurons`;

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach(b => b.dataset.active = (b === btn) ? 'true' : 'false');
    document.getElementById('panel-evolve').classList.toggle('hidden', activeTab !== 'evolve');
    document.getElementById('panel-growth').classList.toggle('hidden', activeTab !== 'growth');
    document.getElementById('panel-sandbox').classList.toggle('hidden', activeTab !== 'sandbox');
    if (activeTab !== 'evolve' && evTimer) { clearInterval(evTimer); evTimer = null; document.getElementById('evPlayBtn').textContent = 'Play'; }
    if (activeTab !== 'growth') { grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; }
    renderAll();
  });
});

// Build case selector pills
function buildCaseBars() {
  const evBar = document.getElementById('evolveCaseBar');
  const grBar = document.getElementById('growthCaseBar');
  evBar.innerHTML = ''; grBar.innerHTML = '';
  DATA.cases.forEach((c, idx) => {
    const b1 = document.createElement('button');
    b1.className = 'pill-btn text-xs px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)] whitespace-nowrap cursor-pointer transition';
    b1.textContent = c.title;
    b1.dataset.active = idx === evCaseIdx ? 'true' : 'false';
    b1.onclick = () => { evCaseIdx = idx; buildCaseBars(); drawEvolve(); };
    evBar.appendChild(b1);

    const b2 = document.createElement('button');
    b2.className = 'pill-btn text-xs px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)] whitespace-nowrap cursor-pointer transition';
    b2.textContent = c.title;
    b2.dataset.active = idx === grCaseIdx ? 'true' : 'false';
    b2.onclick = () => { grCaseIdx = idx; grPos = 0; grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; buildCaseBars(); drawGrowth(); };
    grBar.appendChild(b2);
  });
}

// =========================================================================
// TAB 1 RENDERING: Evolution Timelapse + NEAT Brain + History
// =========================================================================
const evSlider = document.getElementById('evSlider');
evSlider.max = Math.max(0, DATA.snapshots.length - 1);
evSlider.value = 0;

evSlider.addEventListener('input', () => { evSnapIdx = parseInt(evSlider.value, 10); drawEvolve(); });
document.getElementById('evStepBack').onclick = () => { evSnapIdx = Math.max(0, evSnapIdx - 1); evSlider.value = evSnapIdx; drawEvolve(); };
document.getElementById('evStepFwd').onclick = () => { evSnapIdx = Math.min(DATA.snapshots.length - 1, evSnapIdx + 1); evSlider.value = evSnapIdx; drawEvolve(); };
['chkSwarm','chkValley','chkCubic','chkPchip','chkHelium'].forEach(id => {
  document.getElementById(id).addEventListener('change', drawEvolve);
});

document.getElementById('evPlayBtn').onclick = () => {
  if (evTimer) {
    clearInterval(evTimer); evTimer = null;
    document.getElementById('evPlayBtn').textContent = 'Play';
    return;
  }
  if (evSnapIdx >= DATA.snapshots.length - 1) evSnapIdx = 0;
  document.getElementById('evPlayBtn').textContent = 'Pause';
  const tick = () => {
    evSnapIdx++;
    if (evSnapIdx >= DATA.snapshots.length) {
      evSnapIdx = DATA.snapshots.length - 1;
      clearInterval(evTimer); evTimer = null;
      document.getElementById('evPlayBtn').textContent = 'Play';
    }
    evSlider.value = evSnapIdx;
    drawEvolve();
  };
  const ms = parseInt(document.getElementById('evSpeed').value, 10);
  evTimer = setInterval(tick, ms);
};

function drawEvolve() {
  const pal = getPalette();
  const snap = DATA.snapshots[evSnapIdx];
  const cs = DATA.cases[evCaseIdx];
  const cSnap = snap.curves[cs.id];

  document.getElementById('evGenLabel').textContent = `Gen ${snap.gen}`;
  document.getElementById('evCaseTitle').textContent = cs.title;
  document.getElementById('evCaseSub').textContent = cs.subtitle;

  const crashedCnt = cSnap.swarm.filter(s => s.crashed).length;
  // Compute live current-generation consensus hidden-dot RMSE
  let liveHidTxt = '';
  if (cs.hidden_tau.length > 0) {
    let sq = 0;
    for (let i = 0; i < cs.hidden_tau.length; i++) {
      const ht = cs.hidden_tau[i];
      const idxF = ht * (DATA.grid.length - 1);
      const i0 = Math.max(0, Math.min(DATA.grid.length - 2, Math.floor(idxF)));
      const fr = idxF - i0;
      const pred = cSnap.consensus[i0] * (1 - fr) + cSnap.consensus[i0 + 1] * fr;
      sq += (pred - cs.hidden_y[i]) ** 2;
    }
    liveHidTxt = ` | Gen ${snap.gen} hidRMSE: <span style="color:${pal.hadron}">${Math.sqrt(sq / cs.hidden_tau.length).toFixed(4)}</span>`;
  }
  document.getElementById('evCrashStat').innerHTML =
    `<span style="color:${crashedCnt > 0 ? '#ef4444' : '#10b981'}">${crashedCnt}/${cSnap.swarm.length} crashed y&lt;0</span>${liveHidTxt}`;

  // --- Main curve canvas ---
  const { ctx, w, h } = setupCanvas(document.getElementById('evCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);

  // Analytical truth (dashed neutral)
  if (cs.y_true) {
    strokePolyline(ctx, DATA.grid, cs.y_true, box, pal.truth, 1.5, [4, 4]);
  }

  // Honest baseline overlays
  if (document.getElementById('chkCubic').checked) strokePolyline(ctx, DATA.grid, cs.baselines.cubic, box, pal.cubic, 1.4, [6, 4]);
  if (document.getElementById('chkPchip').checked) strokePolyline(ctx, DATA.grid, cs.baselines.pchip, box, pal.pchip, 1.4, [3, 3]);
  if (document.getElementById('chkHelium').checked) strokePolyline(ctx, DATA.grid, cs.baselines.helium, box, pal.helium, 1.5, [8, 3]);

  // Surviving Ecosystem Valley of Uncertainty
  if (document.getElementById('chkValley').checked) {
    ctx.fillStyle = pal.valleyFill;
    ctx.beginPath();
    for (let i = 0; i < DATA.grid.length; i++) {
      const px = box.toX(DATA.grid[i]), py = box.toY(clip(cSnap.upper[i], box.yMin, box.yMax));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    for (let i = DATA.grid.length - 1; i >= 0; i--) {
      const px = box.toX(DATA.grid[i]), py = box.toY(clip(cSnap.lower[i], box.yMin, box.yMax));
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
  }

  // Population Swarm (all ~36 organisms simultaneously!)
  if (document.getElementById('chkSwarm').checked) {
    for (let i = cSnap.swarm.length - 1; i >= 1; i--) {
      const s = cSnap.swarm[i];
      const col = s.crashed
        ? 'rgba(239,68,68,0.28)'
        : pal.swarmColors[s.sp % pal.swarmColors.length] + '38';
      strokePolyline(ctx, DATA.grid, s.y, box, col, 1.1);
      // Crash X sparks
      if (s.crashed && s.crash_pts.length) {
        ctx.strokeStyle = 'rgba(239,68,68,0.65)';
        ctx.lineWidth = 1.2;
        for (const [cx, cy] of s.crash_pts) {
          const px = box.toX(cx), py = box.toY(clip(cy, box.yMin, 0));
          ctx.beginPath();
          ctx.moveTo(px - 3, py - 3); ctx.lineTo(px + 3, py + 3);
          ctx.moveTo(px + 3, py - 3); ctx.lineTo(px - 3, py + 3);
          ctx.stroke();
        }
      }
    }
  }

  // Hadron Ecosystem Consensus Analog Object
  strokePolyline(ctx, DATA.grid, cSnap.consensus, box, pal.hadron, 2.8);
  // Generation Champion (thin gold)
  strokePolyline(ctx, DATA.grid, cSnap.champ_y, box, pal.champ, 1.4, [3, 2]);

  // Champion C0 hinge markers
  for (const hj of cSnap.champ_hinges) {
    if (hj >= 0 && hj < cs.tau.length) {
      const px = box.toX(cs.tau[hj]), py = box.toY(cs.yn[hj]);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.PI / 4);
      ctx.strokeStyle = pal.hinge;
      ctx.lineWidth = 2;
      ctx.strokeRect(-6, -6, 12, 12);
      ctx.restore();
    }
  }

  // Invisible hidden checkpoints (gold target rings!)
  for (let i = 0; i < cs.hidden_tau.length; i++) {
    const px = box.toX(cs.hidden_tau[i]), py = box.toY(cs.hidden_y[i]);
    ctx.strokeStyle = pal.champ;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.stroke();
  }

  // Visible joint dots
  for (let i = 0; i < cs.tau.length; i++) {
    const px = box.toX(cs.tau[i]), py = box.toY(cs.yn[i]);
    ctx.fillStyle = pal.fg;
    ctx.strokeStyle = pal.canvasBg;
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(px, py, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }

  // Scoreboard
  const m = cs.metrics;
  const rows = [
    ['Hadron Eco', m.hadron_eco, pal.hadron],
    ['Cubic', m.cubic, pal.cubic],
    ['PCHIP', m.pchip, pal.pchip],
    ['Helium', m.helium, pal.helium],
  ];
  let tbl = `<table class="w-full text-left border-collapse"><thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]"><th class="py-1 pr-2">Final Model</th><th class="py-1 pr-2">Hidden RMSE</th><th class="py-1 pr-2">True RMSE</th><th class="py-1 pr-2">Min Y</th><th class="py-1">Zero Ring</th></tr></thead><tbody>`;
  for (const [label, r, col] of rows) {
    tbl += `<tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 font-semibold" style="color:${col}">${label}</td><td class="py-1 pr-2">${r.hidden_rmse.toFixed(4)}</td><td class="py-1 pr-2">${r.true_rmse === null ? '-' : r.true_rmse.toFixed(4)}</td><td class="py-1 pr-2" style="color:${r.min_val < -0.005 ? '#ef4444' : 'inherit'}">${r.min_val >= 0 ? '+' : ''}${r.min_val.toFixed(4)}</td><td class="py-1">${r.zero_ring.toFixed(4)}</td></tr>`;
  }
  tbl += `</tbody></table>`;
  document.getElementById('evScoreboard').innerHTML = tbl;

  drawBrain(snap, pal);
  drawHistory(snap, pal);
}

const HEAD_IN_SHORT = ['1','dphi','turn','prev','zig','brdg','bend','dL','dt','y','y+1','phi'];
const HEAD_OUT_SHORT = ['neck','arr','hinge','taut','sock'];
const IK_IN_SHORT = ['1','trq','inB','outB','dL','y','ymin','tip'];
const IK_OUT_SHORT = ['ik_c','taut','brk'];

function drawBrain(snap, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById('brainCanvas'));
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, w, h);

  const brain = snap.champion_brain;
  document.getElementById('brainStats').textContent =
    `${snap.champ_hidden} hidden | ${snap.champ_conns} synapses | ${snap.n_species} species`;

  function drawSubnet(net, x0, x1, title, inLabels, outLabels) {
    const pos = new Map();
    const groups = new Map();
    for (const nd of net.nodes) {
      const k = nd.layer.toFixed(3);
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(nd);
    }
    const padY = 24, usableH = h - padY - 10;
    for (const [k, arr] of groups.entries()) {
      const lay = parseFloat(k);
      const px = x0 + lay * (x1 - x0);
      arr.forEach((nd, idx) => {
        const py = padY + ((idx + 0.5) / arr.length) * usableH;
        pos.set(nd.id, [px, py, nd.kind]);
      });
    }
    ctx.fillStyle = pal.muted;
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(title, 0.5 * (x0 + x1), 13);

    // Connections
    for (const c of net.conns) {
      if (!c.en) continue;
      const p1 = pos.get(c.in), p2 = pos.get(c.out);
      if (!p1 || !p2) continue;
      const mag = Math.min(1, Math.abs(c.w) / 2.2);
      ctx.strokeStyle = c.w >= 0
        ? `rgba(56,189,248,${0.16 + 0.72 * mag})`
        : `rgba(244,63,94,${0.16 + 0.72 * mag})`;
      ctx.lineWidth = 0.6 + 2.1 * mag;
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    }

    // Neurons + crisp input/output labels
    ctx.font = '10px ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    for (const [nid, [px, py, kind]] of pos.entries()) {
      ctx.beginPath();
      const rad = kind === 'hidden' ? 5.2 : 3.6;
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fillStyle = kind === 'hidden' ? '#c084fc' : (kind === 'output' ? pal.champ : pal.fg);
      ctx.fill();
      if (kind === 'hidden') {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      } else if (kind === 'input' && inLabels[nid]) {
        ctx.fillStyle = pal.muted;
        ctx.textAlign = 'right';
        ctx.fillText(inLabels[nid], px - 6, py);
      } else if (kind === 'output' && outLabels[nid - net.n_in]) {
        ctx.fillStyle = pal.champ;
        ctx.textAlign = 'left';
        ctx.fillText(outLabels[nid - net.n_in], px + 6, py);
      }
    }
  }

  ctx.strokeStyle = pal.gridLine;
  ctx.beginPath(); ctx.moveTo(w * 0.54, 8); ctx.lineTo(w * 0.54, h - 8); ctx.stroke();
  drawSubnet(brain.head, 36, w * 0.45, `Head Cortex (${brain.head.nodes.filter(n => n.kind==='hidden').length}h)`, HEAD_IN_SHORT, HEAD_OUT_SHORT);
  drawSubnet(brain.ik, w * 0.62, w - 34, `Tail IK (${brain.ik.nodes.filter(n => n.kind==='hidden').length}h)`, IK_IN_SHORT, IK_OUT_SHORT);
}

function drawHistory(snap, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById('histCanvas'));
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, w, h);

  const hist = DATA.history;
  document.getElementById('histStats').textContent = `fit ${snap.best_fit.toFixed(3)} | avg hid ${snap.mean_hidden}`;

  const padL = 40, padR = 28, padT = 14, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;
  const fits = hist.map(r => r.best_fit);
  const fMin = Math.min(...fits), fMax = Math.max(...fits) + 1e-4;
  const maxH = Math.max(2, ...hist.map(r => r.champ_hidden));
  const maxG = Math.max(1, hist.length - 1);

  const gx = (g) => padL + (g / maxG) * pw;
  const fy = (v) => padT + (1 - (v - fMin) / (fMax - fMin)) * ph;
  const hy = (v) => padT + (1 - v / maxH) * ph;

  // Hidden neurons curve (purple)
  ctx.strokeStyle = 'rgba(192,132,252,0.75)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  hist.forEach((r, i) => {
    const x = gx(i), y = hy(r.champ_hidden);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Best fitness curve (cyan)
  ctx.strokeStyle = pal.hadron;
  ctx.lineWidth = 2;
  ctx.beginPath();
  hist.forEach((r, i) => {
    const x = gx(i), y = fy(r.best_fit);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Current generation vertical playhead
  const px = gx(snap.gen);
  ctx.strokeStyle = pal.champ;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = pal.muted;
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(fMax.toFixed(2), padL - 4, padT + 4);
  ctx.fillText(fMin.toFixed(2), padL - 4, padT + ph);
  ctx.fillStyle = '#c084fc';
  ctx.textAlign = 'left';
  ctx.fillText(`${maxH}h`, padL + pw + 4, padT + 4);
}

// =========================================================================
// TAB 2 RENDERING: Causal Dot-by-Dot FK/IK Growth Replay
// =========================================================================
const grSlider = document.getElementById('grSlider');
grSlider.addEventListener('input', () => {
  const frames = DATA.cases[grCaseIdx].growth_frames;
  grPos = (parseFloat(grSlider.value) / 100.0) * Math.max(0, frames.length - 1);
  drawGrowth();
});
document.getElementById('grResetBtn').onclick = () => { grPos = 0; grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; grSlider.value = 0; drawGrowth(); };
['chkHandles','chkVeil','chkGrBase'].forEach(id => document.getElementById(id).addEventListener('change', drawGrowth));

document.getElementById('grPlayBtn').onclick = () => {
  const frames = DATA.cases[grCaseIdx].growth_frames;
  if (grPlaying) {
    grPlaying = false;
    document.getElementById('grPlayBtn').textContent = 'Play Growth';
    return;
  }
  if (grPos >= frames.length - 1.01) grPos = 0;
  grPlaying = true;
  document.getElementById('grPlayBtn').textContent = 'Pause';
  grLastTs = performance.now();
  const loop = (ts) => {
    if (!grPlaying) return;
    const dt = Math.min(0.05, (ts - grLastTs) / 1000.0);
    grLastTs = ts;
    grPos += dt * 0.95; // ~1 dot per second so tail IK bending is crystal clear!
    if (grPos >= frames.length - 1) {
      grPos = frames.length - 1;
      grPlaying = false;
      document.getElementById('grPlayBtn').textContent = 'Play Growth';
    }
    grSlider.value = String((grPos / Math.max(1, frames.length - 1)) * 100);
    drawGrowth();
    if (grPlaying) grRaf = requestAnimationFrame(loop);
  };
  grRaf = requestAnimationFrame(loop);
};

function drawGrowth() {
  const pal = getPalette();
  const cs = DATA.cases[grCaseIdx];
  const frames = cs.growth_frames;
  const fIdx = Math.min(frames.length - 1, Math.floor(grPos));
  const fNext = Math.min(frames.length - 1, fIdx + 1);
  const tRaw = grPos - fIdx;
  const t = tRaw * tRaw * (3 - 2 * tRaw); // smoothstep

  const frA = frames[fIdx];
  const frB = frames[fNext];
  const headRevealed = t > 0.02 ? frB.head_idx : frA.head_idx;

  document.getElementById('grTitle').textContent = `${cs.title} — Causal Head Growth & Backward IK`;
  document.getElementById('grStepLabel').textContent = `Dot ${headRevealed} / ${cs.tau.length - 1}`;

  const maxIk = Math.max(...frB.ik_deltas.map(Math.abs));
  const hingedNow = frB.hinged.map((h, i) => h ? i : -1).filter(i => i >= 0);
  document.getElementById('grExplain').textContent =
    `Organism sees ONLY P_${headRevealed} ahead and its own tail 0..${headRevealed - 1}. Turning the head ripples torque backward down earlier joints.`;
  document.getElementById('grIkReadout').innerHTML =
    `Max IK bend: <span style="color:${pal.ikPulse}">${(maxIk * 180 / Math.PI).toFixed(1)} deg</span>` +
    (hingedNow.length ? ` | <span style="color:${pal.hinge}">C0 Hinge @ joint ${hingedNow.join(',')}</span>` : '');

  const { ctx, w, h } = setupCanvas(document.getElementById('grCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);

  if (document.getElementById('chkGrBase').checked) {
    strokePolyline(ctx, DATA.grid, cs.baselines.cubic, box, pal.cubic, 1.2, [5, 4]);
    strokePolyline(ctx, DATA.grid, cs.baselines.helium, box, pal.helium, 1.2, [6, 3]);
  }
  if (cs.y_true) strokePolyline(ctx, DATA.grid, cs.y_true, box, pal.truth, 1.2, [4, 4]);

  // Future veil covering unseen dots > headRevealed
  if (document.getElementById('chkVeil').checked && headRevealed < cs.tau.length - 1) {
    const veilX = box.toX(cs.tau[headRevealed]) + 6;
    ctx.fillStyle = pal.isLight ? 'rgba(15,23,42,0.08)' : 'rgba(2,6,23,0.58)';
    ctx.fillRect(veilX, box.padT, box.padL + box.pw - veilX, box.ph);
    ctx.strokeStyle = pal.muted;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(veilX, box.padT); ctx.lineTo(veilX, box.padT + box.ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = pal.muted;
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('UNSEEN FUTURE', Math.min(veilX + 8, w - 108), box.padT + 16);
  }

  // Interpolate already-grown tail joints smoothly between frA and frB!
  const nTail = frA.taus.length;
  const curY = [], curThIn = [], curThOut = [], curAO = [], curAI = [];
  for (let j = 0; j < nTail; j++) {
    curY.push(frA.ys[j] + t * (frB.ys[j] - frA.ys[j]));
    curThIn.push(frA.theta_in[j] + t * (frB.theta_in[j] - frA.theta_in[j]));
    curThOut.push(frA.theta_out[j] + t * (frB.theta_out[j] - frA.theta_out[j]));
  }
  for (let j = 0; j < nTail - 1; j++) {
    curAO.push(frA.alpha_out[j] + t * (frB.alpha_out[j] - frA.alpha_out[j]));
    curAI.push(frA.alpha_in[j] + t * (frB.alpha_in[j] - frA.alpha_in[j]));
  }

  // Draw already-grown elastic Bezier tail bones
  for (let j = 0; j < nTail - 1; j++) {
    const [x0, y0, cx1, cy1, cx2, cy2, x1, y1] = boneCP(
      frA.taus[j], curY[j], frA.taus[j + 1], curY[j + 1],
      curThOut[j], curThIn[j + 1], curAO[j], curAI[j]
    );
    const ikMag = Math.min(1, Math.abs(frB.ik_deltas[j] || 0) * 3.5) * Math.sin(t * Math.PI);
    ctx.strokeStyle = ikMag > 0.08 ? pal.ikPulse : pal.hadron;
    ctx.lineWidth = 2.6 + 2.2 * ikMag;
    ctx.beginPath();
    ctx.moveTo(box.toX(x0), box.toY(y0));
    ctx.bezierCurveTo(box.toX(cx1), box.toY(cy1), box.toX(cx2), box.toY(cy2), box.toX(x1), box.toY(y1));
    ctx.stroke();

    if (document.getElementById('chkHandles').checked) {
      ctx.strokeStyle = 'rgba(251,191,36,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(box.toX(x0), box.toY(y0)); ctx.lineTo(box.toX(cx1), box.toY(cy1));
      ctx.moveTo(box.toX(x1), box.toY(y1)); ctx.lineTo(box.toX(cx2), box.toY(cy2));
      ctx.stroke();
      ctx.fillStyle = pal.champ;
      ctx.beginPath(); ctx.arc(box.toX(cx1), box.toY(cy1), 2.5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(box.toX(cx2), box.toY(cy2), 2.5, 0, Math.PI * 2); ctx.fill();
    }
  }

  // Draw the newly sprouting head bone from frA.head_idx -> frB.head_idx progressively with t!
  if (fNext > fIdx && t > 0.01) {
    const k = frA.head_idx;
    const [x0, y0, cx1, cy1, cx2, cy2, x1, y1] = boneCP(
      frB.taus[k], curY[k], frB.taus[k + 1], frB.ys[k + 1],
      curThOut[k], frB.theta_in[k + 1], frB.alpha_out[k], frB.alpha_in[k]
    );
    ctx.strokeStyle = pal.champ;
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    const steps = 28;
    for (let s = 0; s <= steps; s++) {
      const u = (s / steps) * t;
      const o = 1 - u;
      const bx = o*o*o*x0 + 3*o*o*u*cx1 + 3*o*u*u*cx2 + u*u*u*x1;
      const by = o*o*o*y0 + 3*o*o*u*cy1 + 3*o*u*u*cy2 + u*u*u*y1;
      if (s === 0) ctx.moveTo(box.toX(bx), box.toY(by)); else ctx.lineTo(box.toX(bx), box.toY(by));
    }
    ctx.stroke();
  }

  // Glowing IK ripple halos on flexing tail joints
  for (let j = 0; j < nTail; j++) {
    const d = Math.abs(frB.ik_deltas[j] || 0);
    if (d > 0.015 && fNext > fIdx) {
      const pulse = Math.sin(t * Math.PI);
      const px = box.toX(frA.taus[j]), py = box.toY(curY[j]);
      ctx.strokeStyle = `rgba(34,211,238,${0.85 * pulse})`;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(px, py, 6 + 18 * Math.min(1, d * 2.5) * pulse, 0, Math.PI * 2); ctx.stroke();
    }
    if (frB.hinged[j] && (fNext === fIdx || t > 0.2)) {
      const px = box.toX(frB.taus[j]), py = box.toY(curY[j]);
      ctx.save(); ctx.translate(px, py); ctx.rotate(Math.PI / 4);
      ctx.strokeStyle = pal.hinge; ctx.lineWidth = 2.2;
      ctx.strokeRect(-7, -7, 14, 14);
      ctx.restore();
    }
  }

  // Dots (revealed bright, unseen dimmed)
  for (let i = 0; i < cs.tau.length; i++) {
    const px = box.toX(cs.tau[i]), py = box.toY(cs.yn[i]);
    const seen = i <= headRevealed;
    ctx.fillStyle = i === headRevealed ? pal.champ : (seen ? pal.fg : pal.muted);
    ctx.globalAlpha = seen ? 1.0 : 0.3;
    ctx.beginPath(); ctx.arc(px, py, i === headRevealed ? 5.5 : 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1.0;
  }
}

// =========================================================================
// TAB 3 RENDERING: Live Interactive Sandbox (Exact Evolved NEAT Ecosystem!)
// =========================================================================
const SANDBOX_PRESETS = {
  pk: [[0,0],[0.06,0.45],[0.12,0.88],[0.26,0.92],[0.45,0.58],[0.70,0.28],[1.0,0.08]],
  cliff: [[0,1],[0.333,0],[0.667,0],[1.0,0]],
  switch: [[0,0],[0.08,0.52],[0.18,0.85],[0.30,0.96],[0.40,1.0],[0.46,0.62],[0.56,0.34],[0.72,0.14],[1.0,0.04]],
  noisy: [[0,0.20],[0.1,0.31],[0.2,0.28],[0.3,0.44],[0.4,0.40],[0.5,0.57],[0.6,0.54],[0.7,0.68],[0.8,0.64],[0.9,0.79],[1.0,0.77]],
  wave: [[0,0.95],[0.14,0.35],[0.26,0.06],[0.40,0.62],[0.54,0.68],[0.68,0.24],[0.84,0.48],[1.0,0.36]],
};
sbDots = SANDBOX_PRESETS.pk.map(p => [...p]);

document.querySelectorAll('.sb-preset').forEach(btn => {
  btn.onclick = () => { sbDots = SANDBOX_PRESETS[btn.dataset.preset].map(p => [...p]); drawSandbox(); };
});
document.getElementById('sbUndoBtn').onclick = () => { if (sbDots.length > 0) sbDots.pop(); drawSandbox(); };
document.getElementById('sbClearBtn').onclick = () => { sbDots = []; drawSandbox(); };
['chkSbSpecies','chkSbValley'].forEach(id => document.getElementById(id).addEventListener('change', drawSandbox));

document.getElementById('sbCanvas').addEventListener('pointerdown', (ev) => {
  const canvas = document.getElementById('sbCanvas');
  const rect = canvas.getBoundingClientRect();
  const box = makePlotBox(rect.width, rect.height);
  const pt = box.fromXY(ev.clientX - rect.left, ev.clientY - rect.top);
  // Avoid duplicate tau collision
  if (sbDots.some(d => Math.abs(d[0] - pt.tau) < 0.015)) return;
  sbDots.push([pt.tau, pt.y]);
  sbDots.sort((a, b) => a[0] - b[0]);
  drawSandbox();
});

function drawSandbox() {
  const pal = getPalette();
  const { ctx, w, h } = setupCanvas(document.getElementById('sbCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);

  if (sbDots.length >= 2) {
    // Normalize into canonical [0, 1] gauge frame like gauge.py
    const t0 = sbDots[0][0], tMax = Math.max(sbDots[sbDots.length - 1][0], 1e-6);
    const yMax = Math.max(...sbDots.map(d => d[1]), 1e-6);
    const taus = sbDots.map(d => d[0] / tMax);
    const yn = sbDots.map(d => d[1] / yMax);

    const grid = DATA.grid.map(g => taus[0] + g * (taus[taus.length - 1] - taus[0]));
    const eco = DATA.ecosystem;
    const spines = eco.map(org => growSpineJS(taus, yn, org));
    const eMin = Math.min(...spines.map(s => s.energy));
    const weights = spines.map(s => Math.exp(clip(-8.0 * (s.energy - eMin), -40, 0)));
    const wSum = weights.reduce((a, b) => a + b, 0) || 1;
    const wn = weights.map(x => x / wSum);

    const curves = spines.map(s => evalSpineOnGrid(s, grid, true));
    const cons = new Array(grid.length).fill(0);
    const lo = new Array(grid.length).fill(0);
    const hi = new Array(grid.length).fill(0);
    for (let gi = 0; gi < grid.length; gi++) {
      let c = 0;
      const pairs = curves.map((arr, si) => [arr[gi], wn[si]]).sort((a, b) => a[0] - b[0]);
      let acc = 0, q05 = pairs[0][0], q95 = pairs[pairs.length - 1][0];
      for (const [v, wt] of pairs) {
        c += v * wt;
        const prev = acc; acc += wt;
        if (prev < 0.05 && acc >= 0.05) q05 = v;
        if (prev < 0.95 && acc >= 0.95) q95 = v;
      }
      cons[gi] = c * yMax; lo[gi] = q05 * yMax; hi[gi] = q95 * yMax;
    }
    const plotGrid = grid.map(g => g * tMax);

    if (document.getElementById('chkSbValley').checked) {
      ctx.fillStyle = pal.valleyFill;
      ctx.beginPath();
      for (let i = 0; i < plotGrid.length; i++) {
        const px = box.toX(plotGrid[i]), py = box.toY(clip(hi[i], box.yMin, box.yMax));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = plotGrid.length - 1; i >= 0; i--) {
        ctx.lineTo(box.toX(plotGrid[i]), box.toY(clip(lo[i], box.yMin, box.yMax)));
      }
      ctx.closePath(); ctx.fill();
    }

    if (document.getElementById('chkSbSpecies').checked) {
      spines.forEach((sp, si) => {
        if (wn[si] < 0.005) return;
        const col = pal.swarmColors[si % pal.swarmColors.length] + (wn[si] > 0.08 ? '66' : '28');
        strokePolyline(ctx, plotGrid, curves[si].map(v => v * yMax), box, col, 1.2);
      });
    }
    strokePolyline(ctx, plotGrid, cons, box, pal.hadron, 3.0);

    // Champion hinge markers
    const bestSi = wn.indexOf(Math.max(...wn));
    const bestSp = spines[bestSi];
    bestSp.hinged.forEach((isH, j) => {
      if (isH) {
        const px = box.toX(sbDots[j][0]), py = box.toY(sbDots[j][1]);
        ctx.save(); ctx.translate(px, py); ctx.rotate(Math.PI / 4);
        ctx.strokeStyle = pal.hinge; ctx.lineWidth = 2.2;
        ctx.strokeRect(-7, -7, 14, 14);
        ctx.restore();
      }
    });
    const nSurv = wn.filter(x => x >= 0.01).length;
    document.getElementById('sbStats').textContent =
      `${sbDots.length} dots | ${nSurv}/${eco.length} surviving species | ${bestSp.hinged.filter(Boolean).length} hinges`;
  } else {
    document.getElementById('sbStats').textContent = `${sbDots.length} dot(s) — click to add at least 2 dots`;
  }

  // Draw user dots
  for (const [tx, ty] of sbDots) {
    ctx.fillStyle = pal.fg;
    ctx.strokeStyle = pal.canvasBg;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(box.toX(tx), box.toY(ty), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
}

function renderAll() {
  if (activeTab === 'evolve') drawEvolve();
  else if (activeTab === 'growth') drawGrowth();
  else drawSandbox();
}

buildCaseBars();
renderAll();
window.addEventListener('resize', renderAll);
window.addEventListener('themechange', renderAll);
</script>
</body>
</html>
"""


def build_evolution_studio_html(replay: dict[str, Any]) -> str:
    """Embed a recorded evolution replay JSON into the standalone HTML5 Evolution Studio."""
    payload = json.dumps(replay, separators=(",", ":"))
    return _HTML_TEMPLATE.replace("__HADRON_REPLAY_JSON__", payload)


def render_evolution_studio(replay_path: Path, out_html: Path) -> Path:
    """Read ``replay_path`` JSON and write the self-contained HTML5 Evolution Studio."""
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    html = build_evolution_studio_html(replay)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
