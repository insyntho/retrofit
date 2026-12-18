"""Hadron Live Evolution Studio v3: Single-Organism Real-Time Dot-by-Dot 2D Vector FK/IK.

ZERO swarm. ZERO global curve flash. ZERO unexplained holdout dots.

Two modes:
1. Watch Him Evolve (Live Dot-by-Dot): auto-plays ONE single NEAT organism across
   its real training lineage (Gen 0 -> Gen N). Every generation starts at P_0 with
   future dots hidden behind an unseen-future veil, drives micro-step by micro-step
   using live 2D vectors (heading v, target r, 1D reference line T_k), visibly bends
   its already-grown tail backward via pinned-joint IK (or snaps a C0 hinge), and
   genuinely dies on gate misses or y < 0 floor crashes while its NEAT brain grows
   from 0 hidden neurons right beside the canvas.
2. Sandbox & Evolve From Scratch: drop your own dots (or pick presets) and either
   watch the single evolved champion solve them live dot-by-dot, OR spawn a brand-new
   0-hidden-neuron clueless organism and watch it evolve LIVE in your browser!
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
<title>Hadron Live Evolution — Single-Organism 2D Vector FK/IK</title>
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
    background: color-mix(in srgb, var(--primary) 18%, transparent);
  }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 sm:p-4">
<div class="max-w-7xl mx-auto space-y-3 min-w-0">

  <!-- HEADER -->
  <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div class="min-w-0">
      <div class="flex items-center gap-2 flex-wrap">
        <h1 class="text-base sm:text-lg font-semibold tracking-tight">Hadron Live Evolution (Single Organism, Dot-by-Dot)</h1>
        <span id="metaBadge" class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)]">1 Guy | 0 Swarm</span>
      </div>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
        Starts at P0 seeing ONLY P1 via 1D vector T_k — drives step-by-step with 2D vector inertia, bends its tail via backward IK, and dies if it misses or hits y &lt; 0
      </p>
    </div>
    <div class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap max-w-full">
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="evolve" data-active="true">1. Watch Him Evolve (Live)</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="sandbox" data-active="false">2. Sandbox &amp; Live Evolve</button>
    </div>
  </div>

  <!-- TAB 1: WATCH ONE GUY EVOLVE LIVE DOT-BY-DOT -->
  <section id="panel-evolve" class="space-y-3">
    <div id="caseBar" class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap pb-1"></div>

    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-2.5 text-xs">
      <button id="playBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Pause</button>
      <button id="restartBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Restart Gen 0</button>
      <button id="prevGenBtn" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer" aria-label="Previous generation">&lt; Gen</button>
      <button id="nextGenBtn" class="px-2 py-1.5 rounded border border-[var(--border)] cursor-pointer" aria-label="Next generation">Gen &gt;</button>
      <label class="flex items-center gap-2 flex-1 min-w-[150px]">
        <span class="font-mono whitespace-nowrap tabular-nums" id="genLabel">Gen 0</span>
        <input id="genSlider" type="range" min="0" max="1" value="0" class="w-full accent-[var(--primary)]" />
      </label>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">Speed</span>
        <select id="speedSel" class="bg-[var(--background)] border border-[var(--border)] rounded px-1.5 py-1 text-xs">
          <option value="0.5">0.5x</option>
          <option value="1.0" selected>1x</option>
          <option value="2.2">2x</option>
          <option value="4.5">4x</option>
        </select>
      </label>
      <div class="flex items-center gap-3 flex-wrap">
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkVeil" type="checkbox" checked class="accent-[var(--primary)]" />Unseen Future Veil</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkGhost" type="checkbox" class="accent-[var(--primary)]" />Prev Best Ghost</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkCubic" type="checkbox" class="accent-[var(--primary)]" />Cubic Ref</label>
      </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div class="min-w-0">
            <div id="caseTitle" class="text-sm font-semibold"></div>
            <div id="liveCaption" class="text-xs text-[var(--muted-foreground)]"></div>
          </div>
          <div id="liveBadge" class="text-xs font-mono tabular-nums px-2 py-0.5 rounded border border-[var(--border)]"></div>
        </div>

        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="mainCanvas" class="w-full" style="height:375px"></canvas>
        </div>

        <div class="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums text-[var(--muted-foreground)] bg-[var(--background)] border border-[var(--border)] rounded px-2.5 py-1.5">
          <span id="vecReadout">v = (0.00, 0.00) | v×r = 0.00 | steer u = 0.00</span>
          <span id="ikReadout">Tail IK: 0.0 deg</span>
        </div>

        <div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[var(--muted-foreground)]">
          <span><span class="inline-block w-2.5 h-0.5 align-middle mr-1" style="background:#fbbf24"></span>Growing Head + 1D Line T_k</span>
          <span><span class="inline-block w-2.5 h-0.5 align-middle mr-1" style="background:#38bdf8"></span>Grown Tail (Pinned Joints)</span>
          <span><span class="inline-block w-2.5 h-0.5 align-middle mr-1" style="background:#22d3ee"></span>Live Heading v &amp; IK Flex</span>
          <span><span class="inline-block w-2.5 h-2.5 rotate-45 align-middle mr-1" style="background:#f97316"></span>C0 Hinge</span>
          <span><span class="inline-block w-2.5 h-0.5 align-middle mr-1" style="background:#ef4444"></span>Miss / Floor Death</span>
        </div>
      </div>

      <div class="lg:col-span-5 flex flex-col gap-3 min-w-0">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs gap-2 flex-wrap">
            <span class="font-semibold">His Growing NEAT Brain (1 Single Guy)</span>
            <span id="brainStats" class="font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="brainCanvas" class="w-full" style="height:245px"></canvas>
          </div>
          <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)]">
            <span>Purple = sprouted hidden neurons</span>
            <span>Cyan = +w, Coral = -w</span>
          </div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs gap-2 flex-wrap">
            <span class="font-semibold">Single-Guy Learning Curve (Dots Hit % &amp; Hidden)</span>
            <span id="histStats" class="font-mono tabular-nums text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="histCanvas" class="w-full" style="height:148px"></canvas>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: INTERACTIVE SANDBOX + LIVE IN-BROWSER EVOLUTION FROM GEN 0 -->
  <section id="panel-sandbox" class="hidden space-y-3">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
      <div class="flex items-center gap-1.5 flex-wrap">
        <span class="text-[var(--muted-foreground)] mr-1">Presets:</span>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="pk">PK Peak</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="cliff">Zero Cliff</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="switch">C0 Switch</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="wave">Wave</button>
        <button class="sb-preset px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer" data-preset="exp">exp(-3t)</button>
      </div>
      <div class="flex items-center gap-2 flex-wrap">
        <button id="sbRunChampBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Run Evolved Guy (Dot-by-Dot)</button>
        <button id="sbLiveEvoBtn" class="px-3 py-1.5 rounded font-medium border border-[var(--primary)] text-[var(--foreground)] cursor-pointer">Evolve New Guy Live From Gen 0</button>
        <button id="sbUndoBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Undo</button>
        <button id="sbClearBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Clear</button>
      </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
        <div class="flex items-center justify-between flex-wrap gap-2 text-xs">
          <span class="font-semibold">Click anywhere in [0, 1] x [0, 1] to add dots — watch ONE guy drive dot-by-dot &amp; bend his tail</span>
          <span id="sbStatus" class="font-mono tabular-nums text-[var(--muted-foreground)]"></span>
        </div>
        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="sbCanvas" class="w-full cursor-crosshair" style="height:400px"></canvas>
        </div>
      </div>

      <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
        <div class="flex items-center justify-between text-xs gap-2 flex-wrap">
          <span class="font-semibold">Active Sandbox Brain</span>
          <span id="sbBrainStats" class="font-mono tabular-nums text-[var(--muted-foreground)]"></span>
        </div>
        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="sbBrainCanvas" class="w-full" style="height:310px"></canvas>
        </div>
        <p class="text-xs text-[var(--muted-foreground)]">
          Click "Evolve New Guy Live From Gen 0" to spawn a brand-new 0-hidden-neuron brain and watch single-lineage NEAT mutation literally learn your custom dots live in your browser!
        </p>
      </div>
    </div>
  </section>

</div>

<script>
const DATA = __HADRON_REPLAY_JSON__;

// =========================================================================
// Exact JS Port of Hadron v3 2D Vector FK/IK Physics + NEAT Evaluation
// =========================================================================
const VX_MIN = 0.015;
const THETA_MAX = Math.acos(VX_MIN);
const KAPPA_MAX = 4.8;
const STEER_JERK_MAX = 16.0;
const MICRO_STEPS_BASE = 16;
const MAX_MICRO_STEPS = 34;
const GATE_RADIUS = 0.085;
const FLOOR_CRASH_Y = -0.008;
const CEIL_CRASH_Y = 1.65;
const IK_EPS = 1e-3;

function clip(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }

function evalNeatJS(net, inputs) {
  const vals = new Map();
  for (let i = 0; i < net.n_in; i++) vals.set(i, inputs[i]);
  const inc = new Map();
  for (const nd of net.nodes) inc.set(nd.id, []);
  for (const c of net.conns) if (c.en && inc.has(c.out)) inc.get(c.out).push(c);
  for (const nd of net.nodes) {
    if (nd.kind === 'input') continue;
    let s = nd.bias;
    for (const c of inc.get(nd.id)) s += (vals.get(c.in) || 0) * c.w;
    vals.set(nd.id, Math.tanh(s));
  }
  const out = [];
  for (let o = 0; o < net.n_out; o++) out.push(vals.get(net.n_in + o) || 0);
  return out;
}

function bendSpanTrailJS(xs, ys, x0, x1, chordLen, th0Old, dth0, th1Old, dth1) {
  const dx = Math.max(x1 - x0, 1e-12);
  const amp0 = chordLen * Math.cos(clip(th0Old, -THETA_MAX, THETA_MAX)) * Math.sin(clip(dth0, -1.2, 1.2));
  const amp1 = chordLen * Math.cos(clip(th1Old, -THETA_MAX, THETA_MAX)) * Math.sin(clip(dth1, -1.2, 1.2));
  const ny = ys.slice();
  let minY = Infinity;
  for (let i = 0; i < xs.length; i++) {
    const u = clip((xs[i] - x0) / dx, 0, 1), o = 1 - u;
    const yv = ys[i] + amp0 * (u * o * o) + amp1 * (-u * u * o);
    ny[i] = yv; if (yv < minY) minY = yv;
  }
  ny[0] = ys[0]; ny[ny.length - 1] = ys[ys.length - 1];
  return [ny, minY];
}

function growSpineJS(taus, yDots, org, recordFrames = true) {
  const n = taus.length;
  const spanXs = [], spanYs = [], spanLens = [], spanT = [];
  const thIn = new Array(n).fill(0), thOut = new Array(n).fill(0);
  const hinged = new Array(n).fill(false);
  const missErrors = [], spanJerks = [], spanInfls = [], frames = [];
  let dotsReached = 0, diedReason = 'survived', deathPt = null, kappaArr = 0.0, partialProg = 0.0;

  for (let k = 0; k < n - 1; k++) {
    const px0 = taus[k], py0 = yDots[k], tx = taus[k + 1], ty = yDots[k + 1];
    const dxK = tx - px0, dyK = ty - py0, lenK = Math.max(Math.hypot(dxK, dyK), 1e-8);
    const Tx = dxK / lenK, Ty = dyK / lenK, phiK = Math.atan2(dyK, dxK);

    let chordBend = 0, logDL = 0, zigzag = 0, vxArr = Tx, vyArr = Ty;
    if (k >= 1) {
      const [Tpx, Tpy] = spanT[k - 1];
      chordBend = Tpx * Ty - Tpy * Tx;
      logDL = clip(Math.log((lenK + 1e-4) / (spanLens[k - 1] + 1e-4)) / 3.0, -1, 1);
      if (k >= 2) {
        const [Tp2x, Tp2y] = spanT[k - 2];
        zigzag = Math.tanh(8.0 * chordBend * (Tp2x * Tpy - Tp2y * Tpx));
      }
      const thA = clip(thIn[k], -THETA_MAX, THETA_MAX);
      vxArr = Math.cos(thA); vyArr = Math.sin(thA);
    } else { thIn[0] = phiK; }

    const [oNeck, oIk, oHinge, oK0] = evalNeatJS(org.ik, [
      1.0, vxArr * Tx + vyArr * Ty, vxArr * Ty - vyArr * Tx,
      chordBend, zigzag, logDL, py0, ty, Ty, k >= 1 ? 1.0 : 0.0
    ]);

    const ikDeltas = new Array(k + 1).fill(0);
    const oldThK = thIn[k];
    let torque = 0, kappa = 0;

    if (k === 0) {
      thOut[0] = thIn[0] = phiK;
      kappa = clip(1.4 * oK0, -KAPPA_MAX, KAPPA_MAX);
    } else if (oHinge > 0.55) {
      hinged[k] = true;
      thOut[k] = clip(phiK, -THETA_MAX, THETA_MAX);
      torque = 0.0;
      kappa = clip(0.8 * oK0, -KAPPA_MAX, KAPPA_MAX);
    } else {
      hinged[k] = false;
      const lTh = clip(oldThK + 0.28 * (1.0 + oNeck) * (phiK - oldThK), -THETA_MAX, THETA_MAX);
      thIn[k] = thOut[k] = lTh;
      torque = lTh - oldThK;
      ikDeltas[k] = torque;
      const lr = clip(lenK / Math.max(spanLens[k - 1], 1e-4), 0.25, 3.0);
      kappa = clip(0.55 * kappaArr * lr + 1.4 * oK0, -KAPPA_MAX, KAPPA_MAX);
    }

    if (k >= 1 && Math.abs(torque) > IK_EPS) {
      const cBase = 0.50 + 0.25 * oIk;
      let curTrq = torque, j = k - 1;
      while (j >= 0 && Math.abs(curTrq) > IK_EPS) {
        const dthL = !hinged[j] ? -cBase * curTrq : 0.0;
        const oldL = thOut[j], newL = clip(oldL + dthL, -THETA_MAX, THETA_MAX);
        let actL = newL - oldL;
        const [bYs, bMin] = bendSpanTrailJS(spanXs[j], spanYs[j], taus[j], taus[j + 1], spanLens[j], oldL, actL, thIn[j + 1] - curTrq, curTrq);
        if (bMin < 0 && Math.min(...spanYs[j]) >= -1e-6) {
          const [bYs2, bMin2] = bendSpanTrailJS(spanXs[j], spanYs[j], taus[j], taus[j + 1], spanLens[j], oldL, 0.35 * actL, thIn[j + 1] - curTrq, 0.35 * curTrq);
          if (bMin2 >= -1e-4) { spanYs[j] = bYs2; actL *= 0.35; thOut[j] = oldL + actL; ikDeltas[j] = actL; }
          break;
        }
        spanYs[j] = bYs; thOut[j] = newL; ikDeltas[j] = actL;
        if (j === 0 || hinged[j]) { if (j === 0) thIn[0] = newL; break; }
        thIn[j] = newL; curTrq = actL; j--;
      }
    }

    let px = px0, py = py0;
    const th0c = clip(thOut[k], -THETA_MAX, THETA_MAX);
    let vx = Math.cos(th0c), vy = Math.sin(th0c);
    const ds = lenK / MICRO_STEPS_BASE, dsN = 1.0 / MICRO_STEPS_BASE;
    const trX = [px], trY = [py], kaps = [kappa];
    const tel = [{ vx, vy, vcr: 0, u: 0, kap: kappa }];
    let jerkSq = 0, reached = false, stepDied = '';

    for (let st = 0; st < MAX_MICRO_STEPS; st++) {
      const rx = tx - px, ry = ty - py, dist = Math.max(Math.hypot(rx, ry), 1e-8);
      const rux = rx / dist, ruy = ry / dist;
      const relX = px - px0, relY = py - py0;
      const vCrossR = vx * ruy - vy * rux;
      const u = evalNeatJS(org.steer, [
        1.0, vx * rux + vy * ruy, vCrossR,
        vx * Tx + vy * Ty, vx * Ty - vy * Tx,
        clip((relX * Ty - relY * Tx) / lenK, -1, 1),
        clip((relX * Tx + relY * Ty) / lenK, -0.2, 1.2),
        clip(dist / lenK, 0, 2), kappa / KAPPA_MAX, clip(py, -0.2, 1.2), vy, chordBend
      ])[0];
      jerkSq += u * u * dsN;
      kappa = clip(kappa + u * STEER_JERK_MAX * dsN, -KAPPA_MAX, KAPPA_MAX);
      const newTh = clip(Math.atan2(vy, vx) + kappa * dsN, -THETA_MAX, THETA_MAX);
      vx = Math.cos(newTh); vy = Math.sin(newTh);
      const nx = px + ds * vx, ny = py + ds * vy;

      if (nx >= tx) {
        const fr = (tx - px) / Math.max(nx - px, 1e-12), yC = py + fr * (ny - py);
        if (yC < FLOOR_CRASH_Y) {
          trX.push(tx); trY.push(yC); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
          stepDied = 'floor_crash'; deathPt = [tx, yC]; partialProg = clip((px - px0) / Math.max(dxK, 1e-12), 0, 0.95); break;
        }
        const miss = Math.abs(yC - ty);
        if (miss <= GATE_RADIUS) {
          trX.push(tx); trY.push(yC); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
          const ml = trX.length, resY = ty - yC;
          if (ml > 2 && Math.abs(resY) > 1e-12) for (let i = 1; i < ml; i++) trY[i] += ((i / (ml - 1)) ** 2) * resY;
          trY[ml - 1] = ty;
          thIn[k + 1] = thOut[k + 1] = newTh;
          kappaArr = kappa;
          missErrors.push(miss); spanJerks.push(jerkSq);
          let infl = 0, ps = 0;
          for (const kv of kaps) { const s = kv > 0.25 ? 1 : (kv < -0.25 ? -1 : 0); if (s && ps && s !== ps) infl++; if (s) ps = s; }
          spanInfls.push(infl); reached = true; break;
        } else {
          trX.push(tx); trY.push(yC); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
          stepDied = 'missed_gate'; deathPt = [tx, yC];
          partialProg = clip(0.88 * Math.exp(-3.5 * Math.max(0, miss - GATE_RADIUS)), 0, 0.88); break;
        }
      }
      if (ny < FLOOR_CRASH_Y) {
        const ff = (py - FLOOR_CRASH_Y) / Math.max(py - ny, 1e-12);
        const fx = px + ff * (nx - px);
        trX.push(fx); trY.push(FLOOR_CRASH_Y); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
        stepDied = 'floor_crash'; deathPt = [fx, FLOOR_CRASH_Y]; partialProg = clip((fx - px0) / Math.max(dxK, 1e-12), 0, 0.95); break;
      }
      if (ny > CEIL_CRASH_Y) {
        trX.push(nx); trY.push(ny); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
        stepDied = 'ceil_crash'; deathPt = [nx, ny]; partialProg = clip((nx - px0) / Math.max(dxK, 1e-12), 0, 0.95); break;
      }
      px = nx; py = ny; trX.push(px); trY.push(py); kaps.push(kappa); tel.push({ vx, vy, vcr: vCrossR, u, kap: kappa });
    }
    if (!reached && !stepDied) { stepDied = 'stalled'; deathPt = [px, py]; partialProg = clip((px - px0) / Math.max(dxK, 1e-12), 0, 0.9); }
    spanXs.push(trX); spanYs.push(trY); spanLens.push(lenK); spanT.push([Tx, Ty]);
    if (recordFrames) {
      frames.push({
        step_idx: k + 1, reached, died: stepDied,
        span_xs: spanXs.map(a => a.slice()), span_ys: spanYs.map(a => a.slice()),
        hinged: hinged.slice(0, k + 2), ik_deltas: ikDeltas.slice(), death_pt: deathPt, tel
      });
    }
    if (!reached) { diedReason = stepDied; break; }
    dotsReached++;
  }

  const fx = [], fy = [];
  for (let i = 0; i < spanXs.length; i++) {
    const st = i === 0 ? 0 : 1;
    for (let j = st; j < spanXs[i].length; j++) { fx.push(spanXs[i][j]); fy.push(spanYs[i][j]); }
  }
  let yMin = Infinity, crashL2 = 0;
  for (let i = 0; i < fy.length; i++) {
    if (fy[i] < yMin) yMin = fy[i];
    if (i > 0) { const nm = Math.max(-0.5 * (fy[i - 1] + fy[i]), 0); crashL2 += nm * nm * Math.max(fx[i] - fx[i - 1], 0); }
  }
  const kTot = Math.max(n - 1, 1);
  let qSum = 0;
  for (let i = 0; i < missErrors.length; i++) {
    qSum += 0.52 / (1 + 0.16 * spanJerks[i] + 0.45 * spanInfls[i]) + 0.48 / (1 + 22 * missErrors[i]);
  }
  const nHinges = hinged.filter(Boolean).length;
  const survived = dotsReached === kTot;
  const score = (dotsReached + partialProg) / kTot + qSum / kTot + (survived ? 0.45 : 0) - Math.min(0.85, 0.12 * nHinges) - (yMin < -1e-4 ? 0.30 * Math.sqrt(crashL2) : 0);
  return { xs: fx, ys: fy, dotsReached, nTargets: kTot, survived, diedReason, deathPt, hinged, score, frames };
}

// =========================================================================
// Minimal Live In-Browser Single-Lineage NEAT Mutator (Starts at 0 Hidden!)
// =========================================================================
function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function cloneNetJS(net) {
  return {
    n_in: net.n_in, n_out: net.n_out,
    nodes: net.nodes.map(nd => ({ ...nd })),
    conns: net.conns.map(c => ({ ...c })),
  };
}
function cloneOrgJS(org) { return { steer: cloneNetJS(org.steer), ik: cloneNetJS(org.ik) }; }
function countHidden(org) {
  return org.steer.nodes.filter(n => n.kind === 'hidden').length + org.ik.nodes.filter(n => n.kind === 'hidden').length;
}
function countConns(org) {
  return org.steer.conns.filter(c => c.en).length + org.ik.conns.filter(c => c.en).length;
}
function createMinimalNetJS(nIn, nOut, density) {
  const nodes = [];
  for (let i = 0; i < nIn; i++) nodes.push({ id: i, kind: 'input', bias: 0, layer: 0 });
  for (let o = 0; o < nOut; o++) nodes.push({ id: nIn + o, kind: 'output', bias: randn() * 0.25, layer: 1 });
  const conns = [];
  for (let i = 0; i < nIn; i++) {
    for (let o = 0; o < nOut; o++) {
      if (Math.random() < density) conns.push({ in: i, out: nIn + o, w: randn() * 0.55, en: true });
    }
  }
  if (!conns.length) conns.push({ in: 0, out: nIn, w: randn() * 0.5, en: true });
  return { n_in: nIn, n_out: nOut, nodes, conns };
}
function createMinimalOrgJS() {
  return { steer: createMinimalNetJS(12, 1, 0.55), ik: createMinimalNetJS(10, 4, 0.35) };
}
function mutateNetJS(net) {
  for (const c of net.conns) {
    if (Math.random() < 0.78) {
      c.w = Math.random() < 0.12 ? clip(randn() * 1.4, -5, 5) : clip(c.w + randn() * 0.38, -5, 5);
    }
  }
  for (const nd of net.nodes) {
    if (nd.kind !== 'input' && Math.random() < 0.35) nd.bias = clip(nd.bias + randn() * 0.25, -3, 3);
  }
  // Add connection (feedforward respecting layer order)
  if (Math.random() < 0.32) {
    const existing = new Set(net.conns.map(c => c.in + ':' + c.out));
    const cands = [];
    for (const a of net.nodes) for (const b of net.nodes) {
      if (b.kind !== 'input' && a.layer < b.layer && !existing.has(a.id + ':' + b.id)) cands.push([a.id, b.id]);
    }
    if (cands.length) {
      const [src, dst] = cands[Math.floor(Math.random() * cands.length)];
      net.conns.push({ in: src, out: dst, w: randn() * 0.7, en: true });
    }
  }
  // Sprout a brand-new hidden neuron by splitting an enabled synapse!
  if (Math.random() < 0.16 && net.nodes.filter(n => n.kind === 'hidden').length < 8) {
    const enabled = net.conns.filter(c => c.en);
    if (enabled.length) {
      const c = enabled[Math.floor(Math.random() * enabled.length)];
      const nMap = new Map(net.nodes.map(n => [n.id, n]));
      const a = nMap.get(c.in), b = nMap.get(c.out);
      if (a && b && b.layer - a.layer > 1e-3) {
        c.en = false;
        const newId = Math.max(...net.nodes.map(n => n.id)) + 1;
        net.nodes.push({ id: newId, kind: 'hidden', bias: 0, layer: 0.5 * (a.layer + b.layer) });
        net.nodes.sort((x, y) => x.layer - y.layer || x.id - y.id);
        net.conns.push({ in: c.in, out: newId, w: 1.0, en: true });
        net.conns.push({ in: newId, out: c.out, w: c.w, en: true });
      }
    }
  }
}
function mutateOrgJS(parent) {
  const ch = cloneOrgJS(parent);
  mutateNetJS(ch.steer);
  mutateNetJS(ch.ik);
  return ch;
}

// =========================================================================
// Theme & Canvas Rendering Helpers
// =========================================================================
function getPalette() {
  const cs = getComputedStyle(document.documentElement);
  const isLight = document.documentElement.classList.contains('light');
  return {
    fg: cs.getPropertyValue('--foreground').trim() || (isLight ? '#0f172a' : '#f1f5f9'),
    muted: cs.getPropertyValue('--muted-foreground').trim() || '#94a3b8',
    isLight,
    canvasBg: isLight ? '#f8fafc' : '#090e1a',
    gridLine: isLight ? 'rgba(15,23,42,0.09)' : 'rgba(148,163,184,0.12)',
    floorBg: isLight ? 'rgba(239,68,68,0.09)' : 'rgba(239,68,68,0.12)',
    floorLine: '#ef4444',
    tail: isLight ? '#0284c7' : '#38bdf8',
    head: isLight ? '#d97706' : '#fbbf24',
    ikPulse: '#22d3ee',
    hinge: '#f97316',
    cubic: '#f43f5e',
    ghost: isLight ? 'rgba(15,23,42,0.22)' : 'rgba(148,163,184,0.25)',
    veil: isLight ? 'rgba(15,23,42,0.08)' : 'rgba(2,6,23,0.68)',
  };
}

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width)), h = Math.max(120, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function makePlotBox(w, h) {
  const padL = 44, padR = 16, padT = 16, padB = 28, pw = w - padL - padR, ph = h - padT - padB;
  const yMin = -0.20, yMax = 1.20;
  return {
    padL, padR, padT, padB, pw, ph, yMin, yMax,
    toX: t => padL + t * pw,
    toY: v => padT + (1 - (v - yMin) / (yMax - yMin)) * ph,
    fromXY: (px, py) => ({ tau: clip((px - padL) / pw, 0, 1), y: clip(yMin + (1 - (py - padT) / ph) * (yMax - yMin), 0, 1) }),
  };
}

function drawAxesAndFloor(ctx, box, pal) {
  ctx.fillStyle = pal.canvasBg;
  ctx.fillRect(0, 0, box.padL + box.pw + box.padR, box.padT + box.ph + box.padB);
  const y0 = box.toY(0), yBot = box.toY(box.yMin);
  ctx.fillStyle = pal.floorBg; ctx.fillRect(box.padL, y0, box.pw, yBot - y0);
  ctx.strokeStyle = pal.gridLine; ctx.lineWidth = 1; ctx.beginPath();
  for (let i = 0; i <= 4; i++) { const x = box.toX(i * 0.25); ctx.moveTo(x, box.padT); ctx.lineTo(x, yBot); }
  for (const yv of [0.25, 0.5, 0.75, 1.0]) { const y = box.toY(yv); ctx.moveTo(box.padL, y); ctx.lineTo(box.padL + box.pw, y); }
  ctx.stroke();
  ctx.strokeStyle = pal.floorLine; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(box.padL, y0); ctx.lineTo(box.padL + box.pw, y0); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const yv of [0, 0.5, 1.0]) ctx.fillText(yv.toFixed(1), box.padL - 6, box.toY(yv));
  ctx.fillStyle = pal.floorLine; ctx.fillText('y<0', box.padL - 6, box.toY(-0.10));
  ctx.fillStyle = pal.muted; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const tv of [0, 0.25, 0.5, 0.75, 1.0]) ctx.fillText(tv.toFixed(2), box.toX(tv), yBot + 5);
}

function strokePoly(ctx, xs, ys, box, color, lw, dash = []) {
  if (!xs.length) return;
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    const px = box.toX(xs[i]), py = box.toY(clip(ys[i], box.yMin, box.yMax));
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke(); ctx.restore();
}

function drawArrow(ctx, x1, y1, x2, y2, color, lw = 2) {
  const ang = Math.atan2(y2 - y1, x2 - x1), hl = 8;
  ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(ang - 0.4), y2 - hl * Math.sin(ang - 0.4));
  ctx.lineTo(x2 - hl * Math.cos(ang + 0.4), y2 - hl * Math.sin(ang + 0.4));
  ctx.closePath(); ctx.fill(); ctx.restore();
}

const STEER_IN_L = ['1','v·r','v×r','v·T','v×T','lat','prg','dst','kap','y','vy','bnd'];
const STEER_OUT_L = ['u'];
const IK_IN_L = ['1','v·T','v×T','bnd','zig','dL','y','y+1','Ty','tl'];
const IK_OUT_L = ['nck','ik','hng','k0'];

function drawBrainOnCanvas(canvasId, statsId, brain, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById(canvasId));
  ctx.fillStyle = pal.canvasBg; ctx.fillRect(0, 0, w, h);
  const nHid = countHidden(brain), nCon = countConns(brain);
  document.getElementById(statsId).textContent = `${nHid} hidden | ${nCon} synapses`;
  function drawSub(net, x0, x1, title, inL, outL) {
    const pos = new Map(), groups = new Map();
    for (const nd of net.nodes) { const k = nd.layer.toFixed(3); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(nd); }
    const padY = 24, uH = h - padY - 10;
    for (const [k, arr] of groups.entries()) {
      const px = x0 + parseFloat(k) * (x1 - x0);
      arr.forEach((nd, i) => pos.set(nd.id, [px, padY + ((i + 0.5) / arr.length) * uH, nd.kind]));
    }
    ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText(title, 0.5 * (x0 + x1), 13);
    for (const c of net.conns) {
      if (!c.en) continue;
      const p1 = pos.get(c.in), p2 = pos.get(c.out); if (!p1 || !p2) continue;
      const mag = Math.min(1, Math.abs(c.w) / 2.2);
      ctx.strokeStyle = c.w >= 0 ? `rgba(56,189,248,${0.18 + 0.72 * mag})` : `rgba(244,63,94,${0.18 + 0.72 * mag})`;
      ctx.lineWidth = 0.6 + 2.0 * mag;
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    }
    ctx.font = '12px ui-monospace, monospace'; ctx.textBaseline = 'middle';
    for (const [nid, [px, py, kind]] of pos.entries()) {
      ctx.beginPath(); ctx.arc(px, py, kind === 'hidden' ? 5.4 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = kind === 'hidden' ? '#c084fc' : (kind === 'output' ? pal.head : pal.fg); ctx.fill();
      if (kind === 'hidden') { ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2; ctx.stroke(); }
      else if (kind === 'input' && inL[nid]) { ctx.fillStyle = pal.muted; ctx.textAlign = 'right'; ctx.fillText(inL[nid], px - 6, py); }
      else if (kind === 'output' && outL[nid - net.n_in]) { ctx.fillStyle = pal.head; ctx.textAlign = 'left'; ctx.fillText(outL[nid - net.n_in], px + 6, py); }
    }
  }
  ctx.strokeStyle = pal.gridLine; ctx.beginPath(); ctx.moveTo(w * 0.50, 8); ctx.lineTo(w * 0.50, h - 8); ctx.stroke();
  drawSub(brain.steer, 36, w * 0.44, `2D Steer (${brain.steer.nodes.filter(n => n.kind === 'hidden').length}h)`, STEER_IN_L, STEER_OUT_L);
  drawSub(brain.ik, w * 0.60, w - 34, `Neck/IK (${brain.ik.nodes.filter(n => n.kind === 'hidden').length}h)`, IK_IN_L, IK_OUT_L);
}

// =========================================================================
// Shared Live Dot-by-Dot Organism Renderer (NEVER draws unseen global curve!)
// =========================================================================
function drawDotByDotFrame(ctx, box, pal, taus, yn, sp, frameIdx, subT, opts) {
  drawAxesAndFloor(ctx, box, pal);
  const frames = sp.frames;
  if (!frames.length) return { vx: 0, vy: 0, vcr: 0, u: 0, kap: 0, maxIkDeg: 0 };

  const fi = Math.min(frames.length - 1, frameIdx);
  const fr = frames[fi];
  const prevFr = fi > 0 ? frames[fi - 1] : null;
  const headTarget = fr.step_idx;
  const xScale = opts.xScale || 1.0, yScale = opts.yScale || 1.0;

  if (opts.cubicGrid && opts.cubicY) {
    strokePoly(ctx, opts.cubicGrid, opts.cubicY, box, pal.cubic, 1.2, [5, 4]);
  }
  if (opts.ghostX && opts.ghostY && opts.ghostX.length) {
    strokePoly(ctx, opts.ghostX, opts.ghostY, box, pal.ghost, 1.5, [4, 4]);
  }

  // Unseen Future Veil: dots > headTarget do NOT exist yet!
  if (opts.showVeil && headTarget < taus.length - 1) {
    const vx = box.toX(taus[headTarget] * xScale) + 8;
    ctx.fillStyle = pal.veil;
    ctx.fillRect(vx, box.padT, box.padL + box.pw - vx, box.ph);
    ctx.strokeStyle = pal.muted; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(vx, box.padT); ctx.lineTo(vx, box.padT + box.ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText('UNSEEN FUTURE', Math.min(vx + 8, box.padL + box.pw - 108), box.padT + 8);
  }

  // 1D Reference Line Vector T_k = P_{k+1} - P_k (the ONLY forward hint he gets!)
  const k = headTarget - 1;
  drawArrow(
    ctx,
    box.toX(taus[k] * xScale), box.toY(yn[k] * yScale),
    box.toX(taus[k + 1] * xScale), box.toY(yn[k + 1] * yScale),
    'rgba(251,191,36,0.55)', 1.8
  );

  // Phase split: first 28% (when k >= 1) animates backward IK tail flex, rest drives head forward!
  const hasBend = k >= 1 && Math.max(...fr.ik_deltas.map(Math.abs), 0) > 0.005;
  const bendSplit = hasBend ? 0.28 : 0.0;
  const bendT = bendSplit > 0 ? Math.min(1, subT / bendSplit) : 1.0;
  const driveT = subT <= bendSplit ? 0.0 : Math.min(1, (subT - bendSplit) / Math.max(1 - bendSplit, 1e-6));

  // Already-grown tail spans (elastically flexing backward during bendT!)
  const nPrev = fr.span_xs.length - 1;
  for (let j = 0; j < nPrev; j++) {
    const sx = fr.span_xs[j].map(v => v * xScale);
    const syNew = fr.span_ys[j];
    const syOld = (prevFr && prevFr.span_ys[j] && prevFr.span_ys[j].length === syNew.length) ? prevFr.span_ys[j] : syNew;
    const syCur = syNew.map((v, idx) => (syOld[idx] + bendT * (v - syOld[idx])) * yScale);
    const ikMag = Math.min(1, Math.abs(fr.ik_deltas[j] || 0) * 3.5) * Math.sin(bendT * Math.PI);
    strokePoly(ctx, sx, syCur, box, ikMag > 0.06 ? pal.ikPulse : pal.tail, 2.6 + 2.2 * ikMag);
  }

  // Active growing head span advancing micro-step by micro-step through open space!
  const actX = fr.span_xs[nPrev], actY = fr.span_ys[nPrev];
  const fIdxTip = Math.min(actX.length - 1, Math.max(0, Math.floor(driveT * (actX.length - 1))));
  const showX = actX.slice(0, fIdxTip + 1).map(v => v * xScale);
  const showY = actY.slice(0, fIdxTip + 1).map(v => v * yScale);
  const isDyingNow = !fr.reached && driveT >= 0.96;
  strokePoly(ctx, showX, showY, box, isDyingNow ? '#ef4444' : pal.head, 3.0);

  // Target checkpoint gate bracket at P_{k+1}
  const gx = box.toX(taus[headTarget] * xScale);
  ctx.strokeStyle = 'rgba(251,191,36,0.65)'; ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(gx, box.toY(Math.min(1.18, (yn[headTarget] + GATE_RADIUS) * yScale)));
  ctx.lineTo(gx, box.toY(Math.max(box.yMin, (yn[headTarget] - GATE_RADIUS) * yScale)));
  ctx.stroke();

  // Live growing head dot + 2D velocity vector arrow v + faint target vector r!
  const tipX = actX[fIdxTip] * xScale, tipY = actY[fIdxTip] * yScale;
  const tipPx = box.toX(tipX), tipPy = box.toY(clip(tipY, box.yMin, box.yMax));
  const telPt = fr.tel[Math.min(fr.tel.length - 1, fIdxTip)] || { vx: 1, vy: 0, vcr: 0, u: 0, kap: 0 };

  if (!isDyingNow) {
    // Faint dashed vector r = P_{k+1} - p from head to target
    ctx.save(); ctx.strokeStyle = 'rgba(251,191,36,0.35)'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(tipPx, tipPy); ctx.lineTo(gx, box.toY(yn[headTarget] * yScale)); ctx.stroke(); ctx.restore();
    // Glowing 2D velocity vector v arrow on the head
    const vn = Math.hypot(telPt.vx, telPt.vy) || 1;
    drawArrow(ctx, tipPx, tipPy, tipPx + (telPt.vx / vn) * 28, tipPy - (telPt.vy / vn) * 28, pal.ikPulse, 2.4);
    ctx.fillStyle = pal.head; ctx.strokeStyle = pal.canvasBg; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(tipPx, tipPy, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  } else {
    // Red pulsing X death mark right where he missed the gate or hit y < 0!
    ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 3.0;
    ctx.beginPath();
    ctx.moveTo(tipPx - 8, tipPy - 8); ctx.lineTo(tipPx + 8, tipPy + 8);
    ctx.moveTo(tipPx + 8, tipPy - 8); ctx.lineTo(tipPx - 8, tipPy + 8);
    ctx.stroke();
  }

  // Backward IK ripple rings on flexing tail joints
  if (bendT > 0 && bendT < 1) {
    for (let j = 0; j < fr.ik_deltas.length; j++) {
      const d = Math.abs(fr.ik_deltas[j] || 0);
      if (d > 0.015) {
        const pulse = Math.sin(bendT * Math.PI);
        ctx.strokeStyle = `rgba(34,211,238,${0.85 * pulse})`; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(box.toX(taus[j] * xScale), box.toY(yn[j] * yScale), 6 + 18 * Math.min(1, d * 2.5) * pulse, 0, Math.PI * 2); ctx.stroke();
      }
    }
  }

  // Draw dots (ONLY reached dots + single next target bright; unseen dots hidden/faint)
  for (let i = 0; i < taus.length; i++) {
    const seen = i <= headTarget;
    if (!seen && opts.showVeil) continue;
    const px = box.toX(taus[i] * xScale), py = box.toY(yn[i] * yScale);
    if (fr.hinged[i]) {
      ctx.save(); ctx.translate(px, py); ctx.rotate(Math.PI / 4);
      ctx.fillStyle = pal.hinge; ctx.fillRect(-5.5, -5.5, 11, 11); ctx.restore();
    } else {
      ctx.fillStyle = i === headTarget ? pal.head : (seen ? pal.fg : pal.muted);
      ctx.strokeStyle = pal.canvasBg; ctx.lineWidth = 1.8;
      ctx.globalAlpha = seen ? 1.0 : 0.30;
      ctx.beginPath(); ctx.arc(px, py, i === headTarget ? 5.5 : 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.globalAlpha = 1.0;
    }
  }
  const maxIkDeg = Math.max(...fr.ik_deltas.map(Math.abs), 0) * 180 / Math.PI;
  return { vx: telPt.vx, vy: telPt.vy, vcr: telPt.vcr, u: telPt.u, kap: telPt.kap, maxIkDeg };
}

// =========================================================================
// Tab 1 State: Real-Time Dot-by-Dot Evolution Playback (Starts at Gen 0!)
// =========================================================================
let activeTab = 'evolve';
let caseIdx = DATA.cases.findIndex(c => c.id === 'damped_wave');
if (caseIdx < 0) caseIdx = 0;
let genIdx = 0;
let evPlaying = true;
let evFrameIdx = 0;
let evSubT = 0;
let evPhase = 'drive'; // 'drive' | 'hold'
let evHoldTimer = 0;
let evCurSpine = null;
let bestGhost = { reached: -1, xs: [], ys: [] };

const genSlider = document.getElementById('genSlider');
genSlider.max = Math.max(0, DATA.lineage.length - 1);
genSlider.value = 0;

const lastH = DATA.history[DATA.history.length - 1];
document.getElementById('metaBadge').textContent =
  `1 Guy | ${lastH.gen + 1} gens | ${(lastH.val_comp * 100).toFixed(0)}% val dots | ${lastH.champ_hidden} hidden`;

function startGeneration(idx, resetGhost = false) {
  genIdx = clip(idx, 0, DATA.lineage.length - 1);
  genSlider.value = String(genIdx);
  if (resetGhost) bestGhost = { reached: -1, xs: [], ys: [] };
  const cs = DATA.cases[caseIdx];
  const entry = DATA.lineage[genIdx];
  evCurSpine = growSpineJS(cs.tau, cs.yn, entry.brain, true);
  evFrameIdx = 0;
  evSubT = 0;
  evPhase = 'drive';
  evHoldTimer = 0;
}

function drawHistoryChart(entry, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById('histCanvas'));
  ctx.fillStyle = pal.canvasBg; ctx.fillRect(0, 0, w, h);
  const hist = DATA.history;
  document.getElementById('histStats').textContent = `val ${(entry.val_comp * 100).toFixed(0)}% | alive ${(entry.val_alive * 100).toFixed(0)}%`;
  const padL = 42, padR = 32, padT = 14, padB = 20, pw = w - padL - padR, ph = h - padT - padB;
  const maxH = Math.max(2, ...hist.map(r => r.champ_hidden)), maxG = Math.max(1, hist[hist.length - 1].gen);
  const gx = g => padL + (g / maxG) * pw, py = v => padT + (1 - clip(v, 0, 1)) * ph, hy = v => padT + (1 - v / maxH) * ph;
  // Hidden neurons (purple)
  ctx.strokeStyle = 'rgba(192,132,252,0.85)'; ctx.lineWidth = 1.6; ctx.beginPath();
  hist.forEach((r, i) => { if (i === 0) ctx.moveTo(gx(r.gen), hy(r.champ_hidden)); else ctx.lineTo(gx(r.gen), hy(r.champ_hidden)); }); ctx.stroke();
  // Full-track alive % (emerald)
  ctx.strokeStyle = 'rgba(16,185,129,0.75)'; ctx.lineWidth = 1.6; ctx.beginPath();
  hist.forEach((r, i) => { if (i === 0) ctx.moveTo(gx(r.gen), py(r.val_alive)); else ctx.lineTo(gx(r.gen), py(r.val_alive)); }); ctx.stroke();
  // Dots reached % (cyan)
  ctx.strokeStyle = pal.tail; ctx.lineWidth = 2.0; ctx.beginPath();
  hist.forEach((r, i) => { if (i === 0) ctx.moveTo(gx(r.gen), py(r.val_comp)); else ctx.lineTo(gx(r.gen), py(r.val_comp)); }); ctx.stroke();
  // Active generation cursor
  const cx = gx(entry.gen);
  ctx.strokeStyle = pal.head; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'right';
  ctx.fillText('100%', padL - 4, padT + 6); ctx.fillText('0%', padL - 4, padT + ph);
  ctx.fillStyle = '#c084fc'; ctx.textAlign = 'left'; ctx.fillText(`${maxH}h`, padL + pw + 4, padT + 6);
}

function renderEvolveTab() {
  const pal = getPalette();
  const cs = DATA.cases[caseIdx];
  const entry = DATA.lineage[genIdx];
  if (!evCurSpine) startGeneration(genIdx, true);

  document.getElementById('genLabel').textContent = `Gen ${entry.gen}`;
  document.getElementById('caseTitle').textContent = `${cs.title} — Gen ${entry.gen} Single Organism`;

  const fr = evCurSpine.frames[Math.min(evCurSpine.frames.length - 1, evFrameIdx)];
  const targetIdx = fr ? fr.step_idx : 1;
  document.getElementById('liveCaption').textContent =
    `At P_${targetIdx - 1}: sees ONLY [P_0..P_${targetIdx - 1}] behind him + 1D line T_${targetIdx - 1} -> P_${targetIdx}.`;

  const badge = document.getElementById('liveBadge');
  if (evPhase === 'hold') {
    if (evCurSpine.survived) {
      badge.textContent = `SURVIVED ALL ${evCurSpine.nTargets} DOTS!`;
      badge.style.color = '#10b981';
    } else {
      badge.textContent = `DIED at P${targetIdx}: ${evCurSpine.diedReason.replace('_', ' ')}`;
      badge.style.color = '#ef4444';
    }
  } else {
    badge.textContent = `Driving P${targetIdx - 1} -> P${targetIdx} (${evFrameIdx}/${evCurSpine.nTargets} hit)`;
    badge.style.color = pal.head;
  }

  const { ctx, w, h } = setupCanvas(document.getElementById('mainCanvas'));
  const box = makePlotBox(w, h);
  const tel = drawDotByDotFrame(ctx, box, pal, cs.tau, cs.yn, evCurSpine, evFrameIdx, evSubT, {
    showVeil: document.getElementById('chkVeil').checked,
    ghostX: document.getElementById('chkGhost').checked ? bestGhost.xs : null,
    ghostY: document.getElementById('chkGhost').checked ? bestGhost.ys : null,
    cubicGrid: document.getElementById('chkCubic').checked ? DATA.grid : null,
    cubicY: document.getElementById('chkCubic').checked ? cs.baselines.cubic : null,
  });

  document.getElementById('vecReadout').textContent =
    `v=(${tel.vx.toFixed(2)}, ${tel.vy >= 0 ? '+' : ''}${tel.vy.toFixed(2)}) | v×r=${tel.vcr >= 0 ? '+' : ''}${tel.vcr.toFixed(2)} | steer u=${tel.u >= 0 ? '+' : ''}${tel.u.toFixed(2)} | κ=${tel.kap >= 0 ? '+' : ''}${tel.kap.toFixed(2)}`;
  document.getElementById('ikReadout').textContent = `Tail IK: ${tel.maxIkDeg.toFixed(1)}°`;

  drawBrainOnCanvas('brainCanvas', 'brainStats', entry.brain, pal);
  drawHistoryChart(entry, pal);
}

// =========================================================================
// Tab 2 State: Sandbox + Live In-Browser Single-Lineage NEAT Evolution!
// =========================================================================
const SB_PRESETS = {
  pk: [[0,0],[0.06,0.45],[0.12,0.88],[0.26,0.92],[0.45,0.58],[0.70,0.28],[1.0,0.08]],
  cliff: [[0,1],[0.333,0],[0.667,0],[1.0,0]],
  switch: [[0,0],[0.08,0.52],[0.18,0.85],[0.30,0.96],[0.40,1.0],[0.46,0.62],[0.56,0.34],[0.72,0.14],[1.0,0.04]],
  wave: [[0,0.95],[0.14,0.35],[0.26,0.06],[0.40,0.62],[0.54,0.68],[0.68,0.24],[0.84,0.48],[1.0,0.36]],
  exp: [[0,1.0],[0.083,0.638],[0.194,0.350],[0.361,0.142],[0.611,0.037],[1.0,0.005]],
};
let sbDots = SB_PRESETS.pk.map(p => [...p]);
let sbMode = 'champ'; // 'champ' | 'live_evo'
let sbBrain = DATA.champion;
let sbGen = 0;
let sbSpine = null;
let sbFrameIdx = 0;
let sbSubT = 0;
let sbPhase = 'drive';
let sbHold = 0;
let sbBestScore = -1e9;
let sbTMax = 1.0, sbYMax = 1.0, sbTaus = [], sbYn = [];

function startSandboxRun(brain, resetEvo = false) {
  sbBrain = brain;
  if (sbDots.length < 2) { sbSpine = null; return; }
  sbTMax = Math.max(sbDots[sbDots.length - 1][0], 1e-6);
  sbYMax = Math.max(...sbDots.map(d => d[1]), 1e-6);
  sbTaus = sbDots.map(d => d[0] / sbTMax);
  sbYn = sbDots.map(d => d[1] / sbYMax);
  sbSpine = growSpineJS(sbTaus, sbYn, sbBrain, true);
  if (resetEvo) sbBestScore = sbSpine.score;
  sbFrameIdx = 0; sbSubT = 0; sbPhase = 'drive'; sbHold = 0;
}

function stepLiveBrowserEvolution() {
  // True single-lineage (1 + 14) NEAT mutation step directly in browser!
  let bestCand = sbBrain, bestSc = sbBestScore;
  for (let i = 0; i < 14; i++) {
    const cand = mutateOrgJS(sbBrain);
    const sp = growSpineJS(sbTaus, sbYn, cand, false);
    if (sp.score > bestSc) { bestSc = sp.score; bestCand = cand; }
  }
  sbGen++;
  sbBestScore = bestSc;
  startSandboxRun(bestCand, false);
}

function renderSandboxTab() {
  const pal = getPalette();
  const { ctx, w, h } = setupCanvas(document.getElementById('sbCanvas'));
  const box = makePlotBox(w, h);

  if (sbDots.length < 2 || !sbSpine) {
    drawAxesAndFloor(ctx, box, pal);
    for (const [tx, ty] of sbDots) {
      ctx.fillStyle = pal.fg; ctx.strokeStyle = pal.canvasBg; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(box.toX(tx), box.toY(ty), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    document.getElementById('sbStatus').textContent = 'Click to place at least 2 dots';
    drawBrainOnCanvas('sbBrainCanvas', 'sbBrainStats', sbBrain, pal);
    return;
  }

  drawDotByDotFrame(ctx, box, pal, sbTaus, sbYn, sbSpine, sbFrameIdx, sbSubT, {
    showVeil: true, xScale: sbTMax, yScale: sbYMax,
  });

  const prefix = sbMode === 'live_evo' ? `LIVE Gen ${sbGen}` : 'Evolved Champion';
  if (sbPhase === 'hold') {
    document.getElementById('sbStatus').textContent = sbSpine.survived
      ? `${prefix} — SURVIVED ALL ${sbSpine.nTargets} DOTS!`
      : `${prefix} — DIED at P${sbSpine.dotsReached + 1} (${sbSpine.diedReason})`;
  } else {
    document.getElementById('sbStatus').textContent = `${prefix} — Driving dot ${sbFrameIdx + 1}/${sbSpine.nTargets}`;
  }
  drawBrainOnCanvas('sbBrainCanvas', 'sbBrainStats', sbBrain, pal);
}

// =========================================================================
// Main 60fps Real-Time Animation Loop
// =========================================================================
let lastTs = performance.now();
function tick(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;

  if (activeTab === 'evolve') {
    const spd = parseFloat(document.getElementById('speedSel').value);
    if (evPlaying && evCurSpine && evCurSpine.frames.length) {
      if (evPhase === 'drive') {
        // Real-time pace: ~0.60s per dot span at 1x so you see every turn + IK tail flex!
        evSubT += dt * 1.65 * spd;
        if (evSubT >= 1.0) {
          const fr = evCurSpine.frames[evFrameIdx];
          if (fr.reached && evFrameIdx < evCurSpine.frames.length - 1) {
            evFrameIdx++;
            evSubT = 0;
          } else {
            evSubT = 1.0;
            evPhase = 'hold';
            evHoldTimer = evCurSpine.survived ? (1.15 / Math.sqrt(spd)) : (0.55 / Math.sqrt(spd));
            if (evCurSpine.dotsReached > bestGhost.reached) {
              bestGhost = { reached: evCurSpine.dotsReached, xs: evCurSpine.xs.slice(), ys: evCurSpine.ys.slice() };
            }
          }
        }
      } else {
        evHoldTimer -= dt;
        if (evHoldTimer <= 0) {
          if (genIdx < DATA.lineage.length - 1) {
            startGeneration(genIdx + 1, false);
          } else {
            // Reached the final evolved champion cleanly — hold completed result (user can Replay!)
            evPlaying = false;
            document.getElementById('playBtn').textContent = 'Replay Gen 0';
          }
        }
      }
    }
    renderEvolveTab();
  } else {
    if (sbSpine && sbSpine.frames.length) {
      const sbSpd = sbMode === 'live_evo' ? 2.4 : 1.55;
      if (sbPhase === 'drive') {
        sbSubT += dt * sbSpd;
        if (sbSubT >= 1.0) {
          const fr = sbSpine.frames[sbFrameIdx];
          if (fr.reached && sbFrameIdx < sbSpine.frames.length - 1) {
            sbFrameIdx++; sbSubT = 0;
          } else {
            sbSubT = 1.0; sbPhase = 'hold';
            sbHold = sbMode === 'live_evo' ? (sbSpine.survived ? 1.0 : 0.25) : 1.5;
          }
        }
      } else if (sbMode === 'live_evo') {
        sbHold -= dt;
        if (sbHold <= 0 && (!sbSpine.survived || sbGen < 45)) {
          stepLiveBrowserEvolution();
        }
      }
    }
    renderSandboxTab();
  }
  requestAnimationFrame(tick);
}

// =========================================================================
// Controls & Event Wiring
// =========================================================================
function buildCaseBar() {
  const bar = document.getElementById('caseBar');
  bar.innerHTML = '';
  DATA.cases.forEach((c, idx) => {
    const b = document.createElement('button');
    b.className = 'pill-btn text-xs px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)] whitespace-nowrap cursor-pointer transition';
    b.textContent = c.title; b.dataset.active = idx === caseIdx ? 'true' : 'false';
    b.onclick = () => {
      caseIdx = idx; buildCaseBar();
      evPlaying = true; document.getElementById('playBtn').textContent = 'Pause';
      startGeneration(0, true);
    };
    bar.appendChild(b);
  });
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.onclick = () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach(b => b.dataset.active = b === btn ? 'true' : 'false');
    document.getElementById('panel-evolve').classList.toggle('hidden', activeTab !== 'evolve');
    document.getElementById('panel-sandbox').classList.toggle('hidden', activeTab !== 'sandbox');
    if (activeTab === 'sandbox' && !sbSpine) { sbMode = 'champ'; startSandboxRun(DATA.champion, false); }
  };
});

document.getElementById('playBtn').onclick = () => {
  if (!evPlaying && genIdx >= DATA.lineage.length - 1 && evPhase === 'hold') {
    evPlaying = true; document.getElementById('playBtn').textContent = 'Pause';
    startGeneration(0, true); return;
  }
  evPlaying = !evPlaying;
  document.getElementById('playBtn').textContent = evPlaying ? 'Pause' : 'Play';
};
document.getElementById('restartBtn').onclick = () => {
  evPlaying = true; document.getElementById('playBtn').textContent = 'Pause';
  startGeneration(0, true);
};
document.getElementById('prevGenBtn').onclick = () => { startGeneration(Math.max(0, genIdx - 1), false); };
document.getElementById('nextGenBtn').onclick = () => { startGeneration(Math.min(DATA.lineage.length - 1, genIdx + 1), false); };
genSlider.oninput = () => { startGeneration(parseInt(genSlider.value, 10), false); };

document.querySelectorAll('.sb-preset').forEach(btn => btn.onclick = () => {
  sbDots = SB_PRESETS[btn.dataset.preset].map(p => [...p]);
  sbMode = 'champ'; startSandboxRun(DATA.champion, false);
});
document.getElementById('sbRunChampBtn').onclick = () => { sbMode = 'champ'; startSandboxRun(DATA.champion, false); };
document.getElementById('sbLiveEvoBtn').onclick = () => {
  sbMode = 'live_evo'; sbGen = 0; startSandboxRun(createMinimalOrgJS(), true);
};
document.getElementById('sbUndoBtn').onclick = () => { if (sbDots.length) sbDots.pop(); startSandboxRun(sbBrain, sbMode === 'live_evo'); };
document.getElementById('sbClearBtn').onclick = () => { sbDots = []; sbSpine = null; };
document.getElementById('sbCanvas').addEventListener('pointerdown', ev => {
  const rect = ev.target.getBoundingClientRect();
  const pt = makePlotBox(rect.width, rect.height).fromXY(ev.clientX - rect.left, ev.clientY - rect.top);
  if (sbDots.some(d => Math.abs(d[0] - pt.tau) < 0.015)) return;
  sbDots.push([pt.tau, pt.y]); sbDots.sort((a, b) => a[0] - b[0]);
  sbMode = 'champ'; startSandboxRun(DATA.champion, false);
});

buildCaseBar();
startGeneration(0, true);
requestAnimationFrame(tick);
window.addEventListener('themechange', () => { if (activeTab === 'evolve') renderEvolveTab(); else renderSandboxTab(); });
</script>
</body>
</html>
"""


def build_evolution_studio_html(replay: dict[str, Any]) -> str:
    """Embed recorded single-organism v3 lineage JSON into standalone live HTML5 Studio."""
    payload = json.dumps(replay, separators=(",", ":"))
    return _HTML_TEMPLATE.replace("__HADRON_REPLAY_JSON__", payload)


def render_evolution_studio(replay_path: Path, out_html: Path) -> Path:
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    html = build_evolution_studio_html(replay)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
