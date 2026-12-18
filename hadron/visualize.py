"""Hadron Evolution Studio v2: Interactive HTML5 Canvas Visualizer for True 2D Vector FK/IK.

Three modes:
1. Evolution Timelapse (Gen 0 -> Gen N): watch 30+ organisms sprout from P_0,
   miss early dots or crash red into y < 0 with X death sparks, and progressively
   evolve dot-by-dot survival across all 6 Gauntlet curves while the dual NEAT
   brain (2D Vector Steering + Tail IK) literally grows hidden neurons!
2. Causal FK/IK Vector Growth Replay: watch the champion grow one dot at a time
   showing the unseen-future veil, the glowing 1D reference vector T_k, its live
   velocity heading arrow v, and backward elastic IK flexing of already-grown tail trails!
3. Live Interactive Dot Sandbox: exact JavaScript port of Hadron's 2D vector
   steering + IK engine running the evolved NEAT ecosystem live as you drop dots!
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
<title>Hadron Evolution Studio — 2D Vector FK/IK</title>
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

  <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div class="min-w-0">
      <div class="flex items-center gap-2 flex-wrap">
        <h1 class="text-base sm:text-lg font-semibold tracking-tight">Hadron Evolution Studio (2D Vector FK/IK)</h1>
        <span id="metaBadge" class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)]">Zero Curve Fitting</span>
      </div>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
        True dot-by-dot 2D vector steering (real misses &amp; floor deaths) + pinned-joint backward IK tail bending + NEAT growth
      </p>
    </div>
    <div class="flex items-center gap-1.5 flex-wrap">
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="evolve" data-active="true">1. Evolution Timelapse</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="growth" data-active="false">2. Causal FK/IK Growth</button>
      <button class="tab-btn text-xs font-medium px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] cursor-pointer transition" data-tab="sandbox" data-active="false">3. Live Dot Sandbox</button>
    </div>
  </div>

  <!-- TAB 1: EVOLUTION TIMELAPSE -->
  <section id="panel-evolve" class="space-y-3">
    <div id="evolveCaseBar" class="flex items-center gap-1.5 overflow-x-auto pb-1"></div>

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
          <option value="600" selected>1x</option>
          <option value="240">2.5x</option>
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

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <div>
            <div id="evCaseTitle" class="text-sm font-semibold"></div>
            <div id="evCaseSub" class="text-xs text-[var(--muted-foreground)]"></div>
          </div>
          <div id="evSurvStat" class="text-xs font-mono"></div>
        </div>
        <div class="w-full overflow-hidden rounded border border-[var(--border)]">
          <canvas id="evCanvas" class="w-full" style="height:360px"></canvas>
        </div>
        <div id="evScoreboard" class="overflow-x-auto text-xs font-mono pt-1"></div>
      </div>

      <div class="lg:col-span-5 flex flex-col gap-3 min-w-0">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Champion NEAT Brain (Vector Steer + Tail IK)</span>
            <span id="brainStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="brainCanvas" class="w-full" style="height:235px"></canvas>
          </div>
          <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)]">
            <span>Purple = sprouted hidden neurons</span>
            <span>Cyan = +w, Coral = -w</span>
          </div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Survival Progress (Dots Reached % &amp; Hidden Growth)</span>
            <span id="histStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="w-full overflow-hidden rounded border border-[var(--border)]">
            <canvas id="histCanvas" class="w-full" style="height:140px"></canvas>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: CAUSAL FK/IK GROWTH REPLAY -->
  <section id="panel-growth" class="hidden space-y-3">
    <div id="growthCaseBar" class="flex items-center gap-1.5 overflow-x-auto pb-1"></div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <button id="grPlayBtn" class="px-3 py-1.5 rounded font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Play Growth</button>
      <button id="grResetBtn" class="px-2.5 py-1.5 rounded border border-[var(--border)] cursor-pointer">Reset to P0</button>
      <label class="flex items-center gap-2 flex-1 min-w-[160px]">
        <span class="font-mono whitespace-nowrap" id="grStepLabel">Target P1</span>
        <input id="grSlider" type="range" min="0" max="100" value="0" class="w-full accent-[var(--primary)]" />
      </label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkVecT" type="checkbox" checked class="accent-[var(--primary)]" />1D Line T_k</label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkVeil" type="checkbox" checked class="accent-[var(--primary)]" />Unseen Future Veil</label>
      <label class="flex items-center gap-1 cursor-pointer"><input id="chkGrBase" type="checkbox" class="accent-[var(--primary)]" />Baselines</label>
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

  <!-- TAB 3: LIVE INTERACTIVE SANDBOX -->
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
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkSbSpecies" type="checkbox" checked class="accent-[var(--primary)]" />All Species</label>
        <label class="flex items-center gap-1 cursor-pointer"><input id="chkSbValley" type="checkbox" checked class="accent-[var(--primary)]" />Valley</label>
        <button id="sbUndoBtn" class="px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer">Undo Dot</button>
        <button id="sbClearBtn" class="px-2.5 py-1 rounded border border-[var(--border)] cursor-pointer">Clear</button>
      </div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between flex-wrap gap-2 text-xs">
        <span class="font-semibold">Click anywhere in [0, 1] x [0, 1] to place dots — watch the evolved 2D vector NEAT ecosystem drive dot-by-dot &amp; flex its tail!</span>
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
// Exact JS Port of Hadron v2 2D Vector FK/IK Physics + NEAT Evaluation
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

function growSpineJS(taus, yDots, org, recordFrames = false) {
  const n = taus.length;
  const spanXs = [], spanYs = [], spanLens = [], spanT = [];
  const thIn = new Array(n).fill(0), thOut = new Array(n).fill(0);
  const hinged = new Array(n).fill(false);
  const missErrors = [], spanJerks = [], spanInfls = [], frames = [];
  let dotsReached = 0, diedReason = 'survived', deathPt = null, kappaArr = 0.0;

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
      thOut[k] = clip(oldThK + (0.72 + 0.28 * oNeck) * (phiK - oldThK), -THETA_MAX, THETA_MAX);
      kappa = clip(1.2 * oK0, -KAPPA_MAX, KAPPA_MAX);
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
    let jerkSq = 0, reached = false, stepDied = '';

    for (let st = 0; st < MAX_MICRO_STEPS; st++) {
      const rx = tx - px, ry = ty - py, dist = Math.max(Math.hypot(rx, ry), 1e-8);
      const rux = rx / dist, ruy = ry / dist;
      const relX = px - px0, relY = py - py0;
      const u = evalNeatJS(org.steer, [
        1.0, vx * rux + vy * ruy, vx * ruy - vy * rux,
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
        if (yC < FLOOR_CRASH_Y) { trX.push(tx); trY.push(yC); stepDied = 'floor_crash'; deathPt = [tx, yC]; break; }
        const miss = Math.abs(yC - ty);
        if (miss <= GATE_RADIUS) {
          trX.push(tx); trY.push(yC);
          const ml = trX.length, resY = ty - yC;
          if (ml > 2 && Math.abs(resY) > 1e-12) for (let i = 1; i < ml; i++) trY[i] += ((i / (ml - 1)) ** 2) * resY;
          trY[ml - 1] = ty;
          thIn[k + 1] = thOut[k + 1] = newTh;
          kappaArr = kappa;
          missErrors.push(miss); spanJerks.push(jerkSq);
          let infl = 0, ps = 0;
          for (const kv of kaps) { const s = kv > 0.25 ? 1 : (kv < -0.25 ? -1 : 0); if (s && ps && s !== ps) infl++; if (s) ps = s; }
          spanInfls.push(infl); reached = true; break;
        } else { trX.push(tx); trY.push(yC); stepDied = 'missed_gate'; deathPt = [tx, yC]; break; }
      }
      if (ny < FLOOR_CRASH_Y) {
        const ff = (py - FLOOR_CRASH_Y) / Math.max(py - ny, 1e-12);
        const fx = px + ff * (nx - px);
        trX.push(fx); trY.push(FLOOR_CRASH_Y); stepDied = 'floor_crash'; deathPt = [fx, FLOOR_CRASH_Y]; break;
      }
      if (ny > CEIL_CRASH_Y) { trX.push(nx); trY.push(ny); stepDied = 'ceil_crash'; deathPt = [nx, ny]; break; }
      px = nx; py = ny; trX.push(px); trY.push(py); kaps.push(kappa);
    }
    if (!reached && !stepDied) { stepDied = 'stalled'; deathPt = [px, py]; }
    spanXs.push(trX); spanYs.push(trY); spanLens.push(lenK); spanT.push([Tx, Ty]);
    if (recordFrames) {
      frames.push({
        step_idx: k + 1, reached, died: stepDied,
        span_xs: spanXs.map(a => a.slice()), span_ys: spanYs.map(a => a.slice()),
        hinged: hinged.slice(0, k + 2), ik_deltas: ikDeltas.slice(), death_pt: deathPt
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
  const unreached = 1.0 - dotsReached / Math.max(n - 1, 1);
  const meanMiss = missErrors.length ? missErrors.reduce((a, b) => a + b, 0) / missErrors.length : 0.25;
  const meanJerk = spanJerks.length ? spanJerks.reduce((a, b) => a + b, 0) / spanJerks.length : 5.0;
  const energy = 6 * unreached + 10 * Math.sqrt(crashL2) + 4 * Math.max(0, -yMin) + 4.5 * meanMiss + 0.06 * meanJerk + 0.12 * spanInfls.reduce((a, b) => a + b, 0) + 0.22 * hinged.filter(Boolean).length;
  return { xs: fx, ys: fy, dotsReached, nTargets: n - 1, survived: dotsReached === n - 1, diedReason, deathPt, hinged, energy, frames };
}

function interpTrail(xs, ys, grid) {
  const out = [];
  let p = 0;
  for (const g of grid) {
    if (g <= xs[0]) { out.push(Math.max(0, ys[0])); continue; }
    if (g >= xs[xs.length - 1]) { out.push(Math.max(0, ys[ys.length - 1])); continue; }
    while (p < xs.length - 2 && xs[p + 1] < g) p++;
    const fr = (g - xs[p]) / Math.max(xs[p + 1] - xs[p], 1e-12);
    out.push(Math.max(0, ys[p] + fr * (ys[p + 1] - ys[p])));
  }
  return out;
}

// =========================================================================
// Theme & Canvas Helpers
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
    hadron: isLight ? '#0284c7' : '#38bdf8',
    valleyFill: isLight ? 'rgba(2,132,199,0.16)' : 'rgba(56,189,248,0.19)',
    champ: isLight ? '#d97706' : '#fbbf24',
    cubic: '#f43f5e', pchip: '#a855f7', helium: '#10b981',
    truth: isLight ? 'rgba(15,23,42,0.42)' : 'rgba(226,232,240,0.42)',
    hinge: '#f97316', ikPulse: '#22d3ee',
    swarmColors: ['#38bdf8','#34d399','#a78bfa','#f472b6','#fbbf24','#60a5fa','#2dd4bf','#fb923c'],
  };
}

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(280, Math.round(rect.width)), h = Math.max(120, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function makePlotBox(w, h) {
  const padL = 44, padR = 16, padT = 16, padB = 28, pw = w - padL - padR, ph = h - padT - padB;
  const yMin = -0.22, yMax = 1.22;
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
  ctx.fillStyle = pal.floorLine; ctx.fillText('y<0', box.padL - 6, box.toY(-0.11));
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

let activeTab = 'evolve', evCaseIdx = 0, evSnapIdx = 0, evTimer = null;
let grCaseIdx = 0, grPos = 0, grPlaying = false, grLastTs = 0;
let sbDots = [[0,0],[0.06,0.45],[0.12,0.88],[0.26,0.92],[0.45,0.58],[0.70,0.28],[1.0,0.08]];

const lastH = DATA.history[DATA.history.length - 1];
document.getElementById('metaBadge').textContent =
  `${DATA.history.length} gens | ${(lastH.val_comp * 100).toFixed(0)}% dots hit | ${lastH.champ_hidden} hidden`;

function drawBrain(snap, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById('brainCanvas'));
  ctx.fillStyle = pal.canvasBg; ctx.fillRect(0, 0, w, h);
  const brain = snap.champion_brain;
  document.getElementById('brainStats').textContent = `${snap.champ_hidden} hidden | ${snap.champ_conns} syn | ${snap.n_species} sp`;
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
      ctx.beginPath(); ctx.arc(px, py, kind === 'hidden' ? 5.2 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = kind === 'hidden' ? '#c084fc' : (kind === 'output' ? pal.champ : pal.fg); ctx.fill();
      if (kind === 'hidden') { ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2; ctx.stroke(); }
      else if (kind === 'input' && inL[nid]) { ctx.fillStyle = pal.muted; ctx.textAlign = 'right'; ctx.fillText(inL[nid], px - 6, py); }
      else if (kind === 'output' && outL[nid - net.n_in]) { ctx.fillStyle = pal.champ; ctx.textAlign = 'left'; ctx.fillText(outL[nid - net.n_in], px + 6, py); }
    }
  }
  ctx.strokeStyle = pal.gridLine; ctx.beginPath(); ctx.moveTo(w * 0.50, 8); ctx.lineTo(w * 0.50, h - 8); ctx.stroke();
  drawSub(brain.steer, 36, w * 0.44, `2D Steer (${brain.steer.nodes.filter(n=>n.kind==='hidden').length}h)`, STEER_IN_L, STEER_OUT_L);
  drawSub(brain.ik, w * 0.60, w - 34, `Neck/IK (${brain.ik.nodes.filter(n=>n.kind==='hidden').length}h)`, IK_IN_L, IK_OUT_L);
}

function drawHistory(snap, pal) {
  const { ctx, w, h } = setupCanvas(document.getElementById('histCanvas'));
  ctx.fillStyle = pal.canvasBg; ctx.fillRect(0, 0, w, h);
  const hist = DATA.history;
  document.getElementById('histStats').textContent = `hit ${(snap.val_comp * 100).toFixed(0)}% | fit ${snap.best_fit.toFixed(2)}`;
  const padL = 44, padR = 30, padT = 14, padB = 20, pw = w - padL - padR, ph = h - padT - padB;
  const maxH = Math.max(2, ...hist.map(r => r.champ_hidden)), maxG = Math.max(1, hist[hist.length - 1].gen);
  const gx = g => padL + (g / maxG) * pw, cy = v => padT + (1 - clip(v, 0, 1)) * ph, hy = v => padT + (1 - v / maxH) * ph;
  ctx.strokeStyle = 'rgba(192,132,252,0.8)'; ctx.lineWidth = 1.6; ctx.beginPath();
  hist.forEach((r, i) => { if (i === 0) ctx.moveTo(gx(r.gen), hy(r.champ_hidden)); else ctx.lineTo(gx(r.gen), hy(r.champ_hidden)); }); ctx.stroke();
  ctx.strokeStyle = pal.hadron; ctx.lineWidth = 2; ctx.beginPath();
  hist.forEach((r, i) => { if (i === 0) ctx.moveTo(gx(r.gen), cy(r.val_comp)); else ctx.lineTo(gx(r.gen), cy(r.val_comp)); }); ctx.stroke();
  const px = gx(snap.gen);
  ctx.strokeStyle = pal.champ; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'right';
  ctx.fillText('100%', padL - 4, padT + 6); ctx.fillText('0%', padL - 4, padT + ph);
  ctx.fillStyle = '#c084fc'; ctx.textAlign = 'left'; ctx.fillText(`${maxH}h`, padL + pw + 4, padT + 6);
}

function drawEvolve() {
  const pal = getPalette(), snap = DATA.snapshots[evSnapIdx], cs = DATA.cases[evCaseIdx], cSnap = snap.curves[cs.id];
  document.getElementById('evGenLabel').textContent = `Gen ${snap.gen}`;
  document.getElementById('evCaseTitle').textContent = cs.title;
  document.getElementById('evCaseSub').textContent = cs.subtitle;
  const nSurv = cSnap.swarm.filter(s => s.survived).length;
  document.getElementById('evSurvStat').innerHTML =
    `<span style="color:${nSurv > 0 ? '#10b981' : '#ef4444'}">${nSurv}/${cSnap.swarm.length} finished alive</span> | champ: ${cSnap.champ_reached}/${cs.tau.length - 1} dots`;

  const { ctx, w, h } = setupCanvas(document.getElementById('evCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);

  if (cs.y_true) strokePoly(ctx, DATA.grid, cs.y_true, box, pal.truth, 1.4, [4, 4]);
  if (document.getElementById('chkCubic').checked) strokePoly(ctx, DATA.grid, cs.baselines.cubic, box, pal.cubic, 1.3, [6, 4]);
  if (document.getElementById('chkPchip').checked) strokePoly(ctx, DATA.grid, cs.baselines.pchip, box, pal.pchip, 1.3, [3, 3]);
  if (document.getElementById('chkHelium').checked) strokePoly(ctx, DATA.grid, cs.baselines.helium, box, pal.helium, 1.4, [8, 3]);

  if (document.getElementById('chkValley').checked && cSnap.eco_survived > 0) {
    ctx.fillStyle = pal.valleyFill; ctx.beginPath();
    for (let i = 0; i < DATA.grid.length; i++) { const px = box.toX(DATA.grid[i]), py = box.toY(clip(cSnap.upper[i], box.yMin, box.yMax)); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
    for (let i = DATA.grid.length - 1; i >= 0; i--) ctx.lineTo(box.toX(DATA.grid[i]), box.toY(clip(cSnap.lower[i], box.yMin, box.yMax)));
    ctx.closePath(); ctx.fill();
  }

  // Real open-space swarm trails (dead organisms terminate mid-graph with red X sparks!)
  if (document.getElementById('chkSwarm').checked) {
    for (let i = cSnap.swarm.length - 1; i >= 1; i--) {
      const s = cSnap.swarm[i];
      const col = s.survived ? pal.swarmColors[s.sp % pal.swarmColors.length] + '48' : 'rgba(239,68,68,0.42)';
      strokePoly(ctx, s.x, s.y, box, col, s.survived ? 1.2 : 1.1);
      if (s.death_pt) {
        const px = box.toX(s.death_pt[0]), py = box.toY(clip(s.death_pt[1], box.yMin, box.yMax));
        ctx.strokeStyle = 'rgba(239,68,68,0.85)'; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(px-3.5,py-3.5); ctx.lineTo(px+3.5,py+3.5); ctx.moveTo(px+3.5,py-3.5); ctx.lineTo(px-3.5,py+3.5); ctx.stroke();
      }
    }
  }

  if (cSnap.eco_survived > 0) strokePoly(ctx, DATA.grid, cSnap.consensus, box, pal.hadron, 2.7);
  strokePoly(ctx, cSnap.champ_x, cSnap.champ_y, box, pal.champ, 2.0, cSnap.champ_survived ? [4, 2] : []);
  if (!cSnap.champ_survived && cSnap.swarm[0].death_pt) {
    const [dx, dy] = cSnap.swarm[0].death_pt;
    const px = box.toX(dx), py = box.toY(clip(dy, box.yMin, box.yMax));
    ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(px-5,py-5); ctx.lineTo(px+5,py+5); ctx.moveTo(px+5,py-5); ctx.lineTo(px-5,py+5); ctx.stroke();
  }

  // Hidden checkpoints (gold rings!) and visible dots (with subtle gate radius ticks)
  for (let i = 0; i < cs.hidden_tau.length; i++) {
    ctx.strokeStyle = pal.champ; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(box.toX(cs.hidden_tau[i]), box.toY(cs.hidden_y[i]), 5.5, 0, Math.PI * 2); ctx.stroke();
  }
  for (let i = 0; i < cs.tau.length; i++) {
    const px = box.toX(cs.tau[i]), py = box.toY(cs.yn[i]);
    if (i > 0) {
      ctx.strokeStyle = 'rgba(148,163,184,0.28)'; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(px, box.toY(Math.min(1.18, cs.yn[i] + GATE_RADIUS))); ctx.lineTo(px, box.toY(Math.max(0, cs.yn[i] - GATE_RADIUS))); ctx.stroke();
    }
    ctx.fillStyle = pal.fg; ctx.strokeStyle = pal.canvasBg; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(px, py, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }

  const m = cs.metrics;
  const rows = [['Hadron (0-shot)', m.hadron_eco, pal.hadron], ['Cubic', m.cubic, pal.cubic], ['PCHIP', m.pchip, pal.pchip], ['Helium', m.helium, pal.helium]];
  let tbl = `<table class="w-full text-left border-collapse"><thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]"><th class="py-1 pr-2">Final Model</th><th class="py-1 pr-2">Hidden RMSE</th><th class="py-1 pr-2">True RMSE</th><th class="py-1 pr-2">Min Y</th><th class="py-1">Zero Ring</th></tr></thead><tbody>`;
  for (const [lbl, r, col] of rows) {
    tbl += `<tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 font-semibold" style="color:${col}">${lbl}</td><td class="py-1 pr-2">${r.hidden_rmse.toFixed(4)}</td><td class="py-1 pr-2">${r.true_rmse === null ? '-' : r.true_rmse.toFixed(4)}</td><td class="py-1 pr-2" style="color:${r.min_val < -0.005 ? '#ef4444' : 'inherit'}">${r.min_val >= 0 ? '+' : ''}${r.min_val.toFixed(4)}</td><td class="py-1">${r.zero_ring.toFixed(4)}</td></tr>`;
  }
  document.getElementById('evScoreboard').innerHTML = tbl + '</tbody></table>';
  drawBrain(snap, pal); drawHistory(snap, pal);
}

function drawGrowth() {
  const pal = getPalette(), cs = DATA.cases[grCaseIdx], frames = cs.growth_frames;
  const fIdx = Math.min(frames.length - 1, Math.floor(grPos));
  const fr = frames[fIdx];
  const prevFr = fIdx > 0 ? frames[fIdx - 1] : null;
  const subT = Math.min(1, grPos - fIdx);
  const headTarget = fr.step_idx;

  document.getElementById('grTitle').textContent = `${cs.title} — Dot-by-Dot 2D Vector Growth + Tail IK`;
  document.getElementById('grStepLabel').textContent = `Target P${headTarget} / P${cs.tau.length - 1}`;
  const maxIk = Math.max(...fr.ik_deltas.map(Math.abs), 0);
  document.getElementById('grExplain').textContent =
    `Organism at P_${headTarget - 1} sees ONLY [P_0..P_${headTarget - 1}] behind it and 1D vector T_${headTarget - 1} -> P_${headTarget}.`;
  document.getElementById('grIkReadout').innerHTML =
    `Status: <span style="color:${fr.reached ? '#10b981' : '#ef4444'}">${fr.reached ? 'REACHED' : fr.died}</span> | Max tail IK bend: <span style="color:${pal.ikPulse}">${(maxIk * 180 / Math.PI).toFixed(1)} deg</span>`;

  const { ctx, w, h } = setupCanvas(document.getElementById('grCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);
  if (document.getElementById('chkGrBase').checked) {
    strokePoly(ctx, DATA.grid, cs.baselines.cubic, box, pal.cubic, 1.2, [5, 4]);
    strokePoly(ctx, DATA.grid, cs.baselines.helium, box, pal.helium, 1.2, [6, 3]);
  }
  if (cs.y_true) strokePoly(ctx, DATA.grid, cs.y_true, box, pal.truth, 1.2, [4, 4]);

  // Future veil hiding dots > headTarget
  if (document.getElementById('chkVeil').checked && headTarget < cs.tau.length - 1) {
    const vx = box.toX(cs.tau[headTarget]) + 6;
    ctx.fillStyle = pal.isLight ? 'rgba(15,23,42,0.08)' : 'rgba(2,6,23,0.62)';
    ctx.fillRect(vx, box.padT, box.padL + box.pw - vx, box.ph);
    ctx.strokeStyle = pal.muted; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(vx, box.padT); ctx.lineTo(vx, box.padT + box.ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = pal.muted; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'left';
    ctx.fillText('UNSEEN FUTURE', Math.min(vx + 8, w - 114), box.padT + 16);
  }

  // Draw 1D reference vector T_k = P_{k+1} - P_k
  if (document.getElementById('chkVecT').checked) {
    const k = headTarget - 1;
    drawArrow(ctx, box.toX(cs.tau[k]), box.toY(cs.yn[k]), box.toX(cs.tau[k + 1]), box.toY(cs.yn[k + 1]), 'rgba(251,191,36,0.55)', 1.8);
  }

  // Draw already-grown tail spans (interpolating IK bend smoothly during first 35% of subT!)
  const bendT = Math.min(1, subT / 0.35);
  const nPrevSpans = fr.span_xs.length - 1;
  for (let j = 0; j < nPrevSpans; j++) {
    const sx = fr.span_xs[j], syNew = fr.span_ys[j];
    const syOld = (prevFr && prevFr.span_ys[j] && prevFr.span_ys[j].length === syNew.length) ? prevFr.span_ys[j] : syNew;
    const syCur = syNew.map((v, i) => syOld[i] + bendT * (v - syOld[i]));
    const ikMag = Math.min(1, Math.abs(fr.ik_deltas[j] || 0) * 3.5) * Math.sin(bendT * Math.PI);
    strokePoly(ctx, sx, syCur, box, ikMag > 0.08 ? pal.ikPulse : pal.hadron, 2.6 + 2.0 * ikMag);
  }

  // Draw the active growing head trail advancing progressively through open space!
  const actX = fr.span_xs[nPrevSpans], actY = fr.span_ys[nPrevSpans];
  const driveT = subT <= 0.15 ? 0 : Math.min(1, (subT - 0.15) / 0.85);
  const showCnt = Math.max(2, Math.round(driveT * actX.length));
  strokePoly(ctx, actX.slice(0, showCnt), actY.slice(0, showCnt), box, pal.champ, 3.0);

  // Draw live velocity arrow at the growing tip!
  if (showCnt >= 2) {
    const iTip = showCnt - 1;
    const vx = actX[iTip] - actX[iTip - 1], vy = actY[iTip] - actY[iTip - 1];
    const vn = Math.hypot(vx, vy) || 1;
    const tipPx = box.toX(actX[iTip]), tipPy = box.toY(actY[iTip]);
    drawArrow(ctx, tipPx, tipPy, tipPx + (vx / vn) * 26, tipPy - (vy / vn) * 26, pal.ikPulse, 2.2);
  }

  // IK ripple halos on flexing tail joints
  for (let j = 0; j < fr.ik_deltas.length; j++) {
    const d = Math.abs(fr.ik_deltas[j] || 0);
    if (d > 0.015) {
      const pulse = Math.sin(bendT * Math.PI);
      ctx.strokeStyle = `rgba(34,211,238,${0.85 * pulse})`; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(box.toX(cs.tau[j]), box.toY(cs.yn[j]), 6 + 18 * Math.min(1, d * 2.5) * pulse, 0, Math.PI * 2); ctx.stroke();
    }
  }

  // Dots
  for (let i = 0; i < cs.tau.length; i++) {
    const seen = i <= headTarget;
    ctx.fillStyle = i === headTarget ? pal.champ : (seen ? pal.fg : pal.muted);
    ctx.globalAlpha = seen ? 1.0 : 0.28;
    ctx.beginPath(); ctx.arc(box.toX(cs.tau[i]), box.toY(cs.yn[i]), i === headTarget ? 5.5 : 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1.0;
  }
}

const SB_PRESETS = {
  pk: [[0,0],[0.06,0.45],[0.12,0.88],[0.26,0.92],[0.45,0.58],[0.70,0.28],[1.0,0.08]],
  cliff: [[0,1],[0.333,0],[0.667,0],[1.0,0]],
  switch: [[0,0],[0.08,0.52],[0.18,0.85],[0.30,0.96],[0.40,1.0],[0.46,0.62],[0.56,0.34],[0.72,0.14],[1.0,0.04]],
  wave: [[0,0.95],[0.14,0.35],[0.26,0.06],[0.40,0.62],[0.54,0.68],[0.68,0.24],[0.84,0.48],[1.0,0.36]],
  exp: [[0,1.0],[0.083,0.638],[0.194,0.350],[0.361,0.142],[0.611,0.037],[1.0,0.005]],
};

function drawSandbox() {
  const pal = getPalette(), { ctx, w, h } = setupCanvas(document.getElementById('sbCanvas'));
  const box = makePlotBox(w, h);
  drawAxesAndFloor(ctx, box, pal);

  if (sbDots.length >= 2) {
    const tMax = Math.max(sbDots[sbDots.length - 1][0], 1e-6), yMax = Math.max(...sbDots.map(d => d[1]), 1e-6);
    const taus = sbDots.map(d => d[0] / tMax), yn = sbDots.map(d => d[1] / yMax);
    const eco = DATA.ecosystem;
    const spines = eco.map(org => growSpineJS(taus, yn, org, false));
    const aliveList = spines.filter(s => s.survived);
    const eMin = Math.min(...(aliveList.length ? aliveList : spines).map(s => s.energy));
    const ws = spines.map(s => (aliveList.length && !s.survived) ? 0 : Math.exp(clip(-6 * (s.energy - eMin), -40, 0)));
    const wSum = ws.reduce((a, b) => a + b, 0) || 1, wn = ws.map(x => x / wSum);

    const grid = Array.from({ length: 80 }, (_, i) => taus[0] + (i / 79) * (taus[taus.length - 1] - taus[0]));
    const curves = spines.map(s => interpTrail(s.xs, s.ys, grid));
    const cons = [], lo = [], hi = [];
    for (let gi = 0; gi < grid.length; gi++) {
      let c = 0;
      const pairs = curves.map((arr, si) => [arr[gi], wn[si]]).filter(p => p[1] > 1e-6).sort((a, b) => a[0] - b[0]);
      if (!pairs.length) { cons.push(0); lo.push(0); hi.push(0); continue; }
      let acc = 0, q05 = pairs[0][0], q95 = pairs[pairs.length - 1][0];
      for (const [v, wt] of pairs) { c += v * wt; const p = acc; acc += wt; if (p < 0.05 && acc >= 0.05) q05 = v; if (p < 0.95 && acc >= 0.95) q95 = v; }
      cons.push(c * yMax); lo.push(q05 * yMax); hi.push(q95 * yMax);
    }
    const pGrid = grid.map(g => g * tMax);

    if (document.getElementById('chkSbValley').checked) {
      ctx.fillStyle = pal.valleyFill; ctx.beginPath();
      for (let i = 0; i < pGrid.length; i++) { const px = box.toX(pGrid[i]), py = box.toY(clip(hi[i], box.yMin, box.yMax)); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
      for (let i = pGrid.length - 1; i >= 0; i--) ctx.lineTo(box.toX(pGrid[i]), box.toY(clip(lo[i], box.yMin, box.yMax)));
      ctx.closePath(); ctx.fill();
    }
    if (document.getElementById('chkSbSpecies').checked) {
      spines.forEach((sp, si) => {
        const col = sp.survived ? pal.swarmColors[si % pal.swarmColors.length] + '55' : 'rgba(239,68,68,0.35)';
        strokePoly(ctx, sp.xs.map(x => x * tMax), sp.ys.map(y => y * yMax), box, col, 1.2);
      });
    }
    strokePoly(ctx, pGrid, cons, box, pal.hadron, 3.0);
    const nAlive = spines.filter(s => s.survived).length;
    document.getElementById('sbStats').textContent = `${sbDots.length} dots | ${nAlive}/${eco.length} species survived all dots`;
  } else {
    document.getElementById('sbStats').textContent = `${sbDots.length} dot(s) — click to add at least 2 dots`;
  }
  for (const [tx, ty] of sbDots) {
    ctx.fillStyle = pal.fg; ctx.strokeStyle = pal.canvasBg; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(box.toX(tx), box.toY(ty), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
}

function buildCaseBars() {
  const evBar = document.getElementById('evolveCaseBar'), grBar = document.getElementById('growthCaseBar');
  evBar.innerHTML = ''; grBar.innerHTML = '';
  DATA.cases.forEach((c, idx) => {
    const b1 = document.createElement('button');
    b1.className = 'pill-btn text-xs px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)] whitespace-nowrap cursor-pointer transition';
    b1.textContent = c.title; b1.dataset.active = idx === evCaseIdx ? 'true' : 'false';
    b1.onclick = () => { evCaseIdx = idx; buildCaseBars(); drawEvolve(); }; evBar.appendChild(b1);

    const b2 = document.createElement('button');
    b2.className = 'pill-btn text-xs px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)] whitespace-nowrap cursor-pointer transition';
    b2.textContent = c.title; b2.dataset.active = idx === grCaseIdx ? 'true' : 'false';
    b2.onclick = () => { grCaseIdx = idx; grPos = 0; grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; buildCaseBars(); drawGrowth(); };
    grBar.appendChild(b2);
  });
}

function renderAll() { if (activeTab === 'evolve') drawEvolve(); else if (activeTab === 'growth') drawGrowth(); else drawSandbox(); }

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.onclick = () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach(b => b.dataset.active = b === btn ? 'true' : 'false');
    document.getElementById('panel-evolve').classList.toggle('hidden', activeTab !== 'evolve');
    document.getElementById('panel-growth').classList.toggle('hidden', activeTab !== 'growth');
    document.getElementById('panel-sandbox').classList.toggle('hidden', activeTab !== 'sandbox');
    if (activeTab !== 'evolve' && evTimer) { clearInterval(evTimer); evTimer = null; document.getElementById('evPlayBtn').textContent = 'Play'; }
    if (activeTab !== 'growth') { grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; }
    renderAll();
  };
});

const evSlider = document.getElementById('evSlider');
evSlider.max = Math.max(0, DATA.snapshots.length - 1); evSlider.value = 0;
evSlider.oninput = () => { evSnapIdx = parseInt(evSlider.value, 10); drawEvolve(); };
document.getElementById('evStepBack').onclick = () => { evSnapIdx = Math.max(0, evSnapIdx - 1); evSlider.value = evSnapIdx; drawEvolve(); };
document.getElementById('evStepFwd').onclick = () => { evSnapIdx = Math.min(DATA.snapshots.length - 1, evSnapIdx + 1); evSlider.value = evSnapIdx; drawEvolve(); };
['chkSwarm','chkValley','chkCubic','chkPchip','chkHelium'].forEach(id => document.getElementById(id).onchange = drawEvolve);
document.getElementById('evPlayBtn').onclick = () => {
  if (evTimer) { clearInterval(evTimer); evTimer = null; document.getElementById('evPlayBtn').textContent = 'Play'; return; }
  if (evSnapIdx >= DATA.snapshots.length - 1) evSnapIdx = 0;
  document.getElementById('evPlayBtn').textContent = 'Pause';
  evTimer = setInterval(() => {
    evSnapIdx++;
    if (evSnapIdx >= DATA.snapshots.length) { evSnapIdx = DATA.snapshots.length - 1; clearInterval(evTimer); evTimer = null; document.getElementById('evPlayBtn').textContent = 'Play'; }
    evSlider.value = evSnapIdx; drawEvolve();
  }, parseInt(document.getElementById('evSpeed').value, 10));
};

document.getElementById('grSlider').oninput = e => { grPos = (parseFloat(e.target.value) / 100) * Math.max(0.01, DATA.cases[grCaseIdx].growth_frames.length - 0.01); drawGrowth(); };
document.getElementById('grResetBtn').onclick = () => { grPos = 0; grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; document.getElementById('grSlider').value = 0; drawGrowth(); };
['chkVecT','chkVeil','chkGrBase'].forEach(id => document.getElementById(id).onchange = drawGrowth);
document.getElementById('grPlayBtn').onclick = () => {
  const frames = DATA.cases[grCaseIdx].growth_frames;
  if (grPlaying) { grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; return; }
  if (grPos >= frames.length - 0.05) grPos = 0;
  grPlaying = true; document.getElementById('grPlayBtn').textContent = 'Pause'; grLastTs = performance.now();
  const loop = ts => {
    if (!grPlaying) return;
    grPos += Math.min(0.05, (ts - grLastTs) / 1000) * 0.75; grLastTs = ts;
    if (grPos >= frames.length - 0.01) { grPos = frames.length - 0.01; grPlaying = false; document.getElementById('grPlayBtn').textContent = 'Play Growth'; }
    document.getElementById('grSlider').value = String((grPos / Math.max(0.01, frames.length - 0.01)) * 100);
    drawGrowth(); if (grPlaying) requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
};

document.querySelectorAll('.sb-preset').forEach(btn => btn.onclick = () => { sbDots = SB_PRESETS[btn.dataset.preset].map(p => [...p]); drawSandbox(); });
document.getElementById('sbUndoBtn').onclick = () => { if (sbDots.length) sbDots.pop(); drawSandbox(); };
document.getElementById('sbClearBtn').onclick = () => { sbDots = []; drawSandbox(); };
['chkSbSpecies','chkSbValley'].forEach(id => document.getElementById(id).onchange = drawSandbox);
document.getElementById('sbCanvas').addEventListener('pointerdown', ev => {
  const rect = ev.target.getBoundingClientRect(), pt = makePlotBox(rect.width, rect.height).fromXY(ev.clientX - rect.left, ev.clientY - rect.top);
  if (sbDots.some(d => Math.abs(d[0] - pt.tau) < 0.015)) return;
  sbDots.push([pt.tau, pt.y]); sbDots.sort((a, b) => a[0] - b[0]); drawSandbox();
});

buildCaseBars(); renderAll();
window.addEventListener('resize', renderAll);
window.addEventListener('themechange', renderAll);
</script>
</body>
</html>
"""


def build_evolution_studio_html(replay: dict[str, Any]) -> str:
    """Embed recorded v2 vector evolution replay JSON into standalone HTML5 Studio."""
    payload = json.dumps(replay, separators=(",", ":"))
    return _HTML_TEMPLATE.replace("__HADRON_REPLAY_JSON__", payload)


def render_evolution_studio(replay_path: Path, out_html: Path) -> Path:
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    html = build_evolution_studio_html(replay)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
