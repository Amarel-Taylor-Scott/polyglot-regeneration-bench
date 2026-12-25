#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const OUT_DIR = __dirname;
const OUT_MP4 = path.join(OUT_DIR, 'out.mp4');
const TMP_WAV = path.join(OUT_DIR, '.tmp_audio.wav');

const W = 540;
const H = 960;
const FPS = 24;
const DURATION = 4.0;
const TOTAL_FRAMES = Math.round(FPS * DURATION); // 96
const SAMPLE_RATE = 48000;
const LAMP_ON_TIME = 2.5;

// Deterministic PRNG (Mulberry32)
function makeRng(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Snow slope height profile across x
function groundY(x) {
  const nx = x / W;
  return 675 + 48 * nx + 14 * Math.sin(nx * Math.PI * 1.4 - 0.4) + 5 * Math.cos(nx * Math.PI * 3.1);
}

function fgRidgeY(x) {
  const nx = x / W;
  return 830 - 26 * nx + 16 * Math.sin(nx * Math.PI * 1.8 + 1.1);
}

// Distance from point (px, py) to line segment (ax, ay)-(bx, by)
function distToSegment(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 <= 1e-8) return Math.hypot(px - ax, py - ay);
  let t = ((px - ax) * dx + (py - ay) * dy) / len2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const cx = ax + t * dx;
  const cy = ay + t * dy;
  return { dist: Math.hypot(px - cx, py - cy), t };
}

// Lamp geometry constants
const LAMP_X = 358;
const LAMP_BASE_Y = groundY(LAMP_X) + 8;
const LAMP_HEAD_X = 358;
const LAMP_HEAD_Y = 398;

// Precompute static sky + mountains + distant pine silhouettes + snow slope base
function buildStaticBackdrop() {
  const bg = new Float32Array(W * H * 3); // RGB in [0, 255]
  const rng = makeRng(20261225);

  // Stars
  const stars = [];
  for (let i = 0; i < 65; i++) {
    stars.push({
      x: rng() * W,
      y: rng() * 440,
      r: 0.6 + rng() * 1.1,
      b: 0.25 + rng() * 0.75,
      phase: rng() * Math.PI * 2,
    });
  }

  // Mountain ridges
  const mtnFar = new Float32Array(W);
  const mtnMid = new Float32Array(W);
  const trees = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const nx = x / W;
    mtnFar[x] = 520 - 45 * Math.sin(nx * 3.8 + 0.5) - 22 * Math.cos(nx * 9.2) - 8 * Math.sin(nx * 19.0);
    mtnMid[x] = 590 - 28 * Math.sin(nx * 4.5 + 1.9) - 14 * Math.sin(nx * 11.4 + 0.7);
    // Pine tree clusters on mid ridge
    const pineNoise = Math.sin(x * 0.37) * Math.cos(x * 0.13) + 0.5 * Math.sin(x * 0.89);
    const spire = Math.pow(Math.max(0, Math.sin(x * 0.55 + 0.3)), 3) * 26;
    const density = smoothstep(0.1, 0.85, Math.sin(nx * Math.PI * 2.3 + 0.2) * 0.5 + 0.5);
    trees[x] = mtnMid[x] - (pineNoise > -0.2 ? spire * (0.35 + 0.65 * density) : 2);
  }

  for (let y = 0; y < H; y++) {
    const ny = y / H;
    // Dusk sky gradient
    let sr, sg, sb;
    if (ny < 0.38) {
      const t = ny / 0.38;
      sr = lerp(10, 28, t);
      sg = lerp(14, 32, t);
      sb = lerp(34, 62, t);
    } else if (ny < 0.68) {
      const t = (ny - 0.38) / 0.30;
      sr = lerp(28, 72, t);
      sg = lerp(32, 54, t);
      sb = lerp(62, 86, t);
    } else {
      const t = (ny - 0.68) / 0.32;
      sr = lerp(72, 92, t);
      sg = lerp(54, 66, t);
      sb = lerp(86, 94, t);
    }

    // Subtle dusk cloud wisps
    const cloudBand = Math.exp(-Math.pow((y - 470) / 85, 2));

    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 3;
      const nx = x / W;
      let r = sr;
      let g = sg;
      let b = sb;

      // Soft dusk horizon glow slightly left-center
      const horizGlow = Math.exp(-Math.pow((y - 590) / 140, 2)) * (0.65 + 0.35 * Math.cos((nx - 0.28) * Math.PI));
      r += horizGlow * 28;
      g += horizGlow * 12;
      b += horizGlow * 14;

      if (cloudBand > 0.02) {
        const wisp = Math.sin(nx * 7.5 + y * 0.03) * Math.cos(nx * 3.2 - y * 0.02);
        if (wisp > 0.1) {
          const cAmt = cloudBand * (wisp - 0.1) * 14;
          r += cAmt * 1.1;
          g += cAmt * 0.85;
          b += cAmt * 1.05;
        }
      }

      // Far mountains
      if (y >= mtnFar[x]) {
        const aa = clamp(y - mtnFar[x], 0, 1);
        const depthFade = smoothstep(mtnFar[x], mtnFar[x] + 90, y);
        const mr = lerp(24, 34, depthFade);
        const mg = lerp(29, 39, depthFade);
        const mb = lerp(54, 66, depthFade);
        r = lerp(r, mr, aa);
        g = lerp(g, mg, aa);
        b = lerp(b, mb, aa);
      }

      // Mid ridge + pines
      if (y >= trees[x]) {
        const aa = clamp(y - trees[x], 0, 1);
        const depthFade = smoothstep(trees[x], trees[x] + 65, y);
        const tr = lerp(16, 23, depthFade);
        const tg = lerp(21, 29, depthFade);
        const tb = lerp(41, 52, depthFade);
        r = lerp(r, tr, aa);
        g = lerp(g, tg, aa);
        b = lerp(b, tb, aa);
      }

      bg[idx] = r;
      bg[idx + 1] = g;
      bg[idx + 2] = b;
    }
  }

  return { bg, stars };
}

// Compute lamp intensity envelope at time t (0 before 2.5s, quick organic warm filament ignite at 2.5s)
function getLampPower(t) {
  if (t < LAMP_ON_TIME) return 0;
  const dt = t - LAMP_ON_TIME;
  // Crisp ignition with a subtle realistic filament flicker and fast warm bloom
  const rise = smoothstep(0.0, 0.22, dt);
  const flicker =
    dt < 0.18
      ? 0.55 + 0.45 * Math.sin(dt * 95.0) * Math.exp(-dt * 12.0)
      : 1.0 + 0.018 * Math.sin(dt * 17.0) + 0.01 * Math.cos(dt * 29.0);
  return clamp(rise * flicker, 0, 1.06);
}

// Fox animation state at time t
function getFoxState(t) {
  // Walks in from x = -46 at t = 0.10 to x = 282 at t = 2.05
  const walkStart = 0.10;
  const walkEnd = 2.05;
  const walkProgress = clamp((t - walkStart) / (walkEnd - walkStart), 0, 1);
  // Ease out cleanly as it arrives under the lamp
  const eased = 1 - Math.pow(1 - walkProgress, 2.15);
  const x = lerp(-68, 282, eased);
  const y = groundY(x);

  const isWalking = t >= walkStart && t < walkEnd;
  const strideSpeed = 11.5;
  const walkAmp = isWalking ? Math.sin(Math.min(1, (walkEnd - t) * 4.5) * (Math.PI / 2)) : 0;
  const phase = t * strideSpeed;

  // Sit/settle transition after stopping
  const settle = smoothstep(1.98, 2.42, t);
  // Look up toward the lamp: subtle curiosity before 2.5s, full upward gaze as lamp lights
  const lookUpPre = smoothstep(2.10, 2.48, t) * 0.35;
  const lookUpGlow = smoothstep(2.48, 2.88, t) * 0.65;
  const lookUp = clamp(lookUpPre + lookUpGlow, 0, 1);

  return { x, y, phase, walkAmp, settle, lookUp, isWalking };
}

// Helper: alpha-blend an RGB color into frame buffer (Uint8Array RGBA)
function blendPixel(buf, idx, r, g, b, a) {
  if (a <= 0.002) return;
  const inv = 1 - a;
  buf[idx] = clamp(buf[idx] * inv + r * a, 0, 255);
  buf[idx + 1] = clamp(buf[idx + 1] * inv + g * a, 0, 255);
  buf[idx + 2] = clamp(buf[idx + 2] * inv + b * a, 0, 255);
}

// Helper: additive glow into frame buffer
function addGlow(buf, idx, r, g, b) {
  buf[idx] = clamp(buf[idx] + r, 0, 255);
  buf[idx + 1] = clamp(buf[idx + 1] + g, 0, 255);
  buf[idx + 2] = clamp(buf[idx + 2] + b, 0, 255);
}

// Draw anti-aliased disc
function drawDisc(buf, cx, cy, radius, r, g, b, alpha, additive = false) {
  const x0 = Math.max(0, Math.floor(cx - radius - 2));
  const x1 = Math.min(W - 1, Math.ceil(cx + radius + 2));
  const y0 = Math.max(0, Math.floor(cy - radius - 2));
  const y1 = Math.min(H - 1, Math.ceil(cy + radius + 2));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d = Math.hypot(x - cx, y - cy);
      const cov = clamp(radius + 0.7 - d, 0, 1);
      if (cov <= 0) continue;
      const a = cov * alpha;
      const idx = (y * W + x) * 4;
      if (additive) addGlow(buf, idx, r * a, g * a, b * a);
      else blendPixel(buf, idx, r, g, b, a);
    }
  }
}

// Evaluate warm lamp light intensity at world coordinate (x, y)
function sampleLampLight(x, y, lampPower) {
  if (lampPower <= 0.001) return 0;
  const dx = x - LAMP_HEAD_X;
  const dy = y - LAMP_HEAD_Y;
  const dist = Math.hypot(dx, dy);

  // Omnidirectional lantern core + downward-biased streetlamp cone
  const core = Math.exp(-dist / 58) * 1.15;
  const radial = 1.0 / (1.0 + Math.pow(dist / 135, 2.05));
  const angleDown = dy > -25 ? smoothstep(-25, 90, dy) : 0.15;
  const coneWidth = 0.72 + 0.28 * Math.exp(-Math.pow(dx / (95 + Math.max(0, dy) * 0.62), 2));
  const raw = (core + radial * angleDown * coneWidth * 1.15) * lampPower;
  return clamp(raw, 0, 1.35);
}

// Draw the vintage wrought-iron street lamp
function drawLamp(buf, lampPower) {
  // Post bounds
  const postTop = LAMP_HEAD_Y + 26;
  const postBottom = LAMP_BASE_Y;
  const xMin = Math.max(0, LAMP_X - 42);
  const xMax = Math.min(W - 1, LAMP_X + 42);
  const yMin = Math.max(0, LAMP_HEAD_Y - 52);
  const yMax = Math.min(H - 1, Math.ceil(postBottom + 8));

  for (let y = yMin; y <= yMax; y++) {
    for (let x = xMin; x <= xMax; x++) {
      const idx = (y * W + x) * 4;
      const dx = x - LAMP_X;
      const adx = Math.abs(dx);

      // Tapered post + fluted base
      let halfW = 0;
      let isMetal = false;
      if (y >= postTop && y <= postBottom) {
        const t = (y - postTop) / (postBottom - postTop);
        halfW = lerp(3.2, 5.4, t);
        if (t > 0.80) halfW += smoothstep(0.80, 0.90, t) * 4.8; // decorative base collar
        if (t > 0.93) halfW += 3.5; // pedestal foot
        if (t < 0.04) halfW += 5.5 * (1 - t / 0.04); // top collar
        // Crossbar at postTop + 14
        if (Math.abs(y - (postTop + 14)) <= 2.3 && adx <= 15) {
          halfW = Math.max(halfW, 15);
        }
        if (adx <= halfW + 1.0) {
          const cov = clamp(halfW + 0.6 - adx, 0, 1);
          if (cov > 0) {
            isMetal = true;
            // Subtle edge highlight from sky on left, warm glint from lantern on top
            const edge = clamp((halfW - adx) / Math.max(1, halfW), 0, 1);
            const warmTop = lampPower * Math.exp(-(y - postTop) / 65) * 0.65;
            const mr = lerp(22, 11, edge) + warmTop * 110 + (dx < 0 ? 7 : 0);
            const mg = lerp(27, 14, edge) + warmTop * 68 + (dx < 0 ? 9 : 0);
            const mb = lerp(42, 22, edge) + warmTop * 20 + (dx < 0 ? 15 : 0);
            blendPixel(buf, idx, mr, mg, mb, cov);
          }
        }
      }

      // Lantern cage & roof (centered at LAMP_HEAD_X, LAMP_HEAD_Y)
      const ly = y - LAMP_HEAD_Y;
      // Glass enclosure: ly in [-19, 22]
      if (ly >= -19 && ly <= 22) {
        const glassHalfW = lerp(15.5, 10.5, (ly + 19) / 41);
        if (adx <= glassHalfW + 1.8) {
          // Glass pane interior
          const glassCov = clamp(glassHalfW - adx, 0, 1);
          // Frame ribs (left, center, right, top, bottom)
          const onFrame =
            Math.abs(adx - glassHalfW) < 1.65 ||
            adx < 1.3 ||
            ly < -16.8 ||
            ly > 19.6;

          if (onFrame) {
            const fCov = clamp(glassHalfW + 1.3 - adx, 0, 1);
            const warmFrame = lampPower * 0.7;
            blendPixel(
              buf,
              idx,
              14 + warmFrame * 95,
              16 + warmFrame * 55,
              25 + warmFrame * 18,
              fCov
            );
          } else if (glassCov > 0 && !isMetal) {
            // Pane glass: cool dusky reflection when off, blazing warm amber core when on
            const distCore = Math.hypot(dx * 1.1, ly * 0.9);
            const coreGlow = Math.exp(-distCore / 11.5);
            const offR = 38, offG = 48, offB = 72;
            const onR = 255, onG = lerp(185, 250, coreGlow), onB = lerp(75, 195, coreGlow);
            const r = lerp(offR, onR, clamp(lampPower, 0, 1));
            const g = lerp(offG, onG, clamp(lampPower, 0, 1));
            const b = lerp(offB, onB, clamp(lampPower, 0, 1));
            const alpha = lerp(0.55, 0.96, clamp(lampPower, 0, 1)) * glassCov;
            blendPixel(buf, idx, r, g, b, alpha);
          }
        }
      }

      // Lantern peaked cap + finial (ly in [-42, -19])
      if (ly >= -42 && ly < -18) {
        let capHalfW;
        if (ly >= -31) {
          capHalfW = lerp(4.0, 18.5, (ly + 31) / 12);
        } else {
          capHalfW = lerp(1.0, 4.0, (ly + 42) / 11);
          if (Math.abs(ly + 35) < 2.2) capHalfW = 3.5; // finial knob
        }
        const cov = clamp(capHalfW + 0.6 - adx, 0, 1);
        if (cov > 0) {
          const rim = dx < 0 ? 10 : 0;
          const warmUnder = ly > -22 ? lampPower * 65 : 0;
          blendPixel(buf, idx, 14 + rim + warmUnder, 17 + rim + warmUnder * 0.6, 28 + rim * 1.5, cov);
        }
      }
    }
  }
}

// Procedural smooth SDF Fox silhouette + fur shading + warm lamp rim lighting
function drawFox(buf, fox, lampPower) {
  const { x: fx, y: fy, phase, walkAmp, settle, lookUp } = fox;

  // Bounding box around fox for fast rasterization
  const x0 = Math.max(0, Math.floor(fx - 70));
  const x1 = Math.min(W - 1, Math.ceil(fx + 56));
  const y0 = Math.max(0, Math.floor(fy - 74));
  const y1 = Math.min(H - 1, Math.ceil(fy + 16));
  if (x1 <= x0 || y1 <= y0) return;

  // Animated body rig parameters (fox faces RIGHT, toward lamp)
  const stride = walkAmp;
  const bob = Math.abs(Math.sin(phase)) * 2.3 * stride;
  const sitDrop = settle * 3.2;

  // Hip & shoulder centers
  const hipX = fx - 14;
  const hipY = fy - 18 - bob + sitDrop * 0.85;
  const shX = fx + 10;
  const shY = fy - 21 - bob * 0.7 + sitDrop * 0.15;

  // Head center & look-up pitch
  const headPitch = lookUp * 0.56; // radians upward
  const neckTopX = shX + 7 - lookUp * 2.5;
  const neckTopY = shY - 11 - lookUp * 2.5;
  const headX = neckTopX + 2;
  const headY = neckTopY - 3;

  // Nose tip rotated upward by headPitch
  const snoutLen = 14.5;
  const noseX = headX + Math.cos(-headPitch + 0.08) * snoutLen;
  const noseY = headY + Math.sin(-headPitch + 0.08) * snoutLen + 1.5;

  // Ears (back & front) pitched slightly with head
  const earBaseX = headX - 2.5;
  const earBaseY = headY - 5.5;
  const earTipX = earBaseX - Math.sin(headPitch) * 7 - 1.0;
  const earTipY = earBaseY - Math.cos(headPitch) * 11.5;
  const ear2BaseX = headX + 2.5;
  const ear2BaseY = headY - 5.0;
  const ear2TipX = ear2BaseX - Math.sin(headPitch) * 6 + 2.2;
  const ear2TipY = ear2BaseY - Math.cos(headPitch) * 10.5;

  // Tail control points (bushy flowing S-curve trailing left)
  const tailSway = Math.sin(phase * 0.65) * 3.0 * stride + Math.sin(fox.phase * 0.22) * 1.5;
  const tailMidX = hipX - 17;
  const tailMidY = hipY + 3 + settle * 4.5 + tailSway * 0.4;
  const tailTipX = hipX - 31 + settle * 4.0;
  const tailTipY = hipY - 4 + settle * 6.5 + tailSway;

  // 4 legs (paws touch groundY)
  function legAngles(pOffset, baseX, baseY, isFront) {
    const s = Math.sin(phase + pOffset) * stride;
    const lift = Math.max(0, Math.cos(phase + pOffset)) * 5.0 * stride;
    const pawX = baseX + s * 9.5 + (isFront ? 2.5 : -1.5);
    const pawY = fy - lift + (settle * (isFront ? 0 : -1.5));
    const kneeX = (baseX + pawX) * 0.5 + (isFront ? -2.0 : 3.0);
    const kneeY = (baseY + pawY) * 0.5;
    return { baseX, baseY, kneeX, kneeY, pawX, pawY };
  }

  const backLegFar = legAngles(Math.PI, hipX - 2, hipY + 4, false);
  const backLegNear = legAngles(0, hipX + 1, hipY + 4, false);
  const frontLegFar = legAngles(0.35, shX - 1, shY + 4, true);
  const frontLegNear = legAngles(Math.PI + 0.35, shX + 2, shY + 4, true);

  // Helper to evaluate distance to tapered capsule
  function capsuleSdf(px, py, ax, ay, bx, by, rA, rB) {
    const res = distToSegment(px, py, ax, ay, bx, by);
    return res.dist - lerp(rA, rB, res.t);
  }

  // Soft snow shadow under fox when lamp turns on
  if (lampPower > 0.01) {
    const shadowCx = fx - 14;
    const shadowCy = fy + 2.5;
    for (let y = Math.max(0, Math.floor(shadowCy - 9)); y <= Math.min(H - 1, Math.ceil(shadowCy + 9)); y++) {
      for (let x = Math.max(0, Math.floor(shadowCx - 38)); x <= Math.min(W - 1, Math.ceil(shadowCx + 28)); x++) {
        const dx = (x - shadowCx) / 31;
        const dy = (y - shadowCy) / 6.2;
        const d2 = dx * dx + dy * dy;
        if (d2 < 1) {
          const sAlpha = Math.pow(1 - d2, 1.5) * 0.34 * lampPower;
          const idx = (y * W + x) * 4;
          blendPixel(buf, idx, 16, 18, 34, sAlpha);
        }
      }
    }
  }

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      // Check parts from far to near
      const dTail1 = capsuleSdf(x, y, hipX - 3, hipY + 1, tailMidX, tailMidY, 4.2, 6.8);
      const dTail2 = capsuleSdf(x, y, tailMidX, tailMidY, tailTipX, tailTipY, 6.8, 3.0);
      const dTail = Math.min(dTail1, dTail2);

      const dBackFar = Math.min(
        capsuleSdf(x, y, backLegFar.baseX, backLegFar.baseY, backLegFar.kneeX, backLegFar.kneeY, 4.4, 2.7),
        capsuleSdf(x, y, backLegFar.kneeX, backLegFar.kneeY, backLegFar.pawX, backLegFar.pawY, 2.6, 1.8)
      );
      const dFrontFar = Math.min(
        capsuleSdf(x, y, frontLegFar.baseX, frontLegFar.baseY, frontLegFar.kneeX, frontLegFar.kneeY, 3.6, 2.3),
        capsuleSdf(x, y, frontLegFar.kneeX, frontLegFar.kneeY, frontLegFar.pawX, frontLegFar.pawY, 2.2, 1.7)
      );

      const dBody = capsuleSdf(x, y, hipX, hipY, shX, shY, 8.2, 8.8);
      const dNeck = capsuleSdf(x, y, shX + 2, shY - 2, headX, headY + 2, 7.2, 6.0);
      const dHead = Math.hypot(x - headX, (y - headY) * 1.08) - 6.7;
      const dSnout = capsuleSdf(x, y, headX + 2, headY + 1.5, noseX, noseY, 4.2, 1.35);
      const dEarFar = capsuleSdf(x, y, ear2BaseX, ear2BaseY, ear2TipX, ear2TipY, 3.3, 0.7);
      const dEarNear = capsuleSdf(x, y, earBaseX, earBaseY, earTipX, earTipY, 3.6, 0.8);

      const dBackNear = Math.min(
        capsuleSdf(x, y, backLegNear.baseX, backLegNear.baseY, backLegNear.kneeX, backLegNear.kneeY, 4.6, 2.8),
        capsuleSdf(x, y, backLegNear.kneeX, backLegNear.kneeY, backLegNear.pawX, backLegNear.pawY, 2.7, 1.9)
      );
      const dFrontNear = Math.min(
        capsuleSdf(x, y, frontLegNear.baseX, frontLegNear.baseY, frontLegNear.kneeX, frontLegNear.kneeY, 3.8, 2.4),
        capsuleSdf(x, y, frontLegNear.kneeX, frontLegNear.kneeY, frontLegNear.pawX, frontLegNear.pawY, 2.3, 1.8)
      );

      const dMin = Math.min(
        dTail, dBackFar, dFrontFar, dBody, dNeck, dHead, dSnout, dEarFar, dEarNear, dBackNear, dFrontNear
      );
      if (dMin > 1.2) continue;

      const cov = clamp(0.8 - dMin, 0, 1);
      if (cov <= 0) continue;

      // Determine fur zone for color shading
      const light = sampleLampLight(x, y, lampPower);
      // Directional rim toward lamp (lamp is above and to the right)
      const toLampX = LAMP_HEAD_X - x;
      const toLampY = LAMP_HEAD_Y - y;
      const toLampLen = Math.hypot(toLampX, toLampY) || 1;
      const rim = clamp((x - fx) * 0.03 + (fy - y) * 0.015, 0, 1);

      // Fur albedo: russet orange body, dark paws/ear-tips, cream chest & tail tip
      let furR = 196, furG = 82, furB = 34; // russet coat
      const isTailTip = dTail2 < 0.8 && Math.hypot(x - tailTipX, y - tailTipY) < 9.5;
      const isChest = (dNeck < 0.8 || dBody < 0.8) && x > shX + 1.5 && y > headY + 3 && y < shY + 7;
      const isDarkPaw =
        (dBackNear < 0.8 || dFrontNear < 0.8 || dBackFar < 0.8 || dFrontFar < 0.8) && y > fy - 9;
      const isEarTip = (dEarNear < 0.8 && Math.hypot(x - earTipX, y - earTipY) < 4.5) ||
                       (dEarFar < 0.8 && Math.hypot(x - ear2TipX, y - ear2TipY) < 4.5);
      const isNose = Math.hypot(x - noseX, y - noseY) < 2.2;

      if (isTailTip || isChest) {
        furR = 242; furG = 228; furB = 208;
      } else if (isDarkPaw || isEarTip || isNose) {
        furR = 28; furG = 22; furB = 30;
      } else if (dBackFar < dBody - 0.5 || dFrontFar < dBody - 0.5 || dEarFar < dHead - 0.5) {
        // Far limbs slightly shadowed
        furR *= 0.72; furG *= 0.72; furB *= 0.76;
      }

      // Dusk ambient vs warm lamp illumination
      const duskAmbR = furR * 0.14 + 14;
      const duskAmbG = furG * 0.16 + 17;
      const duskAmbB = furB * 0.28 + 30;

      const litBoost = light * (0.68 + 0.55 * rim);
      let r = duskAmbR + furR * litBoost * 1.12;
      let g = duskAmbG + furG * litBoost * 0.96;
      let b = duskAmbB + furB * litBoost * 0.72;

      // Subtle cool moon/sky top rim before lamp turns on
      if (dMin > -1.3 && (y < shY - 5 || x < fx)) {
        const skyRim = (1 - clamp(-dMin / 1.3, 0, 1)) * 0.22;
        r += skyRim * 55;
        g += skyRim * 75;
        b += skyRim * 115;
      }

      // Tiny warm eye glint when facing lamp and lamp is on
      const eyeX = headX + 3.4;
      const eyeY = headY - 1.2 - lookUp * 1.4;
      const dEye = Math.hypot(x - eyeX, y - eyeY);
      if (dEye < 1.35) {
        const eyeA = clamp(1.35 - dEye, 0, 1);
        const glint = dEye < 0.65 ? (0.35 + 0.65 * lampPower) : 0;
        r = lerp(r, 12 + glint * 240, eyeA);
        g = lerp(g, 10 + glint * 195, eyeA);
        b = lerp(b, 16 + glint * 110, eyeA);
      }

      const idx = (y * W + x) * 4;
      blendPixel(buf, idx, r, g, b, cov);
    }
  }
}

// Create deterministic snowflake field
function createSnowField() {
  const rng = makeRng(88421);
  const flakes = [];
  const count = 230;
  for (let i = 0; i < count; i++) {
    // Layer 0: far tiny, Layer 1: mid, Layer 2: near soft bokeh
    const layer = i < 110 ? 0 : i < 195 ? 1 : 2;
    flakes.push({
      x0: rng() * W,
      y0: rng() * H,
      layer,
      radius: layer === 0 ? 0.8 + rng() * 0.7 : layer === 1 ? 1.3 + rng() * 1.1 : 2.3 + rng() * 1.6,
      fallSpeed: layer === 0 ? 28 + rng() * 16 : layer === 1 ? 48 + rng() * 24 : 74 + rng() * 32,
      driftPhase: rng() * Math.PI * 2,
      driftAmp: layer === 0 ? 6 + rng() * 6 : layer === 1 ? 12 + rng() * 10 : 18 + rng() * 14,
      alpha: layer === 0 ? 0.35 + rng() * 0.25 : layer === 1 ? 0.55 + rng() * 0.3 : 0.45 + rng() * 0.3,
    });
  }
  return flakes;
}

// Render one complete RGBA frame at frameIdx
function renderFrame(frameIdx, backdrop, flakes, frameBuf) {
  const t = frameIdx / FPS;
  const lampPower = getLampPower(t);
  const fox = getFoxState(t);

  // 1. Copy static sky & mountain backdrop + twinkling stars
  const { bg, stars } = backdrop;
  for (let i = 0, p = 0; i < W * H; i++, p += 3) {
    const o = i * 4;
    frameBuf[o] = clamp(bg[p], 0, 255);
    frameBuf[o + 1] = clamp(bg[p + 1], 0, 255);
    frameBuf[o + 2] = clamp(bg[p + 2], 0, 255);
    frameBuf[o + 3] = 255;
  }

  // Stars twinkle subtly in upper sky
  for (const s of stars) {
    const tw = 0.55 + 0.45 * Math.sin(t * 2.4 + s.phase);
    drawDisc(frameBuf, s.x, s.y, s.r, 200, 215, 255, s.b * tw * 0.7, true);
  }

  // 2. Render snowy slope with dusk shading + warm lamp illumination pool
  for (let x = 0; x < W; x++) {
    const gy = groundY(x);
    const yStart = Math.max(0, Math.floor(gy - 1));
    for (let y = yStart; y < H; y++) {
      const aa = clamp(y - gy + 0.5, 0, 1);
      if (aa <= 0) continue;
      const depth = clamp((y - gy) / (H - gy), 0, 1);
      // Subtle wind-swept snow contour shading
      const ripple = Math.sin(x * 0.032 + y * 0.07) * 0.5 + 0.5;
      let sr = lerp(64, 34, depth) + ripple * 8;
      let sg = lerp(78, 44, depth) + ripple * 9;
      let sb = lerp(114, 70, depth) + ripple * 12;

      // Crisp bright moonlit crest right along slope edge
      if (y - gy < 3.5) {
        const crest = 1 - clamp((y - gy) / 3.5, 0, 1);
        sr += crest * 22;
        sg += crest * 26;
        sb += crest * 34;
      }

      // Warm lamp pool on the snow surface (elliptical perspective projection)
      if (lampPower > 0.001) {
        const dx = x - LAMP_HEAD_X;
        const dy = y - (LAMP_BASE_Y + 6);
        const poolDist = Math.hypot(dx / 1.45, dy * 1.15);
        const pool = Math.exp(-Math.pow(poolDist / 138, 1.85)) * lampPower;
        const hotCenter = Math.exp(-Math.pow(poolDist / 52, 2.0)) * lampPower;
        sr += pool * 185 + hotCenter * 55;
        sg += pool * 118 + hotCenter * 48;
        sb += pool * 38 + hotCenter * 18;
      }

      const idx = (y * W + x) * 4;
      blendPixel(frameBuf, idx, sr, sg, sb, aa);
    }
  }

  // 3. Far & mid snow flakes (behind lamp & fox)
  const windShift = t * 24;
  for (const f of flakes) {
    if (f.layer === 2) continue;
    const fy = (f.y0 + t * f.fallSpeed) % (H + 16) - 8;
    const fx = ((f.x0 + windShift + Math.sin(t * 1.4 + f.driftPhase) * f.driftAmp) % (W + 20) + (W + 20)) % (W + 20) - 10;
    const warm = sampleLampLight(fx, fy, lampPower);
    const r = lerp(155, 255, clamp(warm * 1.2, 0, 1));
    const g = lerp(175, 220, clamp(warm * 1.2, 0, 1));
    const b = lerp(218, 145, clamp(warm * 1.2, 0, 1));
    const a = clamp(f.alpha + warm * 0.35, 0, 0.95);
    drawDisc(frameBuf, fx, fy, f.radius, r, g, b, a, false);
  }

  // 4. Street lamp (right of center)
  drawLamp(frameBuf, lampPower);

  // 5. Small fox walking in from left, stopping beneath lamp, looking up
  drawFox(frameBuf, fox, lampPower);

  // 6. Volumetric warm light halo + downward cone bloom (at 2.5s+)
  if (lampPower > 0.002) {
    const maxR = 360;
    const gx0 = Math.max(0, LAMP_HEAD_X - maxR);
    const gx1 = Math.min(W - 1, LAMP_HEAD_X + maxR);
    const gy0 = Math.max(0, LAMP_HEAD_Y - 260);
    const gy1 = Math.min(H - 1, Math.ceil(LAMP_BASE_Y + 180));

    for (let y = gy0; y <= gy1; y++) {
      const dy = y - LAMP_HEAD_Y;
      for (let x = gx0; x <= gx1; x++) {
        const dx = x - LAMP_HEAD_X;
        const d = Math.hypot(dx, dy);
        // Smooth radial envelope so halo reaches exact 0 inside the bounding box
        const radialFade = 1 - smoothstep(140, 320, d);
        if (radialFade <= 0) continue;
        // Soft atmospheric halo around lantern
        const halo = (Math.exp(-d / 52) * 0.42 + Math.exp(-d / 120) * 0.13) * radialFade;
        // Soft downward volumetric mist cone
        let cone = 0;
        if (dy > -15) {
          const spread = 24 + Math.max(0, dy) * 0.56;
          const horiz = Math.exp(-Math.pow(dx / spread, 2));
          const vert = smoothstep(-15, 35, dy) * Math.exp(-Math.max(0, dy) / 260);
          cone = horiz * vert * 0.24 * radialFade;
        }
        const glow = (halo + cone) * lampPower;
        if (glow > 0.002) {
          const idx = (y * W + x) * 4;
          addGlow(frameBuf, idx, glow * 235, glow * 155, glow * 62);
        }
      }
    }
  }

  // 7. Foreground snow drift + near bokeh snowflakes
  for (let x = 0; x < W; x++) {
    const fgy = fgRidgeY(x);
    for (let y = Math.max(0, Math.floor(fgy - 1)); y < H; y++) {
      const aa = clamp(y - fgy + 0.5, 0, 1);
      if (aa <= 0) continue;
      const depth = clamp((y - fgy) / (H - fgy), 0, 1);
      let r = lerp(42, 22, depth);
      let g = lerp(52, 29, depth);
      let b = lerp(80, 48, depth);
      if (lampPower > 0.001) {
        const dx = x - LAMP_HEAD_X;
        const pool = Math.exp(-Math.pow(dx / 180, 2)) * (1 - depth * 0.65) * 0.35 * lampPower;
        r += pool * 150;
        g += pool * 92;
        b += pool * 32;
      }
      const idx = (y * W + x) * 4;
      blendPixel(frameBuf, idx, r, g, b, aa * 0.92);
    }
  }

  for (const f of flakes) {
    if (f.layer !== 2) continue;
    const fy = (f.y0 + t * f.fallSpeed) % (H + 20) - 10;
    const fx = ((f.x0 + windShift * 1.25 + Math.sin(t * 1.7 + f.driftPhase) * f.driftAmp) % (W + 24) + (W + 24)) % (W + 24) - 12;
    const warm = sampleLampLight(fx, fy, lampPower);
    const r = lerp(170, 255, clamp(warm * 1.3, 0, 1));
    const g = lerp(188, 225, clamp(warm * 1.3, 0, 1));
    const b = lerp(225, 155, clamp(warm * 1.3, 0, 1));
    const a = clamp(f.alpha + warm * 0.3, 0, 0.85);
    drawDisc(frameBuf, fx, fy, f.radius, r, g, b, a, false);
  }

  // Subtle dark vignette for cinematic vertical framing
  for (let y = 0; y < H; y++) {
    const ny = (y / H - 0.5) * 2;
    for (let x = 0; x < W; x++) {
      const nx = (x / W - 0.5) * 2;
      const r2 = nx * nx * 0.7 + ny * ny * 0.55;
      if (r2 > 0.45) {
        const vig = 1 - clamp((r2 - 0.45) * 0.32, 0, 0.38);
        const idx = (y * W + x) * 4;
        frameBuf[idx] *= vig;
        frameBuf[idx + 1] *= vig;
        frameBuf[idx + 2] *= vig;
      }
    }
  }
}

// Synthesize 4.0s stereo 48kHz PCM WAV audio (wind + snow footsteps + warm lamp chime)
function generateStereoWav(outPath) {
  const numSamples = Math.round(SAMPLE_RATE * DURATION);
  const left = new Float32Array(numSamples);
  const right = new Float32Array(numSamples);
  const rng = makeRng(4410099);

  // Pink-ish noise state for left and right cold winter breeze
  let lpL1 = 0, lpL2 = 0, lpR1 = 0, lpR2 = 0;

  // Footstep timestamps during fox walk (0.20s .. 1.98s)
  const stepTimes = [0.22, 0.48, 0.74, 1.00, 1.26, 1.52, 1.78, 1.96];

  // Warm harmonic chime notes triggered at 2.50s (Dmaj9 gentle celesta-like shimmer)
  const chimeNotes = [
    { freq: 293.66, delay: 0.00, amp: 0.16, decay: 1.45, pan: 0.56 }, // D4
    { freq: 440.00, delay: 0.02, amp: 0.13, decay: 1.35, pan: 0.52 }, // A4
    { freq: 554.37, delay: 0.06, amp: 0.10, decay: 1.25, pan: 0.62 }, // C#5
    { freq: 659.25, delay: 0.11, amp: 0.09, decay: 1.20, pan: 0.48 }, // E5
    { freq: 739.99, delay: 0.16, amp: 0.07, decay: 1.15, pan: 0.58 }, // F#5
  ];

  for (let i = 0; i < numSamples; i++) {
    const t = i / SAMPLE_RATE;

    // 1. Soft stereo winter wind bed
    const wL = rng() * 2 - 1;
    const wR = rng() * 2 - 1;
    lpL1 = lpL1 * 0.965 + wL * 0.035;
    lpL2 = lpL2 * 0.988 + lpL1 * 0.012;
    lpR1 = lpR1 * 0.965 + wR * 0.035;
    lpR2 = lpR2 * 0.988 + lpR1 * 0.012;
    const gust = 0.72 + 0.28 * Math.sin(t * 1.15) + 0.12 * Math.cos(t * 2.6);
    const windGain = 0.26 * gust;
    let sL = lpL2 * windGain;
    let sR = lpR2 * windGain;

    // 2. Subtle quiet dusk drone before & after lamp
    const padEnv = smoothstep(0.0, 0.8, t) * (1 - smoothstep(3.5, 4.0, t));
    const duskPad = 0.035 * Math.sin(2 * Math.PI * 146.83 * t) * padEnv;
    sL += duskPad;
    sR += duskPad * 0.95;

    // 3. Soft snow paw-steps panned along fox path
    for (let k = 0; k < stepTimes.length; k++) {
      const dt = t - stepTimes[k];
      if (dt >= 0 && dt < 0.09) {
        const env = Math.exp(-dt * 48) * Math.sin(Math.min(1, dt / 0.012) * Math.PI * 0.5);
        const crunch = (rng() * 2 - 1) * 0.12 * env + Math.sin(2 * Math.PI * 185 * dt) * 0.03 * Math.exp(-dt * 65);
        const pan = lerp(0.22, 0.50, k / (stepTimes.length - 1));
        sL += crunch * (1 - pan);
        sR += crunch * pan;
      }
    }

    // 4. Lamp relay click + warm glow hum + harmonic chime at 2.50s
    if (t >= LAMP_ON_TIME) {
      const dt = t - LAMP_ON_TIME;
      // Crisp tiny switch click at 2.50s
      if (dt < 0.03) {
        const click = Math.sin(2 * Math.PI * 1480 * dt) * Math.exp(-dt * 190) * 0.14;
        sL += click * 0.45;
        sR += click * 0.55;
      }
      // Warm filament hum (110Hz + 220Hz soft)
      const humEnv = smoothstep(0.0, 0.25, dt) * (1 - smoothstep(3.6, 4.0, t));
      const hum = (Math.sin(2 * Math.PI * 110 * dt) * 0.038 + Math.sin(2 * Math.PI * 220 * dt) * 0.015) * humEnv;
      sL += hum * 0.44;
      sR += hum * 0.56;

      // Chime chord
      for (const n of chimeNotes) {
        const nt = dt - n.delay;
        if (nt >= 0) {
          const attack = smoothstep(0.0, 0.014, nt);
          const env = attack * Math.exp(-nt / n.decay);
          const tone =
            (Math.sin(2 * Math.PI * n.freq * nt) * 0.8 +
             Math.sin(2 * Math.PI * n.freq * 2.0 * nt) * 0.2 * Math.exp(-nt * 2.5)) *
            n.amp *
            env;
          sL += tone * (1 - n.pan) * 1.4;
          sR += tone * n.pan * 1.4;
        }
      }
    }

    // Master fade-in / fade-out
    const masterEnv = smoothstep(0.0, 0.12, t) * (1 - smoothstep(3.75, 4.0, t));
    left[i] = Math.tanh(sL * masterEnv * 1.25) * 0.78;
    right[i] = Math.tanh(sR * masterEnv * 1.25) * 0.78;
  }

  // Write 16-bit PCM WAV header + interleaved samples
  const dataBytes = numSamples * 4;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write('WAVE', 8);
  wav.write('fmt ', 12);
  wav.writeUInt32LE(16, 16); // PCM chunk size
  wav.writeUInt16LE(1, 20); // PCM format
  wav.writeUInt16LE(2, 22); // Stereo
  wav.writeUInt32LE(SAMPLE_RATE, 24);
  wav.writeUInt32LE(SAMPLE_RATE * 4, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(dataBytes, 40);

  let off = 44;
  for (let i = 0; i < numSamples; i++) {
    const l = clamp(Math.round(left[i] * 32767), -32768, 32767);
    const r = clamp(Math.round(right[i] * 32767), -32768, 32767);
    wav.writeInt16LE(l, off);
    wav.writeInt16LE(r, off + 2);
    off += 4;
  }
  fs.writeFileSync(outPath, wav);
}

async function main() {
  const startMs = Date.now();
  generateStereoWav(TMP_WAV);

  const backdrop = buildStaticBackdrop();
  const flakes = createSnowField();
  const frameBuf = Buffer.alloc(W * H * 4);

  const ffmpegArgs = [
    '-y',
    '-f', 'rawvideo',
    '-pix_fmt', 'rgba',
    '-s', `${W}x${H}`,
    '-r', String(FPS),
    '-i', 'pipe:0',
    '-i', TMP_WAV,
    '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p',
    '-crf', '18',
    '-preset', 'medium',
    '-c:a', 'aac',
    '-b:a', '192k',
    '-shortest',
    '-movflags', '+faststart',
    OUT_MP4,
  ];

  const ff = spawn('ffmpeg', ffmpegArgs, { stdio: ['pipe', 'ignore', 'pipe'] });
  let stderr = '';
  ff.stderr.on('data', (chunk) => {
    stderr += chunk.toString();
  });

  const ffDone = new Promise((resolve, reject) => {
    ff.on('error', reject);
    ff.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg exited with code ${code}: ${stderr.slice(-600)}`));
    });
  });

  for (let f = 0; f < TOTAL_FRAMES; f++) {
    renderFrame(f, backdrop, flakes, frameBuf);
    const ok = ff.stdin.write(frameBuf);
    if (!ok) {
      await new Promise((r) => ff.stdin.once('drain', r));
    }
  }
  ff.stdin.end();
  await ffDone;

  try {
    fs.unlinkSync(TMP_WAV);
  } catch (_) {}

  const elapsedMs = Date.now() - startMs;
  console.log(JSON.stringify({ out: OUT_MP4, renderMs: elapsedMs, frames: TOTAL_FRAMES }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
