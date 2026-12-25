#!/usr/bin/env python3
"""Procedural dusk snowfall, fox, streetlamp, and stereo audio generator."""

import math
import os
import struct
import subprocess
import sys
import threading
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_MP4 = os.path.join(OUT_DIR, "out.mp4")

WIDTH = 540
HEIGHT = 960
FPS = 24
DURATION = 4.0
NUM_FRAMES = int(FPS * DURATION)  # 96
SAMPLE_RATE = 44100
LAMP_ON_TIME = 2.5


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def hill_y(x: float) -> float:
    """Foreground snowy hill contour."""
    return 716.0 - 42.0 * math.sin((x - 50.0) / 540.0 * math.pi * 0.92) - 14.0 * math.cos(x / 165.0)


def hill_slope(x: float) -> float:
    """Slope dy/dx of foreground snowy hill."""
    eps = 1.0
    return (hill_y(x + eps) - hill_y(x - eps)) / (2.0 * eps)


def mid_hill_y(x: float) -> float:
    """Mid-ground snow ridge behind the main hill."""
    return 642.0 - 26.0 * math.sin((x + 110.0) / 480.0 * math.pi) + 12.0 * math.cos(x / 130.0)


def far_ridge_y(x: float) -> float:
    """Distant mountain/tree ridge."""
    return 596.0 + 18.0 * math.sin(x / 150.0) + 9.0 * math.cos(x / 65.0)


def lamp_intensity(t: float) -> float:
    """Warm tungsten ignition curve starting cleanly at t = 2.5s."""
    if t < LAMP_ON_TIME:
        return 0.0
    dt = t - LAMP_ON_TIME
    rise = 1.0 - math.exp(-dt * 15.0)
    # Subtle warm filament bloom settle
    overshoot = 0.08 * math.exp(-dt * 7.5) * math.sin(dt * 18.0)
    return max(0.0, min(1.1, rise + overshoot))


def build_static_backdrop() -> tuple[np.ndarray, np.ndarray]:
    """Build twilight sky, distant ridges, snow hills, and precomputed light maps."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    # Vertical twilight sky gradient: deep indigo zenith -> muted violet -> dusty rose horizon
    ny = np.clip(yy / 640.0, 0.0, 1.0)
    # Color stops
    c_top = np.array([11.0, 17.0, 38.0], dtype=np.float32)
    c_mid = np.array([34.0, 44.0, 78.0], dtype=np.float32)
    c_low = np.array([106.0, 74.0, 98.0], dtype=np.float32)
    c_hor = np.array([162.0, 110.0, 112.0], dtype=np.float32)

    sky = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    w1 = np.clip(ny / 0.45, 0.0, 1.0)[..., None]
    w2 = np.clip((ny - 0.45) / 0.35, 0.0, 1.0)[..., None]
    w3 = np.clip((ny - 0.80) / 0.20, 0.0, 1.0)[..., None]

    sky = c_top * (1.0 - w1) + c_mid * w1
    sky = np.where(ny[..., None] > 0.45, c_mid * (1.0 - w2) + c_low * w2, sky)
    sky = np.where(ny[..., None] > 0.80, c_low * (1.0 - w3) + c_hor * w3, sky)

    # Subtle dusk atmospheric glow left-of-center near horizon
    glow_dx = (xx - 170.0) / 260.0
    glow_dy = (yy - 585.0) / 150.0
    horizon_glow = np.exp(-(glow_dx * glow_dx + glow_dy * glow_dy))
    sky += horizon_glow[..., None] * np.array([32.0, 18.0, 16.0], dtype=np.float32)

    # Deterministic twilight stars in upper sky
    rng = np.random.default_rng(42)
    for _ in range(55):
        sx = int(rng.integers(10, WIDTH - 10))
        sy = int(rng.integers(15, 340))
        bright = float(rng.uniform(0.35, 0.95)) * (1.0 - sy / 380.0)
        sky[sy, sx] += np.array([210.0, 220.0, 245.0]) * bright

    # Distant misty ridge + soft pine silhouettes
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    far_pts = [(x, far_ridge_y(x)) for x in range(0, WIDTH + 10, 10)]
    draw.polygon(far_pts + [(WIDTH, HEIGHT), (0, HEIGHT)], fill=(38, 43, 69, 255))

    # Faint distant spruce silhouettes on left & far right
    tree_rng = np.random.default_rng(77)
    for tx in list(range(18, 200, 22)) + list(range(455, 535, 24)):
        base_y = far_ridge_y(tx) + 6
        th = float(tree_rng.uniform(28, 56))
        tw = th * 0.34
        pts = [
            (tx, base_y - th),
            (tx - tw, base_y),
            (tx + tw, base_y),
        ]
        draw.polygon(pts, fill=(30, 35, 58, 230))

    # Mid-ground snow ridge
    mid_pts = [(x, mid_hill_y(x)) for x in range(0, WIDTH + 8, 8)]
    draw.polygon(mid_pts + [(WIDTH, HEIGHT), (0, HEIGHT)], fill=(63, 76, 110, 255))

    # Foreground main snow hill with vertical twilight shading
    fg_arr = np.array(img, dtype=np.float32)
    xs = np.arange(WIDTH, dtype=np.float32)
    hy = np.array([hill_y(float(x)) for x in xs], dtype=np.float32)
    fg_mask = yy >= hy[None, :]

    # Depth below snow crest gives smooth cool slate gradient
    depth = np.clip((yy - hy[None, :]) / 290.0, 0.0, 1.0)
    snow_crest = np.array([138.0, 152.0, 186.0], dtype=np.float32)
    snow_mid = np.array([82.0, 96.0, 134.0], dtype=np.float32)
    snow_deep = np.array([34.0, 44.0, 74.0], dtype=np.float32)

    snow_col = np.where(
        depth[..., None] < 0.35,
        snow_crest * (1.0 - depth[..., None] / 0.35) + snow_mid * (depth[..., None] / 0.35),
        snow_mid * (1.0 - (depth[..., None] - 0.35) / 0.65)
        + snow_deep * ((depth[..., None] - 0.35) / 0.65),
    )
    # Subtle grain/sparkle texture on snow surface
    grain = rng.normal(0.0, 2.5, (HEIGHT, WIDTH, 1)).astype(np.float32)
    snow_col = np.clip(snow_col + grain, 0.0, 255.0)

    # Soft anti-aliased hill edge (2px blend)
    edge_alpha = np.clip((yy - hy[None, :] + 1.0) / 2.0, 0.0, 1.0)[..., None]
    base_rgb = fg_arr * (1.0 - edge_alpha) + snow_col * edge_alpha

    # Precompute lamp volumetric cone & snow ground illumination map
    lamp_x = 368.0
    lamp_head_y = 326.0
    snow_ground_y = hill_y(lamp_x)  # ~674

    # Cone beam from lantern downward
    dy = np.maximum(0.0, yy - lamp_head_y)
    cone_half_w = 24.0 + dy * 0.48
    dx_norm = (xx - lamp_x) / np.maximum(1.0, cone_half_w)
    vertical_falloff = np.exp(-dy / 360.0) * np.clip((yy - (lamp_head_y - 12.0)) / 24.0, 0.0, 1.0)
    cone_radial = np.exp(-1.55 * dx_norm * dx_norm)
    beam_map = cone_radial * vertical_falloff

    # Intense warm halo directly around lantern bulb
    bulb_dist2 = ((xx - lamp_x) ** 2 + (yy - lamp_head_y) ** 2)
    bulb_halo = np.exp(-bulb_dist2 / (46.0 ** 2)) * 1.15 + np.exp(-bulb_dist2 / (18.0 ** 2)) * 1.4

    # Ground snow pool reflection centered slightly below lamp on hill
    pool_dx = (xx - (lamp_x - 10.0)) / 145.0
    pool_dy = (yy - (snow_ground_y + 28.0)) / 62.0
    snow_pool = np.exp(-(pool_dx * pool_dx + pool_dy * pool_dy) * 1.35) * edge_alpha[..., 0]

    # Combined warm light field (RGB additive + multiplicative boost on snow)
    light_field = (beam_map * 0.42 + bulb_halo * 0.72 + snow_pool * 0.92)[..., None]

    return base_rgb.astype(np.float32), light_field.astype(np.float32)


def draw_streetlamp(overlay: Image.Image, lamp_x: float, base_y: float, glow: float) -> None:
    """Draw the ornate dark streetlamp to the right of center and its warm bulb."""
    draw = ImageDraw.Draw(overlay, "RGBA")
    iron_dark = (15, 19, 32, 255)
    iron_rim = (48, 58, 86, 200) if glow < 0.05 else (95, 76, 56, 220)

    top_y = 344.0
    # Stepped cast-iron pedestal base anchored into snow
    draw.rectangle([lamp_x - 14, base_y - 8, lamp_x + 14, base_y + 6], fill=iron_dark)
    draw.polygon(
        [
            (lamp_x - 11, base_y - 8),
            (lamp_x + 11, base_y - 8),
            (lamp_x + 7, base_y - 42),
            (lamp_x - 7, base_y - 42),
        ],
        fill=iron_dark,
    )
    draw.rectangle([lamp_x - 9, base_y - 47, lamp_x + 9, base_y - 41], fill=iron_dark)

    # Tapered main post
    draw.polygon(
        [
            (lamp_x - 5.2, base_y - 47),
            (lamp_x + 5.2, base_y - 47),
            (lamp_x + 3.2, top_y + 16),
            (lamp_x - 3.2, top_y + 16),
        ],
        fill=iron_dark,
    )
    # Subtle rim highlight along left edge of post
    draw.line([(lamp_x - 3.5, base_y - 48), (lamp_x - 2.3, top_y + 18)], fill=iron_rim, width=1)

    # Decorative collar & crossbar
    draw.rectangle([lamp_x - 14, top_y + 14, lamp_x + 14, top_y + 18], fill=iron_dark)
    draw.ellipse([lamp_x - 7, top_y + 10, lamp_x + 7, top_y + 22], fill=iron_dark)

    # Lantern housing (bottom frame y=top_y+12 -> top_y-28)
    l_bot = top_y + 12
    l_top = top_y - 28

    # Glass pane backdrop
    if glow > 0.01:
        r_g = int(110 + 145 * min(1.0, glow))
        g_g = int(95 + 135 * min(1.0, glow))
        b_g = int(85 + 65 * min(1.0, glow))
        glass_col = (r_g, g_g, b_g, 240)
    else:
        glass_col = (44, 56, 82, 190)

    draw.polygon(
        [
            (lamp_x - 10, l_bot),
            (lamp_x + 10, l_bot),
            (lamp_x + 15, l_top),
            (lamp_x - 15, l_top),
        ],
        fill=glass_col,
    )

    # Glowing filament core when lit
    if glow > 0.01:
        br = int(10 + 5 * min(1.0, glow))
        draw.ellipse(
            [lamp_x - br, (l_bot + l_top) * 0.5 - br, lamp_x + br, (l_bot + l_top) * 0.5 + br],
            fill=(255, 248, 210, int(255 * min(1.0, glow))),
        )

    # Lantern struts & frame
    draw.line([(lamp_x - 10, l_bot), (lamp_x - 15, l_top)], fill=iron_dark, width=3)
    draw.line([(lamp_x + 10, l_bot), (lamp_x + 15, l_top)], fill=iron_dark, width=3)
    draw.line([(lamp_x, l_bot), (lamp_x, l_top)], fill=iron_dark, width=2)
    draw.line([(lamp_x - 11, l_bot), (lamp_x + 11, l_bot)], fill=iron_dark, width=3)

    # Peaked pagoda cap & finial
    draw.polygon(
        [
            (lamp_x - 18, l_top),
            (lamp_x + 18, l_top),
            (lamp_x + 7, l_top - 12),
            (lamp_x - 7, l_top - 12),
        ],
        fill=iron_dark,
    )
    draw.polygon(
        [
            (lamp_x - 5, l_top - 12),
            (lamp_x + 5, l_top - 12),
            (lamp_x, l_top - 22),
        ],
        fill=iron_dark,
    )


def rot_pt(px: float, py: float, cx: float, cy: float, angle: float) -> tuple[float, float]:
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = px - cx, py - cy
    return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca


def draw_fox(
    overlay: Image.Image,
    x: float,
    t: float,
    walk_amp: float,
    phase: float,
    head_pitch: float,
    glow: float,
) -> None:
    """Draw a small articulated fox walking in from the left and looking up at the lamp."""
    draw = ImageDraw.Draw(overlay, "RGBA")
    ground_y = hill_y(x)
    slope_ang = math.atan(hill_slope(x)) * 0.65

    # Warmth shifts the fox coat from twilight dusk russet to sunlit-warm amber
    def lerp_col(c0, c1, u):
        return (
            int(c0[0] + (c1[0] - c0[0]) * u),
            int(c0[1] + (c1[1] - c0[1]) * u),
            int(c0[2] + (c1[2] - c0[2]) * u),
            255,
        )

    w = min(1.0, glow * 0.95)
    fur_main = lerp_col((128, 66, 62), (222, 108, 46), w)
    fur_dark = lerp_col((68, 44, 58), (154, 62, 28), w)
    fur_rim = lerp_col((148, 92, 86), (255, 178, 92), w)
    cream = lerp_col((178, 178, 198), (252, 236, 212), w)
    paw_col = lerp_col((24, 24, 38), (38, 28, 30), w)

    # Subtle vertical walk bob
    bob = -abs(math.sin(phase)) * 2.8 * walk_amp
    hip_x, hip_y = x - 17.0, ground_y - 23.0 + bob
    sh_x, sh_y = x + 15.0, ground_y - 24.0 + bob

    # Ground shadow under fox (deepens subtly when lamp turns on, pointing left away from lamp)
    sh_alpha = int(55 + 65 * w)
    draw.ellipse(
        [x - 32 - 8 * w, ground_y - 5, x + 24, ground_y + 7],
        fill=(18, 24, 42, sh_alpha),
    )

    # Helper to draw an articulated leg
    def draw_leg(ax: float, ay: float, swing: float, col: tuple, is_front: bool):
        ang_upper = swing * 0.42 * walk_amp + (0.06 if is_front else -0.14)
        len1 = 12.0
        kx = ax + math.sin(ang_upper) * len1
        ky = ay + math.cos(ang_upper) * len1
        ang_lower = ang_upper - 0.18 + max(0.0, -swing) * 0.45 * walk_amp
        len2 = 12.5
        fx = kx + math.sin(ang_lower) * len2
        fy = min(hill_y(fx) + 1.5, ky + math.cos(ang_lower) * len2)
        draw.line([(ax, ay), (kx, ky)], fill=col, width=5)
        draw.line([(kx, ky), (fx, fy)], fill=paw_col, width=4)
        draw.ellipse([fx - 2.5, fy - 2.0, fx + 3.0, fy + 2.2], fill=paw_col)

    # Far legs (drawn behind body)
    draw_leg(hip_x + 2, hip_y + 2, math.sin(phase + math.pi), fur_dark, False)
    draw_leg(sh_x - 2, sh_y + 2, math.sin(phase + 0.35), fur_dark, True)

    # Bushy swaying tail with white tip
    tail_wag = math.sin(t * 2.8) * 0.12 + 0.08 * (1.0 - walk_amp)
    t_pts = [
        (hip_x - 4, hip_y - 1),
        (hip_x - 21, hip_y + 3 + tail_wag * 14),
        (hip_x - 36, hip_y + 10 + tail_wag * 26),
        (hip_x - 44, hip_y + 5 + tail_wag * 30),
        (hip_x - 35, hip_y - 5 + tail_wag * 20),
        (hip_x - 16, hip_y - 7 + tail_wag * 8),
    ]
    draw.polygon(t_pts, fill=fur_main)
    # White tail tip
    tip_pts = [
        t_pts[2],
        t_pts[3],
        t_pts[4],
        ((t_pts[2][0] + t_pts[4][0]) * 0.5 + 4, (t_pts[2][1] + t_pts[4][1]) * 0.5),
    ]
    draw.polygon(tip_pts, fill=cream)

    # Torso polygon aligned gently with slope
    torso = [
        (hip_x - 8, hip_y - 7),
        (x, ground_y - 32 + bob),
        (sh_x + 8, sh_y - 8),
        (sh_x + 6, sh_y + 7),
        (x, ground_y - 17 + bob),
        (hip_x - 6, hip_y + 7),
    ]
    torso = [rot_pt(px, py, x, ground_y - 24, slope_ang) for px, py in torso]
    draw.polygon(torso, fill=fur_main)

    # Warm back rim highlight when lamp is on
    if w > 0.02:
        draw.line([torso[0], torso[1], torso[2]], fill=fur_rim, width=2)

    # Chest ruff
    chest = [
        (sh_x + 1, sh_y - 6),
        (sh_x + 12, sh_y - 4),
        (sh_x + 10, sh_y + 9),
        (sh_x - 1, sh_y + 8),
    ]
    draw.polygon(chest, fill=cream)

    # Near legs (drawn in front of body)
    draw_leg(hip_x - 1, hip_y + 2, math.sin(phase), fur_main, False)
    draw_leg(sh_x + 1, sh_y + 2, math.sin(phase + math.pi + 0.35), fur_main, True)

    # Articulated Neck & Head (pivots smoothly upward when looking at lamp)
    neck_x, neck_y = sh_x + 5.0, sh_y - 6.0
    # Note: positive head_pitch rotates upward (counter-clockwise in screen coords -> negative angle)
    ang = -head_pitch
    head_cx, head_cy = rot_pt(neck_x + 8.0, neck_y - 9.0, neck_x, neck_y, ang * 0.55)

    # Neck bridge
    draw.line([(neck_x - 2, neck_y + 3), (head_cx, head_cy + 3)], fill=fur_main, width=11)

    def hpt(dx: float, dy: float) -> tuple[float, float]:
        return rot_pt(head_cx + dx, head_cy + dy, head_cx, head_cy, ang)

    # Head skull & pointed snout
    head_poly = [
        hpt(-8, -8),
        hpt(4, -10),
        hpt(11, -3),
        hpt(21, -1),
        hpt(21, 2),
        hpt(10, 5),
        hpt(-3, 7),
        hpt(-9, 2),
    ]
    draw.polygon(head_poly, fill=fur_main)

    # White cheek & lower jaw
    cheek_poly = [
        hpt(2, 1),
        hpt(20, 0.5),
        hpt(19, 2.5),
        hpt(8, 5.5),
        hpt(-2, 6),
    ]
    draw.polygon(cheek_poly, fill=cream)

    # Far & Near pointed fox ears
    ear_far = [hpt(-1, -8), hpt(3, -21), hpt(7, -8)]
    ear_near = [hpt(-7, -6), hpt(-4, -22), hpt(2, -8)]
    draw.polygon(ear_far, fill=fur_dark)
    draw.polygon(ear_near, fill=fur_main)
    # Dark ear tips & pale inner ear
    draw.polygon([hpt(-4.8, -16), hpt(-4, -22), hpt(-1.5, -16)], fill=paw_col)
    draw.polygon([hpt(-4.5, -9), hpt(-3.5, -16), hpt(-0.5, -9)], fill=cream)

    # Tiny dark nose tip
    nx, ny = hpt(21.2, -0.2)
    draw.ellipse([nx - 2.0, ny - 1.7, nx + 1.8, ny + 1.7], fill=paw_col)

    # Eye + warm catchlight when lamp illuminates
    ex, ey = hpt(6.5, -3.2)
    draw.ellipse([ex - 1.6, ey - 1.6, ex + 1.6, ey + 1.6], fill=paw_col)
    if w > 0.15:
        draw.point((int(ex + 0.5), int(ey - 0.5)), fill=(255, 240, 190, 255))

    # Subtle cold breath mist puff when stopped in dusk chill
    if t > 1.95:
        for b_start in (2.05, 3.05):
            dt_b = t - b_start
            if 0.0 < dt_b < 0.75:
                alpha_b = int(52 * math.sin(dt_b / 0.75 * math.pi))
                bx = nx + 5.0 + dt_b * 16.0
                by = ny - 3.0 - dt_b * 18.0
                br = 4.0 + dt_b * 9.0
                draw.ellipse(
                    [bx - br, by - br * 0.7, bx + br, by + br * 0.7],
                    fill=(215, 224, 245, alpha_b),
                )


def generate_audio(duration: float, sr: int) -> bytes:
    """Synthesize original stereo winter-dusk soundscape with warm lamp bloom, no clipping."""
    n = int(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(2026)

    # 1. Soft winter wind noise (low-passed white noise with gentle stereo swell)
    white_l = rng.normal(0.0, 1.0, n)
    white_r = rng.normal(0.0, 1.0, n)
    # 2-pole simple leaky integration for deep soft wind rumble
    wind_l = np.zeros(n, dtype=np.float64)
    wind_r = np.zeros(n, dtype=np.float64)
    a1, a2 = 0.988, 0.965
    v1_l = v2_l = v1_r = v2_r = 0.0
    for i in range(n):
        v1_l = a1 * v1_l + (1.0 - a1) * white_l[i]
        v2_l = a2 * v2_l + (1.0 - a2) * v1_l
        wind_l[i] = v2_l
        v1_r = a1 * v1_r + (1.0 - a1) * white_r[i]
        v2_r = a2 * v2_r + (1.0 - a2) * v1_r
        wind_r[i] = v2_r

    swell_l = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.28 * t + 0.4)
    swell_r = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.23 * t + 1.8)
    out_l = wind_l * 0.35 * swell_l
    out_r = wind_r * 0.35 * swell_r

    # 2. Delicate crystalline snow chimes (D minor / Dorian twilight bells)
    def add_chime(t0: float, freq: float, amp: float, pan: float, decay: float):
        mask = t >= t0
        dt = t[mask] - t0
        env = np.exp(-dt * decay) * (1.0 - np.exp(-dt * 120.0))
        sig = (
            0.70 * np.sin(2.0 * math.pi * freq * dt)
            + 0.22 * np.sin(2.0 * math.pi * freq * 2.0 * dt) * np.exp(-dt * 2.2)
            + 0.08 * np.sin(2.0 * math.pi * freq * 3.01 * dt) * np.exp(-dt * 4.5)
        ) * env * amp
        gl = math.cos((pan + 1.0) * math.pi * 0.25)
        gr = math.sin((pan + 1.0) * math.pi * 0.25)
        out_l[mask] += sig * gl
        out_r[mask] += sig * gr

    add_chime(0.25, 587.33, 0.11, -0.35, 1.9)   # D5
    add_chime(0.88, 698.46, 0.09, 0.25, 2.0)    # F5
    add_chime(1.52, 880.00, 0.085, -0.15, 2.1)  # A5

    # 3. Soft snow-crunch footsteps while fox walks (t = 0.18 .. 1.82)
    for step_t in (0.22, 0.50, 0.78, 1.06, 1.34, 1.62, 1.84):
        idx0 = int(step_t * sr)
        step_len = int(0.085 * sr)
        if idx0 + step_len < n:
            st = np.linspace(0.0, 0.085, step_len, endpoint=False)
            crunch_env = np.exp(-st * 48.0) * np.sin(st / 0.085 * math.pi)
            noise = rng.normal(0.0, 1.0, step_len)
            # Band-emphasize gentle crisp snow crunch
            crunch = (noise - np.roll(noise, 2)) * 0.055 * crunch_env
            pan_pos = -0.5 + 0.55 * (step_t / 1.9)
            out_l[idx0 : idx0 + step_len] += crunch * (0.65 - 0.35 * pan_pos)
            out_r[idx0 : idx0 + step_len] += crunch * (0.65 + 0.35 * pan_pos)

    # 4. At t = 2.50s: subtle warm lamp switch click + glowing major-ninth pad + golden bell
    click_idx = int(LAMP_ON_TIME * sr)
    click_len = int(0.015 * sr)
    ct = np.linspace(0.0, 0.015, click_len, endpoint=False)
    click = np.sin(2.0 * math.pi * 1650.0 * ct) * np.exp(-ct * 320.0) * 0.09
    out_l[click_idx : click_idx + click_len] += click * 0.55
    out_r[click_idx : click_idx + click_len] += click * 0.85

    # Warm blooming chord (D4, F#4, A4, E5): shifting dusk minor to warm luminous major
    mask_warm = t >= LAMP_ON_TIME
    dt_w = t[mask_warm] - LAMP_ON_TIME
    pad_env = (1.0 - np.exp(-dt_w * 3.8)) * np.exp(-dt_w * 0.45)
    pad_l = np.zeros_like(dt_w)
    pad_r = np.zeros_like(dt_w)
    for freq, w_amp, det in ((293.66, 0.14, 0.4), (369.99, 0.11, -0.5), (440.00, 0.10, 0.6), (659.25, 0.075, -0.35)):
        pad_l += w_amp * np.sin(2.0 * math.pi * (freq + det) * dt_w)
        pad_r += w_amp * np.sin(2.0 * math.pi * (freq - det) * dt_w)
    out_l[mask_warm] += pad_l * pad_env
    out_r[mask_warm] += pad_r * pad_env

    add_chime(2.52, 1174.66, 0.10, 0.30, 1.45)  # D6 warm glow bell
    add_chime(2.85, 739.99, 0.08, 0.18, 1.6)    # F#5

    # Gentle fade-in and fade-out
    fade_in = np.minimum(1.0, t / 0.15)
    fade_out = np.minimum(1.0, (duration - t) / 0.25)
    env_master = fade_in * fade_out
    out_l *= env_master
    out_r *= env_master

    # Soft limiter & safe peak scaling (guaranteed zero clipping)
    stereo = np.stack([out_l, out_r], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.72:
        stereo = np.tanh(stereo / peak * 0.9) * 0.75

    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    return pcm.tobytes()


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Precompute static scene and lighting field
    base_rgb, light_field = build_static_backdrop()

    # Precompute snow particles (x, y, vx, vy, radius, layer)
    rng = np.random.default_rng(1337)
    n_flakes = 260
    flake_x0 = rng.uniform(0.0, WIDTH, n_flakes)
    flake_y0 = rng.uniform(0.0, HEIGHT, n_flakes)
    flake_depth = rng.uniform(0.25, 1.0, n_flakes)  # 0.25 far, 1.0 near
    flake_vy = 32.0 + 72.0 * flake_depth
    flake_vx = -12.0 + rng.normal(0.0, 6.0, n_flakes)
    flake_phase = rng.uniform(0.0, 2.0 * math.pi, n_flakes)
    flake_freq = rng.uniform(1.1, 2.4, n_flakes)
    flake_rad = 1.0 + 2.2 * (flake_depth ** 1.4)

    # Synthesize procedural audio in memory
    audio_pcm = generate_audio(DURATION, SAMPLE_RATE)

    # Pipe audio through an OS pipe fd so no temp files are written
    audio_r, audio_w = os.pipe()

    def write_audio_pipe():
        try:
            with os.fdopen(audio_w, "wb") as wf:
                # Write standard WAV header + PCM so ffmpeg reads sample rate & channels cleanly
                with wave.open(wf, "wb") as wav:
                    wav.setnchannels(2)
                    wav.setsampwidth(2)
                    wav.setframerate(SAMPLE_RATE)
                    wav.writeframes(audio_pcm)
        except BrokenPipeError:
            pass

    audio_thread = threading.Thread(target=write_audio_pipe, daemon=True)
    audio_thread.start()

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-f",
        "wav",
        "-i",
        f"/dev/fd/{audio_r}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ac",
        "2",
        "-shortest",
        OUT_MP4,
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, pass_fds=(audio_r,))
    os.close(audio_r)

    lamp_x = 368.0
    lamp_base_y = hill_y(lamp_x) + 4.0
    lamp_head_y = 326.0
    warm_tint = np.array([255.0, 198.0, 118.0], dtype=np.float32)

    try:
        for frame_idx in range(NUM_FRAMES):
            t = frame_idx / FPS
            glow = lamp_intensity(t)

            # Fox movement: walks in smoothly from x=-55 at t=0 to x=282 at t=1.90s
            walk_dur = 1.90
            s = min(1.0, t / walk_dur)
            walk_ease = 1.0 - (1.0 - s) ** 2.0
            fox_x = -55.0 + (282.0 - (-55.0)) * walk_ease
            walk_amp = 1.0 - smoothstep(1.55, walk_dur, t)
            stride_phase = (fox_x + 55.0) * 0.145

            # Fox stops and tilts head up toward the streetlamp
            head_pitch = 0.62 * smoothstep(1.62, 2.35, t)

            # Apply warm lighting to static backdrop (sky + snow hill)
            if glow > 0.001:
                frame_rgb = np.clip(base_rgb + light_field * glow * warm_tint, 0.0, 255.0).astype(np.uint8)
            else:
                frame_rgb = np.clip(base_rgb, 0.0, 255.0).astype(np.uint8)

            canvas = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")

            # Draw streetlamp & fox on crisp RGBA overlay
            fg_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            draw_streetlamp(fg_layer, lamp_x, lamp_base_y, glow)
            draw_fox(fg_layer, fox_x, t, walk_amp, stride_phase, head_pitch, glow)

            # Draw falling snow (far -> near) with dynamic warm illumination inside lamp cone
            snow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(snow_layer, "RGBA")

            fx_all = (flake_x0 + flake_vx * t + 14.0 * np.sin(flake_freq * t + flake_phase)) % WIDTH
            fy_all = (flake_y0 + flake_vy * t) % HEIGHT

            for i in range(n_flakes):
                fx = float(fx_all[i])
                fy = float(fy_all[i])
                r = float(flake_rad[i])
                d = float(flake_depth[i])

                # Check if flake lies within the lit streetlamp cone
                in_cone = 0.0
                if glow > 0.01 and fy > lamp_head_y - 16.0:
                    dy_c = max(0.0, fy - lamp_head_y)
                    half_w = 24.0 + dy_c * 0.48
                    dx_n = (fx - lamp_x) / half_w
                    in_cone = math.exp(-1.5 * dx_n * dx_n) * math.exp(-dy_c / 380.0) * min(1.0, glow)

                cr = int(198 + (255 - 198) * in_cone)
                cg = int(210 + (228 - 210) * in_cone)
                cb = int(236 + (152 - 236) * in_cone)
                alpha = int((110 + 115 * d) * (0.82 + 0.18 * in_cone))
                sdraw.ellipse([fx - r, fy - r, fx + r, fy + r], fill=(cr, cg, cb, min(255, alpha)))

            # Composite layers cleanly
            canvas = Image.alpha_composite(canvas, fg_layer)
            canvas = Image.alpha_composite(canvas, snow_layer)

            # Soft radial lantern bloom post-pass when lamp turns on
            if glow > 0.01:
                bloom = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                bdraw = ImageDraw.Draw(bloom, "RGBA")
                br_outer = 42.0 + 12.0 * glow
                bdraw.ellipse(
                    [lamp_x - br_outer, lamp_head_y - br_outer, lamp_x + br_outer, lamp_head_y + br_outer],
                    fill=(255, 195, 95, int(68 * min(1.0, glow))),
                )
                bloom = bloom.filter(ImageFilter.GaussianBlur(radius=16))
                canvas = Image.alpha_composite(canvas, bloom)

            out_rgb = canvas.convert("RGB")
            proc.stdin.write(out_rgb.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        audio_thread.join(timeout=5.0)
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with status {ret}")
    except Exception:
        proc.kill()
        raise

    elapsed_ms = int((time.perf_counter() - t_start) * 1000.0)
    print(f"RENDER_MS={elapsed_ms}")
    print(f"OUT_MP4={OUT_MP4}")


if __name__ == "__main__":
    main()
