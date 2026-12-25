#!/usr/bin/env python3
"""Standalone generator for a 4.0s vertical (540x960, 24fps) winter dusk scene:
a little fox walks in from the left, pauses beneath an unlit streetlamp, looks up,
and at t=2.5s the lamp ignites with warm golden light, accompanied by non-clipping
procedural stereo audio.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH = 540
HEIGHT = 960
FPS = 24
DURATION = 4.0
NUM_FRAMES = int(round(FPS * DURATION))  # 96
SAMPLE_RATE = 48000
NUM_SAMPLES = int(round(SAMPLE_RATE * DURATION))

LAMP_X = 352.0
LAMP_BASE_Y = 716.0
LAMP_HEAD_X = 352.0
LAMP_HEAD_Y = 446.0
IGNITE_TIME = 2.5


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_sine(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def snow_slope_y(x: np.ndarray | float) -> np.ndarray | float:
    """Foreground snow slope height as a function of x."""
    nx = np.asarray(x, dtype=np.float32) / WIDTH
    y = (
        734.0
        - 32.0 * np.sin(nx * 2.15 - 0.35)
        + 14.0 * np.cos(nx * 4.2 + 0.6)
        - 20.0 * np.exp(-((nx - 0.66) ** 2) / 0.08)
    )
    if np.isscalar(x):
        return float(y)
    return y


def mid_hill_y(x: np.ndarray) -> np.ndarray:
    nx = x / WIDTH
    return 628.0 + 28.0 * np.sin(nx * 3.1 + 1.2) - 18.0 * np.cos(nx * 1.9)


def far_ridge_y(x: np.ndarray) -> np.ndarray:
    nx = x / WIDTH
    return (
        545.0
        - 36.0 * np.sin(nx * 2.4 + 0.4)
        - 16.0 * np.sin(nx * 6.8 + 1.9)
        - 8.0 * np.cos(nx * 11.5)
    )


def draw_pine_silhouette(
    draw: ImageDraw.ImageDraw,
    cx: float,
    base_y: float,
    height: float,
    width: float,
    color: tuple[int, int, int, int],
) -> None:
    tiers = 4
    for i in range(tiers):
        frac = i / tiers
        top_y = base_y - height * (1.0 - frac * 0.58)
        bot_y = base_y - height * (0.62 - frac * 0.62)
        if i == tiers - 1:
            bot_y = base_y + 4.0
        half_w = width * (0.22 + 0.28 * frac)
        draw.polygon(
            [(cx, top_y), (cx - half_w, bot_y), (cx + half_w, bot_y)],
            fill=color,
        )


def build_static_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute:
    - base_rgb: (H, W, 3) float32 [0, 1] twilight background + snow slopes + unlit lamp
    - light_rgb: (H, W, 3) float32 [0, 1] additive warm lamp glow + snow illumination
    - fg_mask: (H, W) float32 [0, 1] lamp post foreground mask (for fox depth/occlusion if needed)
    """
    rng = np.random.default_rng(202612)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    ny = yy / HEIGHT
    nx = xx / WIDTH

    # 1. Dusk sky gradient: deep twilight indigo -> plum lavender -> muted rose-amber horizon
    sky_stops = np.array([0.0, 0.28, 0.48, 0.63], dtype=np.float32)
    sky_cols = np.array(
        [
            [0.065, 0.088, 0.195],  # deep zenith indigo
            [0.145, 0.165, 0.320],  # mid twilight slate
            [0.325, 0.235, 0.380],  # plum dusk
            [0.640, 0.390, 0.365],  # warm dusk horizon
        ],
        dtype=np.float32,
    )
    sky = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for c in range(3):
        sky[:, :, c] = np.interp(ny, sky_stops, sky_cols[:, c])

    # Subtle horizon afterglow on the left-center
    glow_dx = (nx - 0.30) / 0.55
    glow_dy = (ny - 0.54) / 0.14
    horizon_glow = np.exp(-(glow_dx * glow_dx + glow_dy * glow_dy))
    sky += horizon_glow[:, :, None] * np.array([0.15, 0.075, 0.045], dtype=np.float32)

    # Soft wispy dusk clouds
    cloud_band = np.exp(-(((ny - 0.33) / 0.11) ** 2)) * (
        0.5 + 0.5 * np.sin(nx * 5.2 + np.cos(ny * 14.0) * 0.9)
    )
    cloud_band *= 0.5 + 0.5 * np.cos(nx * 11.0 - 1.4)
    sky += cloud_band[:, :, None] * np.array([0.045, 0.032, 0.055], dtype=np.float32)

    # Faint stars in upper sky
    for _ in range(42):
        sx = float(rng.uniform(16, WIDTH - 16))
        sy = float(rng.uniform(18, 360))
        rad = float(rng.uniform(0.8, 1.8))
        bright = float(rng.uniform(0.22, 0.65)) * max(0.0, 1.0 - sy / 380.0)
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2
        star = np.exp(-d2 / (rad * rad)) * bright
        sky += star[:, :, None] * np.array([0.85, 0.90, 1.0], dtype=np.float32)

    # Subtle crescent moon upper-left
    mx, my = 112.0, 138.0
    r_moon = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    r_cut = np.sqrt((xx - (mx + 6.5)) ** 2 + (yy - (my - 3.5)) ** 2)
    moon_disk = np.clip((17.0 - r_moon) * 0.9, 0.0, 1.0)
    moon_shadow = np.clip((15.5 - r_cut) * 0.9, 0.0, 1.0)
    crescent = np.clip(moon_disk - moon_shadow, 0.0, 1.0)
    moon_halo = np.exp(-((r_moon / 46.0) ** 2)) * 0.12
    sky += crescent[:, :, None] * np.array([0.75, 0.72, 0.65], dtype=np.float32)
    sky += moon_halo[:, :, None] * np.array([0.45, 0.48, 0.68], dtype=np.float32)

    # 2. Far snowy ridge + distant pine silhouettes
    ridge_h = far_ridge_y(xx[0])[None, :]
    far_mask = np.clip((yy - ridge_h) * 0.7 + 0.5, 0.0, 1.0)
    far_snow_col = np.array([0.23, 0.24, 0.36], dtype=np.float32)[None, None, :] + (
        np.clip((yy - ridge_h) / 140.0, 0.0, 1.0)[:, :, None]
        * np.array([-0.04, -0.02, 0.03], dtype=np.float32)
    )
    canvas = sky * (1.0 - far_mask[:, :, None]) + far_snow_col * far_mask[:, :, None]

    # Paint distant pines on PIL overlay
    pine_img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pine_img)
    for tx in np.linspace(14, WIDTH - 14, 19):
        jitter = float(rng.uniform(-10, 10))
        px = float(tx + jitter)
        py = float(far_ridge_y(np.array([px], dtype=np.float32))[0]) + 5.0
        ph = float(rng.uniform(22, 46))
        pw = ph * float(rng.uniform(0.36, 0.48))
        draw_pine_silhouette(pdraw, px, py, ph, pw, (44, 48, 76, 225))
    pine_arr = np.asarray(pine_img, dtype=np.float32) / 255.0
    canvas = canvas * (1.0 - pine_arr[:, :, 3:4]) + pine_arr[:, :, :3] * pine_arr[:, :, 3:4]

    # 3. Midground snow slope + closer pines on far edges
    mid_h = mid_hill_y(xx[0])[None, :]
    mid_mask = np.clip((yy - mid_h) * 0.8 + 0.5, 0.0, 1.0)
    mid_depth = np.clip((yy - mid_h) / 130.0, 0.0, 1.0)
    mid_col = (
        np.array([0.44, 0.47, 0.60], dtype=np.float32)[None, None, :] * (1.0 - mid_depth[:, :, None])
        + np.array([0.28, 0.32, 0.46], dtype=np.float32)[None, None, :] * mid_depth[:, :, None]
    )
    canvas = canvas * (1.0 - mid_mask[:, :, None]) + mid_col * mid_mask[:, :, None]

    mid_pine_img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    mpdraw = ImageDraw.Draw(mid_pine_img)
    for px, ph in [(36, 76), (72, 60), (478, 86), (512, 68)]:
        py = float(mid_hill_y(np.array([px], dtype=np.float32))[0]) + 8.0
        draw_pine_silhouette(mpdraw, float(px), py, float(ph), ph * 0.42, (30, 35, 58, 240))
    mid_pine_arr = np.asarray(mid_pine_img, dtype=np.float32) / 255.0
    canvas = canvas * (1.0 - mid_pine_arr[:, :, 3:4]) + mid_pine_arr[:, :, :3] * mid_pine_arr[:, :, 3:4]

    # 4. Foreground snow slope
    fg_h = snow_slope_y(xx[0])[None, :]
    fg_mask_snow = np.clip((yy - fg_h) * 0.9 + 0.5, 0.0, 1.0)
    fg_depth = np.clip((yy - fg_h) / 250.0, 0.0, 1.0)
    # Soft blue-lavender twilight snow with subtle painterly grain
    grain = rng.normal(0.0, 0.012, (HEIGHT, WIDTH, 1)).astype(np.float32)
    fg_top_col = np.array([0.62, 0.65, 0.77], dtype=np.float32)
    fg_bot_col = np.array([0.36, 0.40, 0.55], dtype=np.float32)
    fg_col = fg_top_col[None, None, :] * (1.0 - fg_depth[:, :, None]) + fg_bot_col[None, None, :] * fg_depth[:, :, None]
    # Subtle crest highlight along foreground snow ridge
    crest = np.exp(-(((yy - (fg_h + 2.5)) / 5.0) ** 2))
    fg_col += crest[:, :, None] * np.array([0.10, 0.09, 0.11], dtype=np.float32)
    fg_col = np.clip(fg_col + grain, 0.0, 1.0)
    canvas = canvas * (1.0 - fg_mask_snow[:, :, None]) + fg_col * fg_mask_snow[:, :, None]

    # 5. Render dark vintage streetlamp at 2x supersampling then downsample
    scale = 2
    lw, lh = WIDTH * scale, HEIGHT * scale
    lamp_img = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lamp_img)
    lx = LAMP_X * scale
    by = LAMP_BASE_Y * scale
    hy = LAMP_HEAD_Y * scale

    dark_iron = (22, 25, 36, 255)
    iron_edge = (54, 62, 84, 255)
    glass_unlit = (46, 56, 78, 175)
    snow_cap = (182, 190, 214, 255)

    # Small snow mound around lamp base
    ld.ellipse((lx - 26 * scale, by - 6 * scale, lx + 26 * scale, by + 10 * scale), fill=(138, 146, 176, 210))
    # Pedestal base
    ld.polygon(
        [
            (lx - 13 * scale, by + 2 * scale),
            (lx + 13 * scale, by + 2 * scale),
            (lx + 9 * scale, by - 36 * scale),
            (lx - 9 * scale, by - 36 * scale),
        ],
        fill=dark_iron,
    )
    ld.rounded_rectangle((lx - 15 * scale, by - 6 * scale, lx + 15 * scale, by + 4 * scale), radius=4, fill=dark_iron)
    ld.rounded_rectangle((lx - 11 * scale, by - 40 * scale, lx + 11 * scale, by - 32 * scale), radius=4, fill=dark_iron)
    # Tapered pole
    ld.polygon(
        [
            (lx - 5.5 * scale, by - 38 * scale),
            (lx + 5.5 * scale, by - 38 * scale),
            (lx + 3.8 * scale, hy + 24 * scale),
            (lx - 3.8 * scale, hy + 24 * scale),
        ],
        fill=dark_iron,
    )
    # Cool dusk highlight along left edge of post
    ld.line(
        [(lx - 4.2 * scale, by - 38 * scale), (lx - 2.8 * scale, hy + 24 * scale)],
        fill=iron_edge,
        width=2,
    )
    # Crossbar & collar beneath lantern
    ld.rounded_rectangle((lx - 12 * scale, hy + 20 * scale, lx + 12 * scale, hy + 25 * scale), radius=3, fill=dark_iron)
    ld.rounded_rectangle((lx - 8 * scale, hy + 16 * scale, lx + 8 * scale, hy + 22 * scale), radius=3, fill=dark_iron)

    # Lantern cage (hexagonal/trapezoid vintage lantern)
    top_y = hy - 22 * scale
    bot_y = hy + 16 * scale
    ld.polygon(
        [
            (lx - 18 * scale, top_y),
            (lx + 18 * scale, top_y),
            (lx + 12 * scale, bot_y),
            (lx - 12 * scale, bot_y),
        ],
        fill=glass_unlit,
        outline=dark_iron,
        width=4,
    )
    # Inner vertical struts & dark filament silhouette
    ld.line([(lx - 6 * scale, top_y), (lx - 4 * scale, bot_y)], fill=dark_iron, width=3)
    ld.line([(lx + 6 * scale, top_y), (lx + 4 * scale, bot_y)], fill=dark_iron, width=3)
    ld.line([(lx, hy + 2 * scale), (lx, bot_y)], fill=dark_iron, width=3)
    ld.ellipse((lx - 3.5 * scale, hy - 5 * scale, lx + 3.5 * scale, hy + 4 * scale), fill=(32, 36, 48, 220))

    # Lantern roof cap + finial
    ld.polygon(
        [
            (lx - 23 * scale, top_y + 2 * scale),
            (lx + 23 * scale, top_y + 2 * scale),
            (lx + 10 * scale, top_y - 12 * scale),
            (lx - 10 * scale, top_y - 12 * scale),
        ],
        fill=dark_iron,
    )
    ld.polygon(
        [
            (lx - 10 * scale, top_y - 12 * scale),
            (lx + 10 * scale, top_y - 12 * scale),
            (lx, top_y - 24 * scale),
        ],
        fill=dark_iron,
    )
    ld.ellipse((lx - 3.5 * scale, top_y - 29 * scale, lx + 3.5 * scale, top_y - 22 * scale), fill=dark_iron)
    # Dusting of snow on lantern roof
    ld.polygon(
        [
            (lx - 20 * scale, top_y - 1 * scale),
            (lx - 9 * scale, top_y - 13 * scale),
            (lx + 2 * scale, top_y - 13 * scale),
            (lx + 16 * scale, top_y - 2 * scale),
            (lx + 7 * scale, top_y - 6 * scale),
            (lx - 6 * scale, top_y - 6 * scale),
        ],
        fill=snow_cap,
    )

    lamp_small = lamp_img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    lamp_arr = np.asarray(lamp_small, dtype=np.float32) / 255.0
    canvas = canvas * (1.0 - lamp_arr[:, :, 3:4]) + lamp_arr[:, :, :3] * lamp_arr[:, :, 3:4]

    # 6. Precompute warm lighting map when lamp is lit (additive + reflective)
    dx_h = xx - LAMP_HEAD_X
    dy_h = yy - LAMP_HEAD_Y
    dist_h = np.sqrt(dx_h * dx_h + dy_h * dy_h)

    # Volumetric radial halo around lantern head (multi-octave falloff)
    core_glow = np.exp(-((dist_h / 18.0) ** 2)) * 1.15
    inner_halo = np.exp(-((dist_h / 58.0) ** 2)) * 0.58
    outer_halo = np.exp(-((dist_h / 165.0) ** 1.6)) * 0.24
    wide_mist = np.exp(-((dist_h / 320.0) ** 1.4)) * 0.08

    # Downward lantern light cone
    cone_dy = np.maximum(0.0, yy - (LAMP_HEAD_Y - 8.0))
    cone_half_w = 24.0 + cone_dy * 0.72
    cone_lat = np.exp(-((dx_h / cone_half_w) ** 2))
    cone_vert = np.exp(-((cone_dy / 260.0) ** 1.6)) * (yy > LAMP_HEAD_Y - 10.0)
    cone_glow = cone_lat * cone_vert * 0.26

    # Warm pool of light on the foreground snow slope
    pool_dx = (xx - (LAMP_X - 28.0)) / 185.0
    pool_dy = (yy - (LAMP_BASE_Y + 12.0)) / 82.0
    snow_pool = np.exp(-(pool_dx * pool_dx + pool_dy * pool_dy)) * fg_mask_snow * 0.56

    # Warm sparkles on lit snow
    sparkle_grid = rng.random((HEIGHT, WIDTH)).astype(np.float32)
    sparkles = ((sparkle_grid > 0.9965).astype(np.float32)) * snow_pool * 1.15

    # Preserve dark wrought-iron post silhouette against the warm snow/cone behind it
    post_mask = (
        (np.abs(dx_h) <= 6.5)
        & (yy >= LAMP_HEAD_Y + 20.0)
        & (yy <= LAMP_BASE_Y + 4.0)
    ) | (
        (np.abs(dx_h) <= 15.0)
        & (yy >= LAMP_BASE_Y - 38.0)
        & (yy <= LAMP_BASE_Y + 4.0)
    )
    lit_env = np.where(post_mask, 0.14, 1.0).astype(np.float32)

    light_rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    light_rgb += core_glow[:, :, None] * np.array([1.05, 0.92, 0.62], dtype=np.float32)
    light_rgb += inner_halo[:, :, None] * np.array([0.98, 0.66, 0.26], dtype=np.float32) * lit_env[:, :, None]
    light_rgb += outer_halo[:, :, None] * np.array([0.85, 0.48, 0.16], dtype=np.float32) * lit_env[:, :, None]
    light_rgb += wide_mist[:, :, None] * np.array([0.55, 0.30, 0.12], dtype=np.float32) * lit_env[:, :, None]
    light_rgb += cone_glow[:, :, None] * np.array([0.95, 0.62, 0.24], dtype=np.float32) * lit_env[:, :, None]
    light_rgb += snow_pool[:, :, None] * np.array([0.92, 0.58, 0.22], dtype=np.float32) * lit_env[:, :, None]
    light_rgb += sparkles[:, :, None] * np.array([1.0, 0.88, 0.60], dtype=np.float32) * lit_env[:, :, None]

    # Bright lantern glass interior warmth
    glass_mask = (
        (np.abs(dx_h) < 12.0)
        & (yy >= LAMP_HEAD_Y - 19.0)
        & (yy <= LAMP_HEAD_Y + 14.0)
    ).astype(np.float32)
    light_rgb += glass_mask[:, :, None] * np.array([0.75, 0.58, 0.28], dtype=np.float32)

    # Subtle overall grain on base
    canvas = np.clip(canvas + rng.normal(0.0, 0.004, canvas.shape).astype(np.float32), 0.0, 1.0)

    return canvas, light_rgb, lamp_arr[:, :, 3]


def draw_fox_frame(
    fox_x: float,
    fox_y: float,
    walk_phase: float,
    walk_amp: float,
    head_pitch: float,
    tail_wag: float,
    lamp_power: float,
    blink: float,
) -> tuple[Image.Image, tuple[int, int]]:
    """Draw the little fox at 2x supersampling onto a local transparent canvas
    and return (1x RGBA Image, (paste_x, paste_y)).
    """
    box_w, box_h = 220, 190
    s = 2
    img = Image.new("RGBA", (box_w * s, box_h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Anchor point inside local box: paws rest near (116, 148)
    ax, ay = 116.0 * s, 148.0 * s
    body_bob = (-abs(math.sin(walk_phase)) * 3.2 * walk_amp + math.sin(walk_phase * 0.5) * 0.5) * s
    cx = ax
    cy = ay - 30.0 * s + body_bob

    # Colors shift warmly when the lamp lights up
    def mix_col(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int, int]:
        return (
            int(c0[0] + (c1[0] - c0[0]) * t),
            int(c0[1] + (c1[1] - c0[1]) * t),
            int(c0[2] + (c1[2] - c0[2]) * t),
            255,
        )

    fur_main = mix_col((176, 84, 48), (236, 118, 54), lamp_power)
    fur_shadow = mix_col((120, 54, 38), (178, 76, 36), lamp_power)
    fur_rim = mix_col((205, 116, 78), (255, 194, 112), lamp_power)
    cream = mix_col((208, 204, 214), (252, 238, 212), lamp_power)
    dark_paw = mix_col((38, 30, 38), (52, 34, 30), lamp_power)

    def rot_pt(px: float, py: float, ox: float, oy: float, ang: float) -> tuple[float, float]:
        ca, sa = math.cos(ang), math.sin(ang)
        dx, dy = px - ox, py - oy
        return ox + dx * ca - dy * sa, oy + dx * sa + dy * ca

    def draw_leg(hip_x: float, hip_y: float, angle: float, col_upper: tuple[int, int, int, int]) -> None:
        knee_x, knee_y = rot_pt(hip_x, hip_y + 15 * s, hip_x, hip_y, angle)
        foot_x, foot_y = rot_pt(knee_x, knee_y + 15 * s, knee_x, knee_y, angle * 0.45 - 0.08 * walk_amp)
        # Upper thigh
        d.line([(hip_x, hip_y), (knee_x, knee_y)], fill=col_upper, width=int(8 * s))
        d.ellipse((hip_x - 4.5 * s, hip_y - 4.5 * s, hip_x + 4.5 * s, hip_y + 4.5 * s), fill=col_upper)
        # Lower dark stocking
        d.line([(knee_x, knee_y), (foot_x, foot_y)], fill=dark_paw, width=int(5.2 * s))
        d.ellipse((foot_x - 3.6 * s, foot_y - 2.6 * s, foot_x + 4.2 * s, foot_y + 2.8 * s), fill=dark_paw)

    # Gait angles
    stride_fl = math.sin(walk_phase) * 0.48 * walk_amp
    stride_fr = math.sin(walk_phase + math.pi) * 0.48 * walk_amp
    stride_bl = math.sin(walk_phase + math.pi * 0.85) * 0.44 * walk_amp
    stride_br = math.sin(walk_phase - math.pi * 0.15) * 0.44 * walk_amp

    # Far legs (slightly darker)
    draw_leg(cx - 18 * s, cy + 7 * s, stride_bl, fur_shadow)
    draw_leg(cx + 15 * s, cy + 8 * s, stride_fl, fur_shadow)

    # Fluffy bushy tail with S-curve and gentle sway
    tail_base_x, tail_base_y = cx - 24 * s, cy + 2 * s
    wag = math.sin(tail_wag) * 6.5 * s + walk_amp * math.sin(walk_phase - 0.8) * 3.5 * s
    t_pts = [
        (tail_base_x, tail_base_y),
        (tail_base_x - 16 * s, tail_base_y + 4 * s + wag * 0.35),
        (tail_base_x - 34 * s, tail_base_y - 4 * s + wag * 0.75),
        (tail_base_x - 46 * s, tail_base_y - 16 * s + wag),
    ]
    # Build smooth thick tail polygon
    tail_upper = []
    tail_lower = []
    radii = [7.5 * s, 11.5 * s, 10.5 * s, 2.8 * s]
    for i in range(21):
        u = i / 20.0
        # Cubic Bezier
        omt = 1.0 - u
        bx = (
            omt**3 * t_pts[0][0]
            + 3 * omt**2 * u * t_pts[1][0]
            + 3 * omt * u**2 * t_pts[2][0]
            + u**3 * t_pts[3][0]
        )
        by = (
            omt**3 * t_pts[0][1]
            + 3 * omt**2 * u * t_pts[1][1]
            + 3 * omt * u**2 * t_pts[2][1]
            + u**3 * t_pts[3][1]
        )
        rad = (
            omt**3 * radii[0]
            + 3 * omt**2 * u * radii[1]
            + 3 * omt * u**2 * radii[2]
            + u**3 * radii[3]
        )
        tail_upper.append((bx, by - rad))
        tail_lower.append((bx, by + rad))

    d.polygon(tail_upper + list(reversed(tail_lower)), fill=fur_main)
    # White tail tip
    tip_u = tail_upper[14:]
    tip_l = list(reversed(tail_lower[14:]))
    d.polygon(tip_u + tip_l, fill=cream)

    # Torso (oval + chest ruff)
    d.ellipse((cx - 26 * s, cy - 12 * s, cx + 24 * s, cy + 14 * s), fill=fur_main)
    # Warm upper back rim highlight when lamp is lit
    if lamp_power > 0.02:
        d.arc((cx - 24 * s, cy - 12 * s, cx + 22 * s, cy + 12 * s), start=195, end=345, fill=fur_rim, width=int(2.4 * s))

    # Near legs
    draw_leg(cx - 14 * s, cy + 8 * s, stride_br, fur_main)
    draw_leg(cx + 18 * s, cy + 8 * s, stride_fr, fur_main)

    # Cream chest / neck ruff
    d.polygon(
        [
            (cx + 12 * s, cy - 12 * s),
            (cx + 27 * s, cy - 6 * s),
            (cx + 26 * s, cy + 12 * s),
            (cx + 11 * s, cy + 11 * s),
        ],
        fill=cream,
    )

    # Head group pivoted around neck (nx, ny)
    neck_x, neck_y = cx + 22 * s, cy - 11 * s
    # Negative head_pitch tilts nose upward (clockwise negative in screen coords -> counter-clockwise)
    ang = -head_pitch

    def hpt(dx: float, dy: float) -> tuple[float, float]:
        return rot_pt(neck_x + dx * s, neck_y + dy * s, neck_x, neck_y, ang)

    # Back ear
    d.polygon([hpt(-4, -14), hpt(-10, -32), hpt(5, -20)], fill=fur_shadow)
    d.polygon([hpt(-7, -23), hpt(-10, -32), hpt(-1, -24)], fill=dark_paw)

    # Head skull & muzzle
    head_poly = [
        hpt(-11, -6),
        hpt(-9, -18),
        hpt(4, -20),
        hpt(16, -11),
        hpt(28, -5),  # nose tip
        hpt(26, 0),
        hpt(12, 4),
        hpt(-3, 5),
    ]
    d.polygon(head_poly, fill=fur_main)

    # White cheek & lower muzzle
    cheek_poly = [
        hpt(-3, -2),
        hpt(10, -4),
        hpt(26, -2),
        hpt(25, 1),
        hpt(11, 5),
        hpt(-4, 4),
    ]
    d.polygon(cheek_poly, fill=cream)

    # Front ear (with cream inner fluff & dark tip)
    d.polygon([hpt(-8, -11), hpt(-16, -33), hpt(2, -18)], fill=fur_main)
    d.polygon([hpt(-8, -14), hpt(-12, -26), hpt(-2, -18)], fill=cream)
    d.polygon([hpt(-13.5, -26), hpt(-16, -33), hpt(-9, -26)], fill=dark_paw)

    # Nose button
    nxp, nyp = hpt(27.5, -3.5)
    d.ellipse((nxp - 2.6 * s, nyp - 2.2 * s, nxp + 2.6 * s, nyp + 2.2 * s), fill=dark_paw)

    # Expressive eye
    ex, ey = hpt(9.5, -9.5)
    if blink > 0.5:
        ex2, ey2 = hpt(13.5, -9.0)
        d.line([(ex - 2 * s, ey), (ex2, ey2)], fill=dark_paw, width=int(2 * s))
    else:
        d.ellipse((ex - 2.6 * s, ey - 2.8 * s, ex + 2.6 * s, ey + 2.8 * s), fill=(26, 20, 26, 255))
        # Eye catchlight (brighter & warmer when lamp turns on)
        catch_col = mix_col((185, 195, 225), (255, 232, 165), lamp_power)
        d.ellipse((ex + 0.3 * s, ey - 1.9 * s, ex + 1.8 * s, ey - 0.4 * s), fill=catch_col)

    # Warm forehead/muzzle rim when lamp is lit
    if lamp_power > 0.05:
        p1 = hpt(4, -19.5)
        p2 = hpt(16, -11)
        p3 = hpt(26, -5.5)
        d.line([p1, p2, p3], fill=fur_rim, width=int(1.8 * s))

    small = img.resize((box_w, box_h), Image.Resampling.LANCZOS)
    paste_x = int(round(fox_x - 116.0))
    paste_y = int(round(fox_y - 148.0))
    return small, (paste_x, paste_y)


def generate_snowflakes(num_flakes: int = 165) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7741)
    layers = rng.choice([0, 1, 2], size=num_flakes, p=[0.48, 0.36, 0.16])
    radii = np.where(layers == 0, rng.uniform(1.0, 1.8, num_flakes),
            np.where(layers == 1, rng.uniform(2.0, 3.2, num_flakes),
                     rng.uniform(3.8, 5.8, num_flakes)))
    vy = np.where(layers == 0, rng.uniform(36.0, 56.0, num_flakes),
         np.where(layers == 1, rng.uniform(62.0, 92.0, num_flakes),
                  rng.uniform(96.0, 138.0, num_flakes)))
    alpha = np.where(layers == 0, rng.uniform(0.32, 0.58, num_flakes),
            np.where(layers == 1, rng.uniform(0.50, 0.78, num_flakes),
                     rng.uniform(0.24, 0.44, num_flakes)))
    return {
        "x0": rng.uniform(-30.0, WIDTH + 30.0, num_flakes).astype(np.float32),
        "y0": rng.uniform(-40.0, HEIGHT + 40.0, num_flakes).astype(np.float32),
        "radii": radii.astype(np.float32),
        "vy": vy.astype(np.float32),
        "vx_drift": rng.uniform(10.0, 24.0, num_flakes).astype(np.float32),
        "sway_amp": rng.uniform(8.0, 22.0, num_flakes).astype(np.float32),
        "sway_freq": rng.uniform(1.1, 2.3, num_flakes).astype(np.float32),
        "sway_phase": rng.uniform(0.0, 2.0 * math.pi, num_flakes).astype(np.float32),
        "alpha": alpha.astype(np.float32),
        "layers": layers,
    }


def fox_trajectory(t: float) -> tuple[float, float, float, float, float, float]:
    """Return (fox_x, walk_phase, walk_amp, head_pitch, tail_wag, blink) at time t."""
    start_x = -88.0
    stop_x = 248.0
    walk_end = 1.95

    if t <= walk_end:
        u = ease_out_cubic(t / walk_end)
        fox_x = start_x + (stop_x - start_x) * u
        # Step phase tied smoothly to distance traveled so paws never slide
        dist = fox_x - start_x
        walk_phase = dist * 0.135
        walk_amp = 1.0 - smoothstep(1.60, walk_end, t)
    else:
        fox_x = stop_x
        walk_phase = (stop_x - start_x) * 0.135
        walk_amp = 0.0

    # Fox tilts head upward toward the lantern starting around t=1.65s
    look_up = smoothstep(1.65, 2.25, t)
    post_ignite_lift = smoothstep(2.50, 2.78, t) * 0.08
    head_pitch = look_up * 0.38 + post_ignite_lift

    # Gentle tail sway once settled and especially after lamp lights up
    tail_wag = t * 2.2 if t < IGNITE_TIME else (t * 3.1)
    blink = 1.0 if (2.22 <= t <= 2.31) else 0.0
    return fox_x, walk_phase, walk_amp, head_pitch, tail_wag, blink


def precompute_pawprint_events() -> list[tuple[float, float, float]]:
    """Return list of (spawn_time, x, y) for snow pawprints during fox walk."""
    events = []
    for step_t in np.arange(0.24, 1.85, 0.22):
        fx, _, _, _, _, _ = fox_trajectory(float(step_t))
        if 8.0 <= fx <= 262.0:
            fy = snow_slope_y(fx) + 3.0
            events.append((float(step_t), fx, fy))
    return events


def synthesize_audio() -> bytes:
    """Synthesize 4.0s of 48kHz stereo non-clipping procedural audio as PCM int16 bytes."""
    rng = np.random.default_rng(9042)
    t = np.linspace(0.0, DURATION, NUM_SAMPLES, endpoint=False, dtype=np.float64)

    # 1. Winter dusk breeze (filtered stereo noise with gentle swell)
    n_l = rng.normal(0.0, 1.0, NUM_SAMPLES)
    n_r = rng.normal(0.0, 1.0, NUM_SAMPLES)
    # 2-stage low-pass smoothing in frequency domain for clean pink/breeze character
    freqs = np.fft.rfftfreq(NUM_SAMPLES, d=1.0 / SAMPLE_RATE)
    wind_tilt = 1.0 / np.sqrt(np.maximum(freqs, 18.0))
    wind_lpf = np.exp(-((freqs / 720.0) ** 2))
    wind_resp = wind_tilt * wind_lpf
    wind_l = np.fft.irfft(np.fft.rfft(n_l) * wind_resp, n=NUM_SAMPLES)
    wind_r = np.fft.irfft(np.fft.rfft(n_r) * wind_resp, n=NUM_SAMPLES)
    wind_l /= max(np.max(np.abs(wind_l)), 1e-6)
    wind_r /= max(np.max(np.abs(wind_r)), 1e-6)

    breeze_env = 0.055 + 0.025 * np.sin(2.0 * math.pi * 0.28 * t + 0.4)
    # Slight drop in breeze prominence after warm lamp blooms
    breeze_env *= 1.0 - 0.18 * np.clip((t - IGNITE_TIME) / 0.8, 0.0, 1.0)
    left = wind_l * breeze_env
    right = wind_r * breeze_env

    # 2. Soft fox footsteps in snow (0.18s .. 1.80s)
    for idx, step_t in enumerate(np.arange(0.20, 1.82, 0.22)):
        s_start = int(step_t * SAMPLE_RATE)
        s_len = int(0.11 * SAMPLE_RATE)
        if s_start + s_len >= NUM_SAMPLES:
            continue
        lt = np.arange(s_len, dtype=np.float64) / SAMPLE_RATE
        crunch_env = np.exp(-lt / 0.026) * (1.0 - np.exp(-lt / 0.003))
        # Band-limited noise burst for crisp snow crunch
        raw = rng.normal(0.0, 1.0, s_len)
        cfreqs = np.fft.rfftfreq(s_len, d=1.0 / SAMPLE_RATE)
        cresp = np.exp(-(((cfreqs - 1650.0) / 850.0) ** 2)) + 0.6 * np.exp(-(((cfreqs - 520.0) / 260.0) ** 2))
        crunch = np.fft.irfft(np.fft.rfft(raw) * cresp, n=s_len)
        crunch /= max(np.max(np.abs(crunch)), 1e-6)
        crunch *= crunch_env * (0.075 * (1.0 - 0.3 * (idx / 8.0)))

        # Pan from left (-0.75) toward center-left (-0.1)
        pan = -0.75 + 0.65 * (idx / 7.0)
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        left[s_start : s_start + s_len] += crunch * gl
        right[s_start : s_start + s_len] += crunch * gr

    # 3. Delicate dusk music box / felt notes before ignition (D minor 9 mood)
    def add_bell_note(
        start_t: float,
        freq: float,
        dur: float,
        amp: float,
        pan: float,
        warmth: float = 0.22,
    ) -> None:
        i0 = int(start_t * SAMPLE_RATE)
        n_n = int(dur * SAMPLE_RATE)
        if i0 >= NUM_SAMPLES:
            return
        n_n = min(n_n, NUM_SAMPLES - i0)
        nt = np.arange(n_n, dtype=np.float64) / SAMPLE_RATE
        env = (1.0 - np.exp(-nt / 0.008)) * np.exp(-nt / (dur * 0.36))
        sig = (
            np.sin(2.0 * math.pi * freq * nt)
            + warmth * np.sin(2.0 * math.pi * freq * 2.0 * nt) * np.exp(-nt / 0.35)
            + 0.08 * np.sin(2.0 * math.pi * freq * 3.0 * nt) * np.exp(-nt / 0.14)
        ) * env * amp
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        left[i0 : i0 + n_n] += sig * gl
        right[i0 : i0 + n_n] += sig * gr

    # Sparse curious walking motif (D4, A4, E5, F5, C5)
    add_bell_note(0.15, 293.66, 1.4, 0.11, -0.35, 0.18)
    add_bell_note(0.65, 440.00, 1.3, 0.10, -0.15, 0.20)
    add_bell_note(1.15, 659.25, 1.2, 0.09, 0.05, 0.16)
    add_bell_note(1.65, 698.46, 1.3, 0.10, 0.15, 0.16)
    add_bell_note(2.05, 523.25, 1.1, 0.08, 0.10, 0.14)

    # 4. Lamp ignition click + warm tungsten hum + radiant major chord bloom at t = 2.50s
    ig_idx = int(IGNITE_TIME * SAMPLE_RATE)
    # Soft mechanical relay click right at 2.50s
    click_len = int(0.035 * SAMPLE_RATE)
    ct = np.arange(click_len, dtype=np.float64) / SAMPLE_RATE
    click_sig = (
        np.sin(2.0 * math.pi * 1180.0 * ct) * np.exp(-ct / 0.004) * 0.12
        + np.sin(2.0 * math.pi * 340.0 * ct) * np.exp(-ct / 0.009) * 0.10
    )
    left[ig_idx : ig_idx + click_len] += click_sig * 0.65
    right[ig_idx : ig_idx + click_len] += click_sig * 0.78

    # Warm harmonic pad bloom (Fmaj9: F3, C4, A4, E5, G5) from t=2.50s to 4.0s
    bloom_len = NUM_SAMPLES - ig_idx
    bt = np.arange(bloom_len, dtype=np.float64) / SAMPLE_RATE
    bloom_env = (1.0 - np.exp(-bt / 0.16)) * np.exp(-np.maximum(0.0, bt - 0.85) / 0.55)
    chord_freqs = [174.61, 261.63, 349.23, 440.00, 659.25]
    chord_amps = [0.14, 0.11, 0.10, 0.08, 0.06]
    pad_l = np.zeros(bloom_len, dtype=np.float64)
    pad_r = np.zeros(bloom_len, dtype=np.float64)
    for k, (cf, ca) in enumerate(zip(chord_freqs, chord_amps)):
        detune = 0.35 * (1 if k % 2 == 0 else -1)
        pad_l += ca * np.sin(2.0 * math.pi * (cf + detune) * bt)
        pad_r += ca * np.sin(2.0 * math.pi * (cf - detune) * bt)
    # Subtle warm 60Hz-style vintage filament hum (gentle 120Hz)
    hum = 0.025 * np.sin(2.0 * math.pi * 120.0 * bt) * (1.0 - np.exp(-bt / 0.08))
    left[ig_idx:] += (pad_l + hum * 0.6) * bloom_env
    right[ig_idx:] += (pad_r + hum * 0.8) * bloom_env

    # Sparkle chimes on lamp ignition
    add_bell_note(2.51, 880.00, 1.45, 0.11, 0.25, 0.25)
    add_bell_note(2.64, 1046.50, 1.35, 0.09, 0.32, 0.22)
    add_bell_note(2.82, 1318.51, 1.15, 0.075, 0.20, 0.20)
    add_bell_note(3.12, 783.99, 0.88, 0.065, -0.15, 0.18)

    # Gentle fade-in and fade-out to prevent edge clicks
    fade_in = np.minimum(1.0, t / 0.06)
    fade_out = np.minimum(1.0, (DURATION - t) / 0.12)
    fade = fade_in * fade_out
    left *= fade
    right *= fade

    # Strict non-clipping soft limiter + peak headroom normalization (<= 0.84)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.84:
        stereo = stereo * (0.84 / peak)
    stereo = np.tanh(stereo * 1.05) / math.tanh(1.05) * 0.84

    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


def render() -> tuple[Path, Path, int]:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    out_mp4 = out_dir / "out.mp4"

    base_rgb, light_rgb, _ = build_static_layers()
    flakes = generate_snowflakes(165)
    paw_events = precompute_pawprint_events()
    audio_bytes = synthesize_audio()

    # Use os.pipe for zero-temp-file audio streaming alongside stdin video streaming
    audio_r_fd, audio_w_fd = os.pipe()
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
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
        "s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-i",
        f"/dev/fd/{audio_r_fd}",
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
        "192k",
        "-shortest",
        str(out_mp4),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        pass_fds=(audio_r_fd,),
    )
    os.close(audio_r_fd)

    def feed_audio() -> None:
        try:
            view = memoryview(audio_bytes)
            written = 0
            while written < len(view):
                written += os.write(audio_w_fd, view[written:])
        finally:
            os.close(audio_w_fd)

    audio_thread = threading.Thread(target=feed_audio, daemon=True)
    audio_thread.start()

    assert proc.stdin is not None
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    for frame_idx in range(NUM_FRAMES):
        t = frame_idx / FPS

        # Lamp ignition curve: dark before 2.5s, rapid warm flare at 2.5s with gentle breathe
        if t < IGNITE_TIME:
            lamp_power = 0.0
        else:
            dt = t - IGNITE_TIME
            flare = 1.0 - math.exp(-dt / 0.09)
            settle = 1.0 + 0.06 * math.exp(-dt / 0.25) * math.sin(dt * 18.0)
            breathe = 1.0 + 0.015 * math.sin(dt * 4.2)
            lamp_power = min(1.12, flare * settle * breathe)

        # Start from static dusk scene + lamp illumination
        frame = base_rgb + light_rgb * lamp_power

        # Stamp subtle snow pawprints along the fox's path
        for sp_t, px, py in paw_events:
            if t >= sp_t:
                age_fade = min(1.0, (t - sp_t) / 0.12)
                d2 = ((xx - px) / 5.5) ** 2 + ((yy - py) / 2.2) ** 2
                mask = np.exp(-d2) * 0.22 * age_fade
                # Shadowed depression in snow
                frame *= 1.0 - mask[:, :, None] * np.array([0.36, 0.30, 0.18], dtype=np.float32)

        # Fox state & contact/cast shadows on snow
        fox_x, walk_phase, walk_amp, head_pitch, tail_wag, blink = fox_trajectory(t)
        fox_y = snow_slope_y(fox_x) + 3.0

        # Subtle dusk contact shadow under fox paws
        cs_d2 = ((xx - fox_x) / 28.0) ** 2 + ((yy - (fox_y + 2.0)) / 5.5) ** 2
        cs_mask = np.exp(-cs_d2) * 0.20
        frame *= 1.0 - cs_mask[:, :, None] * np.array([0.38, 0.34, 0.24], dtype=np.float32)

        if lamp_power > 0.01:
            # Soft shadow cast left-downward from lamp onto snow slope
            sh_cx = fox_x - 26.0
            sh_cy = fox_y + 5.0
            sh_d2 = ((xx - sh_cx) / 42.0) ** 2 + ((yy - sh_cy) / 9.5) ** 2
            sh_mask = np.exp(-sh_d2) * 0.32 * min(1.0, lamp_power)
            frame *= 1.0 - sh_mask[:, :, None] * np.array([0.45, 0.40, 0.26], dtype=np.float32)

        # Draw fox & alpha composite onto frame
        fox_img, (paste_x, paste_y) = draw_fox_frame(
            fox_x, fox_y, walk_phase, walk_amp, head_pitch, tail_wag, min(1.0, lamp_power), blink
        )
        fox_arr = np.asarray(fox_img, dtype=np.float32) / 255.0
        fh, fw = fox_arr.shape[:2]
        x0 = max(0, paste_x)
        y0 = max(0, paste_y)
        x1 = min(WIDTH, paste_x + fw)
        y1 = min(HEIGHT, paste_y + fh)
        if x1 > x0 and y1 > y0:
            fx0 = x0 - paste_x
            fy0 = y0 - paste_y
            fx1 = fx0 + (x1 - x0)
            fy1 = fy0 + (y1 - y0)
            fa = fox_arr[fy0:fy1, fx0:fx1, 3:4]
            fc = fox_arr[fy0:fy1, fx0:fx1, :3]
            frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1.0 - fa) + fc * fa

        # Soft breath vapor puff from fox's nose after stopping (t > 1.85s)
        if t > 1.85:
            cycle = (t - 1.85) % 1.35
            if cycle < 0.95:
                p_u = cycle / 0.95
                bx = fox_x + 48.0 + p_u * 14.0
                by = fox_y - 46.0 - p_u * 18.0
                brad = 3.5 + p_u * 8.5
                balpha = math.sin(p_u * math.pi) * 0.14
                bd2 = ((xx - bx) ** 2 + (yy - by) ** 2) / (brad * brad)
                bm = np.exp(-bd2) * balpha
                bcol = np.array([0.82, 0.85, 0.94], dtype=np.float32) * (1.0 - 0.4 * min(1.0, lamp_power)) + np.array([0.98, 0.86, 0.68], dtype=np.float32) * (0.4 * min(1.0, lamp_power))
                frame += bm[:, :, None] * bcol

        # Falling parallax snowflakes (tinting warm gold near lit lamp)
        fx_all = (
            flakes["x0"]
            + flakes["vx_drift"] * t
            + flakes["sway_amp"] * np.sin(flakes["sway_freq"] * t + flakes["sway_phase"])
        ) % (WIDTH + 40.0) - 20.0
        fy_all = (flakes["y0"] + flakes["vy"] * t) % (HEIGHT + 40.0) - 20.0

        for i in range(len(fx_all)):
            sx = float(fx_all[i])
            sy = float(fy_all[i])
            rad = float(flakes["radii"][i])
            al = float(flakes["alpha"][i])
            pad = int(math.ceil(rad * 2.2)) + 1
            ix0 = max(0, int(sx) - pad)
            ix1 = min(WIDTH, int(sx) + pad + 1)
            iy0 = max(0, int(sy) - pad)
            iy1 = min(HEIGHT, int(sy) + pad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            sub_x = xx[iy0:iy1, ix0:ix1] - sx
            sub_y = yy[iy0:iy1, ix0:ix1] - sy
            r2 = sub_x * sub_x + sub_y * sub_y
            flake_m = np.exp(-r2 / (rad * rad * 0.65)) * al

            # Warm illumination near lamp head when lit
            if lamp_power > 0.01:
                ld2 = (sx - LAMP_HEAD_X) ** 2 + (sy - LAMP_HEAD_Y) ** 2
                warm = math.exp(-ld2 / (155.0 * 155.0)) * min(1.0, lamp_power)
            else:
                warm = 0.0

            col = np.array(
                [
                    0.86 + 0.14 * warm,
                    0.90 - 0.06 * warm,
                    0.98 - 0.36 * warm,
                ],
                dtype=np.float32,
            )
            sub_f = frame[iy0:iy1, ix0:ix1]
            frame[iy0:iy1, ix0:ix1] = sub_f + flake_m[:, :, None] * (col - sub_f)

        # Gentle filmic highlight compression so lamp core glows without harsh clipping
        frame = frame / (1.0 + 0.12 * np.maximum(0.0, frame - 0.78))
        out_u8 = np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)
        proc.stdin.write(out_u8.tobytes())

    proc.stdin.close()
    audio_thread.join()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret}")

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    return Path(__file__).resolve(), out_mp4, elapsed_ms


if __name__ == "__main__":
    script_path, video_path, render_ms = render()
    print(f"SCRIPT={script_path}")
    print(f"VIDEO={video_path}")
    print(f"RENDER_MS={render_ms}")
