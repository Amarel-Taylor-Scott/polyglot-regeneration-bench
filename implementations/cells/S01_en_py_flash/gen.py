#!/usr/bin/env python3
"""Procedural vertical winter dusk animation: fox beneath a street lamp."""

from __future__ import annotations

import math
import os
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Configuration grid for deterministic scene parameters
SCENE_GRID = {
    "video": {
        "width": 540,
        "height": 960,
        "fps": 24,
        "duration_s": 4.0,
        "crf": 18,
        "preset": "medium",
    },
    "audio": {
        "sample_rate": 44100,
        "channels": 2,
        "peak_ceiling": 0.72,
    },
    "timing": {
        "walk_start_s": 0.0,
        "walk_end_s": 2.05,
        "look_up_s": 2.25,
        "lamp_on_s": 2.50,
        "lamp_ramp_s": 0.22,
    },
    "lamp": {
        "post_x": 366.0,
        "lantern_x": 334.0,
        "lantern_y": 428.0,
        "cone_radius_air": 235.0,
        "ground_pool_rx": 185.0,
        "ground_pool_ry": 56.0,
    },
    "fox": {
        "start_x": -48.0,
        "stop_x": 292.0,
        "scale": 1.0,
    },
    "snow": {
        "seed": 20261225,
        "layers": [
            {"count": 95, "size_min": 1.1, "size_max": 1.8, "vy": 44.0, "vx": 14.0, "alpha": 0.45},
            {"count": 80, "size_min": 2.0, "size_max": 3.1, "vy": 78.0, "vx": 22.0, "alpha": 0.72},
            {"count": 32, "size_min": 3.4, "size_max": 5.2, "vy": 118.0, "vx": 32.0, "alpha": 0.85},
        ],
    },
}


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def slope_y(x: np.ndarray | float) -> np.ndarray | float:
    """Quiet snowy hill sloping gently upward from left to right."""
    norm = x / 540.0
    return 758.0 - 44.0 * norm - 18.0 * np.sin(norm * math.pi * 1.15 - 0.35)


def distant_hill_y(x: np.ndarray) -> np.ndarray:
    norm = x / 540.0
    return 664.0 - 26.0 * np.sin(norm * math.pi * 1.4 + 0.4) - 16.0 * norm


def far_ridge_y(x: np.ndarray) -> np.ndarray:
    norm = x / 540.0
    return 615.0 + 18.0 * np.cos(norm * math.pi * 1.8) - 10.0 * norm


def build_static_backdrop(width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build static dusk sky, distant ridges, snow slope, and coordinate grids."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Dusk sky gradient: deep indigo -> steel dusk -> muted lavender-rose horizon
    v = yy / float(height)
    sky_r = np.interp(v, [0.0, 0.38, 0.68, 0.85], [16.0, 32.0, 74.0, 108.0])
    sky_g = np.interp(v, [0.0, 0.38, 0.68, 0.85], [23.0, 47.0, 76.0, 96.0])
    sky_b = np.interp(v, [0.0, 0.38, 0.68, 0.85], [44.0, 82.0, 114.0, 128.0])
    canvas = np.stack([sky_r, sky_g, sky_b], axis=-1)

    # Faint dusk stars in upper third
    rng = np.random.default_rng(109)
    for _ in range(42):
        sx = int(rng.integers(14, width - 14))
        sy = int(rng.integers(16, int(height * 0.44)))
        brightness = float(rng.uniform(0.35, 0.85)) * (1.0 - sy / (height * 0.48))
        canvas[sy, sx] = np.clip(canvas[sy, sx] + brightness * np.array([180.0, 195.0, 230.0]), 0, 255)

    x_1d = np.arange(width, dtype=np.float32)

    # Far misty ridge
    ry_far = far_ridge_y(x_1d)[None, :]
    far_mask = yy >= ry_far
    far_col = np.array([46.0, 58.0, 86.0], dtype=np.float32)
    canvas[far_mask] = far_col

    # Mid-ground hill with silhouetted distant pines
    ry_mid = distant_hill_y(x_1d)[None, :]
    mid_mask = yy >= ry_mid
    mid_col = np.array([34.0, 45.0, 69.0], dtype=np.float32)
    canvas[mid_mask] = mid_col

    # Paint subtle pine silhouettes along the mid ridge using PIL
    pine_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pine_img)
    pine_positions = [38, 66, 94, 148, 174, 212, 418, 452, 488, 516]
    for idx, px in enumerate(pine_positions):
        base_y = float(distant_hill_y(np.array([px], dtype=np.float32))[0]) + 4.0
        ph = 32.0 + (idx % 3) * 14.0
        pw = 11.0 + (idx % 2) * 4.0
        for tier in range(3):
            ty_top = base_y - ph + tier * (ph * 0.24)
            ty_bot = ty_top + ph * 0.42
            tw = pw * (0.55 + tier * 0.26)
            pdraw.polygon(
                [(px, ty_top), (px - tw, ty_bot), (px + tw, ty_bot)],
                fill=(30, 40, 63, 215),
            )
    pine_arr = np.asarray(pine_img, dtype=np.float32)
    pa = pine_arr[..., 3:4] / 255.0
    canvas = canvas * (1.0 - pa) + pine_arr[..., :3] * pa

    # Foreground quiet snowy slope
    gy = slope_y(x_1d)[None, :]
    slope_mask = yy >= gy
    depth = np.clip((yy - gy) / 240.0, 0.0, 1.0)
    snow_top = np.array([154.0, 170.0, 200.0], dtype=np.float32)
    snow_deep = np.array([86.0, 102.0, 134.0], dtype=np.float32)
    snow_grad = snow_top * (1.0 - depth[..., None]) + snow_deep * depth[..., None]

    # Subtle wind-swept snow drift shading
    drift_wave = np.sin(xx * 0.018 + yy * 0.03) * 5.0
    snow_grad = np.clip(snow_grad + drift_wave[..., None], 0.0, 255.0)
    canvas[slope_mask] = snow_grad[slope_mask]

    # Soft ridge highlight at snow lip
    lip_band = np.exp(-((yy - gy) / 3.2) ** 2) * slope_mask
    canvas += lip_band[..., None] * np.array([28.0, 32.0, 42.0], dtype=np.float32)

    return np.clip(canvas, 0.0, 255.0), xx, yy, slope_mask


def draw_street_lamp(
    width: int,
    height: int,
    post_x: float,
    lantern_x: float,
    lantern_y: float,
    lamp_power: float,
) -> Image.Image:
    """Render the dark wrought-iron street lamp and lantern with optional glow."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    base_y = float(slope_y(post_x)) + 4.0
    iron_dark = (18, 23, 34, 255)
    iron_mid = (34, 42, 60, 255)
    # Warm tint on iron surfaces near the lantern when lit
    rim_r = int(42 + 135 * lamp_power)
    rim_g = int(52 + 88 * lamp_power)
    rim_b = int(74 + 10 * lamp_power)
    iron_rim = (rim_r, rim_g, rim_b, 255)

    # Pedestal base
    draw.polygon(
        [
            (post_x - 16, base_y + 4),
            (post_x + 16, base_y + 4),
            (post_x + 11, base_y - 14),
            (post_x - 11, base_y - 14),
        ],
        fill=iron_dark,
    )
    draw.rectangle([post_x - 9, base_y - 46, post_x + 9, base_y - 14], fill=iron_dark)
    draw.rectangle([post_x - 12, base_y - 50, post_x + 12, base_y - 44], fill=iron_mid)

    # Tapered lamp post
    arm_join_y = lantern_y - 46.0
    draw.polygon(
        [
            (post_x - 6, base_y - 50),
            (post_x + 6, base_y - 50),
            (post_x + 3.5, arm_join_y),
            (post_x - 3.5, arm_join_y),
        ],
        fill=iron_dark,
    )
    # Subtle left-edge highlight facing the lantern
    draw.line([(post_x - 4, base_y - 50), (post_x - 2.5, arm_join_y + 8)], fill=iron_rim, width=2)

    # Decorative collar rings
    for cy in (base_y - 110, arm_join_y + 28):
        draw.rounded_rectangle([post_x - 7, cy - 3, post_x + 7, cy + 3], radius=2, fill=iron_mid)

    # Curved swan-neck bracket arm extending left to lantern
    arm_pts = []
    for i in range(21):
        u = i / 20.0
        ax = post_x * (1.0 - u) + lantern_x * u
        arch = math.sin(u * math.pi) * 34.0
        ay = arm_join_y * (1.0 - u) + (lantern_y - 24.0) * u - arch
        arm_pts.append((ax, ay))
    draw.line(arm_pts, fill=iron_dark, width=6)
    draw.line(arm_pts, fill=iron_mid, width=2)

    # Scrollwork curl under bracket
    draw.arc([lantern_x + 6, arm_join_y - 22, post_x - 2, arm_join_y + 18], start=190, end=20, fill=iron_mid, width=3)

    # Lantern housing
    lx, ly = lantern_x, lantern_y
    # Glass pane (dark cold slate when off, warm glowing amber when on)
    if lamp_power > 0.01:
        core_col = (
            int(70 + 185 * lamp_power),
            int(75 + 150 * lamp_power),
            int(95 + 45 * lamp_power),
            245,
        )
    else:
        core_col = (44, 56, 78, 185)

    glass_poly = [(lx - 11, ly - 14), (lx + 11, ly - 14), (lx + 8, ly + 13), (lx - 8, ly + 13)]
    draw.polygon(glass_poly, fill=core_col)

    # Inner filament / flame glow
    if lamp_power > 0.01:
        r_bulb = 4.0 + 4.5 * lamp_power
        draw.ellipse([lx - r_bulb, ly - r_bulb - 1, lx + r_bulb, ly + r_bulb - 1], fill=(255, 248, 214, int(255 * lamp_power)))

    # Iron cage ribs & bottom finial
    draw.line([(lx - 11, ly - 14), (lx - 8, ly + 13)], fill=iron_dark, width=3)
    draw.line([(lx + 11, ly - 14), (lx + 8, ly + 13)], fill=iron_dark, width=3)
    draw.line([(lx, ly - 14), (lx, ly + 13)], fill=iron_dark, width=2)
    draw.polygon([(lx - 9, ly + 13), (lx + 9, ly + 13), (lx, ly + 22)], fill=iron_dark)

    # Lantern roof cap + snow cap resting on top
    draw.polygon([(lx - 16, ly - 14), (lx + 16, ly - 14), (lx, ly - 29)], fill=iron_dark)
    draw.ellipse([lx - 3, ly - 33, lx + 3, ly - 27], fill=iron_dark)
    # Little snow cap on lantern roof
    draw.polygon([(lx - 15, ly - 15), (lx + 15, ly - 15), (lx, ly - 30)], fill=(195, 208, 232, 220))
    draw.polygon([(lx - 13, ly - 14), (lx + 13, ly - 14), (lx, ly - 25)], fill=iron_dark)

    return img


def draw_fox(
    width: int,
    height: int,
    fox_x: float,
    walk_phase: float,
    walk_speed_factor: float,
    look_up_amount: float,
    lamp_power: float,
    breath: float,
) -> Image.Image:
    """Draw an expressive small fox silhouette with warm rim light when the lamp ignites."""
    # Supersample 2x around the fox for crisp edges
    scale = 2
    img = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    gy = float(slope_y(fox_x))
    # Slope angle so the fox walks naturally up the slight incline
    gy_ahead = float(slope_y(fox_x + 12.0))
    slope_angle = math.atan2(gy_ahead - gy, 12.0)

    # Color palette shifts slightly from cool twilight fur to warm amber-lit russet
    fur_base = (
        int(132 + 98 * lamp_power),
        int(66 + 52 * lamp_power),
        int(48 + 12 * lamp_power),
        255,
    )
    fur_shadow = (
        int(88 + 56 * lamp_power),
        int(42 + 28 * lamp_power),
        int(36 + 6 * lamp_power),
        255,
    )
    fur_highlight = (
        int(156 + 99 * lamp_power),
        int(92 + 88 * lamp_power),
        int(74 + 28 * lamp_power),
        255,
    )
    cream = (
        int(196 + 55 * lamp_power),
        int(198 + 38 * lamp_power),
        int(208 + 8 * lamp_power),
        255,
    )
    dark_points = (24, 24, 34, 255)

    bob = abs(math.sin(walk_phase * 2.0)) * 2.4 * walk_speed_factor + breath * 0.7

    def to_px(lx: float, ly: float) -> tuple[float, float]:
        # Rotate slightly with ground slope, anchor paws near gy
        c, s = math.cos(slope_angle), math.sin(slope_angle)
        rx = lx * c - ly * s
        ry = lx * s + ly * c
        return ((fox_x + rx) * scale, (gy + ry - bob) * scale)

    def poly(pts: list[tuple[float, float]], fill: tuple[int, int, int, int]) -> None:
        draw.polygon([to_px(x, y) for x, y in pts], fill=fill)

    def circle(cx: float, cy: float, r: float, fill: tuple[int, int, int, int]) -> None:
        px, py = to_px(cx, cy)
        rr = r * scale
        draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=fill)

    # Soft ground contact shadow beneath the fox
    sh_alpha = int(85 + 55 * lamp_power)
    sx, sy = to_px(-2.0 - 8.0 * lamp_power, 2.0)
    draw.ellipse([sx - 34 * scale, sy - 5 * scale, sx + 28 * scale, sy + 5 * scale], fill=(16, 22, 38, sh_alpha))

    # Tail (lush brush with gentle sway and white tip)
    tail_sway = math.sin(walk_phase * 1.3 + 0.5) * (3.5 * walk_speed_factor + 1.4)
    tail_droop = 3.0 * look_up_amount
    tail_pts = [
        (-16, -18),
        (-28, -22 + tail_sway * 0.4 + tail_droop * 0.4),
        (-42, -19 + tail_sway + tail_droop),
        (-48, -11 + tail_sway + tail_droop),
        (-39, -7 + tail_sway * 0.6 + tail_droop * 0.7),
        (-24, -10 + tail_sway * 0.2),
        (-14, -12),
    ]
    poly(tail_pts, fur_shadow)
    # Tail upper highlight + white tip
    poly([(-25, -20 + tail_sway * 0.3), (-39, -18 + tail_sway * 0.8 + tail_droop), (-34, -13 + tail_sway * 0.5), (-20, -15)], fur_base)
    poly([(-40, -17 + tail_sway + tail_droop), (-48, -11 + tail_sway + tail_droop), (-41, -7 + tail_sway * 0.8 + tail_droop), (-36, -12 + tail_sway * 0.8 + tail_droop)], cream)

    # Far legs (back-left & front-left)
    stride_bl = math.sin(walk_phase + math.pi) * 8.5 * walk_speed_factor
    stride_fl = math.sin(walk_phase) * 8.5 * walk_speed_factor
    lift_bl = max(0.0, math.cos(walk_phase + math.pi)) * 3.5 * walk_speed_factor
    lift_fl = max(0.0, math.cos(walk_phase)) * 3.5 * walk_speed_factor

    # Far hind leg
    poly([(-14, -14), (-9, -14), (-12 + stride_bl * 0.6, -5), (-11 + stride_bl, 1 - lift_bl), (-15 + stride_bl, 1 - lift_bl), (-16 + stride_bl * 0.5, -6)], fur_shadow)
    poly([(-15 + stride_bl, -3 - lift_bl), (-11 + stride_bl, -3 - lift_bl), (-10 + stride_bl, 1 - lift_bl), (-15 + stride_bl, 1 - lift_bl)], dark_points)

    # Far front leg
    poly([(7, -14), (12, -14), (11 + stride_fl * 0.6, -5), (12 + stride_fl, 1 - lift_fl), (8 + stride_fl, 1 - lift_fl), (7 + stride_fl * 0.5, -6)], fur_shadow)
    poly([(8 + stride_fl, -3 - lift_fl), (12 + stride_fl, -3 - lift_fl), (13 + stride_fl, 1 - lift_fl), (8 + stride_fl, 1 - lift_fl)], dark_points)

    # Torso (slim, graceful winter fox body)
    torso_pts = [
        (-17, -16),
        (-12, -23),
        (2, -23),
        (13, -22),
        (16, -15),
        (11, -10),
        (-4, -10),
        (-15, -11),
    ]
    poly(torso_pts, fur_base)
    # Warm back rim highlight
    poly([(-12, -23), (2, -23), (12, -22), (8, -19), (-9, -19)], fur_highlight)
    # Cream chest bib
    poly([(9, -19), (16, -17), (14, -11), (8, -11)], cream)

    # Near legs (back-right & front-right)
    stride_br = math.sin(walk_phase) * 8.5 * walk_speed_factor
    stride_fr = math.sin(walk_phase + math.pi) * 8.5 * walk_speed_factor
    lift_br = max(0.0, math.cos(walk_phase)) * 3.5 * walk_speed_factor
    lift_fr = max(0.0, math.cos(walk_phase + math.pi)) * 3.5 * walk_speed_factor

    # Near hind leg
    poly([(-13, -15), (-7, -15), (-9 + stride_br * 0.6, -5), (-8 + stride_br, 1 - lift_br), (-13 + stride_br, 1 - lift_br), (-14 + stride_br * 0.5, -6)], fur_base)
    poly([(-13 + stride_br, -3 - lift_br), (-9 + stride_br, -3 - lift_br), (-8 + stride_br, 1 - lift_br), (-13 + stride_br, 1 - lift_br)], dark_points)

    # Near front leg
    poly([(9, -15), (14, -15), (13 + stride_fr * 0.6, -5), (14 + stride_fr, 1 - lift_fr), (10 + stride_fr, 1 - lift_fr), (9 + stride_fr * 0.5, -6)], fur_base)
    poly([(10 + stride_fr, -3 - lift_fr), (14 + stride_fr, -3 - lift_fr), (15 + stride_fr, 1 - lift_fr), (10 + stride_fr, 1 - lift_fr)], dark_points)

    # Head & neck pivoted upward when looking at the lamp
    head_pitch = -0.62 * look_up_amount - 0.04 * math.sin(walk_phase * 2.0) * walk_speed_factor
    pivot_x, pivot_y = 13.0, -21.0

    def h_pt(hx: float, hy: float) -> tuple[float, float]:
        cp, sp = math.cos(head_pitch), math.sin(head_pitch)
        rx = hx * cp - hy * sp
        ry = hx * sp + hy * cp
        return (pivot_x + rx, pivot_y + ry)

    # Neck bridge
    poly([(9, -22), (16, -21), h_pt(2, -4), h_pt(-3, 4)], fur_base)

    # Head skull & pointed snout
    head_poly = [
        h_pt(-5, -6),
        h_pt(4, -8),
        h_pt(11, -3),
        h_pt(19, 0),
        h_pt(18, 2.5),
        h_pt(9, 4),
        h_pt(0, 4.5),
        h_pt(-6, 0),
    ]
    poly(head_poly, fur_base)

    # Cream cheek / lower jaw
    poly([h_pt(1, 1.5), h_pt(10, 1.5), h_pt(17, 2.2), h_pt(9, 4.0), h_pt(1, 4.0)], cream)
    # Warm forehead highlight
    poly([h_pt(-2, -6), h_pt(5, -7.5), h_pt(12, -2.5), h_pt(5, -3)], fur_highlight)

    # Far ear & near ear
    poly([h_pt(2, -6), h_pt(5, -16), h_pt(8, -5)], fur_shadow)
    poly([h_pt(-2, -5), h_pt(1, -17), h_pt(6, -6)], fur_base)
    poly([h_pt(-0.5, -12), h_pt(1, -17), h_pt(3.5, -11)], dark_points)
    poly([h_pt(0.5, -7), h_pt(1.5, -13), h_pt(4.0, -7)], cream)

    # Nose tip & bright dark eye with warm catchlight
    nx, ny = h_pt(18.5, 0.8)
    circle(nx, ny, 1.5, dark_points)

    ex, ey = h_pt(8.2, -2.2)
    circle(ex, ey, 1.55, dark_points)
    if lamp_power > 0.05:
        cx_eye, cy_eye = h_pt(8.7, -2.6)
        circle(cx_eye, cy_eye, 0.65, (255, 244, 200, int(230 * lamp_power)))

    return img.resize((width, height), Image.Resampling.LANCZOS)


def apply_lamp_lighting(
    frame: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    slope_mask: np.ndarray,
    lantern_x: float,
    lantern_y: float,
    lamp_power: float,
) -> np.ndarray:
    """Apply volumetric cone falloff and warm snow surface illumination."""
    if lamp_power <= 0.001:
        return frame

    # Air scatter / soft lantern halo around the glass head
    dx_air = xx - lantern_x
    dy_air = yy - lantern_y
    dist_air = np.sqrt(dx_air * dx_air + (dy_air * 0.88) ** 2)

    inner_glow = np.exp(-((dist_air / 34.0) ** 2))
    mid_halo = np.exp(-((dist_air / 115.0) ** 1.6))
    # Downward volumetric cone bias
    angle_down = np.clip((dy_air + 25.0) / np.maximum(dist_air, 1.0), 0.0, 1.0)
    cone_width = np.exp(-((dx_air / (85.0 + 0.52 * np.maximum(dy_air, 0.0))) ** 2))
    cone_reach = np.exp(-np.maximum(dy_air, 0.0) / 290.0) * (dy_air > -25.0)
    volumetric_cone = cone_width * cone_reach * angle_down

    # Warm snow pool projected onto the snowy slope beneath the lantern
    pool_cx = lantern_x - 6.0
    pool_cy = float(slope_y(pool_cx)) + 26.0
    pool_dist2 = ((xx - pool_cx) / 185.0) ** 2 + ((yy - pool_cy) / 58.0) ** 2
    snow_pool = np.exp(-pool_dist2 * 1.45) * slope_mask

    warm_core = np.array([255.0, 232.0, 168.0], dtype=np.float32)
    warm_amber = np.array([255.0, 178.0, 82.0], dtype=np.float32)
    warm_snow = np.array([175.0, 122.0, 60.0], dtype=np.float32)

    lit = frame.copy()
    lit += lamp_power * (
        inner_glow[..., None] * warm_core * 0.85
        + mid_halo[..., None] * warm_amber * 0.36
        + volumetric_cone[..., None] * warm_amber * 0.24
    )
    # Screen-like warm bounce on snow slope
    snow_boost = (1.0 - lit / 255.0) * snow_pool[..., None] * warm_snow * (1.28 * lamp_power)
    lit += snow_boost

    return np.clip(lit, 0.0, 255.0)


def generate_snow_particles(cfg: dict) -> list[dict]:
    rng = np.random.default_rng(cfg["seed"])
    particles = []
    for layer_idx, spec in enumerate(cfg["layers"]):
        n = spec["count"]
        particles.append(
            {
                "layer": layer_idx,
                "x0": rng.uniform(0.0, 540.0, n).astype(np.float32),
                "y0": rng.uniform(0.0, 960.0, n).astype(np.float32),
                "size": rng.uniform(spec["size_min"], spec["size_max"], n).astype(np.float32),
                "vy": (spec["vy"] * rng.uniform(0.85, 1.18, n)).astype(np.float32),
                "vx": (spec["vx"] * rng.uniform(0.75, 1.25, n)).astype(np.float32),
                "phase": rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32),
                "freq": rng.uniform(1.1, 2.3, n).astype(np.float32),
                "sway": rng.uniform(6.0, 15.0, n).astype(np.float32),
                "alpha": float(spec["alpha"]),
            }
        )
    return particles


def render_snow_layer(
    frame: np.ndarray,
    particles: list[dict],
    t: float,
    lantern_x: float,
    lantern_y: float,
    lamp_power: float,
    layer_indices: tuple[int, ...],
) -> np.ndarray:
    """Render falling snow flakes, catching warm lantern light when near the lit lamp."""
    h, w, _ = frame.shape
    snow_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(snow_img)

    for p in particles:
        if p["layer"] not in layer_indices:
            continue
        xs = (p["x0"] + p["vx"] * t + np.sin(p["phase"] + p["freq"] * t) * p["sway"]) % float(w)
        ys = (p["y0"] + p["vy"] * t) % float(h)
        sizes = p["size"]
        base_alpha = p["alpha"]

        for i in range(len(xs)):
            x = float(xs[i])
            y = float(ys[i])
            r = float(sizes[i])
            # Fade gently near bottom slope
            gy = float(slope_y(x))
            if y > gy + 28.0:
                continue

            warmth = 0.0
            if lamp_power > 0.01:
                dist = math.hypot((x - lantern_x) * 0.85, (y - (lantern_y + 70.0)) * 0.65)
                warmth = lamp_power * math.exp(-((dist / 170.0) ** 2))

            cr = int(218 + 37 * warmth)
            cg = int(228 + 14 * warmth)
            cb = int(246 - 78 * warmth)
            ca = int(255 * min(1.0, base_alpha + 0.25 * warmth))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(cr, cg, cb, ca))

    if 2 in layer_indices:
        # Slight soft bokeh blur for foreground snow layer
        snow_img = snow_img.filter(ImageFilter.GaussianBlur(radius=0.55))

    s_arr = np.asarray(snow_img, dtype=np.float32)
    sa = s_arr[..., 3:4] / 255.0
    return np.clip(frame * (1.0 - sa) + s_arr[..., :3] * sa, 0.0, 255.0)


def synthesize_audio(wav_path: Path, grid: dict) -> None:
    """Synthesize stereo winter ambiance, snow footsteps, and warm lamp ignition chime."""
    sr = grid["audio"]["sample_rate"]
    dur = grid["video"]["duration_s"]
    n_samples = int(round(sr * dur))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    rng = np.random.default_rng(7719)
    # 1. Soft stereo winter wind bed (smoothed brown/pink-like noise with slow swell)
    white_l = rng.normal(0.0, 1.0, n_samples)
    white_r = rng.normal(0.0, 1.0, n_samples)
    # Simple multi-tap lowpass via cumulative moving average / exponential smoothing
    wind_l = np.zeros(n_samples, dtype=np.float64)
    wind_r = np.zeros(n_samples, dtype=np.float64)
    alpha_lp = 0.018
    acc_l = 0.0
    acc_r = 0.0
    for i in range(n_samples):
        acc_l += alpha_lp * (white_l[i] - acc_l)
        acc_r += alpha_lp * (white_r[i] - acc_r)
        wind_l[i] = acc_l
        wind_r[i] = acc_r

    wind_mod = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.22 * t + 0.4)
    wind_env = np.minimum(1.0, t / 0.45) * np.minimum(1.0, (dur - t) / 0.45)
    wind_l *= 0.28 * wind_mod * wind_env
    wind_r *= 0.28 * wind_mod * wind_env

    left = wind_l.copy()
    right = wind_r.copy()

    # 2. Gentle snow paw footsteps from t = 0.18s to 1.95s, panning left -> right-of-center
    step_times = [0.20, 0.44, 0.69, 0.94, 1.19, 1.44, 1.69, 1.92]
    for st in step_times:
        idx0 = int(st * sr)
        step_len = int(0.085 * sr)
        if idx0 + step_len >= n_samples:
            continue
        tau = np.arange(step_len, dtype=np.float64) / float(sr)
        crunch_noise = rng.normal(0.0, 1.0, step_len)
        # Band-shaped crisp snow crunch
        crunch_env = np.exp(-tau / 0.024) * np.sin(math.pi * np.minimum(1.0, tau / 0.012))
        thud = np.sin(2.0 * math.pi * 92.0 * tau) * np.exp(-tau / 0.018) * 0.35
        step_sig = (crunch_noise * 0.22 + thud) * crunch_env

        # Pan from left (-0.55) to slightly right (+0.12)
        u = min(1.0, st / 2.05)
        pan = -0.55 * (1.0 - u) + 0.12 * u
        gain_l = math.sqrt(0.5 * (1.0 - pan))
        gain_r = math.sqrt(0.5 * (1.0 + pan))
        left[idx0 : idx0 + step_len] += step_sig * gain_l
        right[idx0 : idx0 + step_len] += step_sig * gain_r

    # 3. At t = 2.50s: subtle warm lamp relay click + glowing harmonic bell chord (Cmaj9/D)
    lamp_t = grid["timing"]["lamp_on_s"]
    idx_lamp = int(lamp_t * sr)
    rem = n_samples - idx_lamp
    if rem > 0:
        tau = np.arange(rem, dtype=np.float64) / float(sr)
        # Soft electrical switch click
        click_env = np.exp(-tau / 0.004)
        click_sig = (np.sin(2.0 * math.pi * 420.0 * tau) * 0.4 + rng.normal(0.0, 0.15, rem)) * click_env * 0.25

        # Warm glowing pad / celesta shimmer panned gently toward the lamp (+0.22)
        chord_freqs = [293.66, 440.00, 554.37, 659.25, 880.00]  # D major 9
        chord = np.zeros(rem, dtype=np.float64)
        for k, freq in enumerate(chord_freqs):
            attack = 1.0 - np.exp(-tau / (0.04 + 0.025 * k))
            decay = np.exp(-tau / (1.35 - 0.15 * k))
            partial = np.sin(2.0 * math.pi * freq * tau) + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * tau)
            chord += partial * attack * decay * (0.22 / (1.0 + 0.25 * k))

        # Subtle warm 60/120 Hz filament hum tail
        hum = (0.04 * np.sin(2.0 * math.pi * 120.0 * tau) + 0.02 * np.sin(2.0 * math.pi * 240.0 * tau)) * (
            1.0 - np.exp(-tau / 0.12)
        )
        fade_end = np.minimum(1.0, (dur - lamp_t - tau) / 0.25)
        lamp_sig = (click_sig + chord + hum) * fade_end

        pan_lamp = 0.22
        gl = math.sqrt(0.5 * (1.0 - pan_lamp))
        gr = math.sqrt(0.5 * (1.0 + pan_lamp))
        left[idx_lamp:] += lamp_sig * gl
        right[idx_lamp:] += lamp_sig * gr

    # Soft limiter & normalization strictly below peak_ceiling (no clipping)
    stereo = np.stack([left, right], axis=-1)
    stereo = np.tanh(stereo * 1.15)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo * (grid["audio"]["peak_ceiling"] / peak)

    pcm16 = np.clip(stereo * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(grid["audio"]["channels"])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    out_mp4 = out_dir / "out.mp4"
    tmp_wav = out_dir / "_tmp_audio.wav"

    vcfg = SCENE_GRID["video"]
    tcfg = SCENE_GRID["timing"]
    lcfg = SCENE_GRID["lamp"]
    fcfg = SCENE_GRID["fox"]

    w, h = vcfg["width"], vcfg["height"]
    fps = vcfg["fps"]
    total_frames = int(round(fps * vcfg["duration_s"]))

    synthesize_audio(tmp_wav, SCENE_GRID)
    backdrop, xx, yy, slope_mask = build_static_backdrop(w, h)
    particles = generate_snow_particles(SCENE_GRID["snow"])

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(tmp_wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        vcfg["preset"],
        "-crf",
        str(vcfg["crf"]),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ac",
        "2",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        assert proc.stdin is not None
        for frame_idx in range(total_frames):
            t = frame_idx / float(fps)

            # Fox movement & look-up envelope
            walk_u = smoothstep(tcfg["walk_start_s"], tcfg["walk_end_s"], t)
            fox_x = fcfg["start_x"] + (fcfg["stop_x"] - fcfg["start_x"]) * walk_u
            # Smoothly drop gait amplitude as fox comes to a stop
            walk_speed_factor = 1.0 - smoothstep(tcfg["walk_end_s"] - 0.35, tcfg["walk_end_s"], t)
            walk_phase = t * 8.6
            look_up = smoothstep(tcfg["walk_end_s"] - 0.12, tcfg["look_up_s"], t)
            breath = math.sin(t * 2.8)

            # Street lamp ignition at 2.5s
            lamp_power = smoothstep(tcfg["lamp_on_s"], tcfg["lamp_on_s"] + tcfg["lamp_ramp_s"], t)

            # Compose frame layers
            frame = backdrop.copy()
            frame = render_snow_layer(frame, particles, t, lcfg["lantern_x"], lcfg["lantern_y"], lamp_power, (0,))

            # Draw fox & lamp with alpha composite
            fox_rgba = draw_fox(w, h, fox_x, walk_phase, walk_speed_factor, look_up, lamp_power, breath)
            lamp_rgba = draw_street_lamp(w, h, lcfg["post_x"], lcfg["lantern_x"], lcfg["lantern_y"], lamp_power)

            fox_arr = np.asarray(fox_rgba, dtype=np.float32)
            fa = fox_arr[..., 3:4] / 255.0
            frame = frame * (1.0 - fa) + fox_arr[..., :3] * fa

            lamp_arr = np.asarray(lamp_rgba, dtype=np.float32)
            la = lamp_arr[..., 3:4] / 255.0
            frame = frame * (1.0 - la) + lamp_arr[..., :3] * la

            # Volumetric + slope lighting falloff
            frame = apply_lamp_lighting(frame, xx, yy, slope_mask, lcfg["lantern_x"], lcfg["lantern_y"], lamp_power)

            # Mid-ground and foreground snow flakes
            frame = render_snow_layer(frame, particles, t, lcfg["lantern_x"], lcfg["lantern_y"], lamp_power, (1, 2))

            rgb_u8 = np.clip(frame, 0.0, 255.0).astype(np.uint8)
            proc.stdin.write(rgb_u8.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}:\n{stderr_out}")
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Rendered {out_mp4} in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
