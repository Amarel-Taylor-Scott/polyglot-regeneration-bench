#!/usr/bin/env python3
"""Procedural twilight snow, streetlamp, and fox animation generator."""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class SceneSpec:
    width: int = 540
    height: int = 960
    fps: int = 24
    duration_sec: float = 4.0
    sample_rate: int = 48000
    seed: int = 20261225
    lamp_x: float = 366.0
    lamp_top_y: float = 345.0
    lamp_on_sec: float = 2.5
    fox_start_x: float = -48.0
    fox_stop_x: float = 290.0
    fox_stop_sec: float = 2.12
    snow_count: int = 240
    crf: int = 17
    preset: str = "medium"
    audio_bitrate: str = "192k"

    @property
    def num_frames(self) -> int:
        return int(round(self.fps * self.duration_sec))


def clamp(v: float | np.ndarray, lo: float, hi: float) -> float | np.ndarray:
    if isinstance(v, np.ndarray):
        return np.clip(v, lo, hi)
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(edge0: float, edge1: float, x: float | np.ndarray) -> float | np.ndarray:
    if edge1 <= edge0:
        if isinstance(x, np.ndarray):
            return (x >= edge1).astype(x.dtype)
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    inv = 1.0 - t
    return 1.0 - inv * inv * inv


def ground_y(x: float | np.ndarray) -> float | np.ndarray:
    """Calm snowy slope rising gently from left toward the lamp mound."""
    return (
        712.0
        - 28.0 * np.sin(x * 0.0052 - 0.35)
        - 12.0 * np.exp(-((x - 365.0) / 145.0) ** 2)
    )


def ground_slope_dx(x: float) -> float:
    eps = 0.5
    return float((ground_y(x + eps) - ground_y(x - eps)) / (2.0 * eps))


def lamp_power(t: float, on_sec: float) -> float:
    """Smooth ignition curve with subtle filament warm-up overshoot at t=2.5s."""
    if t < on_sec:
        return 0.0
    dt = t - on_sec
    rise = 1.0 - math.exp(-dt * 18.0)
    overshoot = 0.09 * math.exp(-dt * 11.0) * math.sin(dt * 24.0)
    shimmer = 0.015 * math.sin(dt * 17.3) + 0.01 * math.sin(dt * 31.7)
    return clamp(rise + overshoot + shimmer * smoothstep(0.05, 0.35, dt), 0.0, 1.15)


def build_static_layers(spec: SceneSpec) -> dict[str, np.ndarray]:
    """Precompute twilight sky, pine ridge, snow surface, and lamp light fields."""
    w, h = spec.width, spec.height
    rng = np.random.default_rng(spec.seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(h)
    xn = xx / float(w)

    # 1. Twilight sky gradient (deep indigo zenith -> slate lavender horizon)
    sky = np.zeros((h, w, 3), dtype=np.float32)
    stops = [
        (0.00, np.array([10.0, 16.0, 38.0], dtype=np.float32)),
        (0.35, np.array([22.0, 34.0, 68.0], dtype=np.float32)),
        (0.62, np.array([48.0, 65.0, 102.0], dtype=np.float32)),
        (0.78, np.array([82.0, 88.0, 118.0], dtype=np.float32)),
        (1.00, np.array([42.0, 50.0, 74.0], dtype=np.float32)),
    ]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        mask = (yn >= p0) & (yn <= p1)
        alpha = np.clip((yn - p0) / max(p1 - p0, 1e-5), 0.0, 1.0)[..., None]
        sky = np.where(mask[..., None], c0 * (1.0 - alpha) + c1 * alpha, sky)

    # Subtle dusk afterglow band behind the western/left horizon
    horizon_glow = np.exp(-((yn - 0.67) / 0.11) ** 2) * np.exp(-((xn - 0.25) / 0.55) ** 2)
    sky += horizon_glow[..., None] * np.array([34.0, 22.0, 28.0], dtype=np.float32)

    # Faint twinkling twilight stars in upper sky
    star_field = rng.random((h, w), dtype=np.float32)
    stars = np.where((star_field > 0.9988) & (yn < 0.45), (star_field - 0.9988) / 0.0012, 0.0)
    stars *= (1.0 - smoothstep(0.15, 0.45, yn))
    sky += stars[..., None] * np.array([150.0, 165.0, 205.0], dtype=np.float32)

    # 2. Distant rolling hills & pine silhouettes rendered via supersampled PIL
    ridge_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(ridge_img)

    # Far hill ridge
    far_pts = [(0, h)]
    for x in range(0, w + 8, 8):
        ry = 585.0 - 22.0 * math.sin(x * 0.011 + 0.8) - 8.0 * math.cos(x * 0.029)
        far_pts.append((x, ry))
    far_pts.append((w, h))
    rdraw.polygon(far_pts, fill=(32, 43, 72, 255))

    # Mid pine treeline silhouette
    py_base = lambda x: 618.0 - 16.0 * math.sin(x * 0.009 - 0.5) + 7.0 * math.sin(x * 0.024)
    tree_rng = random.Random(spec.seed + 17)
    for tx in range(-10, w + 15, 13):
        ty = py_base(tx)
        th = tree_rng.uniform(22.0, 52.0)
        tw = th * tree_rng.uniform(0.32, 0.44)
        # Layered pine tiers
        for tier in range(3):
            f0 = tier / 3.0
            top_y = ty - th * (1.0 - f0 * 0.55)
            bot_y = ty - th * (0.35 - f0 * 0.35) + 4.0
            half_w = tw * (0.45 + f0 * 0.55)
            rdraw.polygon(
                [(tx, top_y), (tx - half_w, bot_y), (tx + half_w, bot_y)],
                fill=(22, 31, 56, 255),
            )
    mid_hill = [(0, h)] + [(x, py_base(x)) for x in range(0, w + 8, 8)] + [(w, h)]
    rdraw.polygon(mid_hill, fill=(22, 31, 56, 255))
    ridge_img = ridge_img.filter(ImageFilter.GaussianBlur(radius=0.8))

    ridge_arr = np.asarray(ridge_img, dtype=np.float32)
    ridge_alpha = ridge_arr[..., 3:4] / 255.0
    sky = sky * (1.0 - ridge_alpha) + ridge_arr[..., :3] * ridge_alpha

    # 3. Calm snow slope mask & cool twilight snow shading
    gy = ground_y(xx)
    snow_alpha = np.clip(yy - gy + 0.8, 0.0, 1.5) / 1.5
    snow_depth = np.clip((yy - gy) / (h - gy + 1e-5), 0.0, 1.0)

    # Cool blue-slate snow palette: lighter near ridge crest, deeper slate in foreground
    snow_top = np.array([102.0, 120.0, 152.0], dtype=np.float32)
    snow_mid = np.array([68.0, 84.0, 118.0], dtype=np.float32)
    snow_bot = np.array([38.0, 49.0, 76.0], dtype=np.float32)
    snow_base = np.where(
        snow_depth[..., None] < 0.32,
        snow_top * (1.0 - snow_depth[..., None] / 0.32)
        + snow_mid * (snow_depth[..., None] / 0.32),
        snow_mid * (1.0 - (snow_depth[..., None] - 0.32) / 0.68)
        + snow_bot * ((snow_depth[..., None] - 0.32) / 0.68),
    )

    # Gentle snow micro-drift waves & fine ice-crystal grain
    drift = 7.0 * np.sin(xx * 0.025 + yy * 0.045) + 4.0 * np.cos(xx * 0.06 - yy * 0.03)
    grain = rng.normal(0.0, 2.6, (h, w)).astype(np.float32)
    snow_base = np.clip(snow_base + (drift + grain)[..., None] * (0.4 + 0.6 * (1.0 - snow_depth[..., None])), 0.0, 255.0)

    # 4. Precompute streetlamp light falloff fields
    lx, ly = spec.lamp_x, spec.lamp_top_y
    dx = xx - lx
    dy = yy - ly
    dist2 = dx * dx + dy * dy + 1e-3
    dist = np.sqrt(dist2)

    # Downward lantern cone direction (angled slightly forward/downward)
    dir_y = dy / dist
    cone_dir = np.clip((dir_y + 0.18) / 1.18, 0.0, 1.0) ** 1.35
    horiz_spread = np.exp(-((dx / (115.0 + np.maximum(dy, 0.0) * 0.52)) ** 2))

    # Volumetric atmospheric halo + downward light cone
    halo = np.exp(-dist / 42.0) * 0.95 + np.exp(-dist / 135.0) * 0.28
    cone = cone_dir * horiz_spread * np.exp(-np.maximum(dy, 0.0) / 310.0) * 0.42
    air_glow = np.clip(halo + cone, 0.0, 1.4)

    # Snow ground illumination from lamp
    # Ground-level distance from lamp foot (lx, ground_y(lx)) plus vertical height attenuation
    foot_y = float(ground_y(lx))
    gdx = xx - lx
    gdy = (yy - foot_y) * 1.85  # foreshorten vertically to create realistic elliptical ground pool
    ground_r = np.sqrt(gdx * gdx + gdy * gdy)
    snow_pool = (
        np.exp(-(ground_r / 195.0) ** 1.65) * 0.92
        + np.exp(-(ground_r / 88.0) ** 1.8) * 0.55
    )
    # Slightly stronger near ridge crest catching grazing light
    ridge_catch = np.exp(-snow_depth * 6.5) * np.exp(-(gdx / 230.0) ** 2) * 0.25
    snow_light_field = np.clip((snow_pool + ridge_catch) * snow_alpha, 0.0, 1.4)

    # Subtle ambient film grain mask
    return {
        "sky": sky,
        "snow_base": snow_base,
        "snow_alpha": snow_alpha[..., None],
        "air_glow": air_glow[..., None],
        "snow_light_field": snow_light_field,
        "xx": xx,
        "yy": yy,
    }


def render_streetlamp_layer(
    spec: SceneSpec, power: float
) -> np.ndarray:
    """Render crisp 2x supersampled streetlamp post, lantern frame, and warm glass."""
    scale = 2
    w, h = spec.width * scale, spec.height * scale
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    lx = spec.lamp_x * scale
    base_y = float(ground_y(spec.lamp_x)) * scale + 10.0
    ly = spec.lamp_top_y * scale

    iron_dark = (14, 19, 32, 255)
    # Warm rim tint on iron when lamp is lit
    rim_r = int(28 + 165 * clamp(power, 0.0, 1.0))
    rim_g = int(38 + 102 * clamp(power, 0.0, 1.0))
    rim_b = int(60 + 20 * clamp(power, 0.0, 1.0))
    iron_rim = (rim_r, rim_g, rim_b, 255)

    # Stepped cast-iron plinth embedded in snow
    draw.polygon(
        [
            (lx - 26, base_y + 10),
            (lx + 26, base_y + 10),
            (lx + 20, base_y - 34),
            (lx - 20, base_y - 34),
        ],
        fill=iron_dark,
    )
    draw.polygon(
        [
            (lx - 18, base_y - 34),
            (lx + 18, base_y - 34),
            (lx + 11, base_y - 82),
            (lx - 11, base_y - 82),
        ],
        fill=iron_dark,
    )
    # Snow cap hugging lamp base
    draw.ellipse((lx - 28, base_y - 2, lx + 28, base_y + 16), fill=(0, 0, 0, 0))

    # Tapered main pole
    pole_bot_y = base_y - 80
    pole_top_y = ly + 74
    draw.polygon(
        [
            (lx - 9.5, pole_bot_y),
            (lx + 9.5, pole_bot_y),
            (lx + 5.5, pole_top_y),
            (lx - 5.5, pole_top_y),
        ],
        fill=iron_dark,
    )
    # Subtle vertical highlight along pole edge
    draw.line(
        [(lx - 4.5, pole_top_y + 4), (lx - 7.5, pole_bot_y - 4)],
        fill=iron_rim,
        width=2,
    )

    # Decorative collar & crossbar bracket
    draw.rounded_rectangle(
        (lx - 13, pole_top_y + 24, lx + 13, pole_top_y + 34), radius=4, fill=iron_dark
    )
    draw.rounded_rectangle(
        (lx - 22, pole_top_y - 4, lx + 22, pole_top_y + 6), radius=3, fill=iron_dark
    )
    # Scroll brackets under crossbar
    draw.arc((lx - 32, pole_top_y + 2, lx - 6, pole_top_y + 36), 180, 360, fill=iron_dark, width=4)
    draw.arc((lx + 6, pole_top_y + 2, lx + 32, pole_top_y + 36), 180, 360, fill=iron_dark, width=4)

    # Lantern glass housing (hexagonal-style trapezoid)
    glass_bot_y = pole_top_y - 4
    glass_top_y = ly - 32
    bot_hw = 17.0
    top_hw = 27.0
    glass_poly = [
        (lx - top_hw, glass_top_y),
        (lx + top_hw, glass_top_y),
        (lx + bot_hw, glass_bot_y),
        (lx - bot_hw, glass_bot_y),
    ]
    if power <= 0.01:
        draw.polygon(glass_poly, fill=(32, 46, 72, 210))
        # Subtle twilight glass reflection
        draw.polygon(
            [
                (lx - top_hw + 5, glass_top_y + 4),
                (lx - 4, glass_top_y + 4),
                (lx - 2, glass_bot_y - 4),
                (lx - bot_hw + 4, glass_bot_y - 4),
            ],
            fill=(62, 82, 118, 120),
        )
    else:
        p = clamp(power, 0.0, 1.15)
        gr = int(clamp(42 + 213 * p, 0, 255))
        gg = int(clamp(50 + 168 * p, 0, 255))
        gb = int(clamp(70 + 55 * p, 0, 255))
        draw.polygon(glass_poly, fill=(gr, gg, gb, 250))
        # Bright incandescent core
        core_r = 12.0 + 6.0 * p
        draw.ellipse(
            (lx - core_r, ly - core_r * 1.15, lx + core_r, ly + core_r * 1.15),
            fill=(255, 248, 218, int(clamp(230 * p, 0, 255))),
        )

    # Lantern iron mullions & frame
    draw.line(glass_poly + [glass_poly[0]], fill=iron_dark, width=4)
    draw.line([(lx - 7, glass_top_y), (lx - 4, glass_bot_y)], fill=iron_dark, width=3)
    draw.line([(lx + 7, glass_top_y), (lx + 4, glass_bot_y)], fill=iron_dark, width=3)
    # Lantern bottom cup
    draw.polygon(
        [
            (lx - bot_hw - 3, glass_bot_y),
            (lx + bot_hw + 3, glass_bot_y),
            (lx + 9, glass_bot_y + 12),
            (lx - 9, glass_bot_y + 12),
        ],
        fill=iron_dark,
    )
    # Peaked lantern roof & spire finial
    draw.polygon(
        [
            (lx - top_hw - 8, glass_top_y + 2),
            (lx + top_hw + 8, glass_top_y + 2),
            (lx + 11, glass_top_y - 20),
            (lx - 11, glass_top_y - 20),
        ],
        fill=iron_dark,
    )
    draw.polygon(
        [
            (lx - 13, glass_top_y - 18),
            (lx + 13, glass_top_y - 18),
            (lx, glass_top_y - 44),
        ],
        fill=iron_dark,
    )
    draw.ellipse((lx - 4, glass_top_y - 50, lx + 4, glass_top_y - 42), fill=iron_dark)
    # Soft rim on roof underglow when lit
    if power > 0.02:
        draw.line(
            [(lx - top_hw - 6, glass_top_y + 2), (lx + top_hw + 6, glass_top_y + 2)],
            fill=iron_rim,
            width=3,
        )

    down = img.resize((spec.width, spec.height), Image.Resampling.LANCZOS)
    return np.asarray(down, dtype=np.float32)


def rot_pt(pt: tuple[float, float], pivot: tuple[float, float], angle_rad: float) -> tuple[float, float]:
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    dx = pt[0] - pivot[0]
    dy = pt[1] - pivot[1]
    return (pivot[0] + dx * ca - dy * sa, pivot[1] + dx * sa + dy * ca)


def draw_fox_layer(
    spec: SceneSpec,
    t: float,
    lamp_pow: float,
) -> tuple[np.ndarray, float, float]:
    """Render supersampled articulated small fox walking from left, stopping, and looking up."""
    # Motion timeline
    walk_u = clamp(t / spec.fox_stop_sec, 0.0, 1.0)
    # Smooth deceleration as fox arrives under the streetlamp
    move_u = ease_out_cubic(walk_u)
    fx = spec.fox_start_x + (spec.fox_stop_x - spec.fox_start_x) * move_u
    fy = float(ground_y(fx)) + 2.0
    slope_angle = math.atan(ground_slope_dx(fx))

    # Walk cycle speed fades smoothly to zero at arrival
    walk_vel = (1.0 - walk_u) ** 0.75
    stride_phase = t * 8.8
    body_bob = abs(math.sin(stride_phase)) * 2.4 * walk_vel

    # Head gaze upward after stopping; small curious ear perk at lamp ignition
    look_u = smoothstep(spec.fox_stop_sec - 0.15, spec.fox_stop_sec + 0.35, t)
    head_pitch_deg = 4.0 + 38.0 * look_u
    if t >= spec.lamp_on_sec:
        dt_on = t - spec.lamp_on_sec
        head_pitch_deg += 4.5 * math.exp(-dt_on * 5.0) * math.sin(dt_on * 14.0)
    head_pitch = -math.radians(head_pitch_deg)  # negative rotates upward when facing +x

    # Render in a local supersampled canvas around the fox
    scale = 3
    cw, ch = 220, 160
    img = Image.new("RGBA", (cw * scale, ch * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Local origin inside canvas (fox feet contact point)
    ox, oy = 122.0, 134.0

    def to_c(pt: tuple[float, float]) -> tuple[float, float]:
        # Apply terrain slope tilt mildly
        rx, ry = rot_pt(pt, (0.0, 0.0), slope_angle * 0.65)
        return ((ox + rx) * scale, (oy + ry) * scale)

    # Dynamic palette driven by twilight vs warm lamp light
    p = clamp(lamp_pow, 0.0, 1.1)
    # Twilight russet-plum silhouette -> warm lit fox orange + cream
    fur_main = (
        int(clamp(46 + 172 * p, 0, 255)),
        int(clamp(28 + 78 * p, 0, 255)),
        int(clamp(40 + 6 * p, 0, 255)),
        255,
    )
    fur_dark = (
        int(clamp(28 + 102 * p, 0, 255)),
        int(clamp(19 + 44 * p, 0, 255)),
        int(clamp(32 + 2 * p, 0, 255)),
        255,
    )
    fur_far = (
        int(clamp(24 + 88 * p, 0, 255)),
        int(clamp(17 + 36 * p, 0, 255)),
        int(clamp(28 + 4 * p, 0, 255)),
        255,
    )
    cream_col = (
        int(clamp(94 + 156 * p, 0, 255)),
        int(clamp(96 + 136 * p, 0, 255)),
        int(clamp(124 + 78 * p, 0, 255)),
        255,
    )
    rim_col = (
        int(clamp(82 + 173 * p, 0, 255)),
        int(clamp(96 + 124 * p, 0, 255)),
        int(clamp(134 - 4 * p, 0, 255)),
        255,
    )
    sock_col = (
        int(clamp(16 + 26 * p, 0, 255)),
        int(clamp(15 + 16 * p, 0, 255)),
        int(clamp(26 + 8 * p, 0, 255)),
        255,
    )

    # Helper to draw an articulated 2-segment fox leg
    def draw_leg(hip_x: float, hip_y: float, phase: float, col: tuple[int, int, int, int], rest_offset: float) -> None:
        swing = math.sin(stride_phase + phase) * 9.5 * walk_vel + rest_offset * (1.0 - walk_vel)
        lift = max(0.0, math.cos(stride_phase + phase)) * 5.2 * walk_vel
        knee_x = hip_x + swing * 0.45 + (1.5 if hip_x < 0 else -1.0)
        knee_y = hip_y * 0.52 - lift * 0.55
        paw_x = hip_x + swing
        paw_y = -lift
        # Upper leg
        draw.line([to_c((hip_x, hip_y)), to_c((knee_x, knee_y))], fill=col, width=int(5.2 * scale))
        # Lower slender leg
        draw.line([to_c((knee_x, knee_y)), to_c((paw_x, paw_y))], fill=sock_col, width=int(3.6 * scale))
        # Small paw
        px, py = to_c((paw_x + 1.5, paw_y))
        prx, pry = 2.6 * scale, 1.8 * scale
        draw.ellipse((px - prx, py - pry, px + prx, py + pry), fill=sock_col)

    # 1. Far-side legs (drawn behind body)
    draw_leg(-18.0, -19.0 - body_bob, math.pi, fur_far, -3.0)
    draw_leg(10.0, -19.0 - body_bob, 0.0, fur_far, 2.5)

    # 2. Fluffy Tail (multi-segment curved brush with cream tip)
    tail_sway = math.sin(t * 3.1) * (2.6 + 2.5 * walk_vel)
    tail_droop = 3.5 * (1.0 - walk_vel)
    tail_pts = [
        (-22.0, -25.0 - body_bob),
        (-34.0, -28.0 - body_bob + tail_sway * 0.4 + tail_droop * 0.2),
        (-48.0, -26.0 - body_bob + tail_sway * 0.8 + tail_droop * 0.5),
        (-61.0, -20.0 - body_bob + tail_sway + tail_droop),
        (-50.0, -15.0 - body_bob + tail_sway * 0.7 + tail_droop * 0.6),
        (-34.0, -17.0 - body_bob + tail_sway * 0.35 + tail_droop * 0.2),
        (-21.0, -20.0 - body_bob),
    ]
    draw.polygon([to_c(pt) for pt in tail_pts], fill=fur_main)
    # White/cream tail tip
    tip_pts = [
        (-49.0, -25.8 - body_bob + tail_sway * 0.8 + tail_droop * 0.5),
        (-61.0, -20.0 - body_bob + tail_sway + tail_droop),
        (-50.0, -15.2 - body_bob + tail_sway * 0.7 + tail_droop * 0.6),
        (-45.5, -20.5 - body_bob + tail_sway * 0.65 + tail_droop * 0.45),
    ]
    draw.polygon([to_c(pt) for pt in tip_pts], fill=cream_col)

    # 3. Torso & chest ruff
    torso_poly = [
        (-24.0, -22.0 - body_bob),
        (-19.0, -30.5 - body_bob),
        (-6.0, -32.0 - body_bob),
        (9.0, -31.5 - body_bob),
        (17.5, -26.5 - body_bob),
        (15.5, -17.0 - body_bob),
        (1.0, -15.5 - body_bob),
        (-14.0, -16.5 - body_bob),
        (-22.5, -18.5 - body_bob),
    ]
    draw.polygon([to_c(pt) for pt in torso_poly], fill=fur_main)

    # Soft cream chest bib
    chest_poly = [
        (11.0, -28.0 - body_bob),
        (17.5, -25.5 - body_bob),
        (16.0, -17.5 - body_bob),
        (9.5, -17.5 - body_bob),
    ]
    draw.polygon([to_c(pt) for pt in chest_poly], fill=cream_col)

    # 4. Near-side legs
    draw_leg(-16.0, -19.0 - body_bob, 0.35, fur_dark, 1.5)
    draw_leg(11.5, -19.0 - body_bob, math.pi + 0.35, fur_main, -1.5)

    # 5. Neck & Articulated Head (pivoting smoothly upward to look at streetlamp)
    pivot = (13.0, -27.5 - body_bob)

    # Neck bridge
    neck_top = rot_pt((18.0, -37.0 - body_bob), pivot, head_pitch * 0.45)
    neck_back = rot_pt((11.0, -35.0 - body_bob), pivot, head_pitch * 0.45)
    draw.polygon(
        [to_c((8.0, -31.0 - body_bob)), to_c(neck_back), to_c(neck_top), to_c((17.0, -23.5 - body_bob))],
        fill=fur_main,
    )

    def h_pt(dx: float, dy: float) -> tuple[float, float]:
        return to_c(rot_pt((pivot[0] + dx, pivot[1] + dy), pivot, head_pitch))

    # Far ear
    draw.polygon([h_pt(4.0, -12.0), h_pt(9.5, -24.0), h_pt(11.0, -11.0)], fill=fur_far)

    # Head cranium + pointed fox snout
    head_poly = [
        h_pt(-2.5, -7.5),
        h_pt(2.5, -14.5),
        h_pt(10.5, -14.0),
        h_pt(16.0, -10.5),
        h_pt(26.5, -8.0),   # snout tip
        h_pt(25.8, -5.8),   # lower snout
        h_pt(15.5, -4.5),   # jaw
        h_pt(7.5, -2.5),    # fluffy cheek ruff
        h_pt(0.0, -3.5),
    ]
    draw.polygon(head_poly, fill=fur_main)

    # Cream lower cheek/jaw fur
    cheek_poly = [
        h_pt(7.5, -2.8),
        h_pt(15.5, -4.6),
        h_pt(24.5, -6.1),
        h_pt(14.5, -7.2),
        h_pt(7.0, -6.2),
    ]
    draw.polygon(cheek_poly, fill=cream_col)

    # Near ear + inner ear
    draw.polygon([h_pt(0.5, -11.5), h_pt(3.0, -25.0), h_pt(8.5, -12.5)], fill=fur_main)
    draw.polygon([h_pt(2.3, -12.5), h_pt(3.6, -21.2), h_pt(6.8, -13.2)], fill=cream_col if p > 0.25 else fur_dark)

    # Dark snout nose tip
    nx, ny = h_pt(26.2, -7.3)
    draw.ellipse((nx - 2.0 * scale, ny - 1.6 * scale, nx + 2.0 * scale, ny + 1.6 * scale), fill=(12, 12, 18, 255))

    # Expressive eye + golden reflection when lamp turns on
    ex, ey = h_pt(12.2, -9.8)
    draw.ellipse((ex - 1.4 * scale, ey - 1.2 * scale, ex + 1.4 * scale, ey + 1.2 * scale), fill=(14, 14, 20, 255))
    if p > 0.05:
        draw.ellipse(
            (ex - 0.5 * scale, ey - 0.7 * scale, ex + 0.8 * scale, ey + 0.5 * scale),
            fill=(255, 240, 190, int(clamp(220 * p, 0, 255))),
        )

    # 6. Rim highlight along back, ears, and snout facing streetlamp
    rim_pts = [
        to_c((-21.0, -26.5 - body_bob)),
        to_c((-6.0, -32.2 - body_bob)),
        to_c((9.0, -31.6 - body_bob)),
        h_pt(2.5, -14.5),
        h_pt(10.5, -14.0),
        h_pt(16.0, -10.5),
        h_pt(26.3, -8.0),
    ]
    draw.line(rim_pts, fill=rim_col, width=int(1.6 * scale))

    down = img.resize((cw, ch), Image.Resampling.LANCZOS)
    return np.asarray(down, dtype=np.float32), fx - ox, fy - oy


@dataclass
class Snowflake:
    x0: float
    y0: float
    vy: float
    vx: float
    amp: float
    freq: float
    phase: float
    radius: float
    alpha: float
    depth: float


def build_snowflakes(spec: SceneSpec) -> list[Snowflake]:
    rng = random.Random(spec.seed + 99)
    flakes: list[Snowflake] = []
    for i in range(spec.snow_count):
        u = i / float(spec.snow_count)
        if u < 0.50:
            # Far small snow
            depth = rng.uniform(0.25, 0.5)
            radius = rng.uniform(1.0, 1.8)
            vy = rng.uniform(42.0, 70.0)
            alpha = rng.uniform(0.32, 0.58)
        elif u < 0.88:
            # Mid snow
            depth = rng.uniform(0.5, 0.85)
            radius = rng.uniform(1.8, 3.0)
            vy = rng.uniform(68.0, 108.0)
            alpha = rng.uniform(0.55, 0.85)
        else:
            # Foreground soft bokeh flakes
            depth = rng.uniform(0.85, 1.15)
            radius = rng.uniform(3.2, 5.4)
            vy = rng.uniform(95.0, 145.0)
            alpha = rng.uniform(0.28, 0.52)
        flakes.append(
            Snowflake(
                x0=rng.uniform(0.0, spec.width),
                y0=rng.uniform(0.0, spec.height),
                vy=vy,
                vx=rng.uniform(10.0, 26.0) * depth,
                amp=rng.uniform(4.0, 15.0) * depth,
                freq=rng.uniform(1.2, 2.8),
                phase=rng.uniform(0.0, math.tau),
                radius=radius,
                alpha=alpha,
                depth=depth,
            )
        )
    return flakes


def synthesize_audio(spec: SceneSpec) -> bytes:
    """Synthesize clean, non-clipping 48 kHz stereo PCM audio matching scene events."""
    sr = spec.sample_rate
    n = int(round(sr * spec.duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(spec.seed + 303)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # 1. Soft twilight winter breeze (filtered pink-ish noise with slow stereo swell)
    white_l = rng.normal(0.0, 1.0, n)
    white_r = rng.normal(0.0, 1.0, n)
    # 1-pole & 2-pole gentle low-pass smoothing for soft air tone
    def smooth_noise(arr: np.ndarray, coeff: float) -> np.ndarray:
        out = np.empty_like(arr)
        acc = 0.0
        a = 1.0 - coeff
        for idx in range(len(arr)):
            acc = acc * coeff + arr[idx] * a
            out[idx] = acc
        return out

    wind_l = smooth_noise(smooth_noise(white_l, 0.965), 0.92)
    wind_r = smooth_noise(smooth_noise(white_r, 0.965), 0.92)
    breeze_env = 0.55 + 0.35 * np.sin(t * 1.15 + 0.3) + 0.15 * np.sin(t * 2.4)
    # Slight softening when lamp turns on
    wind_amp = 0.30 * breeze_env * (1.0 - 0.18 * np.clip((t - spec.lamp_on_sec) / 0.8, 0.0, 1.0))
    left += wind_l * wind_amp
    right += wind_r * wind_amp * (0.95 + 0.12 * np.sin(t * 0.9))

    # 2. Muffled snow footsteps synced with fox walk (t = 0.12s .. 2.02s)
    step_times = [0.16, 0.44, 0.72, 1.00, 1.29, 1.59, 1.90]
    for st in step_times:
        i0 = int(st * sr)
        dur_s = int(0.095 * sr)
        if i0 + dur_s >= n:
            continue
        lt = np.linspace(0.0, 1.0, dur_s, dtype=np.float64)
        crunch = rng.normal(0.0, 1.0, dur_s)
        # Band-limit snow crunch
        crunch_lp = np.convolve(crunch, np.ones(18) / 18.0, mode="same")
        crunch_bp = crunch_lp - np.convolve(crunch_lp, np.ones(90) / 90.0, mode="same")
        env = np.sin(lt * math.pi) ** 1.4 * np.exp(-lt * 3.2)
        u = clamp(st / spec.fox_stop_sec, 0.0, 1.0)
        # Pan follows fox from left (-0.55) toward center-right (+0.10)
        pan = -0.55 + 0.65 * ease_out_cubic(u)
        gain_l = math.sqrt(0.5 * (1.0 - pan)) * 0.48 * (1.0 - 0.25 * u)
        gain_r = math.sqrt(0.5 * (1.0 + pan)) * 0.48 * (1.0 - 0.25 * u)
        left[i0 : i0 + dur_s] += crunch_bp * env * gain_l
        right[i0 : i0 + dur_s] += crunch_bp * env * gain_r

    # 3. Delicate twilight chimes -> warm harmonic bloom at t = 2.50s
    def add_bell(start_sec: float, freq: float, amp: float, decay: float, pan: float) -> None:
        i0 = int(start_sec * sr)
        if i0 >= n:
            return
        nt = t[i0:] - start_sec
        env = (1.0 - np.exp(-nt * 95.0)) * np.exp(-nt * decay)
        tone = (
            0.70 * np.sin(2.0 * math.pi * freq * nt)
            + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * nt) * np.exp(-nt * (decay * 1.6))
            + 0.08 * np.sin(2.0 * math.pi * (freq * 3.0) * nt) * np.exp(-nt * (decay * 2.5))
        )
        gl = math.sqrt(0.5 * (1.0 - pan)) * amp
        gr = math.sqrt(0.5 * (1.0 + pan)) * amp
        left[i0:] += tone * env * gl
        right[i0:] += tone * env * gr

    # Lonely dusk notes before lamp ignition
    add_bell(0.30, 440.00, 0.085, 2.2, -0.25)   # A4
    add_bell(1.05, 349.23, 0.080, 2.0, 0.15)    # F4
    add_bell(1.80, 329.63, 0.075, 2.3, -0.10)   # E4

    # Lamp click + warm electrical/glass glow at t = 2.50s
    on_idx = int(spec.lamp_on_sec * sr)
    click_len = int(0.032 * sr)
    if on_idx + click_len < n:
        ct = np.arange(click_len, dtype=np.float64) / float(sr)
        click_sig = (
            np.sin(2.0 * math.pi * 1350.0 * ct) * np.exp(-ct * 260.0) * 0.16
            + np.sin(2.0 * math.pi * 240.0 * ct) * np.exp(-ct * 140.0) * 0.22
        )
        # Lamp is right of center -> pan +0.28
        left[on_idx : on_idx + click_len] += click_sig * 0.58
        right[on_idx : on_idx + click_len] += click_sig * 0.82

    # Warm pad / lamp hum + luminous major-9th chime chord after ignition
    lamp_t = np.maximum(0.0, t - spec.lamp_on_sec)
    pad_env = np.where(
        t >= spec.lamp_on_sec,
        (1.0 - np.exp(-lamp_t * 6.5)) * np.exp(-lamp_t * 0.55),
        0.0,
    )
    warm_pad_l = (
        0.10 * np.sin(2.0 * math.pi * 174.61 * lamp_t)
        + 0.06 * np.sin(2.0 * math.pi * 261.63 * lamp_t + 0.2)
        + 0.03 * np.sin(2.0 * math.pi * 120.0 * lamp_t)
    )
    warm_pad_r = (
        0.10 * np.sin(2.0 * math.pi * 174.61 * lamp_t + 0.15)
        + 0.06 * np.sin(2.0 * math.pi * 261.63 * lamp_t - 0.15)
        + 0.035 * np.sin(2.0 * math.pi * 120.0 * lamp_t + 0.3)
    )
    left += warm_pad_l * pad_env
    right += warm_pad_r * pad_env

    # Warm Fmaj9 bell cascade
    add_bell(2.50, 349.23, 0.120, 1.35, 0.25)   # F4
    add_bell(2.56, 440.00, 0.110, 1.30, -0.15)  # A4
    add_bell(2.63, 523.25, 0.115, 1.25, 0.30)   # C5
    add_bell(2.74, 659.25, 0.105, 1.20, -0.22)  # E5
    add_bell(2.92, 783.99, 0.085, 1.35, 0.18)   # G5

    # Smooth fade-in and fade-out to avoid boundary clicks
    fade_in = np.clip(t / 0.08, 0.0, 1.0)
    fade_out = np.clip((spec.duration_sec - t) / 0.22, 0.0, 1.0)
    stereo = np.stack([left, right], axis=1) * (fade_in * fade_out)[:, None]

    # Soft limiting & strict peak normalization (no clipping)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo * (0.78 / max(peak, 0.78))
    stereo = np.tanh(stereo * 0.95) * 0.85

    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


def render_scene(spec: SceneSpec, out_mp4: Path) -> float:
    t0 = time.perf_counter()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    static = build_static_layers(spec)
    flakes = build_snowflakes(spec)
    audio_bytes = synthesize_audio(spec)

    # Pre-render unlit streetlamp once; lit lamp renders smoothly with power
    lamp_unlit = render_streetlamp_layer(spec, 0.0)

    # Snowpaw print positions along the fox's walk path
    paw_steps_x: list[float] = []
    for st in [0.16, 0.44, 0.72, 1.00, 1.29, 1.59, 1.90]:
        u = clamp(st / spec.fox_stop_sec, 0.0, 1.0)
        px = spec.fox_start_x + (spec.fox_stop_x - spec.fox_start_x) * ease_out_cubic(u)
        paw_steps_x.append(px)

    # Open audio pipe for ffmpeg
    r_fd, w_fd = os.pipe()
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
        f"{spec.width}x{spec.height}",
        "-r",
        str(spec.fps),
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ar",
        str(spec.sample_rate),
        "-ac",
        "2",
        "-i",
        f"pipe:{r_fd}",
        "-c:v",
        "libx264",
        "-preset",
        spec.preset,
        "-crf",
        str(spec.crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        spec.audio_bitrate,
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(r_fd,),
    )
    os.close(r_fd)

    def feed_audio() -> None:
        with os.fdopen(w_fd, "wb") as af:
            af.write(audio_bytes)

    audio_thread = threading.Thread(target=feed_audio, daemon=True)
    audio_thread.start()

    sky = static["sky"]
    snow_base = static["snow_base"]
    snow_alpha = static["snow_alpha"]
    air_glow = static["air_glow"]
    snow_light_field = static["snow_light_field"]
    xx = static["xx"]
    yy = static["yy"]

    warm_air_col = np.array([255.0, 186.0, 96.0], dtype=np.float32)
    warm_snow_tint = np.array([1.32, 1.05, 0.72], dtype=np.float32)
    warm_snow_add = np.array([115.0, 72.0, 26.0], dtype=np.float32)

    w, h = spec.width, spec.height
    assert proc.stdin is not None

    try:
        for frame_idx in range(spec.num_frames):
            t = frame_idx / float(spec.fps)
            p = lamp_power(t, spec.lamp_on_sec)

            # Compose sky + snow
            snow_col = snow_base.copy()

            # Fox position for pawprints & shadow
            walk_u = clamp(t / spec.fox_stop_sec, 0.0, 1.0)
            fox_cx = spec.fox_start_x + (spec.fox_stop_x - spec.fox_start_x) * ease_out_cubic(walk_u)
            fox_cy = float(ground_y(fox_cx))

            # Subtle paw prints left in snow behind fox
            for px in paw_steps_x:
                if px < fox_cx - 8.0 and 0.0 <= px < w:
                    py = float(ground_y(px)) + 4.0
                    pmask = np.exp(-(((xx - px) / 5.5) ** 2 + ((yy - py) / 2.2) ** 2))
                    snow_col -= pmask[..., None] * 14.0

            # Warm lamp illumination on snow slope
            if p > 0.005:
                # Cast fox shadow away from the lamp (to the left/downward)
                sh_cx = fox_cx - 32.0
                sh_cy = fox_cy + 5.0
                fox_shadow = 1.0 - 0.58 * np.exp(-(((xx - sh_cx) / 42.0) ** 2 + ((yy - sh_cy) / 9.5) ** 2))
                lamp_shadow = 1.0 - 0.35 * np.exp(-(((xx - (spec.lamp_x - 10.0)) / 14.0) ** 2 + ((yy - (float(ground_y(spec.lamp_x)) + 4.0)) / 6.0) ** 2))
                lit_field = (snow_light_field * p * fox_shadow * lamp_shadow)[..., None]
                snow_col = snow_col * (1.0 + lit_field * (warm_snow_tint - 1.0) * 0.65) + lit_field * warm_snow_add

            frame = sky * (1.0 - snow_alpha) + snow_col * snow_alpha

            # Streetlamp layer
            lamp_layer = lamp_unlit if p <= 0.01 else render_streetlamp_layer(spec, p)
            la = lamp_layer[..., 3:4] / 255.0
            frame = frame * (1.0 - la) + lamp_layer[..., :3] * la

            # Contact ambient shadow under fox
            f_contact = np.exp(-(((xx - fox_cx) / 26.0) ** 2 + ((yy - (fox_cy + 2.5)) / 4.5) ** 2))
            frame *= (1.0 - 0.36 * f_contact[..., None])

            # Fox silhouette/character layer
            fox_rgba, fx0, fy0 = draw_fox_layer(spec, t, p)
            fh, fw = fox_rgba.shape[:2]
            x0_i, y0_i = int(round(fx0)), int(round(fy0))
            x1_i, y1_i = x0_i + fw, y0_i + fh
            dx0, dy0 = max(0, x0_i), max(0, y0_i)
            dx1, dy1 = min(w, x1_i), min(h, y1_i)
            if dx1 > dx0 and dy1 > dy0:
                sx0, sy0 = dx0 - x0_i, dy0 - y0_i
                sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
                sub = fox_rgba[sy0:sy1, sx0:sx1]
                fa = sub[..., 3:4] / 255.0
                frame[dy0:dy1, dx0:dx1] = frame[dy0:dy1, dx0:dx1] * (1.0 - fa) + sub[..., :3] * fa

            # Volumetric warm air cone + bloom around streetlamp
            if p > 0.005:
                frame = frame + air_glow * (p * 0.58) * warm_air_col

            # Falling snow particles (cool blue-white in dusk, glowing amber in lamp beam)
            snow_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(snow_overlay)
            for fl in flakes:
                sx = (fl.x0 + fl.vx * t + fl.amp * math.sin(t * fl.freq + fl.phase)) % (w + 24.0) - 12.0
                sy = (fl.y0 + fl.vy * t) % (h + 24.0) - 12.0
                # Check distance from lamp cone for warm scattering
                if p > 0.02:
                    ldx = sx - spec.lamp_x
                    ldy = sy - spec.lamp_top_y
                    ld = math.hypot(ldx, ldy)
                    in_cone = math.exp(-ld / 145.0) + (
                        math.exp(-(ldx / max(75.0, 75.0 + max(ldy, 0.0) * 0.45)) ** 2)
                        * math.exp(-max(ldy, 0.0) / 280.0)
                        * (1.0 if ldy > -25.0 else 0.15)
                    )
                    warmth = clamp(in_cone * 0.72 * p, 0.0, 1.0)
                else:
                    warmth = 0.0
                cr = int(192 + 63 * warmth)
                cg = int(208 + 26 * warmth)
                cb = int(234 - 72 * warmth)
                ca = int(clamp((fl.alpha + 0.35 * warmth) * 255.0, 0, 255))
                r = fl.radius
                sdraw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(cr, cg, cb, ca))

            snow_arr = np.asarray(snow_overlay, dtype=np.float32)
            sa = snow_arr[..., 3:4] / 255.0
            frame = frame * (1.0 - sa) + snow_arr[..., :3] * sa

            # Subtle vignette to frame the portrait composition
            vig = 1.0 - 0.18 * (((xx - w * 0.5) / (w * 0.65)) ** 2 + ((yy - h * 0.5) / (h * 0.65)) ** 2)
            frame *= np.clip(vig, 0.72, 1.0)[..., None]

            rgb_u8 = np.clip(frame, 0.0, 255.0).astype(np.uint8)
            proc.stdin.write(rgb_u8.tobytes())
    finally:
        proc.stdin.close()
        audio_thread.join(timeout=10.0)

    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr_out}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms


def main() -> int:
    spec = SceneSpec()
    out_path = Path(__file__).resolve().parent / "out.mp4"
    render_ms = render_scene(spec, out_path)
    print(f"RENDER_MS={render_ms:.1f}")
    print(f"OUT_MP4={out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
