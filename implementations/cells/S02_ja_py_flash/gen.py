#!/usr/bin/env python3
"""Procedural dusk snow & streetlamp fox animation generator."""

import math
import os
import subprocess
import sys
import time
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH = 540
HEIGHT = 960
FPS = 24
DURATION = 4.0
NUM_FRAMES = int(FPS * DURATION)  # 96
SAMPLE_RATE = 48000
LIGHT_ON_TIME = 2.5


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c1, c2, t: float):
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def snow_surface_y(x: np.ndarray | float) -> np.ndarray | float:
    """Gentle snowy slope descending subtly from left to right, flattening under the lamp."""
    nx = x / WIDTH
    return 690.0 + 52.0 * nx + 16.0 * np.sin(nx * math.pi * 1.4 - 0.3)


def build_background_assets():
    """Precompute static dusk sky, distant ridge trees, and base snowy slope."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    ny = yy / HEIGHT
    nx = xx / WIDTH

    # Sky gradient: deep indigo -> twilight blue -> muted rose-violet horizon
    sky = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    c_top = np.array([17.0, 22.0, 48.0], dtype=np.float32)
    c_mid = np.array([42.0, 56.0, 96.0], dtype=np.float32)
    c_hor = np.array([124.0, 92.0, 114.0], dtype=np.float32)

    t1 = np.clip(ny / 0.45, 0.0, 1.0)[..., None]
    t2 = np.clip((ny - 0.45) / 0.32, 0.0, 1.0)[..., None]
    sky = c_top * (1.0 - t1) + c_mid * t1
    sky = np.where(ny[..., None] > 0.45, c_mid * (1.0 - t2) + c_hor * t2, sky)

    # Subtle horizon warm-violet band on left-center dusk sky
    horizon_glow = np.exp(-((ny - 0.68) ** 2) / 0.012) * np.exp(-((nx - 0.25) ** 2) / 0.35)
    sky += horizon_glow[..., None] * np.array([48.0, 24.0, 28.0], dtype=np.float32)

    # Subtle stars in upper sky
    rng = np.random.default_rng(42)
    star_coords = []
    for _ in range(42):
        sx = int(rng.integers(12, WIDTH - 12))
        sy = int(rng.integers(15, int(HEIGHT * 0.42)))
        sb = float(rng.uniform(0.35, 0.95))
        phase = float(rng.uniform(0.0, math.tau))
        star_coords.append((sx, sy, sb, phase))

    # Distant mountain/forest ridge silhouettes
    ridge1_y = 635.0 + 28.0 * np.sin(nx * 3.1 + 0.4) + 12.0 * np.cos(nx * 7.5)
    ridge2_y = 665.0 + 22.0 * np.sin(nx * 2.4 + 1.9) + 9.0 * np.sin(nx * 9.0)

    sky_img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(sky_img, "RGBA")

    # Far ridge
    pts1 = [(int(x), int(ridge1_y[0, x])) for x in range(0, WIDTH, 4)] + [(WIDTH, HEIGHT), (0, HEIGHT)]
    draw.polygon(pts1, fill=(31, 41, 68, 255))

    # Mid ridge with soft pine silhouettes
    pts2 = [(int(x), int(ridge2_y[0, x])) for x in range(0, WIDTH, 4)] + [(WIDTH, HEIGHT), (0, HEIGHT)]
    draw.polygon(pts2, fill=(24, 33, 56, 255))

    # Pine tree silhouettes along ridge2
    tree_rng = np.random.default_rng(108)
    for tx in range(8, WIDTH, 14):
        if 315 <= tx <= 395:
            # Leave cleaner negative space around the streetlamp
            if tree_rng.random() < 0.75:
                continue
        ty_base = float(ridge2_y[0, min(WIDTH - 1, tx)]) + 4.0
        th = float(tree_rng.uniform(22.0, 46.0))
        tw = th * 0.36
        tree_poly = [
            (tx, ty_base - th),
            (tx - tw, ty_base),
            (tx + tw, ty_base),
        ]
        draw.polygon(tree_poly, fill=(20, 28, 48, 240))

    # Soft valley mist above the foreground snow slope
    mist = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    mist_draw = ImageDraw.Draw(mist)
    for i in range(6):
        y_m = 640 + i * 10
        mist_draw.ellipse((-80, y_m, WIDTH + 80, y_m + 60), fill=(118, 128, 162, 14))
    mist = mist.filter(ImageFilter.GaussianBlur(14))
    sky_img = Image.alpha_composite(sky_img.convert("RGBA"), mist)

    # Foreground snow slope base (cool twilight tones)
    slope_y = snow_surface_y(xx)
    snow_mask = (yy >= slope_y).astype(np.float32)
    depth_into_snow = np.clip((yy - slope_y) / (HEIGHT - slope_y + 1e-5), 0.0, 1.0)

    c_snow_crest = np.array([186.0, 202.0, 228.0], dtype=np.float32)
    c_snow_mid = np.array([138.0, 158.0, 194.0], dtype=np.float32)
    c_snow_deep = np.array([86.0, 105.0, 144.0], dtype=np.float32)

    snow_col = np.where(
        depth_into_snow[..., None] < 0.25,
        c_snow_crest * (1.0 - depth_into_snow[..., None] / 0.25) + c_snow_mid * (depth_into_snow[..., None] / 0.25),
        c_snow_mid * (1.0 - (depth_into_snow[..., None] - 0.25) / 0.75) + c_snow_deep * ((depth_into_snow[..., None] - 0.25) / 0.75),
    )

    # Subtle snow sparkle/texture variation
    grain = np.sin(xx * 0.09 + yy * 0.05) * 3.0 + np.cos(xx * 0.21 - yy * 0.13) * 2.0
    snow_col = np.clip(snow_col + grain[..., None], 0, 255)

    base_arr = np.array(sky_img.convert("RGB"), dtype=np.float32)
    # Soft anti-aliased edge at slope_y
    aa_mask = np.clip((yy - slope_y + 1.0) * 0.65, 0.0, 1.0)[..., None]
    base_arr = base_arr * (1.0 - aa_mask) + snow_col * aa_mask

    return base_arr, yy, xx, slope_y, star_coords


def init_snowflakes():
    """Create 3 depth layers of snowflakes for smooth parallax."""
    rng = np.random.default_rng(2026)
    flakes = []
    layer_specs = [
        # (count, radius_min, radius_max, speed_y, wind_x, alpha_base)
        (95, 0.8, 1.5, 34.0, -10.0, 115),
        (75, 1.5, 2.6, 56.0, -18.0, 165),
        (32, 2.6, 4.2, 82.0, -26.0, 195),
    ]
    for layer_idx, (count, r_min, r_max, sy, wx, ab) in enumerate(layer_specs):
        for _ in range(count):
            flakes.append({
                "x0": float(rng.uniform(0.0, WIDTH)),
                "y0": float(rng.uniform(0.0, HEIGHT)),
                "r": float(rng.uniform(r_min, r_max)),
                "vy": sy * float(rng.uniform(0.85, 1.18)),
                "vx": wx * float(rng.uniform(0.75, 1.25)),
                "sway_amp": float(rng.uniform(4.0, 14.0)),
                "sway_freq": float(rng.uniform(1.1, 2.4)),
                "phase": float(rng.uniform(0.0, math.tau)),
                "alpha": ab,
                "layer": layer_idx,
            })
    return flakes


def draw_streetlamp(draw: ImageDraw.ImageDraw, lamp_x: float, lamp_ground_y: float, light_level: float):
    """Draw wrought-iron streetlamp at (lamp_x, lamp_ground_y) with optional warm lantern glow."""
    post_h = 265.0
    lantern_cy = lamp_ground_y - post_h

    dark_iron = (22, 26, 40, 255)
    rim_cool = (78, 96, 132, 180)
    rim_warm = (210, 145, 75, int(200 * light_level))

    # Base plinth
    draw.rectangle((lamp_x - 11, lamp_ground_y - 12, lamp_x + 11, lamp_ground_y + 2), fill=dark_iron)
    draw.polygon(
        [
            (lamp_x - 8, lamp_ground_y - 12),
            (lamp_x + 8, lamp_ground_y - 12),
            (lamp_x + 5, lamp_ground_y - 44),
            (lamp_x - 5, lamp_ground_y - 44),
        ],
        fill=dark_iron,
    )
    # Tapered vertical shaft
    draw.polygon(
        [
            (lamp_x - 4.5, lamp_ground_y - 44),
            (lamp_x + 4.5, lamp_ground_y - 44),
            (lamp_x + 3.0, lantern_cy + 26),
            (lamp_x - 3.0, lantern_cy + 26),
        ],
        fill=dark_iron,
    )
    # Decorative collars
    for cy_off, rw in [(44, 7), (165, 5.5), (post_h - 28, 7)]:
        cy = lamp_ground_y - cy_off
        draw.rounded_rectangle((lamp_x - rw, cy - 3, lamp_x + rw, cy + 3), radius=2, fill=dark_iron)

    # Subtle edge highlights on pole
    draw.line([(lamp_x - 3.5, lamp_ground_y - 44), (lamp_x - 2.5, lantern_cy + 26)], fill=rim_cool, width=1)
    if light_level > 0.01:
        draw.line([(lamp_x, lantern_cy + 24), (lamp_x, lamp_ground_y - 30)], fill=rim_warm, width=1)

    # Crossbar / scrollwork under lantern
    draw.line([(lamp_x - 11, lantern_cy + 26), (lamp_x + 11, lantern_cy + 26)], fill=dark_iron, width=3)

    # Lantern housing (trapezoid glass chamber)
    top_y = lantern_cy - 14
    bot_y = lantern_cy + 22
    glass_poly = [
        (lamp_x - 14, top_y),
        (lamp_x + 14, top_y),
        (lamp_x + 9, bot_y),
        (lamp_x - 9, bot_y),
    ]
    if light_level <= 0.01:
        glass_fill = (38, 46, 70, 210)
    else:
        glass_fill = (
            int(lerp(38, 255, light_level)),
            int(lerp(46, 214, light_level)),
            int(lerp(70, 128, light_level)),
            245,
        )
    draw.polygon(glass_poly, fill=glass_fill)

    # Bright filament core when lit
    if light_level > 0.02:
        core_r = 4.0 + 3.5 * light_level
        draw.ellipse(
            (lamp_x - core_r, lantern_cy + 2 - core_r, lamp_x + core_r, lantern_cy + 2 + core_r),
            fill=(255, 248, 215, int(255 * light_level)),
        )

    # Lantern frame bars & cap
    draw.polygon(glass_poly, outline=dark_iron, width=2)
    draw.line([(lamp_x - 4, top_y), (lamp_x - 3, bot_y)], fill=dark_iron, width=2)
    draw.line([(lamp_x + 4, top_y), (lamp_x + 3, bot_y)], fill=dark_iron, width=2)

    # Peaked roof & finial
    draw.polygon(
        [
            (lamp_x - 18, top_y + 1),
            (lamp_x + 18, top_y + 1),
            (lamp_x + 5, top_y - 11),
            (lamp_x - 5, top_y - 11),
        ],
        fill=dark_iron,
    )
    draw.polygon(
        [(lamp_x - 4, top_y - 11), (lamp_x + 4, top_y - 11), (lamp_x, top_y - 21)],
        fill=dark_iron,
    )
    # Little snow cap on top of lantern roof
    draw.polygon(
        [
            (lamp_x - 16, top_y - 1),
            (lamp_x - 4, top_y - 11),
            (lamp_x + 4, top_y - 11),
            (lamp_x + 16, top_y - 1),
            (lamp_x + 7, top_y - 4),
            (lamp_x - 7, top_y - 4),
        ],
        fill=(210, 224, 245, 230),
    )


def draw_fox(
    draw: ImageDraw.ImageDraw,
    fox_x: float,
    ground_y: float,
    walk_phase: float,
    walk_blend: float,
    head_pitch_deg: float,
    breath: float,
    tail_sway: float,
    light_level: float,
):
    """Draw an articulated small fox facing right at (fox_x, ground_y)."""
    # Fur colors shift from cool twilight silhouette to warm illuminated russet
    fur_main = lerp_rgb((92, 56, 62), (222, 112, 46), light_level)
    fur_dark = lerp_rgb((58, 38, 52), (168, 72, 28), light_level)
    fur_belly = lerp_rgb((152, 158, 182), (248, 232, 206), light_level)
    fur_rim = lerp_rgb((128, 144, 178), (255, 208, 134), light_level)
    paw_dark = lerp_rgb((26, 26, 40), (42, 32, 36), light_level)

    bob = math.sin(walk_phase * 2.0) * 2.2 * walk_blend + breath * 0.9 * (1.0 - walk_blend)
    body_cx = fox_x
    body_cy = ground_y - 21.0 + bob

    # Ground contact shadow under fox
    shadow_col = (44, 58, 92, int(85 + 35 * light_level))
    draw.ellipse((fox_x - 24, ground_y - 3, fox_x + 22, ground_y + 5), fill=shadow_col)

    # Helper to draw an articulated leg
    def draw_leg(hip_x, hip_y, phase_offset, is_far: bool):
        ang = math.sin(walk_phase + phase_offset) * 0.42 * walk_blend
        lift = max(0.0, -math.cos(walk_phase + phase_offset)) * 4.5 * walk_blend
        upper_len = 11.0
        lower_len = 10.5
        knee_x = hip_x + math.sin(ang) * upper_len
        knee_y = hip_y + math.cos(ang) * upper_len
        foot_x = knee_x + math.sin(ang * 0.55) * lower_len
        foot_y = min(ground_y + 1.5, knee_y + math.cos(ang * 0.55) * lower_len - lift)
        leg_col = fur_dark if is_far else fur_main
        draw.line([(hip_x, hip_y), (knee_x, knee_y)], fill=leg_col, width=5)
        draw.line([(knee_x, knee_y), (foot_x, foot_y)], fill=paw_dark, width=4)
        draw.ellipse((foot_x - 2.5, foot_y - 2.0, foot_x + 3.5, foot_y + 2.0), fill=paw_dark)

    # Far-side legs (behind torso)
    draw_leg(body_cx - 12, body_cy + 5, math.pi, True)
    draw_leg(body_cx + 11, body_cy + 5, 0.0, True)

    # Bushy curved tail (behind/left of torso)
    tail_wave = math.sin(tail_sway) * (4.0 + 3.0 * walk_blend)
    tail_base = (body_cx - 16, body_cy + 1)
    tail_mid = (body_cx - 33, body_cy - 5 + tail_wave * 0.6)
    tail_tip = (body_cx - 46, body_cy - 14 + tail_wave)
    draw.polygon(
        [
            (tail_base[0], tail_base[1] - 3),
            (tail_mid[0], tail_mid[1] - 8),
            (tail_tip[0], tail_tip[1] - 3),
            (tail_tip[0] - 3, tail_tip[1] + 4),
            (tail_mid[0] + 2, tail_mid[1] + 8),
            (tail_base[0], tail_base[1] + 5),
        ],
        fill=fur_main,
    )
    # White tail tip
    draw.polygon(
        [
            (tail_tip[0] + 7, tail_tip[1] - 4),
            (tail_tip[0] - 4, tail_tip[1] - 1),
            (tail_tip[0] - 6, tail_tip[1] + 4),
            (tail_tip[0] + 6, tail_tip[1] + 5),
        ],
        fill=fur_belly,
    )

    # Torso (sleek horizontal oval + chest ruff)
    draw.ellipse((body_cx - 18, body_cy - 9, body_cx + 18, body_cy + 10), fill=fur_main)
    # Top rim highlight on back
    draw.arc((body_cx - 17, body_cy - 9, body_cx + 17, body_cy + 8), start=195, end=345, fill=fur_rim, width=2)
    # White chest bib
    draw.polygon(
        [
            (body_cx + 8, body_cy - 4),
            (body_cx + 18, body_cy - 2),
            (body_cx + 16, body_cy + 10),
            (body_cx + 5, body_cy + 9),
        ],
        fill=fur_belly,
    )

    # Near-side legs
    draw_leg(body_cx - 10, body_cy + 6, 0.25, False)
    draw_leg(body_cx + 12, body_cy + 6, math.pi + 0.25, False)

    # Neck & articulated head rotating upward when looking at streetlamp
    neck_x = body_cx + 15
    neck_y = body_cy - 6
    rad = math.radians(-head_pitch_deg)  # negative y is up, positive pitch tilts snout up

    def rot_pt(lx: float, ly: float):
        rx = lx * math.cos(rad) - ly * math.sin(rad)
        ry = lx * math.sin(rad) + ly * math.cos(rad)
        return (neck_x + rx, neck_y + ry)

    # Neck bridge
    draw.ellipse((neck_x - 7, neck_y - 9, neck_x + 8, neck_y + 7), fill=fur_main)

    # Back ear (slightly darker)
    back_ear = [rot_pt(-1, -13), rot_pt(-8, -26), rot_pt(5, -17)]
    draw.polygon(back_ear, fill=fur_dark)

    # Head cranium + snout
    head_poly = [
        rot_pt(-9, -6),
        rot_pt(-4, -15),
        rot_pt(7, -14),
        rot_pt(21, -5),  # snout bridge
        rot_pt(23, -2),  # nose tip
        rot_pt(19, 1),   # jaw
        rot_pt(6, 3),    # cheek
        rot_pt(-7, 2),
    ]
    draw.polygon(head_poly, fill=fur_main)

    # White cheek/chin fur
    cheek_poly = [
        rot_pt(2, -3),
        rot_pt(12, -2),
        rot_pt(21, -1),
        rot_pt(18, 2),
        rot_pt(5, 4),
        rot_pt(-2, 1),
    ]
    draw.polygon(cheek_poly, fill=fur_belly)

    # Warm/cool rim light along brow and snout
    brow_p1 = rot_pt(-3, -14)
    brow_p2 = rot_pt(7, -13)
    brow_p3 = rot_pt(19, -5)
    draw.line([brow_p1, brow_p2, brow_p3], fill=fur_rim, width=2)

    # Front ear with pale inner tuft
    front_ear = [rot_pt(-6, -11), rot_pt(-11, -27), rot_pt(2, -16)]
    draw.polygon(front_ear, fill=fur_main)
    front_ear_inner = [rot_pt(-5, -13), rot_pt(-9, -23), rot_pt(0, -16)]
    draw.polygon(front_ear_inner, fill=fur_belly)

    # Nose tip
    nx_p, ny_p = rot_pt(22.5, -2.5)
    draw.ellipse((nx_p - 2.0, ny_p - 1.8, nx_p + 2.0, ny_p + 1.8), fill=paw_dark)

    # Eye + catchlight
    ex_p, ey_p = rot_pt(8.5, -7.2)
    draw.ellipse((ex_p - 1.9, ey_p - 1.9, ex_p + 1.9, ey_p + 1.9), fill=(18, 18, 26, 255))
    if light_level > 0.05:
        draw.ellipse((ex_p - 0.5, ey_p - 1.2, ex_p + 1.2, ey_p + 0.4), fill=(255, 240, 195, int(240 * light_level)))


def generate_audio(wav_path: str):
    """Synthesize non-clipping stereo 48kHz procedural winter dusk + lantern chime audio."""
    n_samples = int(SAMPLE_RATE * DURATION)
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(777)

    # 1. Soft winter wind ambience (low-passed stereo noise with slow gentle swell)
    noise_l = rng.normal(0.0, 1.0, n_samples)
    noise_r = rng.normal(0.0, 1.0, n_samples)

    # Simple 2-stage moving average / one-pole lowpass for warm soft air
    def lowpass(sig, alpha):
        out = np.empty_like(sig)
        acc = 0.0
        for i in range(sig.shape[0]):
            acc += alpha * (sig[i] - acc)
            out[i] = acc
        return out

    wind_l = lowpass(lowpass(noise_l, 0.035), 0.025)
    wind_r = lowpass(lowpass(noise_r, 0.035), 0.025)
    wind_env = 0.065 + 0.025 * np.sin(2.0 * math.pi * 0.22 * t + 0.4)
    wind_l *= wind_env * 2.2
    wind_r *= wind_env * (2.2 * (0.92 + 0.16 * np.sin(2.0 * math.pi * 0.15 * t)))

    # 2. Gentle ambient dusk pad (quiet cool D minor 9 / Fmaj7 feel before 2.5s)
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    dusk_notes = [(146.83, 0.035, -0.2), (220.00, 0.026, 0.2), (261.63, 0.018, -0.15)]
    for freq, amp, pan in dusk_notes:
        sig = amp * np.sin(2.0 * math.pi * freq * t + 0.3) * (0.7 + 0.3 * np.sin(2.0 * math.pi * 0.35 * t))
        pad_l += sig * (0.5 - 0.35 * pan)
        pad_r += sig * (0.5 + 0.35 * pan)

    # 3. Soft snow footsteps while fox walks (t = 0.15s .. 2.00s)
    steps_l = np.zeros(n_samples, dtype=np.float64)
    steps_r = np.zeros(n_samples, dtype=np.float64)
    step_times = [0.18, 0.44, 0.70, 0.96, 1.22, 1.48, 1.74, 1.96]
    for st in step_times:
        idx0 = int(st * SAMPLE_RATE)
        dur_s = int(0.085 * SAMPLE_RATE)
        if idx0 + dur_s >= n_samples:
            continue
        lt = np.linspace(0.0, 1.0, dur_s)
        crunch_env = np.exp(-lt * 11.0) * (1.0 - np.exp(-lt * 60.0))
        crunch_noise = lowpass(rng.normal(0.0, 1.0, dur_s), 0.18) - lowpass(rng.normal(0.0, 1.0, dur_s), 0.04)
        crunch = crunch_noise * crunch_env * 0.28
        # Pan follows fox from left (-0.6) toward center-right (+0.12)
        pan = lerp(-0.6, 0.12, min(1.0, st / 2.0))
        steps_l[idx0 : idx0 + dur_s] += crunch * (0.5 - 0.4 * pan)
        steps_r[idx0 : idx0 + dur_s] += crunch * (0.5 + 0.4 * pan)

    # 4. Warm streetlamp ignition & glowing harmonic swell at t = 2.50s
    lamp_l = np.zeros(n_samples, dtype=np.float64)
    lamp_r = np.zeros(n_samples, dtype=np.float64)
    idx_on = int(LIGHT_ON_TIME * SAMPLE_RATE)
    tail_len = n_samples - idx_on
    lt = np.arange(tail_len, dtype=np.float64) / SAMPLE_RATE

    # Subtle gentle switch click / warm filament bloom
    click_env = np.exp(-lt * 55.0)
    click = np.sin(2.0 * math.pi * 420.0 * lt) * click_env * 0.045

    # Warm blooming chord (Fmaj9: F3, C4, E4, G4, A4) panned subtly right toward the lamp
    warm_freqs = [
        (174.61, 0.11, 0.0),
        (261.63, 0.085, 0.15),
        (329.63, 0.070, 0.25),
        (392.00, 0.055, 0.10),
        (440.00, 0.045, 0.30),
        (523.25, 0.030, 0.20),
    ]
    bloom_env = (1.0 - np.exp(-lt * 5.5)) * np.exp(-lt * 0.55)
    for freq, amp, pan in warm_freqs:
        tone = (np.sin(2.0 * math.pi * freq * lt) + 0.18 * np.sin(2.0 * math.pi * freq * 2.0 * lt)) * amp * bloom_env
        lamp_l[idx_on:] += tone * (0.5 - 0.3 * pan)
        lamp_r[idx_on:] += tone * (0.5 + 0.3 * pan)

    lamp_l[idx_on:] += click * 0.42
    lamp_r[idx_on:] += click * 0.58

    mix_l = wind_l + pad_l + steps_l + lamp_l
    mix_r = wind_r + pad_r + steps_r + lamp_r

    # Smooth fade-in (30ms) & fade-out (120ms)
    fade_in = int(0.03 * SAMPLE_RATE)
    fade_out = int(0.12 * SAMPLE_RATE)
    mix_l[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    mix_r[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    mix_l[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    mix_r[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    # Peak safety limit (< 0.80 full scale, zero clipping)
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-9)
    if peak > 0.78:
        scale = 0.78 / peak
        mix_l *= scale
        mix_r *= scale

    pcm_l = np.clip(np.round(mix_l * 32767.0), -32767, 32767).astype(np.int16)
    pcm_r = np.clip(np.round(mix_r * 32767.0), -32767, 32767).astype(np.int16)
    interleaved = np.empty(n_samples * 2, dtype=np.int16)
    interleaved[0::2] = pcm_l
    interleaved[1::2] = pcm_r

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(interleaved.tobytes())


def main():
    t0 = time.perf_counter()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_mp4 = os.path.join(out_dir, "out.mp4")
    tmp_wav = os.path.join(out_dir, "_tmp_audio.wav")

    base_arr, yy, xx, slope_y, star_coords = build_background_assets()
    flakes = init_snowflakes()
    generate_audio(tmp_wav)

    lamp_x = 358.0
    lamp_ground_y = float(snow_surface_y(lamp_x))
    lantern_x = lamp_x
    lantern_y = lamp_ground_y - 265.0 + 2.0

    # Precompute light cone & snow pool geometry masks for fast per-frame compositing
    dx_cone = xx - lantern_x
    dy_cone = yy - lantern_y
    in_cone_y = np.clip(dy_cone / 330.0, 0.0, 1.0)
    cone_half_w = 18.0 + 185.0 * in_cone_y
    cone_radial = np.exp(-((dx_cone / cone_half_w) ** 2) * 1.45)
    cone_vert = np.where(dy_cone >= -10.0, np.exp(-np.maximum(0.0, dy_cone) / 290.0), 0.0)
    halo = np.exp(-((dx_cone ** 2 + dy_cone ** 2) / (58.0 ** 2)))
    cone_mask = np.clip(cone_radial * cone_vert * 0.42 + halo * 0.72, 0.0, 1.0)

    # Snow ground warm pool illumination mask (strictly on the snow surface)
    snow_mask = np.clip((yy - slope_y + 1.0) * 0.7, 0.0, 1.0)
    pool_dx = (xx - (lamp_x - 14.0)) / 138.0
    pool_dy = (yy - (lamp_ground_y + 8.0)) / 54.0
    snow_pool_mask = np.exp(-(pool_dx ** 2 + pool_dy ** 2) * 1.25) * snow_mask

    # Fox walk waypoints & paw prints
    fox_start_x = -46.0
    fox_stop_x = 304.0
    paw_prints = []
    for px in range(28, int(fox_stop_x) - 8, 30):
        paw_prints.append((px, float(snow_surface_y(px)) + 2.0))

    cmd = [
        "ffmpeg",
        "-y",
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
        "-i",
        tmp_wav,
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
        "-ac",
        "2",
        "-ar",
        str(SAMPLE_RATE),
        "-shortest",
        "-movflags",
        "+faststart",
        out_mp4,
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for frame_idx in range(NUM_FRAMES):
            t = frame_idx / FPS

            # Streetlamp ignition curve at 2.5s (smooth warm glow over ~0.25s + tiny filament breathe)
            light_level = smoothstep(LIGHT_ON_TIME, LIGHT_ON_TIME + 0.25, t)
            if light_level > 0.0:
                light_level = min(1.0, light_level * (0.98 + 0.02 * math.sin(t * 7.5)))

            # Composite base scene + warm light pool on snow
            frame_rgb = base_arr.copy()
            if light_level > 0.001:
                warm_snow = np.array([255.0, 206.0, 126.0], dtype=np.float32)
                pool_strength = (snow_pool_mask * 0.62 * light_level)[..., None]
                frame_rgb = frame_rgb * (1.0 - pool_strength * 0.35) + warm_snow * pool_strength

            img = Image.fromarray(np.clip(frame_rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
            draw = ImageDraw.Draw(img, "RGBA")

            # Twinkling stars in upper sky
            for sx, sy, sb, ph in star_coords:
                tw = 0.6 + 0.4 * math.sin(t * 2.2 + ph)
                a = int(145 * sb * tw)
                draw.point((sx, sy), fill=(225, 232, 255, a))

            # Fox movement & pose timeline:
            # 0.0s .. 2.0s: walks from left to stop point under lamp
            # 2.0s .. 2.45s: settles & tilts head upward toward the streetlamp
            # 2.5s .. 4.0s: bathed in warm light, gazing up peacefully
            walk_progress = smoothstep(0.0, 2.05, t)
            fox_x = lerp(fox_start_x, fox_stop_x, walk_progress)
            fox_ground_y = float(snow_surface_y(fox_x))

            # Slow down walk blend cleanly near arrival
            walk_blend = 1.0 - smoothstep(1.75, 2.08, t)
            walk_phase = t * 8.4
            head_pitch_deg = lerp(0.0, 29.0, smoothstep(1.92, 2.42, t))
            breath = math.sin(t * 2.8)
            tail_sway = t * 2.6

            # Draw subtle paw prints already stepped on by the fox
            for px, py in paw_prints:
                if px < fox_x - 14:
                    p_light = light_level * math.exp(-((px - (lamp_x - 14)) / 135.0) ** 2)
                    p_col = lerp_rgb((105, 122, 158), (185, 138, 86), p_light)
                    draw.ellipse((px - 3, py - 1, px + 3, py + 2), fill=(*p_col, 135))

            # Draw streetlamp post (behind volumetric beam, in front of ridge)
            draw_streetlamp(draw, lamp_x, lamp_ground_y, light_level)

            # Draw fox
            fox_light = light_level * smoothstep(180.0, 265.0, fox_x)
            draw_fox(draw, fox_x, fox_ground_y, walk_phase, walk_blend, head_pitch_deg, breath, tail_sway, fox_light)

            # Volumetric warm light cone overlay (additive-like screen blend)
            if light_level > 0.001:
                arr = np.array(img.convert("RGB"), dtype=np.float32)
                beam_col = np.array([255.0, 198.0, 108.0], dtype=np.float32)
                arr += (cone_mask * light_level * 0.48)[..., None] * beam_col
                img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
                draw = ImageDraw.Draw(img, "RGBA")

            # Draw falling snow layers; flakes inside the warm beam glow golden
            for fl in flakes:
                fx = (fl["x0"] + fl["vx"] * t + math.sin(t * fl["sway_freq"] + fl["phase"]) * fl["sway_amp"]) % WIDTH
                fy = (fl["y0"] + fl["vy"] * t) % HEIGHT

                # Check if flake lies within the streetlamp light cone
                warm_t = 0.0
                if light_level > 0.01 and fy > lantern_y - 40.0 and fy < lamp_ground_y + 20.0:
                    f_dy = max(0.0, fy - lantern_y)
                    f_hw = 22.0 + 185.0 * min(1.0, f_dy / 330.0)
                    f_dist = abs(fx - lantern_x) / f_hw
                    if f_dist < 1.3:
                        warm_t = light_level * math.exp(-(f_dist ** 2) * 1.6) * math.exp(-f_dy / 320.0)

                col = lerp_rgb((224, 234, 252), (255, 232, 168), warm_t)
                alpha = min(255, int(fl["alpha"] * (1.0 + 0.35 * warm_t)))
                r = fl["r"]
                draw.ellipse((fx - r, fy - r, fx + r, fy + r), fill=(*col, alpha))

            # Subtle cinematic vignette
            rgb_bytes = img.convert("RGB").tobytes()
            proc.stdin.write(rgb_bytes)

        proc.stdin.close()
        stderr_bytes = proc.stderr.read()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_bytes.decode('utf-8', errors='replace')}")
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    print(f"RENDER_MS={elapsed_ms}")
    print(f"OUTPUT_MP4={out_mp4}")


if __name__ == "__main__":
    main()
