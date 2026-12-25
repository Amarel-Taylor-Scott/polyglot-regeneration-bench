# polyglot-regeneration-bench

A clean-room, reproducible benchmark studying how **human prompt language**, **target programming language**, and **model family** independently steer code-generated visual media when every stylistic hint is removed, paired with a **two-family blind visual judging harness**.

All analysis code uses the **Python 3.10+ standard library only** and is governed by an externalized configuration grid (`config/bench_grid.json`) with zero hardcoded magic literals in operational modules.

![Master Stochastic Sweep](assets/MASTER_STOCHASTIC_SWEEP_COMPARISON.png)

## Key Findings (Measured 2026-12-25)

1. **Programming language shifts visual output 4.16x more than switching model families** (`mean 24.81` vs `5.97` overall divergence; `72.13` vs `8.61` mean RGB chroma shift, `8.38x`). Holding prompt text (`en`) and model (`flash`) fixed, C++17 (`gen.cpp`) produced a bright pastel periwinkle daylight palette (`mean luma 147.59`), Node.js SVG (`gen.js`) produced a deep nocturnal landscape (`mean luma 41.03`), and Python (`gen.py`) landed in mid-dusk (`mean luma 72.56`).
2. **Human language alone shifts color palette 2.01x more than switching model families** (`mean chroma diff 17.31` vs `8.61`; `mean divergence 8.12` vs `5.97`, `1.36x`) while holding both model (`flash`) and programming language (`python`) constant. With zero stylistic or composition hints in the brief, the Simplified Chinese (`zh-CN`) generator spontaneously added a crescent moon balancing the streetlamp.
3. **Human-language routing beats heavier English models under blind visual judging.** Across two independent vision-judge families (`Gemini Carbon High` and `Gemini Helium High`) scoring anonymized `CAND-A` through `CAND-I` contact sheets, `#1` **German `flash`** (`90.5/100`) and `#2` **Simplified Chinese `flash`** (`84.0/100`) beat English `Gemini Helium (Medium)` (`77.5/100`), English `Gemini Carbon (Medium)` (`71.0/100`), and English `flash` (`65.5/100`).
4. **40.0-point Best-of-N spread within an identical model and runtime budget.** Within the five `flash + python` cells differing only by prompt language (`de, zh-CN, es, en, ja`), blind visual quality spanned `40.0` points from `#1` German (`90.5`) to `#9` Japanese (`50.5`, which suffered a horizontal sky-gradient seam artifact and severe left-edge clipping).
5. **Automated pixel metrics fail to predict perceptual quality (`Spearman = 0.167`).** The deterministic pixel heuristic (`contrast_std`, `temporal_motion_delta`, `audio_rms`, `audio_peak`) ranked `#9` Japanese (`49.07`, broken sky seam) higher than `#1` German (`42.58`, highest blind visual craft). Meanwhile, the two frontier judge families themselves showed moderate rank agreement (`Inter-Judge Spearman = 0.400`), with up to `33`-point single-candidate gaps (`CAND-I`: Carbon `42` vs Helium `75`) on subject legibility vs landscape craft tradeoffs.

## Experimental Design

Each of the 9 cells ran in a **completely blind, zero-shared-context session** from one neutral functional brief with **zero palette, mood, composition, or style hints**:

- **Format:** vertical `540x960` at `24 fps`, `4.0 s` (`96` frames), H.264 video (`yuv420p`) + stereo AAC audio.
- **Scene events:** twilight snow hill, an unlit streetlamp right of center, a fox entering from the left, walking uphill, pausing near the lamp, looking up, and the lamp turning on around `t = 2.5 s` to light the snow and fox.
- **Isolation structure (`9` cells, `36` unordered pairs, `100.0%` compile-and-render pass rate):**
  - **Baseline (`1` cell):** `S01_en_py_flash` (`en`, `python`, `flash`).
  - **Pure Human Language (`4` variants + baseline = `5` cells, `10` isolated pairs):** `en`, `ja`, `es`, `zh-CN`, `de` holding `python` + `flash` fixed.
  - **Pure Programming Language (`2` variants + baseline = `3` cells, `3` isolated pairs):** `python`, `cpp17`, `nodejs_svg` holding `en` + `flash` fixed.
  - **Pure Model Family (`2` variants + baseline = `3` cells, `3` isolated pairs):** `flash`, `Gemini Carbon (Medium)`, `Gemini Helium (Medium)` holding `en` + `python` fixed.
  - **Multi-Axis (`20` remaining pairs):** pairs differing along two or more factors simultaneously.

All 9 sanitized generator scripts are archived verbatim (with only machine-specific output paths replaced by script-relative paths and one comment em dash removed) under `implementations/cells/<CELL_ID>/`.

## Factor-Isolated Divergence Table

Recomputed directly from `results/stochastic_sweep_receipt.json` via `polyglot-bench factor-table` using the weighted five-signal metric (`0.20` luma delta + `0.25` RGB chroma delta + `0.20` histogram entropy delta + `0.20` temporal motion delta + `0.15` 32-bin luma histogram L1, scaled `0-100`):

| Isolated Axis | Pairs | Mean Div | Min Div | Max Div | Mean Chroma Diff | Mean Hist L1 | Mean Motion Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Programming Language** (`python`, `cpp17`, `nodejs_svg`) | 3 | **24.81** | 14.82 | 35.33 | **72.13** | 1.2923 | 0.97 |
| **Pure Human Language** (`en`, `ja`, `es`, `zh-CN`, `de`) | 10 | **8.12** | 3.87 | 14.79 | **17.31** | 0.5151 | 0.49 |
| **Pure Model Family** (`flash`, `Carbon`, `Helium`) | 3 | **5.97** | 5.02 | 7.71 | **8.61** | 0.4511 | 0.97 |
| Multi-Axis (`2+` factors differ) | 20 | 14.79 | 4.13 | 31.60 | 38.86 | 0.7638 | 1.57 |

Ordering: **Programming Language (`24.81`) > Human Language (`8.12`, `2.01x` model chroma shift) > Model Family (`5.97`)**.

## Two-Family Blind Visual Judging Leaderboard

Four-frame contact sheets (`t = 0.5s, 1.5s, 2.7s, 3.6s`) were deterministically shuffled (`seed = 20261225`) into anonymized cards `CAND-A` through `CAND-I` (`assets/blind_cards/` and `assets/BLIND_BOARD_ALL.png`) with zero cell, language, or model metadata visible. Two distinct frontier vision-judge families scored every candidate independently on `visual_craft`, `fox_legibility`, `lamp_reveal_impact`, `composition_atmosphere`, and `overall` (`0-100`).

| Rank | Blind Code | Cell ID | Model | Human Lang | Prog Lang | Carbon | Helium | Blind Mean | Gap | Automated Pixel Score | Notable Visual Observation |
| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `CAND-C` | `S05_de_py_flash` | `flash` | `de` | `python` | 92 | 89 | **90.5** | 3 | 42.58 | Silky snow bokeh, crisp lantern mullions, rich dusk-to-amber lighting arc |
| 2 | `CAND-A` | `S04_zh_py_flash` | `flash` | `zh-CN` | `python` | 88 | 80 | **84.0** | 8 | 48.71 | Unprompted crescent moon, clear fox framing at `t=0.5s`, warm golden pool |
| 3 | `CAND-E` | `S09_en_py_helium` | `Gemini Helium (Medium)` | `en` | `python` | 84 | 71 | **77.5** | 13 | 49.11 | Strong warm snow/flake lighting shift; tail clipped at `t=0.5s` |
| 4 | `CAND-F` | `S08_en_py_carbon` | `Gemini Carbon (Medium)` | `en` | `python` | 56 | 86 | **71.0** | 30 | 50.94 | Minimalist volumetric cone; tiny unlit fox triggers 30-pt inter-judge gap |
| 5 | `CAND-G` | `S03_es_py_flash` | `flash` | `es` | `python` | 75 | 66 | **70.5** | 9 | 47.30 | Full fox visibility across all frames; repetitive triangle treelines |
| 6 | `CAND-B` | `S01_en_py_flash` | `flash` | `en` | `python` | 72 | 59 | **65.5** | 13 | 49.04 | English baseline; warm swan-neck reveal but clipped and tiny fox at `t=0.5s` |
| 7 | `CAND-I` | `S07_en_node_flash` | `flash` | `en` | `nodejs_svg` | 42 | 75 | **58.5** | 33 | 39.03 | Richest night landscape craft, but tiny dark fox triggers 33-pt judge gap |
| 8 | `CAND-D` | `S06_en_cpp_flash` | `flash` | `en` | `cpp17` | 60 | 45 | **52.5** | 15 | 42.18 | Bright pastel periwinkle sky washes out the dusk-to-lamp lighting reveal |
| 9 | `CAND-H` | `S02_ja_py_flash` | `flash` | `ja` | `python` | 50 | 51 | **50.5** | 1 | 49.07 | Horizontal sky-gradient seam artifact across frames + severe left-edge clipping |

- **Inter-Judge Rank Correlation (`Gemini Carbon High` vs `Gemini Helium High`):** `Spearman = 0.400`
- **Blind Mean vs Automated Pixel Score Correlation:** `Spearman = 0.167`
- **Same-Budget Best-of-N Spread (`flash + python` across 5 human languages):** `40.0` points (`90.5` vs `50.5`; `+25.0` points over the `en` baseline `65.5`)

> **Methodology note on Automated Pixel Score (`objective_quality_conf`):** All 9 rendered MP4 files contain verified `h264` video (`540x960`, `96` frames) and stereo `aac` audio streams (recorded in `results/stochastic_sweep_receipt.json`). During the original automated scoring pass, the sweep harness checked a missing `has_video_stream` helper flag on raw `ffprobe` output, causing `playable=False` uniformly across all 9 cells (a constant `-30.0` point offset). Because Spearman rank correlation is strictly invariant to any constant additive shift, `Spearman = 0.167` reflects the exact ordering produced by the pixel and audio metrics (`contrast_std`, `temporal_motion_delta`, `audio_rms`, `audio_peak`).

## Quick Start and Reproduction

### 1. Install and Recompute Every Table From Raw JSON (Pure Python Stdlib)

```bash
pip install -e .

# Executive summary (cells, factor-isolated divergence, leaderboard, Spearman rho)
polyglot-bench summary

# Recompute all 36 pairwise divergences and the 4-row factor-isolated table
polyglot-bench factor-table

# Recompute unblinded leaderboard, Best-of-N spread, and Spearman correlations from raw judge JSONs
polyglot-bench unblind

# Full mathematical, asset, generator-script, and clean-room hygiene verification
polyglot-bench verify
```

Pass `--json` to any subcommand for machine-readable output, or run without installing via `PYTHONPATH=src python3 -m polyglot_bench.cli <subcommand>`.

### 2. Run the Automated Test Suite

```bash
pytest -v
# or stdlib only:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The test suite verifies exact recomputation of all 36 pairwise divergences and 4 factor-isolated rows, exact tie-aware Spearman correlation (`0.40` inter-judge, `0.167` blind-vs-pixel), `GridLedger` lifecycle transitions and bound auto-expansion, AST zero-magic-literal enforcement (`ZeroHardcodedValuesAstGate`), domain-agnostic naming (`DomainAgnosticNamingGate`), presence and syntax of all 9 generator scripts, and zero local paths, secrets, PII, or em dashes across the repository.

### 3. Re-Render Any Individual Cell Video Locally

Optional render prerequisites: `ffmpeg` plus `numpy` + `Pillow` (for Python cells), `g++` (for `S06_en_cpp_flash`), or `node` (for `S07_en_node_flash`).

```bash
# Python cells (S01, S02, S03, S04, S05, S08, S09) write ./out.mp4 next to gen.py
python3 implementations/cells/S05_de_py_flash/gen.py

# Node.js SVG cell (S07) writes ./out.mp4 next to gen.js
node implementations/cells/S07_en_node_flash/gen.js

# C++17 cell (S06) streams raw RGB24 to stdout and stereo 48kHz s16le PCM to --audio FIFO
g++ -O3 -std=c++17 -pthread implementations/cells/S06_en_cpp_flash/gen.cpp -o /tmp/s06_gen
mkfifo /tmp/s06_audio.pcm
/tmp/s06_gen --audio /tmp/s06_audio.pcm | \
  ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 540x960 -r 24 -i pipe:0 \
         -f s16le -ar 48000 -ac 2 -i /tmp/s06_audio.pcm \
         -c:v libx264 -pix_fmt yuv420p -crf 20 -c:a aac -b:a 192k -movflags +faststart \
         implementations/cells/S06_en_cpp_flash/out.mp4
rm -f /tmp/s06_audio.pcm /tmp/s06_gen
```

## Honest Scope Caveats

This release is a tightly controlled pilot dataset, not a final law of scaling. Reviewers and downstream users should note:

- **Small sample size (`n = 9` cells, `1` draw per cell):** Single-draw variance means individual language rankings (such as German `#1` vs Japanese `#9`, where Japanese hit a sky-gradient seam bug) cannot be generalized as permanent language superiority without multi-seed replication (`k >= 5` independent seeds per cell).
- **Single brief (`n = 1`):** All 9 generators implemented one neutral narrative scene (`540x960`, 4s). Magnitude ratios between programming language, human language, and model family may shift on pure data-visualization, UI, or 3D-mesh briefs.
- **Two judge families (`n = 2`):** Both vision judges come from distinct model tiers (`Gemini Carbon High` and `Gemini Helium High`), and their `0.400` inter-judge Spearman correlation confirms substantial rubric weighting variance. Adding a third independent model family plus calibrated human raters is the highest-priority next step.
- **Audio not judged by vision panel:** Blind judges evaluated four-frame visual contact sheets (`t = 0.5s, 1.5s, 2.7s, 3.6s`), so temporal smoothness between keyframes and synthesized stereo audio aesthetics were not scored by the blind panel.

## Repository Layout

- `assets/MASTER_STOCHASTIC_SWEEP_COMPARISON.png`: Labeled 9-row x 4-frame contact sheet of all study cells.
- `assets/BLIND_BOARD_ALL.png` and `assets/blind_cards/CAND-A..I.png`: Exact anonymized cards shown to the two blind vision judges.
- `config/bench_grid.json`: Declarative NodeGrid Generation 1 containing all weights, bounds, precision constants, and study cell specifications.
- `implementations/cells/S01..S09/gen.{py,cpp,js}`: All 9 sanitized blind zero-context generator scripts.
- `results/stochastic_sweep_receipt.json`: Full FFprobe streams, pixel/audio metrics, 36 pairwise divergences, and 4 factor-isolated summaries.
- `results/blind_judge/`: `blind_key.json`, `judge_carbon.json`, `judge_helium.json`, and `unblinded_leaderboard.json`.
- `src/polyglot_bench/`: Pure-stdlib package (`grid.py`, `divergence.py`, `blind_judge.py`, `cli.py`).
- `tests/test_polyglot_bench.py`: Reproducibility, AST, naming, and clean-room hygiene test suite.
- `llms.txt`, `graph/items.jsonl`, `graph/connections.jsonl`: Machine-readable repository map for coding agents and indexers.

## License

MIT License (2026 Taylor Amarel / Teleion Labs). See [LICENSE](LICENSE).
