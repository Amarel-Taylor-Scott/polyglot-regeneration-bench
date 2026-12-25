"""Pure-stdlib blind judging unblinder, spread calculator, and Spearman rank correlation."""
from __future__ import annotations

import math
from typing import Any

from .grid import BenchGrid


def average_ranks(values: list[float], grid: BenchGrid) -> list[float]:
    """Assign 1-based fractional average ranks for tied observations."""
    n = len(values)
    if n == 0:
        return []
    midpoint_div = float(grid.const("rank_midpoint_divisor"))
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (float(i + j) / midpoint_div) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(
    xs: list[float],
    ys: list[float],
    grid: BenchGrid,
) -> float:
    """Compute exact tie-aware Spearman rank correlation using only Python stdlib."""
    if len(xs) != len(ys):
        raise ValueError(f"Mismatched vector lengths: {len(xs)} != {len(ys)}")
    n = len(xs)
    if n == 0:
        return 0.0
    rx = average_ranks([float(v) for v in xs], grid)
    ry = average_ranks([float(v) for v in ys], grid)
    count = float(n)
    mean_x = sum(rx) / count
    mean_y = sum(ry) / count
    num = 0.0
    var_x = 0.0
    var_y = 0.0
    for a, b in zip(rx, ry):
        da = a - mean_x
        db = b - mean_y
        num += da * db
        var_x += da * da
        var_y += db * db
    denom = math.sqrt(var_x) * math.sqrt(var_y)
    if denom == 0.0:
        return 0.0
    return num / denom


def unblind_judge_scores(
    blind_key: list[dict[str, Any]],
    judge_carbon: dict[str, Any],
    judge_helium: dict[str, Any],
    grid: BenchGrid,
) -> dict[str, Any]:
    """Join anonymized blind scores with the key and recompute rankings and correlations."""
    dec = int(grid.const("decimal_precision"))
    sp_prec = int(grid.const("spearman_precision"))
    carbon_cands = judge_carbon.get("candidates", {})
    helium_cands = judge_helium.get("candidates", {})

    rows: list[dict[str, Any]] = []
    for entry in blind_key:
        code = str(entry["blind_code"])
        if code not in carbon_cands or code not in helium_cands:
            raise KeyError(f"Missing judge score for blind candidate: {code}")
        c_item = carbon_cands[code]
        h_item = helium_cands[code]
        c_score = int(c_item["overall"])
        h_score = int(h_item["overall"])
        pair_scores = [float(c_score), float(h_score)]
        blind_mean = round(sum(pair_scores) / float(len(pair_scores)), dec)
        judge_gap = abs(c_score - h_score)
        rows.append(
            {
                "blind_code": code,
                "cell_id": str(entry["cell_id"]),
                "model": str(entry["model"]),
                "human_lang": str(entry["human_lang"]),
                "prog_lang": str(entry["prog_lang"]),
                "objective_quality_conf": float(entry["objective_quality_conf"]),
                "card_png": str(entry["card_png"]),
                "carbon_score": c_score,
                "helium_score": h_score,
                "blind_mean": blind_mean,
                "judge_gap": judge_gap,
                "carbon_reason": str(c_item.get("reason", "")),
                "helium_reason": str(h_item.get("reason", "")),
            }
        )

    rows.sort(key=lambda r: (-float(r["blind_mean"]), str(r["blind_code"])))

    carbon_vec = [float(r["carbon_score"]) for r in rows]
    helium_vec = [float(r["helium_score"]) for r in rows]
    mean_vec = [float(r["blind_mean"]) for r in rows]
    obj_vec = [float(r["objective_quality_conf"]) for r in rows]

    rho_judges = round(spearman_rank_correlation(carbon_vec, helium_vec, grid), sp_prec)
    rho_obj = round(spearman_rank_correlation(mean_vec, obj_vec, grid), sp_prec)

    spread_all = compute_best_of_n_spread(rows, grid)
    base_model = str(grid.const("baseline_model"))
    base_prog = str(grid.const("baseline_prog_lang"))
    same_budget_rows = [
        r for r in rows if r["model"] == base_model and r["prog_lang"] == base_prog
    ]
    spread_human_lang = compute_best_of_n_spread(same_budget_rows, grid)

    return {
        "judges": [
            str(judge_carbon.get("judge_family", "")),
            str(judge_helium.get("judge_family", "")),
        ],
        "spearman_carbon_vs_helium": rho_judges,
        "spearman_blind_mean_vs_objective_pixel_conf": rho_obj,
        "best_of_n_spread_all_cells": spread_all,
        "best_of_n_spread_human_lang_same_budget": spread_human_lang,
        "leaderboard": rows,
    }


def compute_best_of_n_spread(
    leaderboard: list[dict[str, Any]],
    grid: BenchGrid,
) -> dict[str, Any]:
    """Compute top-to-bottom quality spread for Best-of-N search analysis."""
    dec = int(grid.const("decimal_precision"))
    if not leaderboard:
        return {"count": 0, "max_score": 0.0, "min_score": 0.0, "spread": 0.0}
    ordered = sorted(leaderboard, key=lambda r: float(r["blind_mean"]), reverse=True)
    top = ordered[0]
    bottom = ordered[-1]
    top_val = float(top["blind_mean"])
    bot_val = float(bottom["blind_mean"])
    return {
        "count": len(ordered),
        "top_cell_id": str(top["cell_id"]),
        "max_score": round(top_val, dec),
        "bottom_cell_id": str(bottom["cell_id"]),
        "min_score": round(bot_val, dec),
        "spread": round(top_val - bot_val, dec),
    }
