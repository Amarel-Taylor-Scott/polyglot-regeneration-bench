"""Pure-stdlib pairwise visual divergence and single-factor isolation math."""
from __future__ import annotations

import math
from typing import Any

from .grid import BenchGrid


def classify_isolated_axis(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    grid: BenchGrid,
) -> str:
    """Classify which experimental factor differs between two study cells."""
    axis_names = grid.const("axis_names")
    same_model = run_a["model"] == run_b["model"]
    same_human = run_a["human_lang"] == run_b["human_lang"]
    same_prog = run_a["prog_lang"] == run_b["prog_lang"]
    if same_model and same_prog and not same_human:
        return str(axis_names["pure_human_lang"])
    if same_model and same_human and not same_prog:
        return str(axis_names["pure_prog_lang"])
    if same_human and same_prog and not same_model:
        return str(axis_names["pure_model_family"])
    return str(axis_names["multi_axis"])


def compute_pairwise_divergence(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    grid: BenchGrid,
) -> dict[str, Any]:
    """Compute multi-signal divergence between two rendered cell metric payloads."""
    ma = run_a["metrics"]
    mb = run_b["metrics"]
    cell = grid.cell()
    weights = cell["divergence_weights"]
    byte_max = float(grid.const("byte_max_value"))
    max_chroma = float(grid.const("max_chroma_delta"))
    max_ent = float(grid.const("max_entropy_bits"))
    max_mot = float(grid.const("max_motion_delta"))
    max_l1 = float(grid.const("max_l1_hist"))
    scale = float(grid.const("percent_scale"))
    prec = int(grid.const("metric_precision"))
    dec = int(grid.const("decimal_precision"))

    luma_diff = abs(float(ma["mean_luma"]) - float(mb["mean_luma"]))
    rgb_a = [float(v) for v in ma["mean_rgb"]]
    rgb_b = [float(v) for v in mb["mean_rgb"]]
    sq_sum = 0.0
    for ca, cb in zip(rgb_a, rgb_b):
        delta = ca - cb
        sq_sum += delta * delta
    chroma_diff = math.sqrt(sq_sum / float(max(1, len(rgb_a))))

    entropy_diff = abs(float(ma["hist_entropy_bits"]) - float(mb["hist_entropy_bits"]))
    motion_diff = abs(
        float(ma["temporal_motion_delta"]) - float(mb["temporal_motion_delta"])
    )
    hist_a = [float(v) for v in ma["luma_histogram"]]
    hist_b = [float(v) for v in mb["luma_histogram"]]
    hist_l1 = sum(abs(ha - hb) for ha, hb in zip(hist_a, hist_b))

    norm_luma = min(1.0, luma_diff / byte_max)
    norm_chroma = min(1.0, chroma_diff / max_chroma)
    norm_ent = min(1.0, entropy_diff / max_ent)
    norm_mot = min(1.0, motion_diff / max_mot)
    norm_l1 = min(1.0, hist_l1 / max_l1)

    overall = (
        float(weights["luma_delta_weight"]) * norm_luma
        + float(weights["chroma_delta_weight"]) * norm_chroma
        + float(weights["entropy_delta_weight"]) * norm_ent
        + float(weights["motion_delta_weight"]) * norm_mot
        + float(weights["histogram_l1_weight"]) * norm_l1
    ) * scale

    active_signals = sum(
        1 for val in (norm_luma, norm_chroma, norm_ent, norm_mot, norm_l1) if val > 0.0
    )
    div_conf = min(
        float(cell["max_confidence"]),
        float(grid.const("base_divergence_confidence"))
        + float(grid.const("confidence_boost_per_signal")) * float(active_signals),
    )

    id_a = str(run_a["cell_id"])
    id_b = str(run_b["cell_id"])
    axis = classify_isolated_axis(run_a, run_b, grid)
    summary = (
        f"{id_a} vs {id_b}: "
        f"chroma_delta={round(chroma_diff, dec)}, hist_L1={round(hist_l1, prec)}, "
        f"entropy_delta={round(entropy_diff, prec)} bits, motion_delta={round(motion_diff, dec)}"
    )
    return {
        "pair_id": f"{id_a}__VS__{id_b}",
        "run_a": id_a,
        "run_b": id_b,
        "luma_diff": round(luma_diff, prec),
        "chroma_diff": round(chroma_diff, prec),
        "entropy_diff": round(entropy_diff, prec),
        "motion_diff": round(motion_diff, prec),
        "histogram_l1": round(hist_l1, prec),
        "overall_divergence_score": round(overall, dec),
        "divergence_confidence": round(div_conf, dec),
        "summary": summary,
        "isolated_axis": axis,
    }


def recompute_pairwise_divergences(
    runs: list[dict[str, Any]],
    grid: BenchGrid,
) -> list[dict[str, Any]]:
    """Compute all unordered pairwise divergences across rendered runs."""
    ok_runs = [r for r in runs if r.get("status") == "rendered_ok"]
    pairs: list[dict[str, Any]] = []
    total = len(ok_runs)
    for i in range(total):
        for j in range(i + 1, total):
            pairs.append(compute_pairwise_divergence(ok_runs[i], ok_runs[j], grid))
    return pairs


def summarize_factor_isolation(
    pairs: list[dict[str, Any]],
    grid: BenchGrid,
) -> dict[str, dict[str, Any]]:
    """Aggregate pairwise divergences into single-factor and multi-axis summaries."""
    dec = int(grid.const("decimal_precision"))
    prec = int(grid.const("metric_precision"))
    axis_order = list(grid.const("axis_order"))
    out: dict[str, dict[str, Any]] = {}
    for axis_name in axis_order:
        sub = [p for p in pairs if p.get("isolated_axis") == axis_name]
        if not sub:
            out[axis_name] = {"pairs": 0}
            continue
        count = float(len(sub))
        scores = [float(p["overall_divergence_score"]) for p in sub]
        chromas = [float(p["chroma_diff"]) for p in sub]
        hists = [float(p["histogram_l1"]) for p in sub]
        motions = [float(p["motion_diff"]) for p in sub]
        out[axis_name] = {
            "pairs": len(sub),
            "mean_divergence": round(sum(scores) / count, dec),
            "min_divergence": round(min(scores), dec),
            "max_divergence": round(max(scores), dec),
            "mean_chroma_diff": round(sum(chromas) / count, dec),
            "mean_hist_l1": round(sum(hists) / count, prec),
            "mean_motion_diff": round(sum(motions) / count, dec),
        }
    return out


def compute_axis_ratios(
    factor_summary: dict[str, dict[str, Any]],
    grid: BenchGrid,
) -> dict[str, float]:
    """Compute divergence and chroma shift ratios relative to the pure model-family axis."""
    dec = int(grid.const("decimal_precision"))
    names = grid.const("axis_names")
    model_row = factor_summary.get(names["pure_model_family"], {})
    human_row = factor_summary.get(names["pure_human_lang"], {})
    prog_row = factor_summary.get(names["pure_prog_lang"], {})
    model_div = float(model_row.get("mean_divergence", 0.0))
    model_chr = float(model_row.get("mean_chroma_diff", 0.0))
    ratios: dict[str, float] = {}
    if model_div > 0.0:
        ratios["prog_to_model_divergence_ratio"] = round(
            float(prog_row.get("mean_divergence", 0.0)) / model_div, dec
        )
        ratios["human_to_model_divergence_ratio"] = round(
            float(human_row.get("mean_divergence", 0.0)) / model_div, dec
        )
    if model_chr > 0.0:
        ratios["prog_to_model_chroma_ratio"] = round(
            float(prog_row.get("mean_chroma_diff", 0.0)) / model_chr, dec
        )
        ratios["human_to_model_chroma_ratio"] = round(
            float(human_row.get("mean_chroma_diff", 0.0)) / model_chr, dec
        )
    return ratios
