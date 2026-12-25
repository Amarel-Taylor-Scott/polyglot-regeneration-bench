"""Command-line interface for polyglot-regeneration-bench."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .blind_judge import unblind_judge_scores
from .divergence import (
    compute_axis_ratios,
    recompute_pairwise_divergences,
    summarize_factor_isolation,
)
from .grid import BenchGrid


def resolve_repo_root(explicit_root: str | None = None) -> Path:
    """Locate repository root containing config/bench_grid.json."""
    if explicit_root:
        return Path(explicit_root).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "config" / "bench_grid.json").is_file():
        return cwd
    return Path(__file__).resolve().parent.parent.parent


def load_benchmark_artifacts(
    repo_root: Path,
    grid: BenchGrid,
) -> dict[str, Any]:
    """Load sanitized benchmark receipts and blind judge JSON payloads."""
    paths = grid.const("artifact_paths")
    return {
        "receipt": json.loads((repo_root / paths["sweep_receipt"]).read_text(encoding="utf-8")),
        "blind_key": json.loads((repo_root / paths["blind_key"]).read_text(encoding="utf-8")),
        "judge_carbon": json.loads((repo_root / paths["judge_carbon"]).read_text(encoding="utf-8")),
        "judge_helium": json.loads((repo_root / paths["judge_helium"]).read_text(encoding="utf-8")),
        "stored_unblinded": json.loads(
            (repo_root / paths["unblinded_leaderboard"]).read_text(encoding="utf-8")
        ),
    }


def scan_repository_hygiene(repo_root: Path, grid: BenchGrid) -> dict[str, list[str]]:
    """Scan all repository text files for paths, secrets, PII, and em dashes."""
    extensions = set(grid.const("hygiene_scan_extensions"))
    skip_dirs = set(grid.const("hygiene_skip_dirs"))
    raw_patterns = grid.const("hygiene_forbidden_patterns")
    compiled = {name: re.compile(expr) for name, expr in raw_patterns.items()}
    em_dash = chr(int(grid.const("em_dash_codepoint")))

    findings: dict[str, list[str]] = {name: [] for name in compiled}
    findings["em_dash"] = []

    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if path.suffix.lower() not in extensions:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if em_dash in text:
            findings["em_dash"].append(str(rel))
        for name, rx in compiled.items():
            if rx.search(text):
                findings[name].append(str(rel))
    return findings


def verify_repository(repo_root: Path, grid: BenchGrid) -> dict[str, Any]:
    """Run full mathematical, artifact, and clean-room hygiene verification."""
    tol = float(grid.const("float_tolerance"))
    cell = grid.cell()
    artifacts = load_benchmark_artifacts(repo_root, grid)
    receipt = artifacts["receipt"]
    stored_unblinded = artifacts["stored_unblinded"]

    errors: list[str] = []

    # 1. Verify all 9 blind generator scripts exist
    missing_cells: list[str] = []
    for spec in grid.study_cells():
        src_path = repo_root / spec["source_file"]
        if not src_path.is_file():
            missing_cells.append(spec["source_file"])
    if missing_cells:
        errors.append(f"Missing generator scripts: {missing_cells}")

    # 2. Verify required visual assets exist
    paths = grid.const("artifact_paths")
    for key in ("master_comparison_png", "blind_board_png"):
        if not (repo_root / paths[key]).is_file():
            errors.append(f"Missing visual asset: {paths[key]}")
    for entry in artifacts["blind_key"]:
        if not (repo_root / entry["card_png"]).is_file():
            errors.append(f"Missing blind card PNG: {entry['card_png']}")

    # 3. Verify pairwise divergence recomputation matches stored receipt
    runs = receipt.get("runs", [])
    if len(runs) != int(cell["expected_cell_count"]):
        errors.append(
            f"Expected {cell['expected_cell_count']} runs, found {len(runs)}"
        )
    recomputed_pairs = recompute_pairwise_divergences(runs, grid)
    stored_pairs = receipt.get("pairwise_divergences", [])
    if len(recomputed_pairs) != int(cell["expected_pair_count"]):
        errors.append(
            f"Expected {cell['expected_pair_count']} pairs, computed {len(recomputed_pairs)}"
        )
    if len(recomputed_pairs) != len(stored_pairs):
        errors.append(
            f"Pair count mismatch: recomputed={len(recomputed_pairs)} vs stored={len(stored_pairs)}"
        )
    else:
        numeric_fields = (
            "luma_diff",
            "chroma_diff",
            "entropy_diff",
            "motion_diff",
            "histogram_l1",
            "overall_divergence_score",
            "divergence_confidence",
        )
        for rp, sp in zip(recomputed_pairs, stored_pairs):
            if rp["pair_id"] != sp["pair_id"] or rp["isolated_axis"] != sp["isolated_axis"]:
                errors.append(f"Pair identity mismatch: {rp['pair_id']} vs {sp['pair_id']}")
                continue
            for field in numeric_fields:
                if abs(float(rp[field]) - float(sp[field])) > tol:
                    errors.append(
                        f"Pair metric mismatch on {rp['pair_id']}.{field}: "
                        f"recomputed={rp[field]} vs stored={sp[field]}"
                    )

    # 4. Verify factor-isolated summary recomputation matches stored receipt
    recomputed_factors = summarize_factor_isolation(recomputed_pairs, grid)
    stored_factors = receipt.get("factor_isolated_divergence", {})
    for axis_name, rec_row in recomputed_factors.items():
        st_row = stored_factors.get(axis_name, {})
        for k, v in rec_row.items():
            if k not in st_row:
                errors.append(f"Missing stored factor key {axis_name}.{k}")
            elif abs(float(v) - float(st_row[k])) > tol:
                errors.append(
                    f"Factor mismatch {axis_name}.{k}: recomputed={v} vs stored={st_row[k]}"
                )

    # 5. Verify blind-judge unblinding and Spearman correlations match stored JSON
    recomputed_unblind = unblind_judge_scores(
        artifacts["blind_key"],
        artifacts["judge_carbon"],
        artifacts["judge_helium"],
        grid,
    )
    for sp_key in (
        "spearman_carbon_vs_helium",
        "spearman_blind_mean_vs_objective_pixel_conf",
    ):
        if abs(float(recomputed_unblind[sp_key]) - float(stored_unblinded[sp_key])) > tol:
            errors.append(
                f"Spearman mismatch {sp_key}: recomputed={recomputed_unblind[sp_key]} "
                f"vs stored={stored_unblinded[sp_key]}"
            )
    rec_lb = recomputed_unblind["leaderboard"]
    st_lb = stored_unblinded.get("leaderboard", [])
    if [r["cell_id"] for r in rec_lb] != [r["cell_id"] for r in st_lb]:
        errors.append("Leaderboard ranking order mismatch between recomputed and stored JSON")
    else:
        for rr, sr in zip(rec_lb, st_lb):
            for fld in ("carbon_score", "helium_score", "blind_mean", "judge_gap"):
                if abs(float(rr[fld]) - float(sr[fld])) > tol:
                    errors.append(
                        f"Leaderboard mismatch {rr['cell_id']}.{fld}: "
                        f"recomputed={rr[fld]} vs stored={sr[fld]}"
                    )

    # 6. Verify clean-room hygiene across all text files
    hygiene = scan_repository_hygiene(repo_root, grid)
    for category, hits in hygiene.items():
        if hits:
            errors.append(f"Hygiene violation ({category}): {hits}")

    return {
        "ok": len(errors) == 0,
        "cells_verified": len(runs),
        "pairs_verified": len(recomputed_pairs),
        "spearman_carbon_vs_helium": recomputed_unblind["spearman_carbon_vs_helium"],
        "spearman_blind_mean_vs_objective_pixel_conf": recomputed_unblind[
            "spearman_blind_mean_vs_objective_pixel_conf"
        ],
        "hygiene_hit_counts": {k: len(v) for k, v in hygiene.items()},
        "errors": errors,
    }


def _format_factor_table(
    factor_summary: dict[str, dict[str, Any]],
    ratios: dict[str, float],
    grid: BenchGrid,
) -> str:
    labels = grid.const("axis_labels")
    lines = [
        "| Isolated Axis | Pairs | Mean Div | Min Div | Max Div | Mean Chroma | Mean Hist L1 | Mean Motion |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for axis_name in grid.const("axis_order"):
        row = factor_summary.get(axis_name, {})
        lines.append(
            f"| {labels.get(axis_name, axis_name)} | {row.get('pairs', 0)} | "
            f"{row.get('mean_divergence', 0.0):.2f} | {row.get('min_divergence', 0.0):.2f} | "
            f"{row.get('max_divergence', 0.0):.2f} | {row.get('mean_chroma_diff', 0.0):.2f} | "
            f"{row.get('mean_hist_l1', 0.0):.4f} | {row.get('mean_motion_diff', 0.0):.2f} |"
        )
    if ratios:
        lines.append("")
        lines.append(
            f"Programming Language vs Model Family: "
            f"{ratios.get('prog_to_model_divergence_ratio', 0.0):.2f}x divergence, "
            f"{ratios.get('prog_to_model_chroma_ratio', 0.0):.2f}x chroma shift"
        )
        lines.append(
            f"Human Language vs Model Family: "
            f"{ratios.get('human_to_model_divergence_ratio', 0.0):.2f}x divergence, "
            f"{ratios.get('human_to_model_chroma_ratio', 0.0):.2f}x chroma shift"
        )
    return "\n".join(lines)


def _format_leaderboard_table(unblinded: dict[str, Any]) -> str:
    lines = [
        "| Rank | Blind Code | Cell ID | Model | Human Lang | Prog Lang | Carbon | Helium | Blind Mean | Gap | Pixel Score |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, row in enumerate(unblinded["leaderboard"], start=1):
        lines.append(
            f"| {idx} | {row['blind_code']} | {row['cell_id']} | {row['model']} | "
            f"{row['human_lang']} | {row['prog_lang']} | {row['carbon_score']} | "
            f"{row['helium_score']} | {row['blind_mean']:.1f} | {row['judge_gap']} | "
            f"{row['objective_quality_conf']:.2f} |"
        )
    spread = unblinded["best_of_n_spread_human_lang_same_budget"]
    lines.append("")
    lines.append(
        f"Inter-judge Spearman (Carbon vs Helium): {unblinded['spearman_carbon_vs_helium']}"
    )
    lines.append(
        "Blind Mean vs Automated Pixel Score Spearman: "
        f"{unblinded['spearman_blind_mean_vs_objective_pixel_conf']}"
    )
    lines.append(
        f"Same-budget Best-of-N spread ({spread['top_cell_id']} vs {spread['bottom_cell_id']}): "
        f"{spread['spread']:.1f} pts ({spread['max_score']:.1f} vs {spread['min_score']:.1f})"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polyglot-bench",
        description="Reproducible CLI for the 9-cell blind polyglot ablation and visual judge benchmark.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional path to repository root containing config/bench_grid.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        default=False,
        help="Emit machine-readable JSON output.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    specs = (
        ("summary", "Print executive benchmark summary."),
        ("factor-table", "Recompute factor-isolated divergence table from results/."),
        ("unblind", "Recompute two-family blind judging leaderboard and Spearman rho."),
        ("verify", "Verify math, assets, generator scripts, and clean-room hygiene."),
    )
    for name, help_text in specs:
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument(
            "--repo-root",
            default=argparse.SUPPRESS,
            help="Optional path to repository root containing config/bench_grid.json.",
        )
        sp.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            default=argparse.SUPPRESS,
            help="Emit machine-readable JSON output.",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = resolve_repo_root(args.repo_root)
    grid = BenchGrid.load(repo_root / "config" / "bench_grid.json")
    indent = int(grid.const("json_indent"))

    if args.command == "verify":
        report = verify_repository(repo_root, grid)
        if args.as_json:
            print(json.dumps(report, indent=indent))
        else:
            status = "PASS" if report["ok"] else "FAIL"
            print(f"Verification: {status}")
            print(f"Cells verified: {report['cells_verified']}")
            print(f"Pairs verified: {report['pairs_verified']}")
            print(f"Inter-judge Spearman: {report['spearman_carbon_vs_helium']}")
            print(
                "Blind vs Automated Pixel Spearman: "
                f"{report['spearman_blind_mean_vs_objective_pixel_conf']}"
            )
            print(f"Hygiene hit counts: {json.dumps(report['hygiene_hit_counts'])}")
            for err in report["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
        return 0 if report["ok"] else 1

    artifacts = load_benchmark_artifacts(repo_root, grid)
    receipt = artifacts["receipt"]
    pairs = recompute_pairwise_divergences(receipt.get("runs", []), grid)
    factor_summary = summarize_factor_isolation(pairs, grid)
    ratios = compute_axis_ratios(factor_summary, grid)
    unblinded = unblind_judge_scores(
        artifacts["blind_key"],
        artifacts["judge_carbon"],
        artifacts["judge_helium"],
        grid,
    )

    if args.command == "factor-table":
        payload = {
            "pairs_computed": len(pairs),
            "factor_isolated_divergence": factor_summary,
            "ratios": ratios,
        }
        if args.as_json:
            print(json.dumps(payload, indent=indent))
        else:
            print(_format_factor_table(factor_summary, ratios, grid))
        return 0

    if args.command == "unblind":
        if args.as_json:
            print(json.dumps(unblinded, indent=indent))
        else:
            print(_format_leaderboard_table(unblinded))
        return 0

    if args.command == "summary":
        payload = {
            "executed_at": receipt.get("executed_at"),
            "cells_planned": receipt.get("cells_planned"),
            "cells_rendered_ok": receipt.get("cells_rendered_ok"),
            "compile_and_render_pass_rate": receipt.get("compile_and_render_pass_rate"),
            "pairs_computed": len(pairs),
            "factor_isolated_divergence": factor_summary,
            "ratios": ratios,
            "spearman_carbon_vs_helium": unblinded["spearman_carbon_vs_helium"],
            "spearman_blind_mean_vs_objective_pixel_conf": unblinded[
                "spearman_blind_mean_vs_objective_pixel_conf"
            ],
            "best_of_n_spread_human_lang_same_budget": unblinded[
                "best_of_n_spread_human_lang_same_budget"
            ],
            "top_cell": unblinded["leaderboard"][0]["cell_id"],
            "top_score": unblinded["leaderboard"][0]["blind_mean"],
            "bottom_cell": unblinded["leaderboard"][-1]["cell_id"],
            "bottom_score": unblinded["leaderboard"][-1]["blind_mean"],
        }
        if args.as_json:
            print(json.dumps(payload, indent=indent))
        else:
            print(
                f"Polyglot Regeneration Benchmark ({payload['executed_at']}): "
                f"{payload['cells_rendered_ok']}/{payload['cells_planned']} cells rendered "
                f"({payload['compile_and_render_pass_rate']}% pass), {payload['pairs_computed']} pairs."
            )
            print("")
            print(_format_factor_table(factor_summary, ratios, grid))
            print("")
            print(_format_leaderboard_table(unblinded))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
