"""Reproducibility, math, AST conformance, and clean-room hygiene test suite."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from polyglot_bench.blind_judge import (
    average_ranks,
    spearman_rank_correlation,
    unblind_judge_scores,
)
from polyglot_bench.cli import (
    load_benchmark_artifacts,
    main as cli_main,
    scan_repository_hygiene,
    verify_repository,
)
from polyglot_bench.divergence import (
    compute_axis_ratios,
    recompute_pairwise_divergences,
    summarize_factor_isolation,
)
from polyglot_bench.grid import BenchGrid, GridConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent
GRID_PATH = REPO_ROOT / "config" / "bench_grid.json"
ALLOWED_INLINE_NUMBERS = {-1, 0, 1, 0.0, 1.0}
FORBIDDEN_INDUSTRY_TOKENS = (
    "real_estate",
    "realestate",
    "healthcare",
    "fintech",
    "mortgage",
    "hospitality",
    "ecommerce",
    "parcel_permit",
)


class ZeroHardcodedValuesAstGate(unittest.TestCase):
    """Fail closed if any operational module in src/ embeds bare numeric magic literals."""

    def test_zero_magic_numeric_literals_in_src(self) -> None:
        violations: list[str] = []
        src_dir = REPO_ROOT / "src" / "polyglot_bench"
        for py_file in sorted(src_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)
                ):
                    if node.value not in ALLOWED_INLINE_NUMBERS:
                        violations.append(
                            f"{py_file.name}:{getattr(node, 'lineno', '?')} literal={node.value!r}"
                        )
        self.assertEqual(violations, [], f"Hardcoded numeric literals found: {violations}")


class DomainAgnosticNamingGate(unittest.TestCase):
    """Fail closed if filenames, schemas, classes, or functions embed vertical names."""

    def test_no_industry_coupled_names_in_src_or_config(self) -> None:
        violations: list[str] = []
        targets = list((REPO_ROOT / "src" / "polyglot_bench").glob("*.py")) + list(
            (REPO_ROOT / "config").glob("*.json")
        )
        for path in targets:
            lname = path.name.lower()
            for tok in FORBIDDEN_INDUSTRY_TOKENS:
                if tok in lname:
                    violations.append(f"filename:{path.name} matched {tok}")
            if path.suffix == ".py":
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        sym = node.name.lower()
                        for tok in FORBIDDEN_INDUSTRY_TOKENS:
                            if tok in sym:
                                violations.append(f"symbol:{path.name}:{node.name} matched {tok}")
        self.assertEqual(violations, [], f"Industry-coupled names found: {violations}")


class GridLedgerAndBoundsTests(unittest.TestCase):
    def test_grid_ledger_transitions_and_boundary_auto_expansion(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        state = grid.ledger.transition("single_factor_sweep_v1", "represented", "applicable", "init")
        state = grid.ledger.transition("single_factor_sweep_v1", state, "proposed", "spec_ready")
        state = grid.ledger.transition("single_factor_sweep_v1", state, "dispatched", "executed")
        state = grid.ledger.transition("single_factor_sweep_v1", state, "evaluated", "scored")
        state = grid.ledger.transition("single_factor_sweep_v1", state, "verified", "recomputed")
        state = grid.ledger.transition("single_factor_sweep_v1", state, "promoted", "published")
        self.assertEqual(state, "promoted")
        self.assertEqual(len(grid.ledger.history), 6)

        with self.assertRaises(GridConfigError):
            grid.ledger.transition("single_factor_sweep_v1", "represented", "promoted", "skip")

        expanded = grid.auto_expand_bound("expected_cell_count", 64)
        self.assertEqual(expanded["generation"], grid.generation + 1)
        self.assertEqual(expanded["parameter_bounds"]["expected_cell_count"]["high"], 73)


class DivergenceAndFactorIsolationTests(unittest.TestCase):
    def test_exact_pairwise_and_factor_isolated_recomputation(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        artifacts = load_benchmark_artifacts(REPO_ROOT, grid)
        receipt = artifacts["receipt"]

        pairs = recompute_pairwise_divergences(receipt["runs"], grid)
        self.assertEqual(len(pairs), 36)
        self.assertEqual(len(pairs), len(receipt["pairwise_divergences"]))

        for rp, sp in zip(pairs, receipt["pairwise_divergences"]):
            self.assertEqual(rp["pair_id"], sp["pair_id"])
            self.assertEqual(rp["isolated_axis"], sp["isolated_axis"])
            for field in (
                "luma_diff",
                "chroma_diff",
                "entropy_diff",
                "motion_diff",
                "histogram_l1",
                "overall_divergence_score",
                "divergence_confidence",
            ):
                self.assertAlmostEqual(rp[field], sp[field], places=6, msg=f"{rp['pair_id']}.{field}")

        summary = summarize_factor_isolation(pairs, grid)
        self.assertEqual(summary["pure_prog_lang"]["pairs"], 3)
        self.assertEqual(summary["pure_prog_lang"]["mean_divergence"], 24.81)
        self.assertEqual(summary["pure_prog_lang"]["max_divergence"], 35.33)
        self.assertEqual(summary["pure_prog_lang"]["mean_chroma_diff"], 72.13)

        self.assertEqual(summary["pure_human_lang"]["pairs"], 10)
        self.assertEqual(summary["pure_human_lang"]["mean_divergence"], 8.12)
        self.assertEqual(summary["pure_human_lang"]["max_divergence"], 14.79)
        self.assertEqual(summary["pure_human_lang"]["mean_chroma_diff"], 17.31)

        self.assertEqual(summary["pure_model_family"]["pairs"], 3)
        self.assertEqual(summary["pure_model_family"]["mean_divergence"], 5.97)
        self.assertEqual(summary["pure_model_family"]["mean_chroma_diff"], 8.61)

        self.assertEqual(summary["multi_axis"]["pairs"], 20)
        self.assertEqual(summary["multi_axis"]["mean_divergence"], 14.79)

        ratios = compute_axis_ratios(summary, grid)
        self.assertAlmostEqual(ratios["prog_to_model_divergence_ratio"], 4.16, places=2)
        self.assertAlmostEqual(ratios["human_to_model_chroma_ratio"], 2.01, places=2)


class BlindJudgeAndSpearmanTests(unittest.TestCase):
    def test_spearman_math_edge_cases_and_ties(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        self.assertEqual(average_ranks([10.0, 20.0, 20.0, 40.0], grid), [1.0, 2.5, 2.5, 4.0])
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40], grid), 1.0, places=6)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10], grid), -1.0, places=6)
        self.assertEqual(spearman_rank_correlation([5, 5, 5], [1, 2, 3], grid), 0.0)

    def test_unblinding_recomputes_exact_leaderboard_and_correlations(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        artifacts = load_benchmark_artifacts(REPO_ROOT, grid)
        unblinded = unblind_judge_scores(
            artifacts["blind_key"],
            artifacts["judge_carbon"],
            artifacts["judge_helium"],
            grid,
        )
        stored = artifacts["stored_unblinded"]

        self.assertAlmostEqual(unblinded["spearman_carbon_vs_helium"], 0.4, places=3)
        self.assertAlmostEqual(
            unblinded["spearman_blind_mean_vs_objective_pixel_conf"], 0.167, places=3
        )
        self.assertEqual(unblinded["spearman_carbon_vs_helium"], stored["spearman_carbon_vs_helium"])
        self.assertEqual(
            unblinded["spearman_blind_mean_vs_objective_pixel_conf"],
            stored["spearman_blind_mean_vs_objective_pixel_conf"],
        )

        lb = unblinded["leaderboard"]
        self.assertEqual(len(lb), 9)
        self.assertEqual(lb[0]["cell_id"], "S05_de_py_flash")
        self.assertEqual(lb[0]["blind_mean"], 90.5)
        self.assertEqual(lb[1]["cell_id"], "S04_zh_py_flash")
        self.assertEqual(lb[1]["blind_mean"], 84.0)
        self.assertEqual(lb[-1]["cell_id"], "S02_ja_py_flash")
        self.assertEqual(lb[-1]["blind_mean"], 50.5)

        spread = unblinded["best_of_n_spread_human_lang_same_budget"]
        self.assertEqual(spread["count"], 5)
        self.assertEqual(spread["spread"], 40.0)
        self.assertEqual([r["cell_id"] for r in lb], [r["cell_id"] for r in stored["leaderboard"]])


class GeneratorScriptsAndHygieneTests(unittest.TestCase):
    def test_all_nine_generator_scripts_present_and_parseable(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        specs = grid.study_cells()
        self.assertEqual(len(specs), 9)
        for spec in specs:
            src = REPO_ROOT / spec["source_file"]
            self.assertTrue(src.is_file(), f"Missing generator script: {spec['source_file']}")
            text = src.read_text(encoding="utf-8")
            self.assertGreater(len(text.splitlines()), 500)
            if src.suffix == ".py":
                ast.parse(text, filename=str(src))
            elif src.suffix == ".js" and shutil.which("node"):
                res = subprocess.run(["node", "--check", str(src)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"node --check failed on {src}: {res.stderr}")
            elif src.suffix == ".cpp":
                self.assertIn("int main(", text)

    def test_zero_paths_secrets_pii_and_em_dashes(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        hygiene = scan_repository_hygiene(REPO_ROOT, grid)
        for category, hits in hygiene.items():
            self.assertEqual(hits, [], f"Hygiene failure ({category}): {hits}")

    def test_graph_jsonl_and_llms_txt_valid(self) -> None:
        self.assertTrue((REPO_ROOT / "llms.txt").is_file())
        items_path = REPO_ROOT / "graph" / "items.jsonl"
        conns_path = REPO_ROOT / "graph" / "connections.jsonl"
        self.assertTrue(items_path.is_file())
        self.assertTrue(conns_path.is_file())

        items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        conns = [json.loads(line) for line in conns_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        item_ids = {item["id"] for item in items}
        self.assertGreaterEqual(len(items), 12)
        self.assertGreaterEqual(len(conns), 10)
        for edge in conns:
            self.assertIn(edge["from"], item_ids)
            self.assertIn(edge["to"], item_ids)

    def test_cli_verify_and_subcommands_pass(self) -> None:
        grid = BenchGrid.load(GRID_PATH)
        report = verify_repository(REPO_ROOT, grid)
        self.assertTrue(report["ok"], f"verify_repository failed: {report['errors']}")
        self.assertEqual(report["cells_verified"], 9)
        self.assertEqual(report["pairs_verified"], 36)

        for cmd in ("summary", "factor-table", "unblind", "verify"):
            rc_pre = cli_main(["--repo-root", str(REPO_ROOT), "--json", cmd])
            self.assertEqual(rc_pre, 0, f"CLI pre-flag subcommand failed: {cmd}")
            rc_post = cli_main([cmd, "--repo-root", str(REPO_ROOT), "--json"])
            self.assertEqual(rc_post, 0, f"CLI post-flag subcommand failed: {cmd}")


if __name__ == "__main__":
    unittest.main()
