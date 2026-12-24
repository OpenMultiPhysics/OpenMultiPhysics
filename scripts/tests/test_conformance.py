"""Unit tests for scripts/omp_dev/conformance.py (standard-library unittest only; no omp-cli needed)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from omp_dev import conformance as conf  # noqa: E402


def sample_report(run_id: str = "20261223T070000Z-test-a") -> dict:
    return {
        "schema": "omp-conformance-v1",
        "schema_version": 1,
        "disclaimer": "V&V report only",
        "run": {"id": run_id, "profile": "package", "wall_s": 12.5},
        "summary": {
            "outcome": conf.MEETS,
            "meets": 4,
            "does_not_meet": 0,
            "skipped": 1,
            "sections": {
                "scorecard": {"meets": 1, "does_not_meet": 0, "skipped": 0},
                "expected_values": {"meets": 2, "does_not_meet": 0, "skipped": 1},
                "timing": {"meets": 1, "does_not_meet": 0, "skipped": 0},
            },
        },
        "capabilities": {
            "host": {"os": "macos", "arch": "aarch64", "cpu_brand": "Test CPU", "logical_cores": 8},
            "threads": {"logical": 8, "performance": 4},
            "generated": {"omp_version": "0.7.1", "build_profile": "release", "chrono_ref": "abc"},
            "groups": {
                "sparse_real": {"entries": [{"id": "accelerate", "selected": True}, {"id": "faer", "selected": False}]},
                "oidn": {"entries": [{"id": "oidn", "selected": False}]},
            },
        },
        "scorecard": {"items": [{"id": "beam", "outcome": conf.MEETS, "measured": 1.0, "reference": 1.0}]},
        "gpu_selftest": None,
        "timing": [{"demo": "vac_plate_cavity", "outcome": conf.MEETS, "wall_s": 2.0}],
        "expected_values": {
            "entries": [
                {"id": "el_rc", "case": 0, "comp": "c1", "channel": "v", "stat": "Final", "value": 5.0, "got": 5.0, "outcome": conf.MEETS},
                {"id": "el_rl", "case": 0, "comp": "l1", "channel": "i", "stat": "Max", "value": 2.0, "got": 2.0, "outcome": conf.MEETS},
                {"id": "gas_x", "case": 0, "comp": "g", "channel": "p", "stat": "Final", "value": 1.0, "got": None, "outcome": conf.SKIPPED},
            ]
        },
        "not_run": [{"section": "gpu_selftest", "why": "the omp-gpu helper is not installed"}],
    }


class TestConformance(unittest.TestCase):
    def test_identical_reports_have_no_findings(self) -> None:
        a = sample_report()
        res = conf.compare_reports(a, copy.deepcopy(a))
        self.assertEqual(res["capability_changes"], [])
        self.assertEqual(res["outcome_changes"], [])
        self.assertEqual(res["regressions"], [])
        self.assertEqual(res["value_shift_count"], 0)

    def test_outcome_change_and_capability_change_are_listed(self) -> None:
        a = sample_report()
        b = copy.deepcopy(a)
        b["run"]["id"] = "20261223T080000Z-test-b"
        b["expected_values"]["entries"][0]["outcome"] = conf.NOT_MEETS
        b["expected_values"]["entries"][0]["got"] = 5.5
        b["capabilities"]["groups"]["sparse_real"]["entries"] = [
            {"id": "accelerate", "selected": False},
            {"id": "faer", "selected": True},
        ]
        res = conf.compare_reports(a, b)
        self.assertEqual([c["key"] for c in res["capability_changes"]], ["groups.sparse_real"])
        self.assertEqual(len(res["outcome_changes"]), 1)
        self.assertEqual(len(res["regressions"]), 1)
        self.assertEqual(res["value_shifts"][0]["item"], "expected_values:el_rc[0] c1:v Final")
        self.assertAlmostEqual(res["value_shifts"][0]["rel_diff"], 0.5 / 5.5)
        text = conf.format_compare(res)
        self.assertIn("meets criterion -> does not meet criterion", text)
        self.assertNotIn("PASS", text)
        self.assertNotIn("FAIL", text)

    def test_time_changes_are_shown_but_never_a_finding(self) -> None:
        a = sample_report()
        b = copy.deepcopy(a)
        b["timing"][0]["wall_s"] = 200.0
        b["run"]["wall_s"] = 999.0
        res = conf.compare_reports(a, b)
        self.assertEqual(res["outcome_changes"], [])
        self.assertEqual(res["regressions"], [])
        self.assertAlmostEqual(res["times"][0]["ratio_b_over_a"], 100.0)
        self.assertIn("not judged", conf.format_compare(res))

    def test_items_present_in_one_file_only(self) -> None:
        a = sample_report()
        b = copy.deepcopy(a)
        b["expected_values"]["entries"].pop()
        res = conf.compare_reports(a, b)
        self.assertEqual(res["only_in_a"], ["expected_values:gas_x[0] g:p Final"])
        self.assertEqual(res["only_in_b"], [])

    def test_compare_exit_code_follows_outcomes_only(self) -> None:
        a = sample_report()
        b = copy.deepcopy(a)
        b["timing"][0]["wall_s"] = 500.0
        with tempfile.TemporaryDirectory() as d:
            pa, pb = Path(d) / "a.json", Path(d) / "b.json"
            pa.write_text(json.dumps(a))
            pb.write_text(json.dumps(b))
            args = argparse.Namespace(compare=[str(pa), str(pb)])
            self.assertEqual(conf.cmd_conformance(args), 0)
            b["scorecard"]["items"][0]["outcome"] = conf.NOT_MEETS
            pb.write_text(json.dumps(b))
            self.assertEqual(conf.cmd_conformance(args), 1)
            pb.write_text(json.dumps({"schema": "other"}))
            self.assertEqual(conf.cmd_conformance(args), 2)

    def test_table_has_counts_and_not_run_and_no_verdict_words(self) -> None:
        text = conf.format_table(sample_report())
        self.assertIn("scorecard", text)
        self.assertIn("not run: gpu_selftest (the omp-gpu helper is not installed)", text)
        self.assertIn("overall: meets criterion", text)
        self.assertNotIn("PASS", text)
        self.assertNotIn("FAIL", text)

    def test_command_line_for_the_binary(self) -> None:
        args = argparse.Namespace(
            profile="package", budget_min=7, no_gpu=True, no_timing=False, slow=True, only="el_", note="n"
        )
        cmd = conf.build_command(Path("omp-cli"), args)
        self.assertEqual(cmd[1:6], ["conformance", "run", "--profile", "package", "--out"])
        self.assertIn("-", cmd)
        for token in ("--budget-min", "7", "--no-gpu", "--slow", "--only", "el_", "--note", "n"):
            self.assertIn(token, cmd)
        self.assertNotIn("--no-timing", cmd)

    def test_parser_is_registered(self) -> None:
        import dev

        args = dev.build_parser().parse_args(["conformance", "--profile", "quick", "--dry-run"])
        self.assertEqual(args.profile, "quick")
        self.assertTrue(args.dry_run)


if __name__ == "__main__":
    unittest.main()
