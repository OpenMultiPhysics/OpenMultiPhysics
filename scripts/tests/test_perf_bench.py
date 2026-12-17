"""Unit tests for scripts/perf_bench.py (standard-library unittest only)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import perf_bench  # noqa: E402


SAMPLE_MACOS_TIME = """\
warning: transient mesh note on stderr
       16.42 real        28.15 user        63.60 sys
           492830720  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
              123456  page reclaims
                   4  page faults
                   0  swaps
                   0  block input operations
                  12  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
               42000  voluntary context switches
               18500  involuntary context switches
         98765432100  instructions retired
         45678901234  cycles elapsed
           430964736  peak memory footprint
"""

SAMPLE_LINUX_TIME = """\
\tCommand being timed: "target/release/omp-cli run cfd_drone"
\tUser time (seconds): 12.34
\tSystem time (seconds): 1.56
\tPercent of CPU this job got: 142%
\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:09.78
\tAverage shared text size (kbytes): 0
\tAverage unshared data size (kbytes): 0
\tAverage stack size (kbytes): 0
\tAverage total size (kbytes): 0
\tMaximum resident set size (kbytes): 524288
\tAverage resident set size (kbytes): 0
\tMajor (requiring I/O) page faults: 0
\tMinor (reclaiming a frame) page faults: 45123
\tExit status: 0
"""

SAMPLE_LINUX_TIME_HOURS = """\
\tUser time (seconds): 4120.50
\tSystem time (seconds): 88.25
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03
\tMaximum resident set size (kbytes): 1048576
"""

SAMPLE_OMP_LOG_GPU = """\
== Quadrotor Hover CFD (Transient)
   log: profile: release (opt-level=1)
   log: progress 25% | CPU (12%): 45.2 steps/s | GPU (48%): 38.4 MLUPs
   log: progress 50% | CPU (14%): 46.0 steps/s | GPU (56%): 41.6 MLUPs
   log: progress 100% | CPU (10%): 44.8 steps/s | GPU (52%): 40.0 MLUPs
   log: time stepping done: 120 frames stored, 9.45 s of solver time
   log: solver: mean real-time factor 152.400 (wall time / simulated time; mechanics only 0.720)
   log: time per domain: cfd 8.12 s (85.9%), mechanics 980 ms (10.4%), control 350000 us (3.7%)
-- case 'default': 9.62 s wall, coords 42
   120 samples, t_end = 0.0600
"""

SAMPLE_OMP_LOG_A2_NOT_REPORTED = """\
== Gearbox Splash SPH (Transient)
   log: progress 50% | CPU (64% = 42% user + 22% sys): 120 steps/s | GPU (n/a): not reported
   log: progress 100% | CPU (60% = 40% user + 20% sys): 125 steps/s | GPU: not reported
   log: time stepping done: 80 frames stored, 1.85 s of solver time
   log: solver: mean real-time factor 1.850 (wall time / simulated time)
   log: solver: mechanics-only mean real-time factor 0.140
-- case 'default': 1.92 s wall, coords 18
"""

SAMPLE_OMP_LOG_IDLE_AND_ERROR = """\
== Broken Model (Transient)
   log: progress 10% | CPU (18%): 1.20k steps/s | GPU (0%): idle
-- case 'default': 0.50 s wall, coords 6
   ERROR: singular Jacobian at t = 0.012 s
"""

SAMPLE_OMP_INFO = """\
OpenMultiPhysics 0.6.3
Project Chrono develop (library 11.0.0)
Build profile: dist (opt-level=3, omp-core opt-level=3)
PDE matrix engine: accelerate
PDE GPU: Apple M4 Max (Metal, IntegratedGpu, f32+refinement)
SPH GPU: available (Apple M4 Max)
"""


class TestTimeParsing(unittest.TestCase):
    def test_parse_macos_time_l(self) -> None:
        parsed = perf_bench.parse_time_output(SAMPLE_MACOS_TIME)
        self.assertEqual(parsed["parser"], "macos")
        self.assertAlmostEqual(parsed["wall_s"], 16.42, places=4)
        self.assertAlmostEqual(parsed["user_s"], 28.15, places=4)
        self.assertAlmostEqual(parsed["sys_s"], 63.60, places=4)
        self.assertAlmostEqual(parsed["peak_rss_mb"], 470.0, places=2)
        self.assertAlmostEqual(parsed["peak_footprint_mb"], 411.0, places=2)

    def test_parse_linux_time_v(self) -> None:
        parsed = perf_bench.parse_time_output(SAMPLE_LINUX_TIME)
        self.assertEqual(parsed["parser"], "linux")
        self.assertAlmostEqual(parsed["wall_s"], 9.78, places=4)
        self.assertAlmostEqual(parsed["user_s"], 12.34, places=4)
        self.assertAlmostEqual(parsed["sys_s"], 1.56, places=4)
        self.assertAlmostEqual(parsed["peak_rss_mb"], 512.0, places=4)
        self.assertIsNone(parsed["peak_footprint_mb"])
        self.assertAlmostEqual(parsed["cpu_pct_rusage"], 142.0, places=2)

    def test_parse_linux_time_hours_format(self) -> None:
        parsed = perf_bench.parse_time_output(
            SAMPLE_LINUX_TIME_HOURS, platform_hint="linux"
        )
        self.assertAlmostEqual(parsed["wall_s"], 3723.0, places=4)
        self.assertAlmostEqual(parsed["peak_rss_mb"], 1024.0, places=4)


class TestOmpLogAndInfoParsing(unittest.TestCase):
    def test_parse_omp_log_gpu_and_domains(self) -> None:
        parsed = perf_bench.parse_omp_log(SAMPLE_OMP_LOG_GPU)
        self.assertAlmostEqual(parsed["solver_time_s"], 9.45, places=4)
        self.assertAlmostEqual(parsed["case_wall_s"], 9.62, places=4)
        self.assertEqual(parsed["frames_stored"], 120)
        self.assertEqual(parsed["samples"], 120)
        self.assertAlmostEqual(parsed["rtf"], 152.4, places=4)
        self.assertAlmostEqual(parsed["mechanics_rtf"], 0.72, places=4)
        self.assertAlmostEqual(parsed["gpu_pct"], 52.0, places=4)
        self.assertAlmostEqual(parsed["gpu_pct_max"], 56.0, places=4)
        self.assertEqual(parsed["gpu_status"], "active")
        self.assertAlmostEqual(parsed["gpu_mlups"], 40.0, places=4)
        self.assertAlmostEqual(parsed["cpu_pct"], 12.0, places=4)
        self.assertEqual(parsed["profile_log"], "release")
        self.assertEqual(parsed["opt_level_log"], "1")
        self.assertEqual(parsed["errors"], [])

        bd = parsed["domain_breakdown"]
        self.assertIsNotNone(bd)
        self.assertAlmostEqual(bd["cfd"], 8.12, places=4)
        self.assertAlmostEqual(bd["mechanics"], 0.98, places=4)
        self.assertAlmostEqual(bd["control"], 0.35, places=4)

    def test_parse_omp_log_not_reported_and_user_sys(self) -> None:
        parsed = perf_bench.parse_omp_log(SAMPLE_OMP_LOG_A2_NOT_REPORTED)
        self.assertEqual(parsed["gpu_status"], "not reported")
        self.assertIsNone(parsed["gpu_pct"])
        self.assertAlmostEqual(parsed["cpu_pct"], 62.0, places=4)
        self.assertAlmostEqual(parsed["cpu_user_pct"], 41.0, places=4)
        self.assertAlmostEqual(parsed["cpu_sys_pct"], 21.0, places=4)
        self.assertAlmostEqual(parsed["rtf"], 1.85, places=4)
        self.assertAlmostEqual(parsed["mechanics_rtf"], 0.14, places=4)

    def test_parse_omp_log_idle_and_error(self) -> None:
        parsed = perf_bench.parse_omp_log(SAMPLE_OMP_LOG_IDLE_AND_ERROR)
        self.assertEqual(parsed["gpu_status"], "idle")
        self.assertAlmostEqual(parsed["gpu_pct"], 0.0, places=4)
        self.assertEqual(parsed["errors"], ["singular Jacobian at t = 0.012 s"])

    def test_parse_omp_log_ignores_device_info_gpu_lines(self) -> None:
        log = (
            "PDE GPU: unavailable (no GPU adapter)\n"
            "SPH GPU: unavailable (CPU fallback)\n"
            "   log: progress 50% | CPU (30%): 100 steps/s | GPU (0%): idle\n"
        )
        parsed = perf_bench.parse_omp_log(log)
        self.assertEqual(parsed["gpu_status"], "idle")
        self.assertAlmostEqual(parsed["gpu_pct"], 0.0, places=4)

    def test_parse_omp_info_and_path_fallback(self) -> None:
        info = perf_bench.parse_omp_info(SAMPLE_OMP_INFO)
        self.assertEqual(info["version"], "0.6.3")
        self.assertEqual(info["profile"], "dist")
        self.assertEqual(info["opt_level"], "3")
        self.assertEqual(info["omp_core_opt_level"], "3")
        self.assertEqual(info["pde_matrix_engine"], "accelerate")

        alt = perf_bench.parse_omp_info("Build: release (opt-level 1)\n")
        self.assertEqual(alt["profile"], "release")
        self.assertEqual(alt["opt_level"], "1")

        fallback = perf_bench.parse_omp_info(
            "OpenMultiPhysics 0.6.3\n",
            binary_path=Path("/repo/target/release/omp-cli"),
        )
        self.assertEqual(fallback["profile"], "release")
        self.assertIsNone(fallback["opt_level"])


class TestAggregationAndDiff(unittest.TestCase):
    def _make_payload(
        self,
        name: str,
        commit: str,
        profile: str,
        wankel_wall: float,
        wankel_sys: float,
        wankel_rss: float,
        wankel_fp: float | None,
        drone_wall: float,
        drone_gpu: float,
        save_mb: float | None = None,
        save_oh: float | None = None,
    ) -> dict:
        wankel_entry = {
            "demo": "gas_engine_wankel_4rotor",
            "status": "ok",
            "repeats_ok": 3,
            "repeats_total": 3,
            "median": {
                "wall_s": wankel_wall,
                "user_s": 12.0,
                "sys_s": wankel_sys,
                "peak_rss_mb": wankel_rss,
                "peak_footprint_mb": wankel_fp,
                "gpu_pct": 0.0,
                "gpu_status": "idle",
            },
        }
        if save_mb is not None:
            wankel_entry["save"] = {
                "status": "ok",
                "file_size_mb": save_mb,
                "overhead_s": save_oh,
            }
        return {
            "schema_version": 1,
            "name": name,
            "git": {"short_commit": commit, "dirty": False},
            "binary": {"profile": profile, "opt_level": "1"},
            "machine": {"cpu_count": 14, "load_avg_start": [1.5, 1.4, 1.2], "busy_warning": False},
            "results": {
                "gas_engine_wankel_4rotor": wankel_entry,
                "cfd_drone": {
                    "demo": "cfd_drone",
                    "status": "ok",
                    "repeats_ok": 3,
                    "repeats_total": 3,
                    "median": {
                        "wall_s": drone_wall,
                        "user_s": 2.0,
                        "sys_s": 0.4,
                        "peak_rss_mb": 600.0,
                        "peak_footprint_mb": 540.0 if wankel_fp is not None else None,
                        "gpu_pct": drone_gpu,
                        "gpu_status": "active",
                    },
                },
            },
        }

    def test_aggregate_runs_and_save_summary(self) -> None:
        runs = [
            {
                "status": "ok",
                "wall_s": 10.0,
                "user_s": 15.0,
                "sys_s": 1.0,
                "peak_rss_mb": 400.0,
                "peak_footprint_mb": 350.0,
                "gpu_pct": 50.0,
                "gpu_status": "active",
                "domain_breakdown": {"cfd": 8.0, "mechanics": 2.0},
            },
            {
                "status": "ok",
                "wall_s": 8.0,
                "user_s": 14.0,
                "sys_s": 0.8,
                "peak_rss_mb": 420.0,
                "peak_footprint_mb": 360.0,
                "gpu_pct": 56.0,
                "gpu_status": "active",
                "domain_breakdown": {"cfd": 6.4, "mechanics": 1.6},
            },
            {
                "status": "ok",
                "wall_s": 9.0,
                "user_s": 14.5,
                "sys_s": 0.9,
                "peak_rss_mb": 410.0,
                "peak_footprint_mb": 355.0,
                "gpu_pct": 53.0,
                "gpu_status": "active",
                "domain_breakdown": {"cfd": 7.2, "mechanics": 1.8},
            },
        ]
        agg = perf_bench.aggregate_runs("cfd_drone", runs)
        self.assertEqual(agg["status"], "ok")
        self.assertEqual(agg["repeats_ok"], 3)
        self.assertAlmostEqual(agg["median"]["wall_s"], 9.0, places=4)
        self.assertAlmostEqual(agg["min"]["wall_s"], 8.0, places=4)
        self.assertAlmostEqual(agg["max"]["wall_s"], 10.0, places=4)
        self.assertAlmostEqual(agg["median"]["domain_breakdown"]["cfd"], 7.2, places=4)

        save_summary = perf_bench.build_save_summary(
            {
                "status": "ok",
                "file_size_mb": 128.5,
                "wall_s": 12.5,
                "peak_rss_mb": 780.0,
                "peak_footprint_mb": 700.0,
                "errors": [],
            },
            agg["median"],
        )
        self.assertAlmostEqual(save_summary["file_size_mb"], 128.5, places=3)
        self.assertAlmostEqual(save_summary["overhead_s"], 3.5, places=4)
        self.assertAlmostEqual(save_summary["peak_rss_overhead_mb"], 370.0, places=4)
        self.assertAlmostEqual(save_summary["peak_footprint_overhead_mb"], 345.0, places=4)

    def test_diff_plain_and_markdown_tables(self) -> None:
        before = self._make_payload(
            "before", "aaaa111", "release", 16.0, 63.6, 500.0, 440.0, 10.0, 45.0, 236.0, 7.0
        )
        after = self._make_payload(
            "after", "bbbb222", "release", 6.4, 0.3, 450.0, 396.0, 7.5, 72.0, 236.0, 1.5
        )
        rows = perf_bench.compute_diff_rows(before, after)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["speedup_pct"], 60.0, places=2)
        self.assertAlmostEqual(rows[0]["speedup_factor"], 2.5, places=4)
        self.assertAlmostEqual(rows[0]["rss_delta_pct"], -10.0, places=2)
        self.assertAlmostEqual(rows[0]["footprint_delta_pct"], -10.0, places=2)

        plain = perf_bench.format_diff(before, after, markdown=False)
        self.assertIn("gas_engine_wankel_4rotor", plain)
        self.assertIn("+60.0% (2.50x)", plain)
        self.assertIn("-10.0%", plain)
        self.assertIn("45% -> 72%", plain)
        self.assertIn("Footprint (MB)", plain)
        self.assertIn("Save (MB)", plain)
        self.assertIn("Geomean speedup:", plain)

        md = perf_bench.format_diff(before, after, markdown=True)
        md_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
        self.assertEqual(len(md_lines), 4)  # header, separator, 2 models
        self.assertIn("| Model | Wall (s) | Speedup |", md_lines[0])
        self.assertIn("---:", md_lines[1])

    def test_cli_diff_subcommand_and_demo_resolution(self) -> None:
        self.assertEqual(len(perf_bench.DEFAULT_DEMOS), 12)
        self.assertEqual(
            perf_bench._resolve_demos(["a,b", "c", "a"], None), ["a", "b", "c"]
        )
        self.assertEqual(
            perf_bench._resolve_demos(None, "fast"), list(perf_bench.SUBSETS["fast"])
        )

        before = self._make_payload(
            "pre", "1111111", "release", 10.0, 5.0, 300.0, None, 8.0, 50.0
        )
        after = self._make_payload(
            "post", "2222222", "release", 5.0, 1.0, 270.0, None, 6.0, 75.0
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "pre.json").write_text(json.dumps(before), encoding="utf-8")
            (tdir / "post.json").write_text(json.dumps(after), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = perf_bench.main(["diff", "pre", "post", "--md", "--save-dir", tmp])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("| gas_engine_wankel_4rotor |", out)
            self.assertIn("+50.0% (2.00x)", out)
            self.assertNotIn("Footprint (MB)", out)
            self.assertNotIn("Save (MB)", out)


if __name__ == "__main__":
    unittest.main()
