#!/usr/bin/env python3
"""Local performance benchmark runner and comparator for OpenMultiPhysics.

Runs a curated set of OpenMultiPhysics example models through `omp-cli`, wrapping
each invocation with `/usr/bin/time -l` (macOS) or `/usr/bin/time -v` (Linux) to
capture wall time, user/system CPU time, peak RSS, macOS peak memory footprint,
GPU utilization, solver time, real-time factor, per-domain timing breakdowns,
and optional `.ompr` save file size and save overhead.

Results are written as JSON under `TEST_OUTPUT/perf/<name>.json` and compared
with the `diff` subcommand. This is a standalone local tool using only the
Python 3 standard library.

Usage:
  python3 scripts/perf_bench.py run baseline
  python3 scripts/perf_bench.py run quick --subset fast --repeats 1
  python3 scripts/perf_bench.py run after --demos gas_engine_wankel_4rotor sph_gearbox_splash_3d --with-save
  python3 scripts/perf_bench.py diff baseline after
  python3 scripts/perf_bench.py diff baseline after --md
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAVE_DIR = REPO_ROOT / "TEST_OUTPUT" / "perf"
DEFAULT_BINARY = Path("target/release/omp-cli")
BYTES_PER_MIB = 1024.0 * 1024.0

# Default 12-model local performance benchmark suite covering CPU multi-threading,
# gas dynamics, SPH, vibro-acoustics, magnetics, GPU LBM CFD, FE frequency response,
# additive/welding thermo-mechanics, robotics, and power-electronics circuits.
DEFAULT_DEMOS: tuple[str, ...] = (
    "gas_engine_wankel_4rotor",
    "gas_engine_i4_ecu",
    "sph_gearbox_splash_3d",
    "vac_plate_cavity",
    "mag_motor_torque_vib",
    "cfd_drone",
    "cfd_viv_2d",
    "cfd_flex_wing",
    "wbm_gearbox",
    "mfg_tjoint_weld_distortion",
    "robot_arm6_pick_place",
    "el_sst_ev_dcfc",
)

SUBSETS: dict[str, tuple[str, ...]] = {
    "all": DEFAULT_DEMOS,
    "fast": (
        "sph_gearbox_splash_3d",
        "gas_engine_i4_ecu",
        "vac_plate_cavity",
        "cfd_viv_2d",
        "el_sst_ev_dcfc",
    ),
    "cpu": (
        "gas_engine_wankel_4rotor",
        "gas_engine_i4_ecu",
        "sph_gearbox_splash_3d",
        "vac_plate_cavity",
        "mag_motor_torque_vib",
        "robot_arm6_pick_place",
        "el_sst_ev_dcfc",
    ),
    "gpu": (
        "cfd_drone",
        "cfd_viv_2d",
        "cfd_flex_wing",
    ),
    "memory": (
        "wbm_gearbox",
        "mfg_tjoint_weld_distortion",
        "gas_engine_i4_ecu",
        "mag_motor_torque_vib",
    ),
}

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_RE_MAC_TIMES = re.compile(
    r"^\s*([0-9:.]+)\s+real\s+([0-9:.]+)\s+user\s+([0-9:.]+)\s+sys\s*$"
)
_RE_MAC_RSS = re.compile(r"^\s*([0-9]+)\s+maximum resident set size\s*$")
_RE_MAC_FOOTPRINT = re.compile(r"^\s*([0-9]+)\s+peak memory footprint\s*$")

_RE_LINUX_USER = re.compile(r"^\s*User time \(seconds\):\s*([0-9.]+)\s*$")
_RE_LINUX_SYS = re.compile(r"^\s*System time \(seconds\):\s*([0-9.]+)\s*$")
_RE_LINUX_WALL = re.compile(
    r"^\s*Elapsed \(wall clock\) time \([^)]*\):\s*([0-9:.]+)\s*$"
)
_RE_LINUX_RSS = re.compile(
    r"^\s*Maximum resident set size \(kbytes\):\s*([0-9]+)\s*$"
)
_RE_LINUX_CPU_PCT = re.compile(
    r"^\s*Percent of CPU this job got:\s*([0-9.]+)%\s*$"
)

_RE_CASE_WALL = re.compile(r"--\s*case\s+'[^']*':\s*([0-9]+(?:\.[0-9]+)?)\s*s\s+wall")
_RE_SOLVER_TIME = re.compile(
    r"time stepping done:\s*([0-9]+)\s+frames stored,\s*([0-9]+(?:\.[0-9]+)?)\s*s\s+of solver time"
)
_RE_SOLVER_TIME_ALT = re.compile(
    r"\bsolver time\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*s\b", re.IGNORECASE
)
_RE_RTF_PRIMARY = re.compile(
    r"mean real-time factor\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
    re.IGNORECASE,
)
_RE_RTF_MECHANICS = re.compile(
    r"mechanics(?:[- ]only)?(?:\s+mean\s+real-time\s+factor|\s+rtf)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
    re.IGNORECASE,
)
_RE_GPU_PROGRESS = re.compile(
    r"(?:GPU\s*\(\s*(?:([0-9]+(?:\.[0-9]+)?)%|(n/a|-))\s*\)|\|\s*GPU)\s*:\s*([^\r\n|]+)",
    re.IGNORECASE,
)
_RE_GPU_MLUPS = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*MLUPs", re.IGNORECASE)
_RE_CPU_PROGRESS = re.compile(
    r"CPU\s*\(\s*([0-9]+(?:\.[0-9]+)?)%(?:[^)]*)\)",
    re.IGNORECASE,
)
_RE_CPU_USER_SYS = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)%\s*user\b[^0-9\r\n|]*([0-9]+(?:\.[0-9]+)?)%\s*sys\b",
    re.IGNORECASE,
)
_RE_DOMAIN_LINE = re.compile(
    r"(?:time per domain|domain times?)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_RE_DOMAIN_ITEM = re.compile(
    r"([A-Za-z][A-Za-z0-9_/-]*)\s*(?:[:=]\s*|\s+)([0-9]+(?:\.[0-9]+)?)\s*(s|ms|us|µs)\b",
    re.IGNORECASE,
)
_RE_SAMPLES = re.compile(
    r"^\s*([0-9]+)\s+samples,\s*t_end\s*=\s*([0-9eE.+-]+)\s*$"
)
_RE_ERROR_LINE = re.compile(r"^\s*ERROR:\s*(.+)$")
_RE_PROFILE_LINE = re.compile(
    r"(?:(?:build\s+)?profile\s*[:=]|^build\s*:\s*)\s*([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_RE_OPT_LEVEL = re.compile(r"\bopt[-_ ]?level\s*(?:[:=]|\s)\s*([0-3sz])\b", re.IGNORECASE)
_RE_CORE_OPT_LEVEL = re.compile(
    r"\bomp[-_ ]core\s+opt[-_ ]?level\s*(?:[:=]|\s)\s*([0-3sz])\b", re.IGNORECASE
)


def parse_elapsed_time(token: str) -> Optional[float]:
    """Parse seconds from `S.ss`, `M:SS.ss`, or `H:MM:SS(.ss)`."""
    s = token.strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    except ValueError:
        return None
    return None


def parse_time_output(
    stderr: str, platform_hint: Optional[str] = None
) -> dict[str, Any]:
    """Parse `/usr/bin/time -l` (macOS) or `/usr/bin/time -v` (Linux) output.

    All memory values are returned in MiB (`bytes / 1024^2` on macOS,
    `kbytes / 1024` on Linux).
    """
    hint = (platform_hint or "").lower()
    if not hint:
        if "Maximum resident set size (kbytes):" in stderr or "User time (seconds):" in stderr:
            hint = "linux"
        elif "maximum resident set size" in stderr or " real " in stderr:
            hint = "macos"

    wall_s: Optional[float] = None
    user_s: Optional[float] = None
    sys_s: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    peak_footprint_mb: Optional[float] = None
    cpu_pct_rusage: Optional[float] = None
    parser_used = "unknown"

    if hint in ("darwin", "macos", "mac"):
        for line in stderr.splitlines():
            m = _RE_MAC_TIMES.match(line)
            if m:
                wall_s = parse_elapsed_time(m.group(1))
                user_s = parse_elapsed_time(m.group(2))
                sys_s = parse_elapsed_time(m.group(3))
                parser_used = "macos"
                continue
            m = _RE_MAC_RSS.match(line)
            if m:
                peak_rss_mb = int(m.group(1)) / BYTES_PER_MIB
                parser_used = "macos"
                continue
            m = _RE_MAC_FOOTPRINT.match(line)
            if m:
                peak_footprint_mb = int(m.group(1)) / BYTES_PER_MIB
                parser_used = "macos"
                continue
    elif hint.startswith("linux"):
        for line in stderr.splitlines():
            m = _RE_LINUX_USER.match(line)
            if m:
                user_s = float(m.group(1))
                parser_used = "linux"
                continue
            m = _RE_LINUX_SYS.match(line)
            if m:
                sys_s = float(m.group(1))
                parser_used = "linux"
                continue
            m = _RE_LINUX_WALL.match(line)
            if m:
                wall_s = parse_elapsed_time(m.group(1))
                parser_used = "linux"
                continue
            m = _RE_LINUX_RSS.match(line)
            if m:
                peak_rss_mb = int(m.group(1)) / 1024.0
                parser_used = "linux"
                continue
            m = _RE_LINUX_CPU_PCT.match(line)
            if m:
                cpu_pct_rusage = float(m.group(1))
                parser_used = "linux"
                continue

    return {
        "parser": parser_used,
        "wall_s": wall_s,
        "user_s": user_s,
        "sys_s": sys_s,
        "peak_rss_mb": peak_rss_mb,
        "peak_footprint_mb": peak_footprint_mb,
        "cpu_pct_rusage": cpu_pct_rusage,
    }


def _infer_profile_from_path(binary_path: Optional[Path]) -> Optional[str]:
    if binary_path is None:
        return None
    parts = [p.lower() for p in binary_path.parts]
    for candidate in ("dist", "release", "debug", "profiling", "bench"):
        if candidate in parts:
            return candidate
    return None


def parse_omp_info(
    stdout: str, binary_path: Optional[Path] = None
) -> dict[str, Any]:
    """Extract version, build profile, opt-level, and backend details from `omp-cli info`."""
    info: dict[str, Any] = {
        "version": None,
        "chrono": None,
        "profile": None,
        "opt_level": None,
        "omp_core_opt_level": None,
        "pde_matrix_engine": None,
        "pde_gpu": None,
        "sph_gpu": None,
    }
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("OpenMultiPhysics ") and info["version"] is None:
            info["version"] = ln.split(" ", 1)[1].strip()
        elif ln.startswith("Project Chrono ") and info["chrono"] is None:
            info["chrono"] = ln.split("Project Chrono ", 1)[1].strip()
        elif ln.startswith("PDE matrix engine:"):
            info["pde_matrix_engine"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("PDE GPU:"):
            info["pde_gpu"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("SPH GPU:"):
            info["sph_gpu"] = ln.split(":", 1)[1].strip()

        m_prof = _RE_PROFILE_LINE.search(ln)
        if m_prof and info["profile"] is None:
            info["profile"] = m_prof.group(1).lower()
        m_core = _RE_CORE_OPT_LEVEL.search(ln)
        if m_core and info["omp_core_opt_level"] is None:
            info["omp_core_opt_level"] = m_core.group(1)
        m_opt = _RE_OPT_LEVEL.search(ln)
        if m_opt and info["opt_level"] is None:
            # Avoid picking up omp-core's match if it was the only opt-level token.
            if not (m_core and m_opt.start() >= m_core.start() and m_opt.end() <= m_core.end()):
                info["opt_level"] = m_opt.group(1)

    if info["profile"] is None:
        info["profile"] = _infer_profile_from_path(binary_path)
    return info


def parse_domain_breakdown(text: str) -> dict[str, float]:
    """Parse `time per domain: mechanics 1.23 s (45%), gas 0.45 s` into `{domain: seconds}`."""
    breakdown: dict[str, float] = {}
    for m in _RE_DOMAIN_ITEM.finditer(text):
        name = m.group(1).strip().lower()
        val = float(m.group(2))
        unit = m.group(3).lower()
        if unit == "ms":
            val *= 1e-3
        elif unit in ("us", "µs"):
            val *= 1e-6
        breakdown[name] = breakdown.get(name, 0.0) + val
    return breakdown


def parse_omp_log(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse solver time, RTF, GPU/CPU utilization, domain breakdown, and errors from `omp-cli` output."""
    case_walls: list[float] = []
    solver_times: list[float] = []
    frames_total = 0
    rtf_primary: list[float] = []
    rtf_mechanics: list[float] = []
    gpu_pct_samples: list[float] = []
    gpu_mlups_samples: list[float] = []
    gpu_saw_active = False
    gpu_saw_not_reported = False
    gpu_saw_idle = False
    cpu_pct_samples: list[float] = []
    cpu_user_pct_samples: list[float] = []
    cpu_sys_pct_samples: list[float] = []
    domain_totals: dict[str, float] = {}
    errors: list[str] = []
    samples_total = 0
    profile_log: Optional[str] = None
    opt_level_log: Optional[str] = None

    combined = stdout if not stderr else f"{stdout}\n{stderr}"
    for line in combined.splitlines():
        m_err = _RE_ERROR_LINE.match(line)
        if m_err:
            errors.append(m_err.group(1).strip())

        m_cw = _RE_CASE_WALL.search(line)
        if m_cw:
            case_walls.append(float(m_cw.group(1)))

        m_st = _RE_SOLVER_TIME.search(line)
        if m_st:
            frames_total += int(m_st.group(1))
            solver_times.append(float(m_st.group(2)))
        else:
            m_st_alt = _RE_SOLVER_TIME_ALT.search(line)
            if m_st_alt:
                solver_times.append(float(m_st_alt.group(1)))

        m_samp = _RE_SAMPLES.match(line)
        if m_samp:
            samples_total += int(m_samp.group(1))

        lower = line.lower()
        if "real-time factor" in lower or "mechanics" in lower:
            m_mech = _RE_RTF_MECHANICS.search(line)
            is_mech_only_line = bool(
                re.search(
                    r"(?:mechanics[- ]only\s+mean\s+real-time\s+factor|mean\s+real-time\s+factor\s*\(\s*mechanics[- ]only\s*\))",
                    lower,
                )
            )
            if m_mech and ("real-time factor" in lower or "rtf" in lower):
                rtf_mechanics.append(float(m_mech.group(1)))
            if not is_mech_only_line:
                m_rtf = _RE_RTF_PRIMARY.search(line)
                if m_rtf:
                    rtf_primary.append(float(m_rtf.group(1)))

        m_gpu = _RE_GPU_PROGRESS.search(line)
        if m_gpu:
            pct_str = m_gpu.group(1)
            na_str = m_gpu.group(2)
            tail = m_gpu.group(3).strip()
            tail_low = tail.lower()
            m_mlups = _RE_GPU_MLUPS.search(tail)
            if m_mlups:
                gpu_mlups_samples.append(float(m_mlups.group(1)))
                gpu_saw_active = True
            if "not reported" in tail_low or na_str is not None:
                gpu_saw_not_reported = True
            elif "idle" in tail_low and (pct_str is None or float(pct_str) == 0.0):
                gpu_saw_idle = True
            else:
                gpu_saw_active = True

            if pct_str is not None and "not reported" not in tail_low:
                pct_val = float(pct_str)
                gpu_pct_samples.append(pct_val)
                if pct_val > 0.0:
                    gpu_saw_active = True

        m_cpu = _RE_CPU_PROGRESS.search(line)
        if m_cpu:
            cpu_pct_samples.append(float(m_cpu.group(1)))
        m_us = _RE_CPU_USER_SYS.search(line)
        if m_us:
            cpu_user_pct_samples.append(float(m_us.group(1)))
            cpu_sys_pct_samples.append(float(m_us.group(2)))

        m_dom = _RE_DOMAIN_LINE.search(line)
        if m_dom:
            parsed = parse_domain_breakdown(m_dom.group(1))
            for k, v in parsed.items():
                domain_totals[k] = domain_totals.get(k, 0.0) + v

        if profile_log is None:
            m_p = _RE_PROFILE_LINE.search(line)
            if m_p:
                profile_log = m_p.group(1).lower()
        if opt_level_log is None:
            m_o = _RE_OPT_LEVEL.search(line)
            if m_o:
                opt_level_log = m_o.group(1)

    if gpu_saw_active:
        gpu_status = "active"
    elif gpu_saw_not_reported:
        gpu_status = "not reported"
    elif gpu_saw_idle:
        gpu_status = "idle"
    else:
        gpu_status = "none"

    return {
        "case_wall_s": sum(case_walls) if case_walls else None,
        "solver_time_s": sum(solver_times) if solver_times else None,
        "frames_stored": frames_total if frames_total > 0 else None,
        "samples": samples_total if samples_total > 0 else None,
        "rtf": statistics.fmean(rtf_primary) if rtf_primary else None,
        "mechanics_rtf": statistics.fmean(rtf_mechanics) if rtf_mechanics else None,
        "gpu_pct": statistics.fmean(gpu_pct_samples) if gpu_pct_samples else None,
        "gpu_pct_max": max(gpu_pct_samples) if gpu_pct_samples else None,
        "gpu_status": gpu_status,
        "gpu_mlups": statistics.fmean(gpu_mlups_samples) if gpu_mlups_samples else None,
        "cpu_pct": statistics.fmean(cpu_pct_samples) if cpu_pct_samples else None,
        "cpu_user_pct": (
            statistics.fmean(cpu_user_pct_samples) if cpu_user_pct_samples else None
        ),
        "cpu_sys_pct": (
            statistics.fmean(cpu_sys_pct_samples) if cpu_sys_pct_samples else None
        ),
        "domain_breakdown": domain_totals or None,
        "profile_log": profile_log,
        "opt_level_log": opt_level_log,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# System / git / binary metadata collection
# ---------------------------------------------------------------------------


def _run_capture(
    cmd: Sequence[str], cwd: Optional[Path] = None, timeout: float = 10.0
) -> Optional[str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def collect_git_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    commit = _run_capture(["git", "rev-parse", "HEAD"], cwd=repo_root)
    short_commit = _run_capture(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    branch = _run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    porcelain = _run_capture(["git", "status", "--porcelain"], cwd=repo_root)
    chrono_dir = repo_root / "chrono"
    chrono_commit = (
        _run_capture(["git", "rev-parse", "--short", "HEAD"], cwd=chrono_dir)
        if chrono_dir.is_dir()
        else None
    )
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "dirty": bool(porcelain) if porcelain is not None else None,
        "chrono_commit": chrono_commit,
    }


def _get_load_avg() -> Optional[list[float]]:
    if hasattr(os, "getloadavg"):
        try:
            return [round(v, 2) for v in os.getloadavg()]
        except OSError:
            return None
    return None


def collect_machine_info() -> dict[str, Any]:
    sys_name = platform.system()
    cpu_count = os.cpu_count()
    cpu_model: Optional[str] = None
    memory_gb: Optional[float] = None

    if sys_name == "Darwin":
        cpu_model = _run_capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem_raw = _run_capture(["sysctl", "-n", "hw.memsize"])
        if mem_raw and mem_raw.isdigit():
            memory_gb = round(int(mem_raw) / (1024.0**3), 2)
    elif sys_name == "Linux":
        try:
            for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.lower().startswith("model name") and ":" in ln:
                    cpu_model = ln.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        try:
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemTotal:"):
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        memory_gb = round(int(parts[1]) / (1024.0**2), 2)
                    break
        except OSError:
            pass

    load_start = _get_load_avg()
    busy_warning = False
    if load_start and cpu_count:
        busy_warning = load_start[0] > max(2.0, cpu_count * 0.5)

    return {
        "platform": platform.platform(),
        "system": sys_name,
        "arch": platform.machine(),
        "cpu_count": cpu_count,
        "cpu_model": cpu_model,
        "memory_gb": memory_gb,
        "load_avg_start": load_start,
        "load_avg_end": None,
        "busy_warning": busy_warning,
    }


def collect_binary_info(binary: Path) -> dict[str, Any]:
    out = _run_capture([str(binary), "info"], timeout=30.0) or ""
    parsed = parse_omp_info(out, binary_path=binary)
    parsed["path"] = str(binary)
    return parsed


# ---------------------------------------------------------------------------
# Execution & aggregation
# ---------------------------------------------------------------------------


def _time_wrapper_cmd(system: str) -> tuple[list[str], str]:
    time_bin = Path("/usr/bin/time")
    if time_bin.is_file() and os.access(time_bin, os.X_OK):
        if system == "Darwin":
            return [str(time_bin), "-l"], "macos"
        if system == "Linux":
            return [str(time_bin), "-v"], "linux"
    return [], "fallback"


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def run_single_invocation(
    binary: Path,
    demo: str,
    timeout_s: float,
    save_path: Optional[Path] = None,
    extra_env: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Execute one bounded `omp-cli run <demo>` wrapped with `/usr/bin/time`."""
    sys_name = platform.system()
    wrapper, platform_hint = _time_wrapper_cmd(sys_name)
    cmd = list(wrapper) + [str(binary), "run", demo]
    if save_path is not None:
        cmd.extend(["--save", str(save_path)])

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    t0 = time.monotonic()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code: Optional[int] = None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        start_new_session=(os.name == "posix"),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
        try:
            out_tail, err_tail = proc.communicate(timeout=1.0)
            stdout = out_tail or ""
            stderr = err_tail or ""
        except (OSError, subprocess.SubprocessError):
            pass
        exit_code = proc.returncode

    wall_monotonic = time.monotonic() - t0
    time_metrics = parse_time_output(
        stderr, platform_hint=platform_hint if platform_hint != "fallback" else None
    )
    log_metrics = parse_omp_log(stdout, stderr)

    wall_s = time_metrics["wall_s"] if time_metrics["wall_s"] is not None else wall_monotonic
    errors = list(log_metrics["errors"])
    if timed_out:
        status = "timeout"
        errors.append(f"timed out after {timeout_s:.1f}s")
    elif exit_code != 0 or errors:
        status = "error"
        if exit_code != 0 and not errors:
            errors.append(f"non-zero exit code {exit_code}")
    else:
        status = "ok"

    file_size_mb: Optional[float] = None
    if save_path is not None and save_path.is_file():
        file_size_mb = save_path.stat().st_size / BYTES_PER_MIB

    return {
        "status": status,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_s": round(wall_s, 4),
        "wall_monotonic_s": round(wall_monotonic, 4),
        "user_s": (
            round(time_metrics["user_s"], 4)
            if time_metrics["user_s"] is not None
            else None
        ),
        "sys_s": (
            round(time_metrics["sys_s"], 4)
            if time_metrics["sys_s"] is not None
            else None
        ),
        "peak_rss_mb": (
            round(time_metrics["peak_rss_mb"], 2)
            if time_metrics["peak_rss_mb"] is not None
            else None
        ),
        "peak_footprint_mb": (
            round(time_metrics["peak_footprint_mb"], 2)
            if time_metrics["peak_footprint_mb"] is not None
            else None
        ),
        "solver_time_s": (
            round(log_metrics["solver_time_s"], 4)
            if log_metrics["solver_time_s"] is not None
            else None
        ),
        "case_wall_s": (
            round(log_metrics["case_wall_s"], 4)
            if log_metrics["case_wall_s"] is not None
            else None
        ),
        "rtf": (
            round(log_metrics["rtf"], 4)
            if log_metrics["rtf"] is not None
            else None
        ),
        "mechanics_rtf": (
            round(log_metrics["mechanics_rtf"], 4)
            if log_metrics["mechanics_rtf"] is not None
            else None
        ),
        "gpu_pct": (
            round(log_metrics["gpu_pct"], 2)
            if log_metrics["gpu_pct"] is not None
            else None
        ),
        "gpu_pct_max": (
            round(log_metrics["gpu_pct_max"], 2)
            if log_metrics["gpu_pct_max"] is not None
            else None
        ),
        "gpu_status": log_metrics["gpu_status"],
        "gpu_mlups": (
            round(log_metrics["gpu_mlups"], 2)
            if log_metrics["gpu_mlups"] is not None
            else None
        ),
        "cpu_pct": (
            round(log_metrics["cpu_pct"], 2)
            if log_metrics["cpu_pct"] is not None
            else None
        ),
        "cpu_user_pct": (
            round(log_metrics["cpu_user_pct"], 2)
            if log_metrics["cpu_user_pct"] is not None
            else None
        ),
        "cpu_sys_pct": (
            round(log_metrics["cpu_sys_pct"], 2)
            if log_metrics["cpu_sys_pct"] is not None
            else None
        ),
        "frames_stored": log_metrics["frames_stored"],
        "domain_breakdown": log_metrics["domain_breakdown"],
        "file_size_mb": round(file_size_mb, 3) if file_size_mb is not None else None,
        "errors": errors,
    }


_NUMERIC_FIELDS: tuple[str, ...] = (
    "wall_s",
    "user_s",
    "sys_s",
    "peak_rss_mb",
    "peak_footprint_mb",
    "solver_time_s",
    "case_wall_s",
    "rtf",
    "mechanics_rtf",
    "gpu_pct",
    "gpu_pct_max",
    "gpu_mlups",
    "cpu_pct",
    "cpu_user_pct",
    "cpu_sys_pct",
)


def aggregate_runs(demo: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute median, min, and max summaries over successful repeat runs."""
    ok_runs = [r for r in runs if r.get("status") == "ok"]
    if ok_runs:
        status = "ok"
    elif any(r.get("timed_out") for r in runs):
        status = "timeout"
    else:
        status = "error"

    med: dict[str, Any] = {}
    mn: dict[str, Any] = {}
    mx: dict[str, Any] = {}

    for field in _NUMERIC_FIELDS:
        vals = [r[field] for r in ok_runs if r.get(field) is not None]
        if vals:
            med[field] = round(float(statistics.median(vals)), 4)
            mn[field] = round(float(min(vals)), 4)
            mx[field] = round(float(max(vals)), 4)
        else:
            med[field] = None
            mn[field] = None
            mx[field] = None

    # GPU status precedence: active > not reported > idle > none
    gpu_statuses = [r.get("gpu_status", "none") for r in ok_runs]
    if "active" in gpu_statuses:
        med["gpu_status"] = "active"
    elif "not reported" in gpu_statuses:
        med["gpu_status"] = "not reported"
    elif "idle" in gpu_statuses:
        med["gpu_status"] = "idle"
    else:
        med["gpu_status"] = "none"

    # Per-domain median breakdown across successful runs
    all_domains: set[str] = set()
    for r in ok_runs:
        bd = r.get("domain_breakdown")
        if isinstance(bd, dict):
            all_domains.update(bd.keys())
    if all_domains:
        med["domain_breakdown"] = {
            dom: round(
                float(
                    statistics.median(
                        r["domain_breakdown"][dom]
                        for r in ok_runs
                        if isinstance(r.get("domain_breakdown"), dict)
                        and dom in r["domain_breakdown"]
                    )
                ),
                4,
            )
            for dom in sorted(all_domains)
        }
    else:
        med["domain_breakdown"] = None

    return {
        "demo": demo,
        "status": status,
        "repeats_ok": len(ok_runs),
        "repeats_total": len(runs),
        "median": med,
        "min": mn,
        "max": mx,
        "runs": runs,
    }


def build_save_summary(
    save_run: dict[str, Any], base_median: dict[str, Any]
) -> dict[str, Any]:
    """Summarize `--with-save` file size and time/memory overhead vs non-save median."""
    def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return round(a - b, 4)

    return {
        "status": save_run["status"],
        "file_size_mb": save_run.get("file_size_mb"),
        "wall_s": save_run.get("wall_s"),
        "overhead_s": _delta(save_run.get("wall_s"), base_median.get("wall_s")),
        "peak_rss_mb": save_run.get("peak_rss_mb"),
        "peak_rss_overhead_mb": _delta(
            save_run.get("peak_rss_mb"), base_median.get("peak_rss_mb")
        ),
        "peak_footprint_mb": save_run.get("peak_footprint_mb"),
        "peak_footprint_overhead_mb": _delta(
            save_run.get("peak_footprint_mb"), base_median.get("peak_footprint_mb")
        ),
        "errors": save_run.get("errors", []),
    }


# ---------------------------------------------------------------------------
# Diff & table formatting
# ---------------------------------------------------------------------------


def resolve_result_path(spec: str, save_dir: Path) -> Path:
    """Resolve a benchmark name or JSON file path."""
    direct = Path(spec)
    if direct.is_file():
        return direct
    for candidate in (save_dir / spec, save_dir / f"{spec}.json"):
        if candidate.is_file():
            return candidate
    available = (
        sorted(p.stem for p in save_dir.glob("*.json")) if save_dir.is_dir() else []
    )
    hint = f" (available in {save_dir}: {', '.join(available)})" if available else ""
    raise FileNotFoundError(f"benchmark result not found: {spec!r}{hint}")


def _pct_delta(before: Optional[float], after: Optional[float]) -> Optional[float]:
    if before is None or after is None or before <= 0.0:
        return None
    return ((after - before) / before) * 100.0


def _speedup(
    before: Optional[float], after: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    """Return `(speedup_pct, speedup_factor)` where positive % and >1.0x mean faster."""
    if before is None or after is None or before <= 0.0 or after <= 0.0:
        return None, None
    pct = ((before - after) / before) * 100.0
    factor = before / after
    return pct, factor


def compute_diff_rows(
    before_data: dict[str, Any], after_data: dict[str, Any]
) -> list[dict[str, Any]]:
    """Compute per-model comparison rows between two saved benchmark payloads."""
    before_res = before_data.get("results", {})
    after_res = after_data.get("results", {})
    ordered_demos: list[str] = list(before_res.keys())
    for d in after_res.keys():
        if d not in ordered_demos:
            ordered_demos.append(d)

    rows: list[dict[str, Any]] = []
    for demo in ordered_demos:
        b = before_res.get(demo)
        a = after_res.get(demo)
        bm = (b or {}).get("median") or {}
        am = (a or {}).get("median") or {}
        bs = (b or {}).get("save") or {}
        as_ = (a or {}).get("save") or {}

        wall_b = bm.get("wall_s")
        wall_a = am.get("wall_s")
        sp_pct, sp_fac = _speedup(wall_b, wall_a)

        rss_b = bm.get("peak_rss_mb")
        rss_a = am.get("peak_rss_mb")
        rss_delta = _pct_delta(rss_b, rss_a)

        fp_b = bm.get("peak_footprint_mb")
        fp_a = am.get("peak_footprint_mb")
        fp_delta = _pct_delta(fp_b, fp_a)

        rows.append(
            {
                "demo": demo,
                "status_before": (b or {}).get("status", "missing"),
                "status_after": (a or {}).get("status", "missing"),
                "wall_before": wall_b,
                "wall_after": wall_a,
                "speedup_pct": sp_pct,
                "speedup_factor": sp_fac,
                "user_before": bm.get("user_s"),
                "user_after": am.get("user_s"),
                "sys_before": bm.get("sys_s"),
                "sys_after": am.get("sys_s"),
                "rss_before": rss_b,
                "rss_after": rss_a,
                "rss_delta_pct": rss_delta,
                "footprint_before": fp_b,
                "footprint_after": fp_a,
                "footprint_delta_pct": fp_delta,
                "gpu_before": bm.get("gpu_pct"),
                "gpu_after": am.get("gpu_pct"),
                "gpu_status_before": bm.get("gpu_status"),
                "gpu_status_after": am.get("gpu_status"),
                "save_size_before": bs.get("file_size_mb"),
                "save_size_after": as_.get("file_size_mb"),
                "save_overhead_before": bs.get("overhead_s"),
                "save_overhead_after": as_.get("overhead_s"),
            }
        )
    return rows


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def _fmt_pair(
    b: Optional[float], a: Optional[float], digits: int = 2
) -> str:
    if b is None and a is None:
        return "-"
    return f"{_fmt_num(b, digits)} -> {_fmt_num(a, digits)}"


def _fmt_user_sys(u: Optional[float], s: Optional[float]) -> str:
    if u is None and s is None:
        return "-"
    return f"{_fmt_num(u, 1)}/{_fmt_num(s, 1)}"


def _fmt_gpu_one(pct: Optional[float], status: Optional[str]) -> str:
    if status == "not reported":
        return "n/r"
    if pct is not None and (status == "active" or pct > 0.0):
        return f"{pct:.0f}%"
    if status == "idle":
        return "idle"
    if pct is not None:
        return f"{pct:.0f}%"
    return "-"


def _fmt_signed_pct(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{val:+.1f}%"


def _fmt_speedup(pct: Optional[float], factor: Optional[float]) -> str:
    if pct is None or factor is None:
        return "-"
    return f"{pct:+.1f}% ({factor:.2f}x)"


def _meta_line(label: str, data: dict[str, Any]) -> str:
    name = data.get("name", "?")
    git = data.get("git") or {}
    commit = git.get("short_commit") or "?"
    if git.get("dirty"):
        commit += "-dirty"
    binary = data.get("binary") or {}
    prof = binary.get("profile") or "?"
    opt = binary.get("opt_level")
    prof_str = f"{prof} (opt={opt})" if opt else prof
    mach = data.get("machine") or {}
    load = mach.get("load_avg_start")
    load_str = f"load={load[0]:.1f}" if isinstance(load, list) and load else "load=?"
    busy = " [BUSY]" if mach.get("busy_warning") else ""
    return f"{label}: {name} | git={commit} | profile={prof_str} | {load_str}{busy}"


def format_diff(
    before_data: dict[str, Any],
    after_data: dict[str, Any],
    markdown: bool = False,
) -> str:
    """Format a comparison table (plain text or Markdown) between two benchmark runs."""
    rows = compute_diff_rows(before_data, after_data)
    show_footprint = any(
        r["footprint_before"] is not None or r["footprint_after"] is not None
        for r in rows
    )
    show_save = any(
        r["save_size_before"] is not None or r["save_size_after"] is not None
        for r in rows
    )

    headers = [
        "Model",
        "Wall (s)",
        "Speedup",
        "User/Sys (s)",
        "Peak RSS (MB)",
        "RSS Δ",
    ]
    align_right = [False, True, True, True, True, True]
    if show_footprint:
        headers.extend(["Footprint (MB)", "FP Δ"])
        align_right.extend([True, True])
    headers.append("GPU %")
    align_right.append(True)
    if show_save:
        headers.extend(["Save (MB)", "Save OH (s)"])
        align_right.extend([True, True])

    table_rows: list[list[str]] = []
    matched_factors: list[float] = []
    total_wall_b = 0.0
    total_wall_a = 0.0
    matched_count = 0
    max_rss_b: list[float] = []
    max_rss_a: list[float] = []
    max_fp_b: list[float] = []
    max_fp_a: list[float] = []

    for r in rows:
        if r["status_before"] == "ok" and r["status_after"] == "ok":
            if r["wall_before"] is not None and r["wall_after"] is not None:
                total_wall_b += r["wall_before"]
                total_wall_a += r["wall_after"]
                matched_count += 1
            if r["speedup_factor"] is not None and r["speedup_factor"] > 0.0:
                matched_factors.append(r["speedup_factor"])
            if r["rss_before"] is not None:
                max_rss_b.append(r["rss_before"])
            if r["rss_after"] is not None:
                max_rss_a.append(r["rss_after"])
            if r["footprint_before"] is not None:
                max_fp_b.append(r["footprint_before"])
            if r["footprint_after"] is not None:
                max_fp_a.append(r["footprint_after"])

        us_b = _fmt_user_sys(r["user_before"], r["sys_before"])
        us_a = _fmt_user_sys(r["user_after"], r["sys_after"])
        us_cell = "-" if us_b == "-" and us_a == "-" else f"{us_b} -> {us_a}"

        g_b = _fmt_gpu_one(r["gpu_before"], r["gpu_status_before"])
        g_a = _fmt_gpu_one(r["gpu_after"], r["gpu_status_after"])
        gpu_cell = "-" if g_b == "-" and g_a == "-" else f"{g_b} -> {g_a}"

        wall_cell = _fmt_pair(r["wall_before"], r["wall_after"], 2)
        if r["status_before"] != "ok" or r["status_after"] != "ok":
            wall_cell = f"{wall_cell} [{r['status_before']}->{r['status_after']}]"

        row_cells = [
            r["demo"],
            wall_cell,
            _fmt_speedup(r["speedup_pct"], r["speedup_factor"]),
            us_cell,
            _fmt_pair(r["rss_before"], r["rss_after"], 1),
            _fmt_signed_pct(r["rss_delta_pct"]),
        ]
        if show_footprint:
            row_cells.extend(
                [
                    _fmt_pair(r["footprint_before"], r["footprint_after"], 1),
                    _fmt_signed_pct(r["footprint_delta_pct"]),
                ]
            )
        row_cells.append(gpu_cell)
        if show_save:
            row_cells.extend(
                [
                    _fmt_pair(r["save_size_before"], r["save_size_after"], 1),
                    _fmt_pair(
                        r["save_overhead_before"], r["save_overhead_after"], 2
                    ),
                ]
            )
        table_rows.append(row_cells)

    out_lines: list[str] = [
        _meta_line("Before", before_data),
        _meta_line("After ", after_data),
        "",
    ]

    if markdown:
        out_lines.append("| " + " | ".join(headers) + " |")
        sep = ["---:" if right else "---" for right in align_right]
        out_lines.append("| " + " | ".join(sep) + " |")
        for cells in table_rows:
            out_lines.append("| " + " | ".join(cells) + " |")
    else:
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in table_rows))
            if table_rows
            else len(headers[i])
            for i in range(len(headers))
        ]

        def _fmt_row(cells: Sequence[str]) -> str:
            parts = []
            for i, cell in enumerate(cells):
                parts.append(cell.rjust(widths[i]) if align_right[i] else cell.ljust(widths[i]))
            return "  ".join(parts)

        out_lines.append(_fmt_row(headers))
        out_lines.append("  ".join("-" * w for w in widths))
        for cells in table_rows:
            out_lines.append(_fmt_row(cells))

    # Summary footer
    out_lines.append("")
    if matched_count > 0:
        tot_pct, tot_fac = _speedup(total_wall_b, total_wall_a)
        geomean = math.exp(sum(math.log(f) for f in matched_factors) / len(matched_factors)) if matched_factors else 1.0
        summary_parts = [
            f"Matched: {matched_count}/{len(rows)}",
            f"Total wall: {total_wall_b:.2f}s -> {total_wall_a:.2f}s ({_fmt_speedup(tot_pct, tot_fac)})",
            f"Geomean speedup: {geomean:.2f}x",
        ]
        if max_rss_b and max_rss_a:
            mb, ma = max(max_rss_b), max(max_rss_a)
            summary_parts.append(
                f"Max RSS: {mb:.1f} -> {ma:.1f} MB ({_fmt_signed_pct(_pct_delta(mb, ma))})"
            )
        if show_footprint and max_fp_b and max_fp_a:
            fb, fa = max(max_fp_b), max(max_fp_a)
            summary_parts.append(
                f"Max Footprint: {fb:.1f} -> {fa:.1f} MB ({_fmt_signed_pct(_pct_delta(fb, fa))})"
            )
        out_lines.append("Summary: " + " | ".join(summary_parts))
    else:
        out_lines.append("Summary: no matched successful models to aggregate.")

    out_lines.append(
        "Legend: Speedup positive % / >1.00x is faster; RSS Δ / FP Δ negative % is lower memory."
    )
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------


def _resolve_demos(
    demos_arg: Optional[list[str]], subset: Optional[str]
) -> list[str]:
    if demos_arg:
        resolved: list[str] = []
        for token in demos_arg:
            for item in token.split(","):
                item = item.strip()
                if item and item not in resolved:
                    resolved.append(item)
        if not resolved:
            raise ValueError("--demos produced an empty model list")
        return resolved
    if subset:
        if subset not in SUBSETS:
            valid = ", ".join(sorted(SUBSETS.keys()))
            raise ValueError(f"unknown --subset {subset!r}; valid choices: {valid}")
        return list(SUBSETS[subset])
    return list(DEFAULT_DEMOS)


def _resolve_binary(binary_spec: str) -> Path:
    p = Path(binary_spec)
    if p.is_file():
        return p.resolve()
    rel = REPO_ROOT / p
    if rel.is_file():
        return rel.resolve()
    return p


def _parse_extra_env(items: Optional[list[str]]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        env[k.strip()] = v
    return env


def cmd_run(args: argparse.Namespace) -> int:
    if args.repeats < 1:
        print("error: --repeats must be >= 1", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("error: --timeout must be > 0", file=sys.stderr)
        return 2

    try:
        demos = _resolve_demos(args.demos, args.subset)
        extra_env = _parse_extra_env(args.env)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    binary = _resolve_binary(args.binary)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        print(
            f"error: omp-cli binary not found or not executable: {binary}",
            file=sys.stderr,
        )
        return 2

    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = REPO_ROOT / save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / (
        args.name if args.name.endswith(".json") else f"{args.name}.json"
    )

    git_info = collect_git_info()
    machine_info = collect_machine_info()
    binary_info = collect_binary_info(binary)

    print(
        f"== perf_bench run '{args.name}' | {len(demos)} models x {args.repeats} repeats "
        f"| timeout={args.timeout}s | binary={binary}"
    )
    if machine_info.get("busy_warning"):
        print(
            f"   warning: machine load average at start is {machine_info['load_avg_start']} "
            f"(cpus={machine_info['cpu_count']}); timings may reflect contention"
        )

    results: dict[str, Any] = {}
    any_failed = False

    for idx, demo in enumerate(demos, start=1):
        print(f"[{idx}/{len(demos)}] {demo} ...", flush=True)
        runs: list[dict[str, Any]] = []
        for rep in range(1, args.repeats + 1):
            rec = run_single_invocation(
                binary=binary,
                demo=demo,
                timeout_s=args.timeout,
                save_path=None,
                extra_env=extra_env,
            )
            runs.append(rec)
            rss_str = f"{rec['peak_rss_mb']:.1f} MB" if rec["peak_rss_mb"] is not None else "-"
            fp_str = (
                f", fp {rec['peak_footprint_mb']:.1f} MB"
                if rec["peak_footprint_mb"] is not None
                else ""
            )
            gpu_str = _fmt_gpu_one(rec["gpu_pct"], rec["gpu_status"])
            print(
                f"   rep {rep}/{args.repeats}: {rec['status']} "
                f"wall={rec['wall_s']:.2f}s user={_fmt_num(rec['user_s'], 2)}s "
                f"sys={_fmt_num(rec['sys_s'], 2)}s rss={rss_str}{fp_str} gpu={gpu_str}",
                flush=True,
            )

        agg = aggregate_runs(demo, runs)
        if agg["status"] != "ok":
            any_failed = True

        if args.with_save:
            with tempfile.TemporaryDirectory(prefix="omp_perf_save_") as tmpdir:
                ompr_path = Path(tmpdir) / f"{demo}.ompr"
                save_rec = run_single_invocation(
                    binary=binary,
                    demo=demo,
                    timeout_s=args.timeout,
                    save_path=ompr_path,
                    extra_env=extra_env,
                )
            agg["save"] = build_save_summary(save_rec, agg["median"])
            print(
                f"   --save: {agg['save']['status']} "
                f"size={_fmt_num(agg['save']['file_size_mb'], 2)} MB "
                f"overhead={_fmt_num(agg['save']['overhead_s'], 2)}s "
                f"rss={_fmt_num(agg['save']['peak_rss_mb'], 1)} MB",
                flush=True,
            )

        results[demo] = agg

    machine_info["load_avg_end"] = _get_load_avg()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": args.name,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git": git_info,
        "binary": binary_info,
        "machine": machine_info,
        "config": {
            "repeats": args.repeats,
            "timeout_s": args.timeout,
            "with_save": bool(args.with_save),
            "subset": args.subset,
            "demos": demos,
            "extra_env": extra_env,
        },
        "results": results,
    }

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"== saved benchmark results to {out_path}")
    return 1 if any_failed else 0


def cmd_diff(args: argparse.Namespace) -> int:
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = REPO_ROOT / save_dir

    try:
        before_path = resolve_result_path(args.before, save_dir)
        after_path = resolve_result_path(args.after, save_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    before_data = json.loads(before_path.read_text(encoding="utf-8"))
    after_data = json.loads(after_path.read_text(encoding="utf-8"))

    if args.json:
        out = {
            "before": str(before_path),
            "after": str(after_path),
            "rows": compute_diff_rows(before_data, after_data),
        }
        print(json.dumps(out, indent=2))
        return 0

    print(format_diff(before_data, after_data, markdown=bool(args.md)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perf_bench.py",
        description="Local OpenMultiPhysics performance benchmark runner and diff tool.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run benchmark models and save JSON metrics.")
    p_run.add_argument("name", help="Run identifier (saved as <save-dir>/<name>.json).")
    p_run.add_argument(
        "--binary",
        default=str(DEFAULT_BINARY),
        help="Path to omp-cli binary (default: target/release/omp-cli).",
    )
    p_run.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed repetitions per model (default: 3).",
    )
    p_run.add_argument(
        "--demos",
        nargs="+",
        default=None,
        help="Explicit model ids (space- or comma-separated) overriding default set.",
    )
    p_run.add_argument(
        "--subset",
        choices=sorted(SUBSETS.keys()),
        default=None,
        help="Named model subset (all, fast, cpu, gpu, memory).",
    )
    p_run.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-invocation wall-time limit in seconds (default: 300).",
    )
    p_run.add_argument(
        "--save-dir",
        default=str(DEFAULT_SAVE_DIR.relative_to(REPO_ROOT)),
        help="Directory for saved JSON files (default: TEST_OUTPUT/perf).",
    )
    p_run.add_argument(
        "--with-save",
        action="store_true",
        help="Also run one `--save` pass per model to measure .ompr size and save overhead.",
    )
    p_run.add_argument(
        "--env",
        action="append",
        default=None,
        help="Extra KEY=VALUE environment variable passed to omp-cli (repeatable).",
    )
    p_run.set_defaults(func=cmd_run)

    p_diff = sub.add_parser("diff", help="Compare two saved benchmark JSON files.")
    p_diff.add_argument("before", help="Baseline run name or JSON path.")
    p_diff.add_argument("after", help="Candidate run name or JSON path.")
    p_diff.add_argument(
        "--md",
        action="store_true",
        help="Format comparison table as GitHub-flavored Markdown.",
    )
    p_diff.add_argument(
        "--json",
        action="store_true",
        help="Emit structured diff rows as JSON.",
    )
    p_diff.add_argument(
        "--save-dir",
        default=str(DEFAULT_SAVE_DIR.relative_to(REPO_ROOT)),
        help="Directory searched for named JSON files (default: TEST_OUTPUT/perf).",
    )
    p_diff.set_defaults(func=cmd_diff)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
