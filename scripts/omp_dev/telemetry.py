"""Website telemetry aggregator (`python3 scripts/dev.py telemetry`).

Runs `omp-cli scorecard`, workspace library unit tests (`--lib`), and integration
test suites under `OMP_TELEMETRY_SHARD_DIR` / `OMP_TELEMETRY_SUITE`, correlates
Rust JSONL shard events (`Run`, `Comparison`, `Record`) with `libtest` stdout
results by `(suite, thread)`, and emits `omp-website-telemetry-v1` JSON plus a
compact `<stem>-summary.json` rollup for the website.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .common import (
    REPO_ROOT,
    available_test_modules,
    fail,
    header,
    info,
    ok,
    omp_cli_path,
    run_capture,
    warn,
)
from .index import build_overview_index

SCHEMA_VERSION = "omp-website-telemetry-v1"
DEFAULT_OUT_PATH = "benchmarks/website-vv-telemetry.json"
DEFAULT_DISCLAIMER = (
    "Verification & validation benchmark report only; not a regulatory certification "
    "or substitute for independent physical testing and Professional Engineer (PE) sign-off."
)
VALID_VERDICTS: tuple[str, ...] = ("meets", "outside", "skipped", "error")

UNIT_TEST_CRATES: tuple[str, ...] = (
    "omp-ipc",
    "omp-ui",
    "wbm",
    "mpm",
    "vbd",
    "lbm",
    "omp-fmu",
    "omp-core",
    "omp",
)

LIB_DESC_CRATES: tuple[str, ...] = (
    "omp-core",
    "omp",
    "lbm",
    "mpm",
    "vbd",
    "wbm",
    "omp-ui",
    "omp-ipc",
    "omp-fmu",
)

_SUITE_TIMEOUT_OVERRIDES: dict[str, int] = {
    "unit:omp-core": 600,
    "cfd": 600,
    "demos": 3600,
    "vehicle": 600,
    "cross_solver": 600,
}

_SUITE_DOMAIN_MAP: dict[str, str] = {
    "acoustics": "Acoustics",
    "apps": "Applications",
    "cfd": "CFD",
    "circuit": "Circuits",
    "contact": "Contact",
    "continuum": "Continuum",
    "control": "Control",
    "core": "Core",
    "cross_solver": "Cross-Solver",
    "daq": "DAQ",
    "demos": "Demos",
    "electrostatics": "Electrostatics",
    "fea": "FEA",
    "fluids": "Fluids",
    "fmi": "FMI",
    "gas": "Gas",
    "hydraulics": "Hydraulics",
    "life": "Life",
    "magnetics": "Magnetics",
    "mechanics": "Mechanics",
    "mesh": "Mesh",
    "opt": "Optimization",
    "pcb": "PCB",
    "pde": "PDE",
    "perturbation": "Perturbation",
    "platform": "Platform",
    "post3d": "Post3D",
    "refrig": "Refrigeration",
    "render": "Render",
    "rom": "ROM",
    "scorecard": "Scorecard",
    "solver": "Solver",
    "stream": "Stream",
    "thermal": "Thermal",
    "topopt": "Topology Optimization",
    "valvetrain": "Valvetrain",
    "vehicle": "Vehicle",
    "unit:omp-ipc": "Unit: omp-ipc",
    "unit:omp-ui": "Unit: omp-ui",
    "unit:wbm": "Unit: wbm",
    "unit:mpm": "Unit: mpm",
    "unit:vbd": "Unit: vbd",
    "unit:lbm": "Unit: lbm",
    "unit:omp-fmu": "Unit: omp-fmu",
    "unit:omp-core": "Unit: omp-core",
    "unit:omp": "Unit: omp",
}

_VERDICT_MAP: dict[str, str] = {
    "meets": "meets",
    "meets criterion": "meets",
    "pass": "meets",
    "ok": "meets",
    "outside": "outside",
    "outside criterion": "outside",
    "fail": "outside",
    "failed": "outside",
    "skipped": "skipped",
    "skip": "skipped",
    "ignored": "skipped",
    "error": "error",
    "timeout": "error",
    "panic": "error",
}

_LIBTEST_LINE_RE = re.compile(
    r"^test\s+(?P<name>\S+)(?:\s+-\s+should\s+panic)?\s+\.\.\.\s+(?P<status>ok|FAILED|ignored)\b"
)
_LIBTEST_SUMMARY_RE = re.compile(
    r"^test result:\s+(?P<result>ok|FAILED)\.\s+(?P<passed>\d+)\s+passed;\s+(?P<failed>\d+)\s+failed;\s+(?P<ignored>\d+)\s+ignored"
)
_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\(")


def normalize_verdict(raw: str | None) -> str:
    if not raw:
        return "error"
    low = str(raw).strip().lower()
    return _VERDICT_MAP.get(low, "error")


def suite_to_domain(suite_key: str) -> str:
    if suite_key in _SUITE_DOMAIN_MAP:
        return _SUITE_DOMAIN_MAP[suite_key]
    if suite_key.startswith("unit:"):
        return f"Unit: {suite_key[5:]}"
    return suite_key.replace("_", " ").title() if suite_key else "General"


def _humanize_test_title(test_path: str) -> str:
    leaf = test_path.rsplit("::", 1)[-1]
    return leaf.replace("_", " ").strip() or test_path


def _sanitize_suite_dir_name(suite_key: str) -> str:
    return suite_key.replace(":", "__").replace("/", "_")


def _suite_key_to_spec(suite_key: str) -> tuple[str, str]:
    """Return `(kind, target)` for a suite key like `'thermal'` or `'unit:omp-core'`."""
    if suite_key.startswith("unit:"):
        return ("unit", suite_key[5:])
    return ("integration", suite_key)


def _rusage_rss_to_bytes(ru_maxrss: int) -> int:
    if ru_maxrss <= 0:
        return 0
    # macOS/iOS report ru_maxrss in bytes; Linux/BSD report KiB.
    if platform.system() == "Darwin":
        return int(ru_maxrss)
    return int(ru_maxrss) * 1024


def _collect_git_sha(path: Path) -> str | None:
    try:
        cp = run_capture(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], timeout=5)
        if cp.returncode == 0 and cp.stdout.strip():
            return cp.stdout.strip()
    except Exception:
        pass
    return None


def _detect_cpu_brand() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            cp = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
            if cp.returncode == 0 and cp.stdout.strip():
                return cp.stdout.strip()
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    _, _, val = line.partition(":")
                    if val.strip():
                        return val.strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or "unknown"


def render_caps_adapter(entry: Any) -> tuple[str, str, str] | None:
    """`(name, backend, device_type)` of one `adapters[]` element of `omp-cli render-caps`.

    The adapter summary is nested: `{"index": 0, "selected": true, "caps": {"adapter": {"name": ..., "backend": ...,
    "device_type": ...}}}`. A flat `{"name": ..., "backend": ...}` element is accepted too. Returns `None` when the
    element has no name.
    """
    if not isinstance(entry, dict):
        return None
    caps = entry.get("caps")
    summary = caps.get("adapter") if isinstance(caps, dict) else None
    if not isinstance(summary, dict):
        summary = entry
    name = str(summary.get("name") or "").strip()
    if not name:
        return None
    return name, str(summary.get("backend") or "").strip(), str(summary.get("device_type") or "").strip()


def _detect_gpu_devices(cli: Path) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    if not cli.is_file():
        return devices

    # Best-effort compute devices from `omp-cli cfd-devices`
    try:
        cp = run_capture([str(cli), "cfd-devices"], timeout=20)
        if cp.returncode == 0:
            for line in cp.stdout.splitlines():
                m = re.match(
                    r"^\d+:\s+(?P<name>.+?)\s+\((?P<mem>\d+)\s+MB,\s+(?P<kind>[^,]+),\s+runtime=(?P<rt>[^,]+),\s+backend=(?P<be>[^)]+)\)",
                    line.strip(),
                )
                if not m:
                    continue
                name = m.group("name").strip()
                backend = m.group("be").strip()
                key = (name, backend)
                if key in seen:
                    continue
                seen.add(key)
                mem_mb = int(m.group("mem"))
                devices.append({
                    "name": name,
                    "backend": backend,
                    "runtime": m.group("rt").strip(),
                    "is_gpu": "GPU" in m.group("kind"),
                    "vram_bytes": mem_mb * 1024 * 1024 if mem_mb > 0 else None,
                    "source": "cfd-devices",
                })
    except Exception:
        pass

    # Best-effort graphics adapters from `omp-cli render-caps`
    try:
        cp = run_capture([str(cli), "render-caps"], timeout=20)
        if cp.returncode == 0 and cp.stdout.strip():
            raw = json.loads(cp.stdout)
            adapters = raw.get("adapters") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for a in adapters or []:
                summary = render_caps_adapter(a)
                if summary is None:
                    continue
                name, backend, device_type = summary
                if (name, backend) in seen:
                    continue
                seen.add((name, backend))
                devices.append({
                    "name": name,
                    "backend": backend,
                    "device_type": device_type,
                    "is_gpu": device_type.lower() not in ("cpu", "software"),
                    "source": "render-caps",
                })
    except Exception:
        pass

    return devices


def collect_environment(cli: Path | None = None) -> dict[str, Any]:
    env: dict[str, Any] = {
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "platform": platform.platform(),
        "cpu_brand": _detect_cpu_brand(),
        "cpu_threads": os.cpu_count() or 1,
    }
    if cli is not None:
        gpus = _detect_gpu_devices(cli)
        if gpus:
            env["gpu_devices"] = gpus
    return env


def collect_codebase_stats(repo_root: Path | None = None) -> dict[str, Any]:
    r = repo_root or REPO_ROOT
    ov = build_overview_index(r)
    return {
        "domain_descriptors_count": len(ov.get("domain_descriptors", [])),
        "test_modules_count": ov.get("test_modules_count", 0),
        "demo_domains_count": ov.get("demo_domains_count", 0),
        "mcp_tools_count": ov.get("mcp_tools_count", 0),
        "ffi": ov.get("ffi", {}),
    }


def load_cross_solver_metadata(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Index `omp/tests/cross_solver/data/*.json` metadata by case stem."""
    data_dir = (repo_root or REPO_ROOT) / "omp" / "tests" / "cross_solver" / "data"
    out: dict[str, dict[str, Any]] = {}
    if not data_dir.is_dir():
        return out
    for p in sorted(data_dir.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        case_id = str(raw.get("case") or p.stem)
        meta = {
            "solver": raw.get("solver"),
            "version": raw.get("version"),
            "source": raw.get("source"),
            "gallery_url": raw.get("gallery_url"),
            "date_read": raw.get("date_read"),
            "performance": raw.get("performance", "none published"),
        }
        out[p.stem] = meta
        out[case_id] = meta
    return out


def enrich_cross_solver_record(rec: dict[str, Any], meta_by_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out = dict(rec)
    suite = str(out.get("suite") or out.get("module") or "")
    cat = str(out.get("category") or "")
    if suite == "cross_solver" or cat.startswith("cross_solver"):
        out["category"] = "cross_solver_agreement"
        rec_id = str(out.get("id") or "")
        tail = rec_id.split("::", 1)[1] if "::" in rec_id else rec_id
        candidates = [
            str(out.get("case") or ""),
            str(out.get("file_stem") or ""),
            tail.split("::", 1)[0],
            tail.rsplit("::", 1)[-1],
            rec_id.split("::", 1)[0],
        ]
        for cand in candidates:
            if cand and cand in meta_by_case:
                out["external_solver"] = meta_by_case[cand]
                break
    return out


def _summarize_doc_comment(lines: list[str], max_len: int | None = None) -> str:
    """Collapse the first paragraph of stripped doc-comment lines into a clean string."""
    para: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            if para:
                break
            continue
        if s.startswith("```"):
            break
        para.append(s)
    text = " ".join(" ".join(para).split())
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def _index_rs_file_descriptions(rs: Path, prefix_keys: list[str], out: dict[str, str]) -> None:
    text = rs.read_text(encoding="utf-8", errors="replace")
    mod_doc_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("//!"):
            mod_doc_lines.append(stripped[3:])
        elif not stripped and mod_doc_lines:
            break
        elif stripped and not stripped.startswith("//"):
            break
    file_desc = _summarize_doc_comment(mod_doc_lines)
    if file_desc:
        for pk in prefix_keys:
            out.setdefault(pk, file_desc)
        out.setdefault(rs.stem, file_desc)

    pending_doc: list[str] = []
    saw_test_attr = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("///"):
            pending_doc.append(stripped[3:])
        elif stripped.startswith("#[") and "test" in stripped:
            saw_test_attr = True
        elif stripped.startswith("#["):
            continue
        else:
            m = _FN_RE.match(line)
            if m and saw_test_attr:
                fn_name = m.group(1)
                desc = _summarize_doc_comment(pending_doc) or file_desc
                if desc:
                    for pk in prefix_keys:
                        out.setdefault(f"{pk}::{fn_name}", desc)
                        mod_leaf = pk.split("::", 1)[0]
                        out.setdefault(f"{mod_leaf}::{fn_name}", desc)
                    out.setdefault(fn_name, desc)
            pending_doc = []
            saw_test_attr = False


def load_test_descriptions(repo_root: Path | None = None) -> dict[str, str]:
    """Index brief descriptions from `//!` and `///` doc comments across tests and library crates."""
    r = repo_root or REPO_ROOT
    out: dict[str, str] = {}

    # 1. Integration tests under omp/tests/<mod>/<file>.rs
    tests_dir = r / "omp" / "tests"
    if tests_dir.is_dir():
        for mod_dir in sorted(tests_dir.iterdir()):
            if not mod_dir.is_dir() or mod_dir.name == "common":
                continue
            mod = mod_dir.name
            for rs in sorted(mod_dir.glob("*.rs")):
                if rs.name == "main.rs":
                    continue
                stem = rs.stem
                _index_rs_file_descriptions(rs, [f"{mod}::{stem}", mod], out)

    # 2. Library unit tests under workspace crates
    for crate in LIB_DESC_CRATES:
        src_dir = r / crate / "src"
        if not src_dir.is_dir():
            continue
        for rs in sorted(src_dir.rglob("*.rs")):
            rel = rs.relative_to(src_dir)
            parts = list(rel.parts)
            if parts[-1] in ("mod.rs", "lib.rs", "main.rs"):
                parts = parts[:-1]
            else:
                parts[-1] = rs.stem
            mod_path = "::".join(parts)
            prefix_keys = [f"unit:{crate}::{mod_path}"] if mod_path else [f"unit:{crate}"]
            if mod_path:
                prefix_keys.append(mod_path)
            _index_rs_file_descriptions(rs, prefix_keys, out)

    return out


def _resolve_description(rec: dict[str, Any], desc_index: dict[str, str]) -> str:
    existing = rec.get("description")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    rec_id = str(rec.get("id") or "")
    suite = str(rec.get("suite") or "")
    tail = rec_id.split("::", 1)[1] if "::" in rec_id else rec_id
    leaf = rec_id.rsplit("::", 1)[-1]
    candidates = [
        rec_id,
        f"{suite}::{leaf}" if suite else "",
        f"{suite}::{tail}" if suite else "",
        tail,
        str(rec.get("file_stem") or ""),
        rec_id.split("::", 1)[0] if "::" in rec_id else "",
        leaf,
    ]
    for cand in candidates:
        if cand and cand in desc_index:
            return desc_index[cand]
    for fallback_key in ("title", "label", "demo_id"):
        val = rec.get(fallback_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if suite and leaf:
        return f"Verifies {leaf.replace('_', ' ')} in the {suite} suite."
    return rec_id or "Test verification record"


def _scorecard_to_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for o in payload.get("outcomes", []):
        verdict = normalize_verdict(o.get("status") or o.get("verdict"))
        records.append({
            "id": o.get("id", ""),
            "category": "scorecard",
            "suite": "scorecard",
            "domain": o.get("domain", "Scorecard"),
            "title": o.get("title", ""),
            "description": o.get("description") or o.get("formula") or o.get("title", ""),
            "demo_id": o.get("demo_id", ""),
            "measured": o.get("measured"),
            "reference": o.get("reference"),
            "unit": o.get("unit", ""),
            "rel_error_pct": o.get("rel_error_pct"),
            "tol_pct": o.get("tol_pct"),
            "timing": {"wall_time_s": float(o.get("wall_time_s") or 0.0)},
            "verdict": verdict,
            "detail": o.get("detail"),
        })
    return records


def parse_libtest_stdout(text: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Parse `test <path> ... ok|FAILED|ignored` lines and summary from libtest output."""
    tests: list[dict[str, str]] = []
    seen: set[str] = set()
    summary: dict[str, Any] = {"passed": 0, "failed": 0, "ignored": 0, "result": None}
    for line in text.splitlines():
        m = _LIBTEST_LINE_RE.match(line.strip())
        if m:
            name = m.group("name")
            if name not in seen:
                seen.add(name)
                tests.append({"name": name, "status": m.group("status")})
            continue
        ms = _LIBTEST_SUMMARY_RE.match(line.strip())
        if ms:
            summary["result"] = ms.group("result")
            summary["passed"] += int(ms.group("passed"))
            summary["failed"] += int(ms.group("failed"))
            summary["ignored"] += int(ms.group("ignored"))
    return tests, summary


def _run_suite_subprocess(
    cmd: list[str],
    stdout_log: Path,
    *,
    env_overrides: dict[str, str],
    timeout: int,
) -> dict[str, Any]:
    """Run a test suite capturing stdout+stderr and child CPU/RSS usage via `os.wait4`."""
    run_env = dict(os.environ)
    run_env.update(env_overrides)
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rc = 1
    cpu_user_s: float | None = None
    cpu_system_s: float | None = None
    peak_rss_bytes: int | None = None

    with stdout_log.open("wb") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=run_env,
        )
        if hasattr(os, "wait4"):
            deadline = t0 + timeout
            while True:
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid == proc.pid:
                    rc = os.waitstatus_to_exitcode(status)
                    cpu_user_s = round(float(rusage.ru_utime), 6)
                    cpu_system_s = round(float(rusage.ru_stime), 6)
                    rss = _rusage_rss_to_bytes(int(rusage.ru_maxrss))
                    peak_rss_bytes = rss if rss > 0 else None
                    break
                if time.monotonic() >= deadline:
                    proc.kill()
                    _, status, rusage = os.wait4(proc.pid, 0)
                    rc = 124
                    cpu_user_s = round(float(rusage.ru_utime), 6)
                    cpu_system_s = round(float(rusage.ru_stime), 6)
                    rss = _rusage_rss_to_bytes(int(rusage.ru_maxrss))
                    peak_rss_bytes = rss if rss > 0 else None
                    break
                time.sleep(0.05)
        else:
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                rc = 124

    wall_s = round(time.monotonic() - t0, 6)
    return {
        "exit_code": rc,
        "wall_time_s": wall_s,
        "cpu_user_s": cpu_user_s,
        "cpu_system_s": cpu_system_s,
        "peak_rss_bytes": peak_rss_bytes,
    }


def _compact_comparisons(comps: list[dict[str, Any]], *, suite_key: str) -> list[dict[str, Any]]:
    """Group repeated per-sample comparisons by `(label, tol.kind, tol.value)` keeping worst sample."""
    def _rank(c: dict[str, Any]) -> tuple[int, float, float]:
        is_outside = 1 if normalize_verdict(c.get("verdict")) == "outside" else 0
        rel = c.get("rel_error")
        absv = c.get("abs_error")
        rel_f = float(rel) if isinstance(rel, (int, float)) else -1.0
        abs_f = float(absv) if isinstance(absv, (int, float)) else -1.0
        return (is_outside, rel_f, abs_f)

    grouped: dict[tuple[str, str, float], dict[str, Any]] = {}
    order: list[tuple[str, str, float]] = []
    for c in comps:
        tol = c.get("tolerance") or {}
        tv = tol.get("value")
        key = (
            str(c.get("label") or ""),
            str(tol.get("kind") or ""),
            float(tv) if isinstance(tv, (int, float)) else 0.0,
        )
        prev = grouped.get(key)
        if prev is None:
            grouped[key] = c
            order.append(key)
        elif _rank(c) > _rank(prev):
            grouped[key] = c
    deduped = [grouped[k] for k in order]
    if len(deduped) > 64 and suite_key != "demos":
        outside = [c for c in deduped if normalize_verdict(c.get("verdict")) == "outside"]
        meets = [c for c in deduped if normalize_verdict(c.get("verdict")) != "outside"]
        budget = max(0, 64 - len(outside))
        if budget < len(meets):
            meets = sorted(meets, key=_rank, reverse=True)[:budget]
        return outside + meets
    return deduped


def _merge_problem_size(runs: list[dict[str, Any]]) -> dict[str, int]:
    if not runs:
        return {}
    ps = {"bodies": 0, "nodes": 0, "elements": 0, "dofs": 0, "channels": 0, "samples": 0, "frames": 0}
    for r in runs:
        rps = r.get("problem_size") or {}
        if not isinstance(rps, dict):
            continue
        for k in ("bodies", "nodes", "elements", "dofs", "channels"):
            ps[k] = max(ps[k], int(rps.get(k) or 0))
        for k in ("samples", "frames"):
            ps[k] += int(rps.get(k) or 0)
    return ps


def _merge_gpu(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    used_runs = [r.get("gpu") for r in runs if isinstance(r.get("gpu"), dict) and r["gpu"].get("used")]
    if not used_runs:
        return None
    dev_name = next((g.get("device_name") for g in used_runs if g.get("device_name")), None)
    vram_vals = [int(g["peak_vram_bytes"]) for g in used_runs if g.get("peak_vram_bytes") is not None]
    kt_vals = [float(g["kernel_time_s"]) for g in used_runs if g.get("kernel_time_s") is not None]
    out: dict[str, Any] = {"used": True}
    if dev_name:
        out["device_name"] = dev_name
    if vram_vals:
        out["peak_vram_bytes"] = max(vram_vals)
    if kt_vals:
        out["kernel_time_s"] = round(sum(kt_vals), 6)
    return out


def _extract_raw_events(jsonl_dir: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not jsonl_dir.is_dir():
        return events
    for p in sorted(jsonl_dir.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if isinstance(raw, dict):
                    events.append(raw)
            except json.JSONDecodeError:
                continue
    return events


def _unwrap_shard_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize tagged Rust `ShardEvent` JSONL lines into flat telemetry records."""
    ev = raw.get("event")
    if ev == "record" and isinstance(raw.get("record"), dict):
        out = dict(raw["record"])
        if raw.get("suite"):
            out.setdefault("suite", raw["suite"])
        return out
    if ev == "comparison" and isinstance(raw.get("comparison"), dict):
        comp = dict(raw["comparison"])
        comp.setdefault("id", comp.get("label", ""))
        comp.setdefault("category", "validation")
        if raw.get("suite"):
            comp.setdefault("suite", raw["suite"])
        return comp
    if ev == "run":
        out = {
            "id": f"{raw.get('model', 'model')}::case_{raw.get('case_idx', 0)}",
            "category": "run",
            "verdict": "meets" if raw.get("ok") else "error",
            "problem_size": raw.get("problem_size"),
            "timing": raw.get("timing"),
            "resources": raw.get("resources"),
            "gpu": raw.get("gpu"),
            "detail": raw.get("detail"),
        }
        if raw.get("suite"):
            out["suite"] = str(raw["suite"])
        if raw.get("description"):
            out["description"] = str(raw["description"])
        return out
    return raw


def load_shard_dir(shard_dir: Path) -> list[dict[str, Any]]:
    """Load flat telemetry records from legacy flat `*.jsonl` shard files."""
    return [_unwrap_shard_event(ev) for ev in _extract_raw_events(shard_dir)]


def correlate_suite_directory(
    suite_dir: Path,
    *,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
    desc_index: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Correlate `<suite_dir>/stdout.log`, `meta.json`, and `*.jsonl` into full records."""
    meta_path = suite_dir / "meta.json"
    stdout_path = suite_dir / "stdout.log"
    sc_path = suite_dir / "scorecard_telemetry.json"

    if sc_path.is_file():
        sc_json = json.loads(sc_path.read_text(encoding="utf-8"))
        raw_recs = sc_json.get("records") if isinstance(sc_json.get("records"), list) else _scorecard_to_records(sc_json)
        out: list[dict[str, Any]] = []
        for r in raw_recs:
            rec = dict(r)
            rec.setdefault("suite", "scorecard")
            out.append(rec)
        return out, sc_json

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    suite_key = str(meta.get("suite_key") or suite_dir.name.replace("__", ":"))
    kind = str(meta.get("kind") or ("unit" if suite_key.startswith("unit:") else "integration"))
    domain = suite_to_domain(suite_key)

    parsed_tests: list[dict[str, str]] = []
    libtest_summary: dict[str, Any] = {"passed": 0, "failed": 0, "ignored": 0, "result": None}
    if stdout_path.is_file():
        parsed_tests, libtest_summary = parse_libtest_stdout(stdout_path.read_text(encoding="utf-8", errors="replace"))

    raw_events = _extract_raw_events(suite_dir)
    runs_by_thread: dict[str, list[dict[str, Any]]] = {}
    comps_by_thread: dict[str, list[dict[str, Any]]] = {}
    standalone_records: list[dict[str, Any]] = []
    for ev in raw_events:
        kind_ev = ev.get("event")
        thread = str(ev.get("thread") or "")
        if kind_ev == "run":
            runs_by_thread.setdefault(thread, []).append(ev)
        elif kind_ev == "comparison" and isinstance(ev.get("comparison"), dict):
            comps_by_thread.setdefault(thread, []).append(ev["comparison"])
        elif kind_ev == "record" and isinstance(ev.get("record"), dict):
            rec = dict(ev["record"])
            rec.setdefault("suite", suite_key)
            rec.setdefault("domain", domain)
            standalone_records.append(rec)
        elif kind_ev is None:
            standalone_records.append(ev)

    # Suffix fallback map for threads whose libtest name uniquely matches a leaf
    leaf_counts: dict[str, int] = {}
    for t in parsed_tests:
        leaf = t["name"].rsplit("::", 1)[-1]
        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1

    def _claim_for_test(test_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        r_list = runs_by_thread.pop(test_name, [])
        c_list = comps_by_thread.pop(test_name, [])
        if not r_list and not c_list:
            leaf = test_name.rsplit("::", 1)[-1]
            if leaf_counts.get(leaf) == 1:
                r_list = runs_by_thread.pop(leaf, [])
                c_list = comps_by_thread.pop(leaf, [])
        return r_list, c_list

    # Build suite-level resource fallback
    suite_peak_rss = meta.get("peak_rss_bytes")
    suite_cpu_user = meta.get("cpu_user_s")
    suite_cpu_sys = meta.get("cpu_system_s")
    suite_wall = float(meta.get("wall_time_s") or 0.0)

    records: list[dict[str, Any]] = []
    for t in parsed_tests:
        tname = t["name"]
        tstatus = t["status"]
        runs, comps = _claim_for_test(tname)

        # Category
        if suite_key == "cross_solver":
            category = "cross_solver_agreement"
        elif kind == "unit":
            category = "unit_test"
        elif comps:
            category = "validation"
        else:
            category = "structural_check"

        # Verdict
        if tstatus == "ignored":
            verdict = "skipped"
        elif tstatus == "FAILED":
            verdict = "outside"
        elif any(normalize_verdict(c.get("verdict")) == "outside" for c in comps):
            verdict = "outside"
        elif any(not r.get("ok", True) for r in runs) and tstatus != "ok":
            verdict = "error"
        else:
            verdict = "meets"

        # Timing
        run_wall = sum(float((r.get("timing") or {}).get("wall_time_s") or 0.0) for r in runs)
        solver_walls = [
            float((r.get("timing") or {})["solver_wall_time_s"])
            for r in runs
            if (r.get("timing") or {}).get("solver_wall_time_s") is not None
        ]
        sim_times = [
            float((r.get("timing") or {})["simulated_time_s"])
            for r in runs
            if (r.get("timing") or {}).get("simulated_time_s") is not None
        ]
        user_times = [
            float((r.get("timing") or {})["cpu_user_s"])
            for r in runs
            if (r.get("timing") or {}).get("cpu_user_s") is not None
        ]
        sys_times = [
            float((r.get("timing") or {})["cpu_system_s"])
            for r in runs
            if (r.get("timing") or {}).get("cpu_system_s") is not None
        ]
        timing: dict[str, Any] = {"wall_time_s": round(run_wall, 6)}
        if solver_walls:
            timing["solver_wall_time_s"] = round(sum(solver_walls), 6)
        if sim_times:
            timing["simulated_time_s"] = round(sum(sim_times), 6)
        if user_times:
            timing["cpu_user_s"] = round(sum(user_times), 6)
        if sys_times:
            timing["cpu_system_s"] = round(sum(sys_times), 6)

        # Resources
        rss_vals = [
            int((r.get("resources") or {})["peak_rss_bytes"])
            for r in runs
            if (r.get("resources") or {}).get("peak_rss_bytes") is not None
        ]
        rss_deltas = [
            int((r.get("resources") or {})["rss_delta_bytes"])
            for r in runs
            if (r.get("resources") or {}).get("rss_delta_bytes") is not None
        ]
        thread_vals = [
            int((r.get("resources") or {}).get("threads") or 0)
            for r in runs
            if (r.get("resources") or {}).get("threads")
        ]
        resources: dict[str, Any] = {"threads": max(thread_vals) if thread_vals else 1}
        if rss_vals:
            resources["peak_rss_bytes"] = max(rss_vals)
        elif suite_peak_rss:
            resources["peak_rss_bytes"] = int(suite_peak_rss)
        if rss_deltas:
            resources["rss_delta_bytes"] = max(rss_deltas)

        # Description: prefer matched run description, else source doc-comment index
        run_desc = next((str(r["description"]).strip() for r in runs if r.get("description")), "")
        rec: dict[str, Any] = {
            "id": f"{suite_key}::{tname}",
            "suite": suite_key,
            "domain": domain,
            "category": category,
            "title": _humanize_test_title(tname),
            "description": run_desc,
            "verdict": verdict,
            "problem_size": _merge_problem_size(runs),
            "timing": timing,
            "resources": resources,
        }
        gpu = _merge_gpu(runs)
        if gpu is not None:
            rec["gpu"] = gpu
        if comps:
            raw_comp_count = len(comps)
            kept = _compact_comparisons(comps, suite_key=suite_key)
            rec["comparisons"] = kept
            if raw_comp_count > len(kept):
                rec["comparisons_total"] = raw_comp_count
        details = [str(r["detail"]) for r in runs if r.get("detail")]
        if details:
            rec["detail"] = "; ".join(details[:3])
        if meta_by_case is not None:
            rec = enrich_cross_solver_record(rec, meta_by_case)
        if desc_index is not None:
            rec["description"] = _resolve_description(rec, desc_index)
        records.append(rec)

    # Preserve unmatched shard events (e.g., helper threads or suites with no parsed lines)
    for thread, r_list in sorted(runs_by_thread.items()):
        for r in r_list:
            rec = _unwrap_shard_event(r)
            rec.setdefault("suite", suite_key)
            rec.setdefault("domain", domain)
            if thread:
                rec["id"] = f"{suite_key}::{thread}::{r.get('model', 'model')}"
            if desc_index is not None:
                rec["description"] = _resolve_description(rec, desc_index)
            records.append(rec)
    for thread, c_list in sorted(comps_by_thread.items()):
        for c in c_list:
            rec = dict(c)
            rec.setdefault("id", f"{suite_key}::{c.get('label', thread or 'comparison')}")
            rec.setdefault("suite", suite_key)
            rec.setdefault("domain", domain)
            rec.setdefault("category", "validation")
            if desc_index is not None:
                rec["description"] = _resolve_description(rec, desc_index)
            records.append(rec)
    for rec in standalone_records:
        if desc_index is not None:
            rec["description"] = _resolve_description(rec, desc_index)
        records.append(rec)

    suite_info = {
        "suite": suite_key,
        "kind": kind,
        "domain": domain,
        "exit_code": meta.get("exit_code", 0),
        "wall_time_s": round(suite_wall, 6),
        "cpu_user_s": suite_cpu_user,
        "cpu_system_s": suite_cpu_sys,
        "peak_rss_bytes": suite_peak_rss,
        "libtest_summary": libtest_summary,
        "records_count": len(records),
    }
    return records, suite_info


def merge_telemetry_records(
    records: list[dict[str, Any]],
    *,
    disclaimer: str = DEFAULT_DISCLAIMER,
    omp_version: str = "unknown",
    chrono_version: str = "unknown",
    git_commit: str | None = None,
    chrono_commit: str | None = None,
    cantera_available: bool = False,
    environment: dict[str, Any] | None = None,
    codebase_stats: dict[str, Any] | None = None,
    suite_stats: dict[str, dict[str, Any]] | None = None,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
    descriptions: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build validated `(full_doc, summary_doc)` in `omp-website-telemetry-v1` format."""
    cs_meta = meta_by_case if meta_by_case is not None else load_cross_solver_metadata()
    desc_index = descriptions if descriptions is not None else load_test_descriptions()
    normalized: list[dict[str, Any]] = []
    for raw in records:
        rec = enrich_cross_solver_record(raw, cs_meta)
        rec["verdict"] = normalize_verdict(rec.get("verdict") or rec.get("status"))
        rec.pop("status", None)
        rec["description"] = _resolve_description(rec, desc_index)
        normalized.append(rec)

    by_verdict: dict[str, int] = {v: 0 for v in VALID_VERDICTS}
    by_domain: dict[str, dict[str, Any]] = {}
    by_suite: dict[str, dict[str, Any]] = {}
    total_comparisons = 0
    gpu_tests = 0
    total_sim_time = 0.0
    total_record_wall = 0.0
    max_peak_rss = 0
    cat_counts: dict[str, int] = {}

    for rec in normalized:
        v = rec["verdict"]
        by_verdict[v] += 1
        cat = str(rec.get("category") or "other")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        dom = str(rec.get("domain") or rec.get("suite") or "general")
        db = by_domain.setdefault(dom, {k: 0 for k in VALID_VERDICTS})
        db[v] += 1
        sk = str(rec.get("suite") or dom.lower())
        sb = by_suite.setdefault(sk, {k: 0 for k in VALID_VERDICTS})
        sb[v] += 1

        comps = rec.get("comparisons")
        if isinstance(comps, list):
            total_comparisons += int(rec.get("comparisons_total") or len(comps))
        elif rec.get("measured") is not None and rec.get("reference") is not None:
            total_comparisons += 1
        gpu = rec.get("gpu")
        if isinstance(gpu, dict) and gpu.get("used"):
            gpu_tests += 1
        timing = rec.get("timing") or {}
        if isinstance(timing, dict):
            w = timing.get("wall_time_s")
            if isinstance(w, (int, float)):
                total_record_wall += float(w)
            st = timing.get("simulated_time_s")
            if isinstance(st, (int, float)):
                total_sim_time += float(st)
        elif isinstance(rec.get("wall_time_s"), (int, float)):
            total_record_wall += float(rec["wall_time_s"])
        res = rec.get("resources") or {}
        if isinstance(res, dict) and isinstance(res.get("peak_rss_bytes"), (int, float)):
            max_peak_rss = max(max_peak_rss, int(res["peak_rss_bytes"]))

    suite_wall_total = 0.0
    suite_cpu_total = 0.0
    if suite_stats:
        for sk, sinfo in suite_stats.items():
            sb = by_suite.setdefault(sk, {k: 0 for k in VALID_VERDICTS})
            sb["kind"] = sinfo.get("kind")
            sb["domain"] = sinfo.get("domain")
            sb["wall_time_s"] = sinfo.get("wall_time_s")
            sb["cpu_user_s"] = sinfo.get("cpu_user_s")
            sb["cpu_system_s"] = sinfo.get("cpu_system_s")
            sb["peak_rss_bytes"] = sinfo.get("peak_rss_bytes")
            sb["exit_code"] = sinfo.get("exit_code")
            suite_wall_total += float(sinfo.get("wall_time_s") or 0.0)
            suite_cpu_total += float(sinfo.get("cpu_user_s") or 0.0) + float(sinfo.get("cpu_system_s") or 0.0)
            if isinstance(sinfo.get("peak_rss_bytes"), (int, float)):
                max_peak_rss = max(max_peak_rss, int(sinfo["peak_rss_bytes"]))

    scorecard_count = sum(1 for r in normalized if r.get("suite") == "scorecard")
    unit_test_count = sum(
        1 for r in normalized if str(r.get("suite") or "").startswith("unit:") or r.get("category") == "unit_test"
    )
    stats = {
        "total_tests": len(normalized),
        "meets": by_verdict["meets"],
        "outside": by_verdict["outside"],
        "skipped": by_verdict["skipped"],
        "error": by_verdict["error"],
        "scorecard_count": scorecard_count,
        "unit_test_count": unit_test_count,
        "integration_test_count": len(normalized) - scorecard_count - unit_test_count,
        "by_category": dict(sorted(cat_counts.items())),
        "comparisons_count": total_comparisons,
        "gpu_tests_count": gpu_tests,
        "total_suite_wall_time_s": round(suite_wall_total, 4),
        "total_record_wall_time_s": round(total_record_wall, 4),
        "total_cpu_time_s": round(suite_cpu_total, 4),
        "total_simulated_time_s": round(total_sim_time, 4),
        "max_peak_rss_bytes": max_peak_rss if max_peak_rss > 0 else None,
        "domains_count": len(by_domain),
        "suites_count": len(by_suite),
    }

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prov: dict[str, Any] = {
        "omp_version": omp_version,
        "chrono_version": chrono_version,
        "cantera_available": cantera_available,
        "timestamp_utc": ts,
    }
    if git_commit:
        prov["git_commit"] = git_commit
    if chrono_commit:
        prov["chrono_commit"] = chrono_commit

    full_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ts,
        "omp_version": omp_version,
        "chrono_version": chrono_version,
        "cantera_available": cantera_available,
        "provenance": prov,
        "disclaimer": disclaimer,
        "counts": {"total": len(normalized), **by_verdict},
        "stats": stats,
        "by_domain": dict(sorted(by_domain.items())),
        "by_suite": dict(sorted(by_suite.items())),
    }
    summary_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ts,
        "omp_version": omp_version,
        "chrono_version": chrono_version,
        "provenance": prov,
        "disclaimer": disclaimer,
        "counts": {"total": len(normalized), **by_verdict},
        "stats": stats,
        "by_domain": dict(sorted(by_domain.items())),
        "by_suite": dict(sorted(by_suite.items())),
    }
    if environment is not None:
        full_doc["environment"] = environment
        summary_doc["environment"] = environment
    if codebase_stats is not None:
        full_doc["codebase_stats"] = codebase_stats
        summary_doc["codebase_stats"] = codebase_stats
    full_doc["records"] = normalized
    return full_doc, summary_doc


def validate_telemetry_doc(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if doc.get("schema_version") != SCHEMA_VERSION and doc.get("schema") != SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {doc.get('schema_version') or doc.get('schema')!r}")
    if doc.get("disclaimer") != DEFAULT_DISCLAIMER:
        errors.append("telemetry disclaimer missing or does not match canonical PE/V&V wording")
    for idx, rec in enumerate(doc.get("records", [])):
        v = rec.get("verdict")
        if v not in VALID_VERDICTS:
            errors.append(f"record[{idx}] ({rec.get('id', '?')}) has invalid verdict {v!r}")
        desc = rec.get("description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"record[{idx}] ({rec.get('id', '?')}) is missing a non-empty description")
    return errors


def _plan_suites(args: argparse.Namespace) -> list[str]:
    if getattr(args, "scorecard_only", False):
        return []
    if getattr(args, "suite", None):
        return list(args.suite)
    planned: list[str] = []
    include_unit = (getattr(args, "include_unit", False) or getattr(args, "all", False)) and not getattr(
        args, "no_unit", False
    )
    if include_unit:
        for crate in UNIT_TEST_CRATES:
            planned.append(f"unit:{crate}")
    if getattr(args, "all", False):
        for mod in available_test_modules():
            if mod == "perturbation":
                continue
            planned.append(mod)
    return planned


def cmd_telemetry(args: argparse.Namespace) -> int:
    profile = args.profile
    out_path = Path(args.out)
    summary_path = out_path.with_name(f"{out_path.stem}-summary{out_path.suffix or '.json'}")
    cli = omp_cli_path(profile)

    header("OpenMultiPhysics Telemetry Aggregator")
    omp_version = "unknown"
    chrono_version = "unknown"
    cantera_available = False
    disclaimer = DEFAULT_DISCLAIMER

    user_shard_dir = getattr(args, "shard_dir", None)
    keep_shards = bool(getattr(args, "keep_shards", False) or user_shard_dir)
    if user_shard_dir:
        shard_dir = Path(user_shard_dir).resolve()
        shard_dir.mkdir(parents=True, exist_ok=True)
        tmp_obj: tempfile.TemporaryDirectory[str] | None = None
    else:
        tmp_obj = tempfile.TemporaryDirectory(prefix="omp_telemetry_")
        shard_dir = Path(tmp_obj.name)

    try:
        planned_suites = _plan_suites(args)
        run_scorecard = (
            getattr(args, "scorecard_only", False)
            or getattr(args, "all", False)
            or not planned_suites
            or not (shard_dir / "scorecard" / "scorecard_telemetry.json").is_file()
        )

        # 1. Scorecard
        sc_dir = shard_dir / "scorecard"
        if not cli.is_file() and not args.dry_run:
            warn(f"{cli} not found; skipping scorecard execution")
        elif args.dry_run:
            if run_scorecard:
                info(f"[dry-run] {cli} scorecard --telemetry-json {sc_dir / 'scorecard_telemetry.json'} --timeout {args.timeout}")
        elif run_scorecard:
            if sc_dir.exists():
                shutil.rmtree(sc_dir)
            sc_dir.mkdir(parents=True, exist_ok=True)
            sc_tel_path = sc_dir / "scorecard_telemetry.json"
            t0 = time.monotonic()
            cp = run_capture(
                [str(cli), "scorecard", "--telemetry-json", str(sc_tel_path), "--timeout", str(args.timeout)],
                timeout=max(args.timeout * 4, 180),
            )
            sc_wall = round(time.monotonic() - t0, 6)
            if cp.returncode == 0 and sc_tel_path.is_file():
                (sc_dir / "meta.json").write_text(
                    json.dumps(
                        {
                            "suite_key": "scorecard",
                            "kind": "scorecard",
                            "exit_code": 0,
                            "wall_time_s": sc_wall,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                ok(f"Scorecard completed in {sc_wall:.2f}s")
            else:
                warn(f"scorecard exited {cp.returncode}: {(cp.stderr or cp.stdout).strip()[:240]}")

        # 2. Unit & integration test suites
        include_slow = bool(getattr(args, "include_slow", False))
        cargo_prof = ["--release"] if profile == "release" else ["--profile", profile]
        failed_suites: list[str] = []

        for suite_key in planned_suites:
            kind, target = _suite_key_to_spec(suite_key)
            s_dir = shard_dir / _sanitize_suite_dir_name(suite_key)
            if kind == "unit":
                cmd = ["cargo", "test", *cargo_prof, "-p", target, "--lib"]
            else:
                cmd = ["cargo", "test", *cargo_prof, "-p", "omp", "--test", target]
            if args.isolated_mem or (kind == "integration" and target == "demos"):
                cmd.extend(["--", "--test-threads=1"])

            env_overrides = {
                "OMP_TELEMETRY_SHARD_DIR": str(s_dir),
                "OMP_TELEMETRY_SUITE": suite_key,
            }
            if args.isolated_mem:
                env_overrides["RAYON_NUM_THREADS"] = "1"
            if kind == "integration" and target == "demos" and not include_slow:
                env_overrides["OMP_SKIP_SLOW"] = "1"

            if args.dry_run:
                prefix = " ".join(f"{k}={v}" for k, v in sorted(env_overrides.items()))
                info(f"[dry-run] {prefix} {' '.join(cmd)}")
                continue

            if s_dir.exists():
                shutil.rmtree(s_dir)
            s_dir.mkdir(parents=True, exist_ok=True)
            info(f"Running {suite_key}: {' '.join(cmd)}")
            suite_timeout = max(args.timeout, _SUITE_TIMEOUT_OVERRIDES.get(suite_key, 300))
            res_meta = _run_suite_subprocess(
                cmd,
                s_dir / "stdout.log",
                env_overrides=env_overrides,
                timeout=suite_timeout,
            )
            res_meta["suite_key"] = suite_key
            res_meta["kind"] = kind
            res_meta["cmd"] = cmd
            res_meta["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            (s_dir / "meta.json").write_text(json.dumps(res_meta, indent=2), encoding="utf-8")

            stdout_txt = (s_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
            _, lib_sum = parse_libtest_stdout(stdout_txt)
            rc = int(res_meta["exit_code"])
            rss_mb = (res_meta["peak_rss_bytes"] or 0) / (1024 * 1024)
            msg = (
                f"{suite_key}: {lib_sum['passed']} passed, {lib_sum['failed']} failed, "
                f"{lib_sum['ignored']} ignored ({res_meta['wall_time_s']:.2f}s, peak RSS {rss_mb:.1f} MiB)"
            )
            if rc == 0:
                ok(msg)
            else:
                failed_suites.append(suite_key)
                fail(f"{msg} [exit {rc}]")

        if args.dry_run:
            info(f"[dry-run] Would write {out_path} and {summary_path}")
            return 0

        # 3. Correlate & merge all suite subdirectories under shard_dir
        cs_meta = load_cross_solver_metadata()
        desc_index = load_test_descriptions()
        records: list[dict[str, Any]] = []
        suite_stats: dict[str, dict[str, Any]] = {}

        # Legacy flat jsonl directly in shard_dir (backward compatibility)
        flat_records = load_shard_dir(shard_dir)
        if flat_records:
            records.extend(flat_records)

        for child in sorted(shard_dir.iterdir()):
            if not child.is_dir():
                continue
            s_recs, s_info = correlate_suite_directory(child, meta_by_case=cs_meta, desc_index=desc_index)
            if child.name == "scorecard" and isinstance(s_info, dict):
                prov = s_info.get("provenance") or {}
                omp_version = str(prov.get("omp_version") or s_info.get("omp_version") or omp_version)
                chrono_version = str(prov.get("chrono_version") or s_info.get("chrono_version") or chrono_version)
                if s_info.get("disclaimer"):
                    disclaimer = str(s_info["disclaimer"])
                meta_p = child / "meta.json"
                if meta_p.is_file():
                    sc_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    suite_stats["scorecard"] = {
                        "suite": "scorecard",
                        "kind": "scorecard",
                        "domain": "Scorecard",
                        "exit_code": sc_meta.get("exit_code", 0),
                        "wall_time_s": sc_meta.get("wall_time_s", 0.0),
                        "cpu_user_s": None,
                        "cpu_system_s": None,
                        "peak_rss_bytes": None,
                        "records_count": len(s_recs),
                    }
            elif isinstance(s_info, dict):
                suite_stats[s_info["suite"]] = s_info
            records.extend(s_recs)

        env_info = collect_environment(cli if cli.is_file() else None)
        if cli.is_file():
            try:
                cp_ct = run_capture([str(cli), "info", "--require-cantera"], timeout=10)
                cantera_available = cp_ct.returncode == 0
            except Exception:
                cantera_available = False
        codebase_stats = collect_codebase_stats()
        full_doc, summary_doc = merge_telemetry_records(
            records,
            disclaimer=disclaimer,
            omp_version=omp_version,
            chrono_version=chrono_version,
            git_commit=_collect_git_sha(REPO_ROOT),
            chrono_commit=_collect_git_sha(REPO_ROOT / "chrono"),
            cantera_available=cantera_available,
            environment=env_info,
            codebase_stats=codebase_stats,
            suite_stats=suite_stats,
            meta_by_case=cs_meta,
            descriptions=desc_index,
        )
        errs = validate_telemetry_doc(full_doc)
        if errs:
            for e in errs:
                fail(e)
            return 1

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(full_doc, indent=2) + "\n", encoding="utf-8")
        summary_path.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
        c = full_doc["counts"]
        ok(
            f"Wrote {out_path} ({c['total']} record(s): {c['meets']} meets, "
            f"{c['outside']} outside, {c['skipped']} skipped, {c['error']} error)"
        )
        ok(f"Wrote {summary_path} ({len(summary_doc['by_domain'])} domain(s), {len(summary_doc['by_suite'])} suite(s))")
        if failed_suites:
            fail(f"Failed suite(s): {', '.join(failed_suites)}")
            return 1
        return 0
    finally:
        if tmp_obj is not None:
            if keep_shards:
                persist = out_path.parent / "telemetry_shards"
                if persist.exists():
                    shutil.rmtree(persist)
                shutil.copytree(shard_dir, persist)
                info(f"Kept shards at {persist}")
            tmp_obj.cleanup()
