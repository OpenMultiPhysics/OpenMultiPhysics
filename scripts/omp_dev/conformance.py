"""Local conformance run (`python3 scripts/dev.py conformance`).

Developer front end of `omp-cli conformance run`: builds nothing, calls the existing `omp-cli`, adds the git state of
the checkout, stores the result file under `TEST_OUTPUT/conformance/` and prints a compact table. With
`--compare A B` it reports what differs between two result files: capability differences first (they are the usual
explanation), then items whose outcome changed, then value shifts. Wall times are shown for information and never judged.

Outcomes are worded "meets criterion", "does not meet criterion" and "skipped". The files carry the V&V / PE sign-off
disclaimer of the binary; this module only passes it on.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from .common import REPO_ROOT, fail, header, info, ok, omp_cli_path, warn

SCHEMA = "omp-conformance-v1"
DEFAULT_OUT_DIR = REPO_ROOT / "TEST_OUTPUT" / "conformance"
MEETS = "meets criterion"
NOT_MEETS = "does not meet criterion"
SKIPPED = "skipped"
SECTIONS = ("scorecard", "gpu_selftest", "timing", "expected_values")


# ---------------------------------------------------------------------------
# reading result files
# ---------------------------------------------------------------------------


def load_report(path: Path) -> dict[str, Any]:
    """Read a result file and check its schema id."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file")
    return data


def report_items(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every item of a report by a key that is stable between runs: `<section>:<id>`."""
    items: dict[str, dict[str, Any]] = {}
    sc = report.get("scorecard") or {}
    for it in sc.get("items", []):
        items[f"scorecard:{it['id']}"] = {"outcome": it["outcome"], "value": it.get("measured"), "ref": it.get("reference")}
    gpu = report.get("gpu_selftest") or {}
    for part in gpu.get("parts", []):
        items[f"gpu_selftest:{part['part']}"] = {"outcome": part["outcome"], "value": None, "ref": None}
    for it in report.get("timing") or []:
        items[f"timing:{it['demo']}"] = {"outcome": it["outcome"], "value": None, "ref": None}
    ev = report.get("expected_values") or {}
    for it in ev.get("entries", []):
        key = f"expected_values:{it['id']}[{it['case']}] {it['comp']}:{it['channel']} {it['stat']}"
        items[key] = {"outcome": it["outcome"], "value": it.get("got"), "ref": it.get("value")}
    return items


def _selected(report: dict[str, Any]) -> dict[str, str]:
    """The selected backend of every capability group (`group` -> `id`), plus the host facts that decide numbers."""
    caps = report.get("capabilities") or {}
    out: dict[str, str] = {}
    host = caps.get("host") or {}
    for k in ("os", "arch", "cpu_brand", "logical_cores"):
        if host.get(k) is not None:
            out[f"host.{k}"] = str(host[k])
    threads = caps.get("threads") or {}
    for k in ("logical", "performance"):
        if threads.get(k) is not None:
            out[f"threads.{k}"] = str(threads[k])
    for gid, grp in (caps.get("groups") or {}).items():
        sel = [e.get("id") for e in grp.get("entries", []) if e.get("selected")]
        out[f"groups.{gid}"] = ",".join(str(s) for s in sel) if sel else "none"
    gen = caps.get("generated") or {}
    for k in ("omp_version", "build_profile", "chrono_ref"):
        if gen.get(k) is not None:
            out[f"build.{k}"] = str(gen[k])
    return out


def rel_diff(a: float, b: float) -> float:
    """|a - b| / scale with scale the larger magnitude (0 when both are zero)."""
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


# ---------------------------------------------------------------------------
# comparing two result files
# ---------------------------------------------------------------------------


def compare_reports(a: dict[str, Any], b: dict[str, Any], top: int = 10) -> dict[str, Any]:
    """What differs between two result files. Times are listed, never judged."""
    sa, sb = _selected(a), _selected(b)
    capability_changes = [
        {"key": k, "a": sa.get(k), "b": sb.get(k)} for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)
    ]
    ia, ib = report_items(a), report_items(b)
    outcome_changes = [
        {"item": k, "a": ia[k]["outcome"], "b": ib[k]["outcome"]}
        for k in sorted(set(ia) & set(ib))
        if ia[k]["outcome"] != ib[k]["outcome"]
    ]
    regressions = [c for c in outcome_changes if c["a"] == MEETS and c["b"] == NOT_MEETS]
    shifts: list[dict[str, Any]] = []
    for k in set(ia) & set(ib):
        va, vb = ia[k]["value"], ib[k]["value"]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va != vb:
            if math.isfinite(va) and math.isfinite(vb):
                shifts.append({"item": k, "a": va, "b": vb, "rel_diff": rel_diff(va, vb)})
    shifts.sort(key=lambda s: s["rel_diff"], reverse=True)
    times = []
    ta = {t["demo"]: t for t in (a.get("timing") or [])}
    tb = {t["demo"]: t for t in (b.get("timing") or [])}
    for demo in sorted(set(ta) & set(tb)):
        wa, wb = ta[demo].get("wall_s"), tb[demo].get("wall_s")
        if wa and wb:
            times.append({"demo": demo, "a_s": wa, "b_s": wb, "ratio_b_over_a": wb / wa})
    return {
        "a": a.get("run", {}).get("id"),
        "b": b.get("run", {}).get("id"),
        "capability_changes": capability_changes,
        "outcome_changes": outcome_changes,
        "regressions": regressions,
        "only_in_a": sorted(set(ia) - set(ib)),
        "only_in_b": sorted(set(ib) - set(ia)),
        "value_shifts": shifts[:top],
        "value_shift_count": len(shifts),
        "times": times,
    }


def format_compare(res: dict[str, Any]) -> str:
    lines = [f"A: {res['a']}", f"B: {res['b']}", ""]
    caps = res["capability_changes"]
    lines.append(f"Capability differences ({len(caps)}):")
    lines += [f"  {c['key']}: {c['a']} -> {c['b']}" for c in caps] or ["  none"]
    oc = res["outcome_changes"]
    lines.append(f"\nOutcome changes ({len(oc)}):")
    lines += [f"  {c['item']}: {c['a']} -> {c['b']}" for c in oc] or ["  none"]
    for label, key in (("Only in A", "only_in_a"), ("Only in B", "only_in_b")):
        items = res[key]
        lines.append(f"\n{label} ({len(items)}):")
        lines += [f"  {i}" for i in items[:20]] or ["  none"]
        if len(items) > 20:
            lines.append(f"  ... and {len(items) - 20} more")
    lines.append(f"\nValue shifts ({res['value_shift_count']} items differ; largest {len(res['value_shifts'])}):")
    lines += [f"  {s['item']}: {s['a']:.9g} -> {s['b']:.9g} (relative {s['rel_diff']:.2e})" for s in res["value_shifts"]] or [
        "  none"
    ]
    lines.append("\nWall times (information only, not judged):")
    lines += [
        f"  {t['demo']}: {t['a_s']:.2f} s -> {t['b_s']:.2f} s (x{t['ratio_b_over_a']:.2f})" for t in res["times"]
    ] or ["  none"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# table of one result file
# ---------------------------------------------------------------------------


def format_table(report: dict[str, Any]) -> str:
    run = report.get("run", {})
    summ = report.get("summary", {})
    lines = [
        f"{run.get('id')}  profile {run.get('profile')}  {run.get('wall_s', 0):.1f} s",
        f"{'section':<18} {'meets':>6} {'does not':>9} {'skipped':>8}",
    ]
    for name in SECTIONS:
        c = (summ.get("sections") or {}).get(name)
        if c is not None:
            lines.append(f"{name:<18} {c['meets']:>6} {c['does_not_meet']:>9} {c['skipped']:>8}")
    lines.append(f"{'total':<18} {summ.get('meets', 0):>6} {summ.get('does_not_meet', 0):>9} {summ.get('skipped', 0):>8}")
    for n in report.get("not_run", []):
        lines.append(f"not run: {n['section']} ({n['why']})")
    lines.append(f"overall: {summ.get('outcome')}")
    lines.append("Wall times are information only and are not part of any criterion.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------


def git_state() -> dict[str, Any]:
    """Commit, branch and dirty flag of the checkout (empty values when git is not available)."""

    def git(*args: str) -> str:
        try:
            r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), text=True, capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    return {
        "commit": git("rev-parse", "--short=8", "HEAD") or None,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain")),
    }


def build_command(cli: Path, args: argparse.Namespace) -> list[str]:
    cmd = [str(cli), "conformance", "run", "--profile", args.profile, "--out", "-"]
    if args.budget_min is not None:
        cmd += ["--budget-min", str(args.budget_min)]
    for flag, on in (("--no-gpu", args.no_gpu), ("--no-timing", args.no_timing), ("--slow", args.slow)):
        if on:
            cmd.append(flag)
    if args.only:
        cmd += ["--only", args.only]
    if args.note:
        cmd += ["--note", args.note]
    return cmd


def cmd_conformance(args: argparse.Namespace) -> int:
    if args.compare:
        try:
            a, b = (load_report(Path(p)) for p in args.compare)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            fail(str(e))
            return 2
        res = compare_reports(a, b)
        print(format_compare(res))
        # only an item that met its criterion in A and does not in B changes the exit code; times never do
        return 1 if res["regressions"] else 0

    cli = Path(args.bin) if args.bin else omp_cli_path("release")
    if not cli.exists():
        fail(f"{cli} not found; build it first (this command builds nothing)")
        return 2
    cmd = build_command(cli, args)
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    budget = args.budget_min if args.budget_min is not None else (20 if args.profile == "package" else 5)
    header(f"conformance run, profile {args.profile} (budget {budget} min)")
    try:
        r = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, stdout=subprocess.PIPE, timeout=budget * 60 + 600)
    except subprocess.TimeoutExpired:
        fail("omp-cli conformance run exceeded its budget by more than 10 minutes and was stopped")
        return 3
    if r.returncode not in (0, 1) or not r.stdout.strip():
        fail(f"omp-cli conformance run exited with {r.returncode}")
        return r.returncode or 3
    try:
        report = json.loads(r.stdout)
    except json.JSONDecodeError as e:
        fail(f"the result is not JSON: {e}")
        return 3
    report["run"]["git"] = git_state()
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report['run']['id']}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(report))
    info(f"result: {path}")
    if r.returncode == 0:
        ok("no item fails its criterion")
    else:
        warn("at least one item does not meet its criterion")
    return r.returncode


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "conformance",
        help="Run the local conformance profile with the built omp-cli (builds nothing) or compare two result files",
    )
    p.add_argument("--profile", choices=("quick", "package"), default="package", help="quick: scorecard only; package: everything (default)")
    p.add_argument("--budget-min", type=int, help="Whole-run budget in minutes (default: 5 quick, 20 package)")
    p.add_argument("--no-gpu", action="store_true", help="Skip the GPU helper self-tests")
    p.add_argument("--no-timing", action="store_true", help="Skip the timing set")
    p.add_argument("--slow", action="store_true", help="Also check the long-running expected values")
    p.add_argument("--only", help="Only expected values of examples whose id contains this text")
    p.add_argument("--note", default="", help="Free text stored in the result file")
    p.add_argument("--bin", help="omp-cli to use (default: target/release/omp-cli)")
    p.add_argument("--out-dir", help="Folder of the result file (default: TEST_OUTPUT/conformance)")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Compare two result files instead of running")
    p.add_argument("--dry-run", action="store_true", help="Print the omp-cli command without running it")
    p.set_defaults(func=cmd_conformance)
