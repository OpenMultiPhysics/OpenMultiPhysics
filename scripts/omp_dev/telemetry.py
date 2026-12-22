"""Website telemetry aggregator (`python3 scripts/dev.py telemetry`).

Merges `omp-cli scorecard` output and JSONL shard files emitted under
`OMP_TELEMETRY_SHARD_DIR` into an `omp-website-telemetry-v1` JSON document plus a
compact `<stem>-summary.json` per-domain rollup, enriching `cross_solver` records
with open external-solver reference metadata from `omp/tests/cross_solver/data/*.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import tempfile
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
    run_stream,
    warn,
)

SCHEMA_VERSION = "omp-website-telemetry-v1"
DEFAULT_DISCLAIMER = (
    "Verification & validation benchmark report only; not a regulatory certification "
    "or substitute for independent physical testing and Professional Engineer (PE) sign-off."
)
VALID_VERDICTS: tuple[str, ...] = ("meets", "outside", "skipped", "error")

_VERDICT_MAP: dict[str, str] = {
    "meets": "meets",
    "meets criterion": "meets",
    "pass": "meets",
    "ok": "meets",
    "outside": "outside",
    "outside criterion": "outside",
    "fail": "outside",
    "skipped": "skipped",
    "skip": "skipped",
    "ignored": "skipped",
    "error": "error",
    "timeout": "error",
    "panic": "error",
}


def normalize_verdict(raw: str | None) -> str:
    if not raw:
        return "error"
    low = str(raw).strip().lower()
    return _VERDICT_MAP.get(low, "error")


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
        # Match by explicit case field, file stem, or test id prefix
        candidates = [
            str(out.get("case") or ""),
            str(out.get("file_stem") or ""),
            str(out.get("id") or "").split("::", 1)[0],
        ]
        for cand in candidates:
            if cand and cand in meta_by_case:
                out["external_solver"] = meta_by_case[cand]
                break
    return out


def _scorecard_to_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for o in payload.get("outcomes", []):
        verdict = normalize_verdict(o.get("status") or o.get("verdict"))
        records.append({
            "id": o.get("id", ""),
            "category": "scorecard",
            "suite": "scorecard",
            "domain": o.get("domain", ""),
            "title": o.get("title", ""),
            "demo_id": o.get("demo_id", ""),
            "measured": o.get("measured"),
            "reference": o.get("reference"),
            "unit": o.get("unit", ""),
            "rel_error_pct": o.get("rel_error_pct"),
            "tol_pct": o.get("tol_pct"),
            "wall_time_s": o.get("wall_time_s"),
            "verdict": verdict,
            "detail": o.get("detail"),
        })
    return records


def merge_telemetry_records(
    records: list[dict[str, Any]],
    *,
    disclaimer: str = DEFAULT_DISCLAIMER,
    omp_version: str = "unknown",
    chrono_version: str = "unknown",
    cantera_available: bool = False,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build validated `(full_doc, summary_doc)` in `omp-website-telemetry-v1` format."""
    cs_meta = meta_by_case if meta_by_case is not None else load_cross_solver_metadata()
    normalized: list[dict[str, Any]] = []
    for raw in records:
        rec = enrich_cross_solver_record(raw, cs_meta)
        rec["verdict"] = normalize_verdict(rec.get("verdict") or rec.get("status"))
        rec.pop("status", None)
        normalized.append(rec)

    by_verdict: dict[str, int] = {v: 0 for v in VALID_VERDICTS}
    by_domain: dict[str, dict[str, int]] = {}
    for rec in normalized:
        v = rec["verdict"]
        by_verdict[v] += 1
        dom = str(rec.get("domain") or rec.get("suite") or "general")
        bucket = by_domain.setdefault(dom, {k: 0 for k in VALID_VERDICTS})
        bucket[v] += 1

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    full_doc = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ts,
        "omp_version": omp_version,
        "chrono_version": chrono_version,
        "cantera_available": cantera_available,
        "disclaimer": disclaimer,
        "counts": {"total": len(normalized), **by_verdict},
        "records": normalized,
    }
    summary_doc = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ts,
        "omp_version": omp_version,
        "disclaimer": disclaimer,
        "counts": {"total": len(normalized), **by_verdict},
        "by_domain": dict(sorted(by_domain.items())),
    }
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
    return errors


def _unwrap_shard_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize tagged Rust `ShardEvent` JSONL lines into flat telemetry records."""
    ev = raw.get("event")
    if ev == "record" and isinstance(raw.get("record"), dict):
        return dict(raw["record"])
    if ev == "comparison" and isinstance(raw.get("comparison"), dict):
        comp = dict(raw["comparison"])
        comp.setdefault("id", comp.get("label", ""))
        comp.setdefault("category", "validation")
        return comp
    if ev == "run":
        return {
            "id": f"{raw.get('model', 'model')}::case_{raw.get('case_idx', 0)}",
            "category": "run",
            "verdict": "meets" if raw.get("ok") else "error",
            "problem_size": raw.get("problem_size"),
            "timing": raw.get("timing"),
            "resources": raw.get("resources"),
            "gpu": raw.get("gpu"),
            "detail": raw.get("detail"),
        }
    return raw


def load_shard_dir(shard_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not shard_dir.is_dir():
        return records
    for p in sorted(shard_dir.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if isinstance(raw, dict):
                    records.append(_unwrap_shard_event(raw))
            except json.JSONDecodeError:
                continue
    return records


def cmd_telemetry(args: argparse.Namespace) -> int:
    profile = args.profile
    out_path = Path(args.out)
    summary_path = out_path.with_name(f"{out_path.stem}-summary{out_path.suffix or '.json'}")
    cli = omp_cli_path(profile)

    header("OpenMultiPhysics Telemetry Aggregator")
    records: list[dict[str, Any]] = []
    omp_version = "unknown"
    chrono_version = "unknown"
    cantera_available = False
    disclaimer = DEFAULT_DISCLAIMER

    with tempfile.TemporaryDirectory(prefix="omp_telemetry_") as tmp:
        shard_dir = Path(args.shard_dir) if getattr(args, "shard_dir", None) else Path(tmp)

        # 1. Scorecard
        if not cli.is_file() and not args.dry_run:
            warn(f"{cli} not found; skipping scorecard execution")
        elif args.dry_run:
            info(f"[dry-run] {cli} scorecard --telemetry-json <tmp> --timeout {args.timeout}")
        else:
            sc_tel_path = Path(tmp) / "scorecard_telemetry.json"
            sc_cmd = [str(cli), "scorecard", "--telemetry-json", str(sc_tel_path), "--timeout", str(args.timeout)]
            cp = run_capture(sc_cmd, timeout=max(args.timeout * 4, 180))
            if cp.returncode == 0 and sc_tel_path.is_file():
                try:
                    sc_json = json.loads(sc_tel_path.read_text(encoding="utf-8"))
                    prov = sc_json.get("provenance") or {}
                    omp_version = str(prov.get("omp_version") or sc_json.get("omp_version") or omp_version)
                    chrono_version = str(prov.get("chrono_version") or sc_json.get("chrono_version") or chrono_version)
                    if sc_json.get("disclaimer"):
                        disclaimer = str(sc_json["disclaimer"])
                    if isinstance(sc_json.get("records"), list):
                        records.extend(sc_json["records"])
                    else:
                        records.extend(_scorecard_to_records(sc_json))
                    ok(f"Collected {len(records)} scorecard record(s)")
                except json.JSONDecodeError as exc:
                    warn(f"failed to parse scorecard telemetry JSON: {exc}")
            elif cp.returncode != 0 and "telemetry-json" in (cp.stderr + cp.stdout):
                info("Falling back to `omp-cli scorecard --json` (built binary predates --telemetry-json)")
                cp = run_capture(
                    [str(cli), "scorecard", "--json", "--timeout", str(args.timeout)],
                    timeout=max(args.timeout * 4, 180),
                )
                if cp.returncode == 0 and cp.stdout.strip():
                    try:
                        sc_json = json.loads(cp.stdout)
                        omp_version = str(sc_json.get("omp_version") or omp_version)
                        chrono_version = str(sc_json.get("chrono_version") or chrono_version)
                        cantera_available = bool(sc_json.get("cantera_available", False))
                        if sc_json.get("disclaimer"):
                            disclaimer = str(sc_json["disclaimer"])
                        records.extend(_scorecard_to_records(sc_json))
                        ok(f"Collected {len(records)} scorecard record(s)")
                    except json.JSONDecodeError as exc:
                        warn(f"failed to parse scorecard JSON output: {exc}")
                else:
                    warn(f"scorecard exited {cp.returncode}: {(cp.stderr or cp.stdout).strip()[:240]}")
            else:
                warn(f"scorecard exited {cp.returncode}: {(cp.stderr or '').strip()[:200]}")

        # 2. Optional test-suite shard runs
        if not args.scorecard_only:
            suites: list[str] = []
            if args.suite:
                suites = list(args.suite)
            elif args.all:
                suites = available_test_modules()

            env_overrides = {"OMP_TELEMETRY_SHARD_DIR": str(shard_dir)}
            if args.isolated_mem:
                env_overrides["RAYON_NUM_THREADS"] = "1"
            for mod in suites:
                cmd = ["cargo", "test"]
                cmd.extend(["--release"] if profile == "release" else ["--profile", profile])
                cmd.extend(["-p", "omp", "--test", mod])
                if args.isolated_mem:
                    cmd.extend(["--", "--test-threads=1"])
                rc = run_stream(
                    cmd,
                    timeout=max(args.timeout, 300),
                    dry_run=args.dry_run,
                    env_overrides=env_overrides,
                )
                if rc != 0:
                    warn(f"suite {mod} exited {rc} (continuing to aggregate produced shards)")

        # 3. Merge shards
        shard_records = load_shard_dir(shard_dir)
        if shard_records:
            ok(f"Loaded {len(shard_records)} shard record(s) from {shard_dir}")
            records.extend(shard_records)

    full_doc, summary_doc = merge_telemetry_records(
        records,
        disclaimer=disclaimer,
        omp_version=omp_version,
        chrono_version=chrono_version,
        cantera_available=cantera_available,
    )
    errs = validate_telemetry_doc(full_doc)
    if errs:
        for e in errs:
            fail(e)
        return 1

    if args.dry_run:
        info(f"[dry-run] Would write {out_path} and {summary_path}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_doc, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    ok(f"Wrote {out_path} ({full_doc['counts']['total']} record(s))")
    ok(f"Wrote {summary_path} ({len(summary_doc['by_domain'])} domain(s))")
    return 0
