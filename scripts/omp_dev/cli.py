"""Argument parser and entrypoint for `scripts/dev.py`."""

from __future__ import annotations

import argparse

from .audit import cmd_audit, cmd_baseline, cmd_check, cmd_hooks
from .build import cmd_build, cmd_clean, cmd_doctor, cmd_setup
from .conformance import add_parser as add_conformance_parser
from .env_docs import add_parser as add_env_docs_parser
from .impact import VALID_TEST_TIERS, cmd_docs, cmd_impact
from .index import cmd_index
from .ops_sync import add_parser as add_ops_sync_parser
from .scaffold import DOMAIN_LOCATIONS, cmd_new
from .telemetry import cmd_telemetry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 scripts/dev.py",
        description="Unified developer CLI for OpenMultiPhysics.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check toolchains, native libs, build staleness, and git hooks")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doc.set_defaults(func=cmd_doctor)

    # setup
    p_set = sub.add_parser("setup", help="First-time setup: shallow solidcraft init, prebuilt Chrono/Cantera, git hooks")
    p_set.add_argument("--with-chrono-src", action="store_true", help="Check out full recursive submodules (including Chrono/Cantera sources)")
    p_set.add_argument("--submodules", action="store_true", help="Alias for --with-chrono-src (`git submodule update --init --recursive`)")
    p_set.add_argument("--force", action="store_true", help="Re-fetch Chrono/Cantera even if build/ dirs exist")
    p_set.add_argument("--no-hooks", action="store_true", help="Skip installing .githooks")
    p_set.add_argument("--build", action="store_true", help="Also build omp-cli and GPU helpers after setup")
    p_set.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_set.set_defaults(func=cmd_setup)

    # build
    p_bld = sub.add_parser("build", help="Smart incremental build (bridge, omp-cli/omp, GPU helpers, optional Chrono)")
    p_bld.add_argument("--omp", action="store_true", help="Build `omp-cli` by default (combine with --gui or --bins for desktop app)")
    p_bld.add_argument("--gui", action="store_true", help="Build the desktop GUI binary (`--bin omp`)")
    p_bld.add_argument("--bins", action="store_true", help="Build all omp workspace binaries (`--bins`)")
    p_bld.add_argument("--gpu", action="store_true", help="Build GPU compute helpers (`omp-gpu`, `omp-lbm`, `omp-mpm`, `omp-vbd`)")
    p_bld.add_argument("--bridge", action="store_true", help="Rebuild C++ Chrono/Cantera bridge incrementally")
    p_bld.add_argument("--chrono", action="store_true", help="Incrementally rebuild local build/chrono tree, then bridge")
    p_bld.add_argument("--all", action="store_true", help="Build all omp binaries and all GPU compute helpers")
    p_bld.add_argument("--profile", choices=("release", "dist"), default="release", help="Cargo profile (default: release)")
    p_bld.add_argument("--quiet", action="store_true", help="Write build output to TEST_OUTPUT/build-<time>.log; print only compiler errors, warning/error counts, final status and the log path")
    p_bld.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    p_bld.set_defaults(func=cmd_build)

    # impact
    p_imp = sub.add_parser("impact", help="Map git diff to affected test modules, scorecard domains, demos, and rebuilds")
    p_imp.add_argument("--base", help="Git ref to diff against (e.g. origin/main)")
    p_imp.add_argument("--files", nargs="*", help="Explicit repo-relative file paths instead of git diff")
    p_imp.add_argument("--json", action="store_true", help="Output JSON")
    p_imp.set_defaults(func=cmd_impact)

    # audit
    p_aud = sub.add_parser(
        "audit",
        help="Fast zero-compile checks: tests, demos, paths, layers, C ABI, file sizes, quarantine, DCO, git hooks",
    )
    p_aud.add_argument("--base", help="Git ref for commit history audit (e.g. origin/main)")
    p_aud.add_argument("--skip-commits", action="store_true", help="Skip commit message / DCO checks")
    p_aud.add_argument("--soft-commits", action="store_true", help="Treat commit-history findings as warnings")
    p_aud.add_argument("--staged", action="store_true", help="Fast pre-commit hook check on staged files")
    p_aud.add_argument("--commit-msg", help="Validate commit message file (DCO + Conventional Commits)")
    p_aud.add_argument("--layers", action="store_true", help="Run omp-core module layer ratchet check")
    p_aud.add_argument("--write-baseline", action="store_true", help="Write current omp-core layer upward-ref counts to scripts/layer_baseline.json")
    p_aud.add_argument("--paths", action="store_true", help="Run repository path-existence audit (print every file:line:path)")
    p_aud.add_argument("--abi", action="store_true", help="Run C ABI consistency check (omp/bridge/*.h vs Rust extern \"C\")")
    p_aud.add_argument("--sizes", action="store_true", help="Run Rust file-size ratchet check (>2500 lines)")
    p_aud.add_argument("--strict-sizes", action="store_true", help="Fail instead of warn when a tracked large Rust file grows")
    p_aud.add_argument("--write-size-baseline", action="store_true", help="Write current >2500-line Rust files to scripts/size_baseline.json")
    p_aud.add_argument("--quarantine", action="store_true", help="Run ignored / quarantined test check")
    p_aud.add_argument("--docs", action="store_true", help="Run scripts/area_test_map.json and ARCHITECTURE.md sync check")
    p_aud.add_argument("--ratchets", action="store_true", help="Only the size / layer / unsafe ratchets, silent when clean, exit 1 on regression (for a session-end hook)")
    p_aud.add_argument("--touched-since", metavar="MARKER", help="With --ratchets: report only files newer than the marker file (all when it does not exist)")
    p_aud.add_argument("--brief", action="store_true", help="With --ratchets: at most 12 lines")
    p_aud.add_argument("--libs", action="store_true", help="Check native-library folder lists (LIB_SUBDIRS) agree in omp/build.rs, platform.rs and package.sh")
    p_aud.add_argument("--kernels", action="store_true", help="Report free functions that repeat a shared numeric kernel of omp-core/src/math.rs")
    p_aud.add_argument("--unsafe", dest="unsafe_audit", action="store_true", help="Run unsafe allow-list and // SAFETY: ratchet check")
    p_aud.add_argument("--write-unsafe-baseline", action="store_true", help="Write current unsafe allow-list counts to scripts/unsafe_baseline.json")
    p_aud.add_argument("--verbose", "-v", action="store_true", help="Print full lists without per-file truncation")
    p_aud.set_defaults(func=cmd_audit)

    # docs
    p_docs = sub.add_parser("docs", help="Sync or verify generated tables and counts in ARCHITECTURE.md; report stale counts in other docs")
    p_docs.add_argument("--write", action="store_true", help="Rewrite marked table block in ARCHITECTURE.md in place")
    p_docs.add_argument("--check", action="store_true", help="Verify ARCHITECTURE.md matches generated table (default)")
    p_docs.add_argument("--print", dest="print_table", action="store_true", help="Print the marked table snippet to stdout")
    p_docs.set_defaults(func=cmd_docs)

    # clean
    p_cln = sub.add_parser("clean", help="Safely prune stale Cargo units from target/ (never by date)")
    p_cln.add_argument("--stale", action="store_true", help="Identify stale units using Cargo's JSON artifact list (dry-run by default)")
    p_cln.add_argument("--apply", action="store_true", help="Actually delete the stale units (without this flag, dry-run only)")
    p_cln.add_argument("--profile", choices=("release", "dist"), default="release", help="Cargo profile under target/ (default: release)")
    p_cln.add_argument("--drop-debug", action="store_true", help="Also include target/debug in the clean-up")
    p_cln.add_argument("--include-all-bins", action="store_true", help="Query omp, omp-gpu, omp-lbm, omp-mpm, omp-vbd even if not currently built")
    p_cln.add_argument("--from-json", nargs="*", help="Read saved `cargo --message-format=json` files instead of running cargo")
    p_cln.set_defaults(func=cmd_clean)

    # check
    p_chk = sub.add_parser("check", help="Pre-PR verification: audit + affected test modules + scorecard")
    p_chk.add_argument("--base", help="Git ref to diff against (e.g. origin/main)")
    p_chk.add_argument("--quick", action="store_true", help="Run audit and scorecard only (skip cargo test)")
    p_chk.add_argument("--build", action="store_true", help="Rebuild affected targets before checking")
    p_chk.add_argument("--no-audit", action="store_true", help="Skip static audit")
    p_chk.add_argument("--no-test", action="store_true", help="Skip integration tests")
    p_chk.add_argument("--tier", choices=VALID_TEST_TIERS, help="Filter integration tests by dynamic tier (fast/model/slow/gpu/helper)")
    p_chk.add_argument("--include-ignored", action="store_true", help="Also run #[ignore] tests belonging to --tier")
    p_chk.add_argument("--all-tests", action="store_true", help="Run the full omp test suite instead of only affected modules")
    p_chk.add_argument("--no-scorecard", action="store_true", help="Skip omp-cli scorecard")
    p_chk.add_argument("--scorecard-all", action="store_true", help="Run all scorecard cases instead of only affected domains")
    p_chk.add_argument("--timeout", type=int, default=300, help="Per-model timeout in seconds (default: 300)")
    p_chk.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_chk.set_defaults(func=cmd_check)

    # baseline
    p_base = sub.add_parser("baseline", help="Save and diff .ompr simulation baselines across solver edits")
    p_base.add_argument("action", choices=("save", "diff", "list"), help="Baseline action")
    p_base.add_argument("name", nargs="?", default="default", help="Baseline name (stored under TEST_OUTPUT/baselines/<name>)")
    p_base.add_argument("--demos", nargs="*", help="Explicit demo IDs to run")
    p_base.add_argument("--affected", action="store_true", help="Use demos inferred from current git diff")
    p_base.add_argument("--base", help="Git ref for --affected diff")
    p_base.add_argument("--kpi-tol", type=float, default=1e-3, help="Relative KPI tolerance for `diff` (default: 1e-3)")
    p_base.add_argument("--fail-on-regression", action="store_true", help="Return non-zero if `omp-cli diff` detects a regression")
    p_base.add_argument("--md", action="store_true", help="Markdown diff output")
    p_base.add_argument("--timeout", type=int, default=300, help="Per-demo timeout in seconds (default: 300)")
    p_base.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_base.set_defaults(func=cmd_baseline)

    # hooks
    p_hk = sub.add_parser("hooks", help="Manage opt-in repository git hooks (.githooks/)")
    p_hk.add_argument("action", choices=("install", "uninstall", "status"))
    p_hk.set_defaults(func=cmd_hooks)

    # index
    p_idx = sub.add_parser("index", help="Zero-compile compact context maps for coding agents")
    grp_idx = p_idx.add_mutually_exclusive_group()
    grp_idx.add_argument("--domain", help="Index one domain under omp-core/src/<id> and domain_registry.rs")
    grp_idx.add_argument("--touchpoints", help="Locate all repository touchpoints for a component kind")
    grp_idx.add_argument("--ffi", action="store_true", help="Pair chrono.rs/accel.rs/cantera.rs extern \"C\" fns with omp/bridge/")
    grp_idx.add_argument("--mcp", action="store_true", help="List registered MCP tools grouped by module")
    grp_idx.add_argument(
        "--outline",
        metavar="FILE.rs",
        help="Item outline of one Rust file: kind, name, start-end lines, length (top-level and impl/trait/mod items; "
        "ranges are heuristic, from a brace scanner that skips comments and strings)",
    )
    grp_idx.add_argument(
        "--symbol",
        metavar="NAME",
        help="Definitions of a fn/type NAME across workspace crates (not chrono/, solidcraft/, target/), "
        "files referencing it, and same/near-named helpers in shared helper locations",
    )
    grp_idx.add_argument("--kind", metavar="KIND", help="One card for a component kind: domain, definition, attributes, channels, touchpoints, demos, tests")
    grp_idx.add_argument("--changed", action="store_true", help="Summarize the working-tree diff by area: files, +/- lines, affected test modules")
    p_idx.add_argument("--min-lines", type=int, default=0, help="With --outline: only items of at least N lines")
    p_idx.add_argument("--base", help="With --changed: git ref to diff the working tree against (default: HEAD)")
    p_idx.add_argument("--max-items", type=int, default=24, help="Cap list lengths for compact output (default: 24)")
    p_idx.add_argument("--json", action="store_true", help="Output compact JSON")
    p_idx.set_defaults(func=cmd_index)

    # telemetry
    p_tel = sub.add_parser("telemetry", help="Aggregate scorecard, unit, and integration suites into website telemetry JSON")
    p_tel.add_argument("--profile", choices=("release", "dist"), default="release", help="Cargo profile (default: release)")
    p_tel.add_argument("--suite", action="append", help="Test module(s) or unit:<crate> to run with OMP_TELEMETRY_SHARD_DIR (repeatable)")
    p_tel.add_argument("--all", action="store_true", help="Run scorecard, unit suites, and all active integration test modules")
    p_tel.add_argument("--include-unit", action="store_true", help="Include workspace --lib unit test suites (auto-enabled with --all)")
    p_tel.add_argument("--no-unit", action="store_true", help="Skip workspace --lib unit test suites even with --all")
    p_tel.add_argument("--include-slow", action="store_true", help="Do not set OMP_SKIP_SLOW=1 on the demos integration suite")
    p_tel.add_argument("--scorecard-only", action="store_true", help="Only run scorecard (skip cargo test suites)")
    p_tel.add_argument("--isolated-mem", action="store_true", help="Run each test binary single-threaded for memory isolation")
    p_tel.add_argument("--shard-dir", help="Persistent shard directory (retains per-suite folders for incremental re-runs)")
    p_tel.add_argument("--keep-shards", action="store_true", help="Keep temporary shard directory after run")
    p_tel.add_argument("--timeout", type=int, default=300, help="Per-benchmark/suite timeout in seconds (default: 300)")
    p_tel.add_argument(
        "--out",
        default="benchmarks/website-vv-telemetry.json",
        help="Destination telemetry JSON path (also writes <stem>-summary.json)",
    )
    p_tel.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_tel.set_defaults(func=cmd_telemetry)

    # conformance
    add_conformance_parser(sub)
    add_ops_sync_parser(sub)
    add_env_docs_parser(sub)

    # new (scaffolders)
    p_new = sub.add_parser("new", help="Scaffold a new validation test, demo, or component checklist")
    sub_new = p_new.add_subparsers(dest="kind_type", required=True)

    p_nt = sub_new.add_parser("test", help="Create and register an integration test in omp/tests/<module>/")
    p_nt.add_argument("module", help="Physics test module under omp/tests/ (e.g. thermal, circuit, fea, mechanics)")
    p_nt.add_argument("name", help="Test file and function name in snake_case")
    p_nt.add_argument("--desc", help="One-line description of the physical verification check")
    p_nt.add_argument("--demo", help="Optional built-in demo ID to run inside the test")
    p_nt.add_argument("--dry-run", action="store_true", help="Preview generated file without writing")
    p_nt.set_defaults(func=cmd_new)

    p_nd = sub_new.add_parser("demo", help="Create a new example model in omp-demos/src/<domain>/")
    p_nd.add_argument("id", help="Demo identifier in snake_case (file name)")
    p_nd.add_argument("--domain", help="Target domain folder under omp-demos/src/ (default: inferred from --topic or 'mechanics')")
    p_nd.add_argument("--title", help="Human-readable demo title")
    p_nd.add_argument("--topic", default="Mechanics", help='Example browser topic (e.g. "Heat transfer", "Electrical circuits")')
    p_nd.add_argument("--dim", default="0D", help='Dimensionality tag (e.g. "0D", "1D", "2D", "3D", "0D+3D")')
    p_nd.add_argument("--complexity", choices=("Simple", "Intermediate", "Advanced", "Flagship"), default="Intermediate")
    p_nd.add_argument("--register", action="store_true", help="Also append registration line to omp-demos/src/<domain>/mod.rs")
    p_nd.add_argument("--dry-run", action="store_true", help="Preview without writing")
    p_nd.set_defaults(func=cmd_new)

    p_nc = sub_new.add_parser("component", help="Print a tailored DomainDescriptor checklist for adding a new component")
    p_nc.add_argument("kind", help="Component kind identifier in snake_case (e.g. th_phase_change_plate)")
    p_nc.add_argument("--domain", choices=sorted(DOMAIN_LOCATIONS.keys()), default="thermal", help="Primary physics domain")
    p_nc.set_defaults(func=cmd_new)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
