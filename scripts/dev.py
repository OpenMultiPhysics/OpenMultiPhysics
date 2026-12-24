#!/usr/bin/env python3
"""Unified developer CLI entry shim for OpenMultiPhysics.

Implementation lives in `scripts/omp_dev/`. This shim preserves CLI execution
and re-exports public symbols imported by `scripts/tests/test_dev.py`.
"""

from __future__ import annotations

from omp_dev.audit import (
    DEFAULT_UNSAFE_ALLOWLIST,
    _audit_unregistered_demos,
    audit_c_abi,
    audit_file_sizes,
    audit_layers,
    audit_lib_subdirs,
    audit_paths,
    audit_unsafe,
    parse_c_header_prototypes,
    parse_rust_extern_c_fns,
    scan_ignored_tests,
    scan_layer_upward_refs,
    scan_unsafe_usage,
    write_layer_baseline,
    write_size_baseline,
    write_unsafe_baseline,
)
from omp_dev.build import _gpu_helper_specs, collect_live_units_from_json_lines, plan_stale_cleanup
from omp_dev.cli import build_parser, main
from omp_dev.common import (
    AREA_MAP_BEGIN_MARKER,
    AREA_MAP_END_MARKER,
    REPO_ROOT,
    REPO_SUBMODULES,
    available_test_modules,
)
from omp_dev.impact import (
    VALID_TEST_TIERS,
    _sync_marked_block,
    compute_impact,
    generate_architecture_table,
    load_area_test_map,
    load_test_tiers,
    resolve_tier_plan,
)
from omp_dev.scaffold import _infer_demo_domain

__all__ = [
    "AREA_MAP_BEGIN_MARKER",
    "AREA_MAP_END_MARKER",
    "DEFAULT_UNSAFE_ALLOWLIST",
    "REPO_ROOT",
    "REPO_SUBMODULES",
    "VALID_TEST_TIERS",
    "_audit_unregistered_demos",
    "_gpu_helper_specs",
    "_infer_demo_domain",
    "_sync_marked_block",
    "audit_c_abi",
    "audit_file_sizes",
    "audit_layers",
    "audit_lib_subdirs",
    "audit_paths",
    "audit_unsafe",
    "available_test_modules",
    "build_parser",
    "collect_live_units_from_json_lines",
    "compute_impact",
    "generate_architecture_table",
    "load_area_test_map",
    "load_test_tiers",
    "main",
    "parse_c_header_prototypes",
    "parse_rust_extern_c_fns",
    "plan_stale_cleanup",
    "resolve_tier_plan",
    "scan_ignored_tests",
    "scan_layer_upward_refs",
    "scan_unsafe_usage",
    "write_layer_baseline",
    "write_size_baseline",
    "write_unsafe_baseline",
]

if __name__ == "__main__":
    raise SystemExit(main())
