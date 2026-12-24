"""Unit tests for scripts/dev.py (standard-library unittest only)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dev  # noqa: E402


class TestImpactAndDocs(unittest.TestCase):
    def test_repo_area_test_map_is_valid_and_complete(self) -> None:
        data = dev.load_area_test_map()
        self.assertGreater(len(data["rules"]), 50)
        known_mods = set(dev.available_test_modules())
        covered: set[str] = set()
        for rule in data["rules"]:
            prefix = rule["prefix"]
            first = prefix.split("/", 1)[0]
            if first not in dev.REPO_SUBMODULES:
                self.assertTrue(
                    (dev.REPO_ROOT / prefix.rstrip("/")).exists(),
                    f"area_test_map.json prefix missing on disk: {prefix}",
                )
            for t in rule["tests"]:
                self.assertIn(t, known_mods, f"unknown test module {t!r} in {prefix!r}")
                covered.add(t)
        uncovered = sorted((known_mods - covered) - {"perturbation"})
        self.assertEqual(uncovered, [], f"unmapped test modules: {uncovered}")

    def test_compute_impact_post_split_paths(self) -> None:
        imp = dev.compute_impact(
            [
                "omp-core/src/thermal/net.rs",
                "omp-demos/src/circuit/el_rc_step.rs",
                "omp-demos/src/prelude.rs",
                "omp-demos/src/expected/foo_expected.rs",
                "omp-render/src/device.rs",
                "omp-core/build.rs",
                "mpm/src/lib.rs",
                "omp/tests/circuit/rc_step.rs",
            ]
        )
        self.assertIn("thermal", imp["test_modules"])
        self.assertIn("demos", imp["test_modules"])
        self.assertIn("render", imp["test_modules"])
        self.assertIn("continuum", imp["test_modules"])
        self.assertIn("circuit", imp["test_modules"])
        self.assertIn("el_rc_step", imp["demos"])
        self.assertNotIn("prelude", imp["demos"])
        self.assertNotIn("foo_expected", imp["demos"])
        self.assertIn("bridge", imp["rebuilds"])
        self.assertIn("omp", imp["rebuilds"])
        self.assertIn("omp-mpm", imp["rebuilds"])
        self.assertEqual(imp["unmapped_files"], [])

    def test_audit_unregistered_demos_subfolders_and_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ddir = Path(tmp)
            (ddir / "lib.rs").write_text(
                "pub(crate) mod prelude;\nmod circuit;\nconst GROUPS: &[&[DemoEntry]] = &[\n    circuit::ENTRIES,\n];\n",
                encoding="utf-8",
            )
            (ddir / "prelude.rs").write_text("pub use omp_core::model::Project;\n", encoding="utf-8")
            (ddir / "expected").mkdir()
            (ddir / "expected" / "circuit.rs").write_text("// expected\n", encoding="utf-8")
            (ddir / "circuit").mkdir()
            (ddir / "circuit" / "mod.rs").write_text(
                'crate::demo_group! {\n    el_rc_step: "0D", "Electrical circuits", "RC", "", Simple;\n}\n',
                encoding="utf-8",
            )
            (ddir / "circuit" / "el_rc_step.rs").write_text("pub fn build() {}\n", encoding="utf-8")
            (ddir / "circuit" / "empty_placeholder.rs").write_text("", encoding="utf-8")

            self.assertEqual(dev._audit_unregistered_demos(ddir), [])

            # Unregistered demo in domain folder
            (ddir / "circuit" / "el_unreg.rs").write_text("pub fn build() {}\n", encoding="utf-8")
            issues = dev._audit_unregistered_demos(ddir)
            self.assertTrue(any("el_unreg.rs" in i for i in issues), issues)
            (ddir / "circuit" / "el_unreg.rs").unlink()

            # Domain folder missing from GROUPS in lib.rs
            (ddir / "thermal").mkdir()
            (ddir / "thermal" / "mod.rs").write_text("crate::demo_group! {}\n", encoding="utf-8")
            issues2 = dev._audit_unregistered_demos(ddir)
            self.assertTrue(any("thermal::ENTRIES" in i for i in issues2), issues2)

        # Live repository check
        self.assertEqual(dev._audit_unregistered_demos(), [])
        self.assertEqual(dev._infer_demo_domain("Heat transfer", ["thermal", "mechanics"]), "thermal")
        self.assertEqual(dev._infer_demo_domain("Unknown topic", ["thermal", "mechanics"]), "mechanics")

    def test_sync_marked_block_roundtrip_and_errors(self) -> None:
        sample_map = {
            "version": 1,
            "doc_group_order": ["thermal"],
            "rules": [
                {
                    "prefix": "omp-core/src/thermal/",
                    "doc_group": "thermal",
                    "tests": ["thermal"],
                    "scorecard": ["Thermal"],
                    "demos": [],
                    "crates": ["omp-core"],
                }
            ],
        }
        table = dev.generate_architecture_table(sample_map)
        self.assertIn("`omp-core/src/thermal/`", table)
        self.assertIn("`thermal`", table)
        self.assertIn("`Thermal`", table)

        doc = f"# Arch\n{dev.AREA_MAP_BEGIN_MARKER}\nold\n{dev.AREA_MAP_END_MARKER}\nTail\n"
        updated, status = dev._sync_marked_block(doc, dev.AREA_MAP_BEGIN_MARKER, dev.AREA_MAP_END_MARKER, table)
        self.assertEqual(status, "updated")
        assert updated is not None
        self.assertIn(table, updated)

        updated2, status2 = dev._sync_marked_block(updated, dev.AREA_MAP_BEGIN_MARKER, dev.AREA_MAP_END_MARKER, table)
        self.assertEqual(status2, "unchanged")
        self.assertEqual(updated2, updated)

        _, missing_status = dev._sync_marked_block("# No markers\n", dev.AREA_MAP_BEGIN_MARKER, dev.AREA_MAP_END_MARKER, table)
        self.assertEqual(missing_status, "missing_markers")

        inv_doc = f"{dev.AREA_MAP_END_MARKER}\n{dev.AREA_MAP_BEGIN_MARKER}\n"
        _, inv_status = dev._sync_marked_block(inv_doc, dev.AREA_MAP_BEGIN_MARKER, dev.AREA_MAP_END_MARKER, table)
        self.assertEqual(inv_status, "inverted_markers")


class TestPathAudit(unittest.TestCase):
    def test_path_audit_detects_missing_without_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "omp-core" / "src").mkdir(parents=True)
            (root / "omp-core" / "src" / "assemble.rs").write_text("", encoding="utf-8")
            (root / "omp" / "bridge").mkdir(parents=True)
            (root / "omp" / "bridge" / "omp_chrono.h").write_text("", encoding="utf-8")
            (root / "omp-demos" / "src").mkdir(parents=True)
            (root / "omp-demos" / "src" / "lib.rs").write_text("", encoding="utf-8")
            (root / "README.md").write_text(
                "\n".join(
                    [
                        "Valid code span: `omp-core/src/assemble.rs` and glob `omp/bridge/*.h`.",
                        "Valid placeholder: `omp-demos/src/<demo_id>.rs` and `omp-demos/src/my_demo.rs`.",
                        "Valid generated path: `web/dist` and `licenses/rust/RUST_CRATES.txt`.",
                        "Valid URL: https://example.com/omp/src/nonexistent.rs and [ext](https://example.com/x).",
                        "Valid link: [bridge](omp/bridge/omp_chrono.h#L1).",
                        "```bash",
                        "omp/src/inside_fence_ignored.rs",
                        "```",
                        "Broken code span: `omp/src/assemble.rs`.",
                        "Broken placeholder parent: `omp/src/demos/<demo_id>.rs`.",
                        "Broken link: [gone](omp-core/src/does_not_exist.rs).",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            missing = dev.audit_paths(repo_root=root, files=["README.md"])
            self.assertEqual(
                missing,
                [
                    ("README.md", 9, "omp/src/assemble.rs"),
                    ("README.md", 10, "omp/src/demos/<demo_id>.rs"),
                    ("README.md", 11, "omp-core/src/does_not_exist.rs"),
                ],
            )

    def test_dev_py_and_githooks_have_zero_missing_paths(self) -> None:
        missing = dev.audit_paths(
            repo_root=dev.REPO_ROOT,
            files=[
                "scripts/dev.py",
                ".githooks/pre-commit",
                ".githooks/commit-msg",
                ".githooks/README.md",
            ],
        )
        self.assertEqual(missing, [], f"stale paths remain in tooling/hooks: {missing}")


class TestLayerAudit(unittest.TestCase):
    def test_layer_scanner_and_ratchet(self) -> None:
        layers = [
            {"name": "kernel", "modules": ["units"]},
            {"name": "schema", "modules": ["model"]},
            {"name": "engine", "modules": ["run"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "omp-core" / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text("pub mod units;\npub mod model;\npub mod run;\n", encoding="utf-8")
            (src / "units.rs").write_text(
                "\n".join(
                    [
                        "// crate::run::ignored_comment",
                        'const S: &str = "crate::model::ignored_string";',
                        "use crate::model::Project;",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (src / "model.rs").write_text("use crate::units::SI;\n", encoding="utf-8")
            (src / "run.rs").write_text("use crate::{units::SI, model::Project};\n", encoding="utf-8")

            upward, unassigned = dev.scan_layer_upward_refs(src, layers)
            self.assertEqual(unassigned, [])
            self.assertEqual(upward, {"units -> model": 1})

            bpath = root / "layer_baseline.json"
            dev.write_layer_baseline(src, bpath, layers)
            errs, warns, _ = dev.audit_layers(src, bpath)
            self.assertEqual(errs, [])
            self.assertEqual(warns, [])

            # Add a new upward reference via braced import -> must fail
            (src / "model.rs").write_text("use crate::{units::SI, run::CaseResult};\n", encoding="utf-8")
            errs2, _, _ = dev.audit_layers(src, bpath)
            self.assertTrue(any("model -> run" in e for e in errs2), errs2)

            # Remove the existing upward ref -> passes with tighten warning
            (src / "model.rs").write_text("use crate::units::SI;\n", encoding="utf-8")
            (src / "units.rs").write_text("pub const X: f64 = 1.0;\n", encoding="utf-8")
            errs3, warns3, _ = dev.audit_layers(src, bpath)
            self.assertEqual(errs3, [])
            self.assertEqual(len(warns3), 1)

            # Unassigned pub mod in lib.rs -> must fail
            (src / "lib.rs").write_text(
                "pub mod units;\npub mod model;\npub mod run;\npub mod rogue;\n",
                encoding="utf-8",
            )
            errs4, _, _ = dev.audit_layers(src, bpath)
            self.assertTrue(any("rogue" in e for e in errs4), errs4)


class TestCAbiParserAndAudit(unittest.TestCase):
    def test_parse_c_header_and_rust_extern_c(self) -> None:
        header = """
        #ifndef TEST_H
        #define TEST_H
        #ifdef __cplusplus
        extern "C" {
        #endif
        typedef struct OmpSys OmpSys;
        typedef struct OmpAct {
            int a;
            double b;
        } OmpAct;
        enum OmpKind { A = 0, B = 1 };
        typedef int (*cb_fn)(void* ctx, int x);
        // comment fn: int omp_fake(int a);
        OmpSys* omp_zero(void);
        int omp_two(OmpSys* s, const double pos[3]);
        int omp_with_cb(OmpSys* s, int (*law)(void*, int), void* ctx);
        #ifdef __cplusplus
        }
        #endif
        #endif
        """
        c_fns = dev.parse_c_header_prototypes(header)
        self.assertEqual(c_fns, {"omp_zero": 0, "omp_two": 2, "omp_with_cb": 3})

        rust = """
        unsafe extern "C" {
            // fn omp_fake(a: i32);
            fn omp_zero() -> *mut OmpSys;
            fn omp_two(
                s: *mut OmpSys,
                pos: *const f64,
            ) -> c_int;
            fn omp_with_cb(s: *mut OmpSys, law: unsafe extern "C" fn(*mut c_void, c_int) -> c_int, ctx: *mut c_void) -> c_int;
        }
        """
        rs_fns = dev.parse_rust_extern_c_fns(rust)
        self.assertEqual(rs_fns, {"omp_zero": 0, "omp_two": 2, "omp_with_cb": 3})

    def test_c_abi_detects_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "omp" / "bridge").mkdir(parents=True)
            (root / "omp-core" / "src").mkdir(parents=True)
            (root / "omp" / "bridge" / "omp_chrono.h").write_text(
                'extern "C" {\nint omp_ok(int a);\nint omp_mismatch(int a, int b);\nint omp_c_only(void);\n}\n',
                encoding="utf-8",
            )
            (root / "omp-core" / "src" / "chrono.rs").write_text(
                'unsafe extern "C" {\n  fn omp_ok(a: i32) -> i32;\n  fn omp_mismatch(a: i32) -> i32;\n  fn omp_missing(a: i32);\n}\n',
                encoding="utf-8",
            )
            errs, notes, _ = dev.audit_c_abi(root)
            self.assertEqual(len(errs), 2, errs)
            self.assertTrue(any("omp_mismatch" in e for e in errs))
            self.assertTrue(any("omp_missing" in e for e in errs))
            self.assertTrue(any("omp_c_only" in n for n in notes))

    def test_repo_c_abi_is_consistent(self) -> None:
        errs, _, stats = dev.audit_c_abi(dev.REPO_ROOT)
        self.assertEqual(errs, [], f"C ABI mismatches in repo: {errs}")
        self.assertGreaterEqual(stats["rust_chrono_fns"], 240)
        self.assertGreaterEqual(stats["cantera_fns"], 20)


class TestSizeAndQuarantine(unittest.TestCase):
    def test_size_ratchet_detects_growth_and_new_large_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "omp-core" / "src").mkdir(parents=True)
            big = root / "omp-core" / "src" / "big.rs"
            big.write_text("x\n" * 12, encoding="utf-8")
            bpath = root / "size_baseline.json"
            dev.write_size_baseline(root, bpath, threshold=10)
            regs, _, _ = dev.audit_file_sizes(root, bpath)
            self.assertEqual(regs, [])

            big.write_text("x\n" * 15, encoding="utf-8")
            new_big = root / "omp-core" / "src" / "new_big.rs"
            new_big.write_text("y\n" * 11, encoding="utf-8")
            regs2, _, _ = dev.audit_file_sizes(root, bpath)
            self.assertEqual(len(regs2), 2, regs2)

    def test_quarantine_scanner_categorizes_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "omp" / "tests" / "thermal").mkdir(parents=True)
            (root / "omp" / "tests" / "perturbation").mkdir(parents=True)
            (root / "omp" / "tests" / "thermal" / "t.rs").write_text(
                '#[test]\n#[ignore]\nfn bare_ignore() {}\n\n#[test]\n#[ignore = "quarantine: issue 42"]\nfn q_test() {}\n',
                encoding="utf-8",
            )
            (root / "omp" / "tests" / "perturbation" / "p.rs").write_text(
                '#[test]\n#[ignore = "nonstandard perturbation suite"]\nfn pert_test() {}\n',
                encoding="utf-8",
            )
            res = dev.scan_ignored_tests(root)
            self.assertEqual([e["fn"] for e in res["missing_reason"]], ["bare_ignore"])
            self.assertEqual([e["fn"] for e in res["quarantined"]], ["q_test"])
            self.assertEqual([e["fn"] for e in res["opt_in_suite"]], ["pert_test"])


class TestCleanStale(unittest.TestCase):
    def test_clean_stale_keeps_live_units_regardless_of_mtime_and_protects_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp) / "target"
            bdir = troot / "release" / "build"

            # Modern layout: live old unit + stale brand-new unit
            live_modern = bdir / "serde" / "0123456789abcdef"
            stale_modern = bdir / "serde" / "fedcba9876543210"
            (live_modern / "out").mkdir(parents=True)
            (stale_modern / "out").mkdir(parents=True)
            live_file = live_modern / "out" / "libserde.rlib"
            stale_file = stale_modern / "out" / "libserde.rlib"
            live_file.write_bytes(b"a" * 100)
            stale_file.write_bytes(b"b" * 250)
            # Set live unit mtime far in the past to verify cleanup NEVER uses dates
            os.utime(live_file, (1_000_000, 1_000_000))

            # Classic layout: live build-script out_dir + stale classic unit
            live_classic = bdir / "foo-1111222233334444"
            stale_classic = bdir / "foo-5555666677778888"
            (live_classic / "out").mkdir(parents=True)
            (stale_classic / "out").mkdir(parents=True)
            (stale_classic / "out" / "blob").write_bytes(b"c" * 50)

            # Bridge unit not in JSON -> must be protected if no live unit owns a bridge CMakeCache.txt
            bridge_unit = bdir / "omp-core" / "aaaa1111bbbb2222"
            (bridge_unit / "out" / "bridge").mkdir(parents=True)
            (bridge_unit / "out" / "bridge" / "CMakeCache.txt").write_text("CMAKE", encoding="utf-8")

            # Debug dir
            dbg = troot / "debug"
            dbg.mkdir(parents=True)
            (dbg / "bin").write_bytes(b"d" * 400)

            json_lines = [
                json.dumps({"reason": "compiler-artifact", "filenames": [str(live_file)], "executable": None}),
                json.dumps({"reason": "build-script-executed", "out_dir": str(live_classic / "out")}),
            ]
            live_units = dev.collect_live_units_from_json_lines(json_lines, bdir)
            self.assertEqual(live_units, {live_modern.resolve(), live_classic.resolve()})

            plan = dev.plan_stale_cleanup(troot, "release", live_units, drop_debug=True)
            self.assertEqual(set(plan["stale"]), {stale_modern.resolve(), stale_classic.resolve()})
            self.assertEqual(set(plan["bridge_protected"]), {bridge_unit.resolve()})
            self.assertEqual(plan["stale_bytes"], 300)
            self.assertEqual(plan["debug_bytes"], 400)
            # Ensure dry-run helper did not delete anything
            self.assertTrue(stale_modern.is_dir())
            self.assertTrue(dbg.is_dir())


class TestTierResolution(unittest.TestCase):
    def test_resolve_tier_plan_filters_env_and_ignored(self) -> None:
        sample = {
            "schema_version": 1,
            "tiers": {
                "fast": {"default_timeout_s": 60, "env": {"OMP_SKIP_SLOW": "1"}},
                "model": {"default_timeout_s": 180, "env": {"OMP_SKIP_SLOW": "1"}},
                "slow": {"default_timeout_s": 300, "env": {}},
                "gpu": {"default_timeout_s": 300, "env": {}},
                "helper": {"default_timeout_s": 180, "env": {}},
            },
            "modules": {
                "all_fast": {
                    "tests": [
                        {"filter": "a::t1", "tier": "fast"},
                        {"filter": "b::t2", "tier": "fast"},
                    ]
                },
                "mixed": {
                    "tests": [
                        {"filter": "m::fast_one", "tier": "fast"},
                        {"filter": "m::model_one", "tier": "model"},
                    ]
                },
                "perturbation": {
                    "tests": [
                        {"filter": "p::sweep", "tier": "slow", "ignored": True},
                    ]
                },
            },
        }
        fast_plan = dev.resolve_tier_plan("fast", tiers_data=sample)
        self.assertEqual(fast_plan["env"], {"OMP_SKIP_SLOW": "1"})
        self.assertEqual(fast_plan["total_tests"], 3)
        by_mod = {c["module"]: c["cmd"] for c in fast_plan["commands"]}
        # All active tests in `all_fast` are fast -> no filter list needed
        self.assertEqual(by_mod["all_fast"], ["cargo", "test", "--release", "-p", "omp", "--test", "all_fast"])
        # Mixed module -> exact filter list appended after `--`
        self.assertEqual(
            by_mod["mixed"],
            ["cargo", "test", "--release", "-p", "omp", "--test", "mixed", "--", "m::fast_one"],
        )

        # Subset by modules
        sub_plan = dev.resolve_tier_plan("model", modules=["mixed"], tiers_data=sample)
        self.assertEqual(sub_plan["env"], {"OMP_SKIP_SLOW": "1"})
        self.assertEqual(len(sub_plan["commands"]), 1)
        self.assertEqual(sub_plan["commands"][0]["cmd"][-1], "m::model_one")

        # Ignored tests skipped by default, included when requested
        slow_default = dev.resolve_tier_plan("slow", tiers_data=sample)
        self.assertEqual(slow_default["commands"], [])
        self.assertEqual(slow_default["skipped_ignored_count"], 1)

        slow_inc = dev.resolve_tier_plan("slow", tiers_data=sample, include_ignored=True)
        self.assertEqual(len(slow_inc["commands"]), 1)
        self.assertIn("--ignored", slow_inc["commands"][0]["cmd"])

    def test_repo_test_tiers_manifest_resolves_all_tiers(self) -> None:
        data = dev.load_test_tiers()
        self.assertEqual(len(data["modules"]), 36)
        self.assertGreater(data["summary"]["tests"], 2200)
        for tier in dev.VALID_TEST_TIERS:
            plan = dev.resolve_tier_plan(tier, tiers_data=data, include_ignored=(tier == "slow"))
            self.assertGreater(plan["total_tests"], 0, f"tier {tier} resolved 0 tests")
            if tier in ("fast", "model"):
                self.assertEqual(plan["env"].get("OMP_SKIP_SLOW"), "1")


class TestUnsafeAudit(unittest.TestCase):
    def test_unsafe_scanner_ignores_strings_comments_and_cfg_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "omp-core" / "src"
            src.mkdir(parents=True)
            (src / "clean.rs").write_text(
                "\n".join(
                    [
                        '// unsafe { foo(); }',
                        '/* unsafe impl Send for X {} */',
                        'pub const MSG: &str = "unsafe file name";',
                        "pub const Q: char = '\"';",
                        'pub type Cb = unsafe extern "C" fn(i32) -> i32;',
                        "#[cfg(test)]",
                        "mod tests {",
                        "    fn t() { unsafe { let _ = 1; } }",
                        "}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (src / "allowed.rs").write_text(
                "\n".join(
                    [
                        "// SAFETY: verified invariant",
                        "pub fn f() { unsafe { let _ = 1; } }",
                        "pub fn g() { unsafe { let _ = 2; } }",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            scanned = dev.scan_unsafe_usage(root)
            self.assertNotIn("omp-core/src/clean.rs", scanned)
            self.assertEqual(scanned["omp-core/src/allowed.rs"]["total"], 2)
            self.assertEqual(scanned["omp-core/src/allowed.rs"]["missing_safety"], 1)

            bpath = root / "unsafe_baseline.json"
            allowlist = {"omp-core/src/allowed.rs": "ffi"}
            dev.write_unsafe_baseline(root, bpath, allowlist=allowlist)
            errs, warns, _ = dev.audit_unsafe(root, bpath)
            self.assertEqual(errs, [])
            self.assertEqual(warns, [])

            # Add another undocumented unsafe -> must fail
            (src / "allowed.rs").write_text(
                (src / "allowed.rs").read_text(encoding="utf-8") + "pub fn h() { unsafe { let _ = 3; } }\n",
                encoding="utf-8",
            )
            errs2, _, _ = dev.audit_unsafe(root, bpath)
            self.assertTrue(any("missing `// SAFETY:` comments grew" in e for e in errs2), errs2)

            # Unlisted file using unsafe -> must fail
            (src / "unlisted.rs").write_text("// SAFETY: ok\npub fn u() { unsafe {} }\n", encoding="utf-8")
            errs3, _, _ = dev.audit_unsafe(root, bpath)
            self.assertTrue(any("unlisted file uses `unsafe`" in e and "unlisted.rs" in e for e in errs3), errs3)

    def test_repo_unsafe_audit_passes(self) -> None:
        errs, _, stats = dev.audit_unsafe(dev.REPO_ROOT)
        self.assertEqual(errs, [], f"unsafe audit errors: {errs}")
        self.assertGreater(stats["files"], 0)
        self.assertLessEqual(stats["files"], len(dev.DEFAULT_UNSAFE_ALLOWLIST))


class TestPathProseFilterAndGpuPrep(unittest.TestCase):
    def test_path_audit_ignores_prose_slash_lists_in_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / "omp" / "src").mkdir(parents=True)
            (root / "web").mkdir(parents=True)
            (root / ".github" / "workflows" / "build.yml").write_text(
                "\n".join(
                    [
                        "# bins-v1 (compiled omp/omp-fmu/omp-lbm + bridge)",
                        "# skipping omp/omp-fmu/omp-lbm compile and continuing from web/wheel/package",
                        "# real stale path: omp/src/render/device.rs",
                        "# real missing script: scripts/does_not_exist.sh",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            missing = dev.audit_paths(repo_root=root, files=[".github/workflows/build.yml"])
            self.assertEqual(
                missing,
                [
                    (".github/workflows/build.yml", 3, "omp/src/render/device.rs"),
                    (".github/workflows/build.yml", 4, "scripts/does_not_exist.sh"),
                ],
            )

    def test_gpu_helper_specs_recognizes_omp_gpu_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for crate in ("lbm", "mpm", "vbd"):
                (root / crate).mkdir(parents=True)
                (root / crate / "Cargo.toml").write_text("[package]\nname = \"x\"\n", encoding="utf-8")
            specs_without = [b for _, b, _ in dev._gpu_helper_specs(root, "release")]
            self.assertEqual(specs_without, ["omp-lbm", "omp-mpm", "omp-vbd"])

            (root / "omp-gpu").mkdir(parents=True)
            (root / "omp-gpu" / "Cargo.toml").write_text("[package]\nname = \"omp-gpu\"\n", encoding="utf-8")
            specs_with = [b for _, b, _ in dev._gpu_helper_specs(root, "release")]
            self.assertEqual(specs_with, ["omp-gpu", "omp-lbm", "omp-mpm", "omp-vbd"])

        imp = dev.compute_impact(["omp-gpu/src/main.rs"])
        self.assertIn("omp-gpu", imp["rebuilds"])


class TestDomainDescriptorV2Tooling(unittest.TestCase):
    def test_index_parses_v1_and_v2_domain_descriptor_hooks(self) -> None:
        from omp_dev import index as dev_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_dir = root / "omp-core" / "src"
            reg_dir.mkdir(parents=True)
            (reg_dir / "domain_registry.rs").write_text(
                """
static BUILTIN_DOMAINS: &[DomainDescriptor] = &[
    DomainDescriptor {
        id: "alpha",
        kind_prefixes: &["al_"],
        defs: crate::alpha::defs,
        validate: Some(crate::alpha::validate),
        specific_help: None, // Some(crate::alpha::specific_help)
        channel_notes: Some(crate::alpha::channel_notes),
        migrate: None,
    },
    DomainDescriptor {
        id: "beta",
        kind_prefixes: &[
            "be_a",
            "be_b",
        ],
        defs: crate::beta::defs,
        validate: Some(crate::beta::validate),
        specific_help: Some(crate::beta::specific_help),
        channel_notes: Some(crate::beta::channel_notes),
        migrate: Some(crate::beta::migrate),
        assemble: Some(crate::beta::assemble),
        standalone_run: None,
        prompt_guide: Some(crate::beta::prompt_guide),
    },
];
// Unit test fixture outside BUILTIN_DOMAINS must be ignored
fn test_extra() {
    register_domain(DomainDescriptor {
        id: "fake",
        kind_prefixes: &["fk_"],
        defs: defs,
        validate: Some(validate),
        specific_help: None,
        channel_notes: None,
        migrate: None,
    });
}
""",
                encoding="utf-8",
            )
            details = dev_index._parse_domain_descriptor_details(root)
            self.assertEqual(sorted(details.keys()), ["alpha", "beta"])
            self.assertEqual(details["alpha"]["prefixes"], ["al_"])
            self.assertEqual(
                details["alpha"]["hooks"],
                {
                    "validate": True,
                    "specific_help": False,
                    "channel_notes": True,
                    "migrate": False,
                    "assemble": False,
                    "standalone_run": False,
                    "prompt_guide": False,
                },
            )
            self.assertEqual(details["beta"]["prefixes"], ["be_a", "be_b"])
            self.assertEqual(
                details["beta"]["hooks"],
                {
                    "validate": True,
                    "specific_help": True,
                    "channel_notes": True,
                    "migrate": True,
                    "assemble": True,
                    "standalone_run": False,
                    "prompt_guide": True,
                },
            )

            dom_idx = dev_index.build_domain_index("beta", root=root)
            self.assertEqual(dom_idx["hooks"], details["beta"]["hooks"])
            overview = dev_index.build_overview_index(root=root)
            self.assertEqual(overview["domain_descriptors"], ["alpha", "beta"])
            self.assertEqual(overview["domain_hooks"]["alpha"], details["alpha"]["hooks"])
            self.assertEqual(overview["domain_hooks"]["beta"], details["beta"]["hooks"])

            self.assertEqual(
                dev_index._format_hooks(details["beta"]["hooks"]),
                "validate,specific_help,channel_notes,migrate,assemble,prompt_guide",
            )

    def test_scaffold_renders_v2_descriptor_skeleton_and_live_index_works(self) -> None:
        from omp_dev import index as dev_index
        from omp_dev import scaffold as dev_scaffold

        skel = dev_scaffold.render_domain_descriptor_skeleton("thermal", "th_fin")
        for hook in dev_index.DOMAIN_DESCRIPTOR_HOOKS:
            self.assertIn(f"{hook}: None,", skel)
        self.assertIn('kind_prefixes: &["th_"]', skel)
        self.assertIn("defs: crate::thermal::defs,", skel)

        mech_skel = dev_scaffold.render_domain_descriptor_skeleton("mechanics", "custom_joint")
        self.assertIn('kind_prefixes: &["custom_joint"]', mech_skel)

        live_overview = dev_index.build_overview_index(root=dev.REPO_ROOT)
        self.assertIn("valvetrain", live_overview["domain_hooks"])
        vt = live_overview["domain_hooks"]["valvetrain"]
        self.assertEqual(set(vt.keys()), set(dev_index.DOMAIN_DESCRIPTOR_HOOKS))
        self.assertTrue(vt["validate"])
        self.assertTrue(vt["specific_help"])
        self.assertTrue(vt["channel_notes"])


class TestTelemetryDescriptions(unittest.TestCase):
    def test_load_test_descriptions_and_validate(self) -> None:
        from omp_dev import telemetry as dev_tel

        descs = dev_tel.load_test_descriptions(dev.REPO_ROOT)
        self.assertIn("thermal::am_induction_curie_km", descs)
        self.assertTrue(len(descs["thermal::am_induction_curie_km"]) > 20)

        full_doc, _ = dev_tel.merge_telemetry_records(
            [
                {"id": "thermal::am_induction_curie_km", "verdict": "meets", "domain": "Thermal"},
                {"id": "custom::inline", "verdict": "meets", "description": "Explicit summary."},
            ],
            descriptions=descs,
        )
        self.assertEqual(dev_tel.validate_telemetry_doc(full_doc), [])
        self.assertEqual(full_doc["records"][0]["description"], descs["thermal::am_induction_curie_km"])
        self.assertEqual(full_doc["records"][1]["description"], "Explicit summary.")

        bad_doc = dict(full_doc, records=[{"id": "x::y", "verdict": "meets", "description": "   "}])
        errs = dev_tel.validate_telemetry_doc(bad_doc)
        self.assertTrue(any("description" in e for e in errs), errs)

    def test_libtest_parse_thread_correlation_and_stats(self) -> None:
        from omp_dev import telemetry as dev_tel

        sample_out = "\n".join([
            "running 3 tests",
            "test alpha::steady_slab ... ok",
            "test beta::slow_sweep ... ignored",
            "test gamma::bad_case ... FAILED",
            "",
            "test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.42s",
        ])
        parsed, lib_sum = dev_tel.parse_libtest_stdout(sample_out)
        self.assertEqual(
            parsed,
            [
                {"name": "alpha::steady_slab", "status": "ok"},
                {"name": "beta::slow_sweep", "status": "ignored"},
                {"name": "gamma::bad_case", "status": "FAILED"},
            ],
        )
        self.assertEqual(lib_sum["passed"], 1)
        self.assertEqual(lib_sum["failed"], 1)
        self.assertEqual(lib_sum["ignored"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "thermal"
            s_sub = sdir
            s_sub.mkdir()
            (s_sub / "stdout.log").write_text(sample_out, encoding="utf-8")
            (s_sub / "meta.json").write_text(
                json.dumps({
                    "suite_key": "thermal",
                    "kind": "integration",
                    "exit_code": 101,
                    "wall_time_s": 0.42,
                    "cpu_user_s": 0.35,
                    "cpu_system_s": 0.05,
                    "peak_rss_bytes": 67108864,
                }),
                encoding="utf-8",
            )
            events = [
                {
                    "event": "run",
                    "schema": dev_tel.SCHEMA_VERSION,
                    "timestamp_utc_epoch_s": 1,
                    "suite": "thermal",
                    "thread": "alpha::steady_slab",
                    "model": "slab",
                    "case_idx": 0,
                    "ok": True,
                    "description": "Steady 1D conduction slab.",
                    "problem_size": {"bodies": 2, "nodes": 10, "elements": 8, "dofs": 10, "channels": 2, "samples": 5, "frames": 0},
                    "timing": {"wall_time_s": 0.12, "solver_wall_time_s": 0.1, "simulated_time_s": 1.0},
                    "resources": {"peak_rss_bytes": 33554432, "threads": 4},
                },
                {
                    "event": "comparison",
                    "schema": dev_tel.SCHEMA_VERSION,
                    "timestamp_utc_epoch_s": 1,
                    "suite": "thermal",
                    "thread": "alpha::steady_slab",
                    "comparison": {
                        "label": "T_end",
                        "measured": 100.01,
                        "reference": 100.0,
                        "unit": "K",
                        "abs_error": 0.01,
                        "rel_error": 1e-4,
                        "tolerance": {"kind": "rel", "value": 1e-2, "unit": ""},
                        "verdict": "meets",
                    },
                },
            ]
            (s_sub / "shard_1_1.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n",
                encoding="utf-8",
            )
            recs, s_info = dev_tel.correlate_suite_directory(s_sub, desc_index={})
            self.assertIsNotNone(s_info)
            assert s_info is not None
            by_id = {r["id"]: r for r in recs}
            alpha = by_id["thermal::alpha::steady_slab"]
            self.assertEqual(alpha["verdict"], "meets")
            self.assertEqual(alpha["category"], "validation")
            self.assertEqual(alpha["description"], "Steady 1D conduction slab.")
            self.assertEqual(alpha["comparisons"][0]["label"], "T_end")
            self.assertEqual(alpha["timing"]["simulated_time_s"], 1.0)
            self.assertEqual(by_id["thermal::beta::slow_sweep"]["verdict"], "skipped")
            self.assertEqual(by_id["thermal::gamma::bad_case"]["verdict"], "outside")

            full_doc, summary_doc = dev_tel.merge_telemetry_records(
                recs,
                codebase_stats={"domain_descriptors_count": 10},
                suite_stats={"thermal": s_info},
                descriptions={},
            )
            self.assertEqual(dev_tel.validate_telemetry_doc(full_doc), [])
            self.assertEqual(full_doc["stats"]["total_tests"], 3)
            self.assertEqual(full_doc["stats"]["comparisons_count"], 1)
            self.assertEqual(full_doc["stats"]["max_peak_rss_bytes"], 67108864)
            self.assertEqual(full_doc["codebase_stats"]["domain_descriptors_count"], 10)
            self.assertIn("thermal", summary_doc["by_suite"])
            self.assertIn("Thermal", summary_doc["by_domain"])

    def test_scorecard_count_and_comparison_compaction(self) -> None:
        from omp_dev import telemetry as dev_tel

        with tempfile.TemporaryDirectory() as tmp:
            s_sub = Path(tmp) / "circuit"
            s_sub.mkdir()
            (s_sub / "stdout.log").write_text("test loop_cmp ... ok\n", encoding="utf-8")
            (s_sub / "meta.json").write_text(
                json.dumps({"suite_key": "circuit", "kind": "integration", "exit_code": 0, "wall_time_s": 0.1}),
                encoding="utf-8",
            )
            events = [
                {
                    "event": "comparison",
                    "schema": dev_tel.SCHEMA_VERSION,
                    "timestamp_utc_epoch_s": 1,
                    "suite": "circuit",
                    "thread": "loop_cmp",
                    "comparison": {
                        "label": "v_node",
                        "measured": 1.0 + i * 0.001,
                        "reference": 1.0,
                        "unit": "V",
                        "abs_error": i * 0.001,
                        "rel_error": i * 0.001,
                        "tolerance": {"kind": "rel", "value": 0.05, "unit": ""},
                        "verdict": "meets",
                    },
                }
                for i in range(5)
            ]
            # Add one outside entry for a distinct label to ensure it's kept
            events.append({
                "event": "comparison",
                "schema": dev_tel.SCHEMA_VERSION,
                "timestamp_utc_epoch_s": 1,
                "suite": "circuit",
                "thread": "loop_cmp",
                "comparison": {
                    "label": "i_branch",
                    "measured": 2.0,
                    "reference": 1.0,
                    "unit": "A",
                    "abs_error": 1.0,
                    "rel_error": 1.0,
                    "tolerance": {"kind": "rel", "value": 0.01, "unit": ""},
                    "verdict": "outside",
                },
            })
            (s_sub / "shard_1_1.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
            )
            recs, _ = dev_tel.correlate_suite_directory(s_sub, desc_index={})
            self.assertEqual(len(recs), 1)
            r = recs[0]
            self.assertEqual(len(r["comparisons"]), 2)
            self.assertEqual(r["comparisons_total"], 6)
            self.assertEqual(r["verdict"], "outside")
            v_cmp = next(c for c in r["comparisons"] if c["label"] == "v_node")
            self.assertAlmostEqual(v_cmp["rel_error"], 0.004)

            sc_rec = {
                "id": "circuit_rc_step_tau",
                "suite": "scorecard",
                "domain": "Electrical",
                "category": "validation",
                "description": "RC step at tau.",
                "verdict": "meets",
                "comparisons": [{"label": "C1", "verdict": "meets"}],
            }
            full_doc, _ = dev_tel.merge_telemetry_records(recs + [sc_rec], descriptions={})
            self.assertEqual(full_doc["stats"]["scorecard_count"], 1)
            self.assertEqual(full_doc["stats"]["integration_test_count"], 1)
            self.assertEqual(full_doc["stats"]["unit_test_count"], 0)
            self.assertEqual(full_doc["stats"]["comparisons_count"], 7)


class TestNavigation(unittest.TestCase):
    SRC = """\
use std::fmt;

pub const LIMIT: usize = 3;

/// A struct with a "}" in a string and a comment { brace.
pub struct Widget {
    name: String, // trailing }
}

impl Widget {
    pub fn new() -> Self {
        let s = "{ not a brace";
        Widget { name: s.into() }
    }

    fn helper(&self) -> usize {
        1
    }
}

macro_rules! twice {
    ($e:expr) => { $e + $e };
}

pub fn free_fn(x: f64) -> f64 {
    x * 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn it_works() {
        assert_eq!(free_fn(1.0), 2.0);
    }
}
"""

    def test_outline_items_ranges_and_test_flag(self) -> None:
        from omp_dev.navigate import outline_rust_source

        items = outline_rust_source(self.SRC)
        by_name = {(i["kind"], i["name"]): i for i in items}
        self.assertEqual((by_name[("struct", "Widget")]["start"], by_name[("struct", "Widget")]["end"]), (6, 8))
        impl = by_name[("impl", "Widget")]
        self.assertEqual((impl["start"], impl["end"]), (10, 19))
        self.assertEqual(by_name[("fn", "new")]["depth"], 1)
        self.assertEqual((by_name[("fn", "free_fn")]["start"], by_name[("fn", "free_fn")]["end"]), (25, 27))
        self.assertIn(("const", "LIMIT"), by_name)
        self.assertIn(("macro_rules", "twice"), by_name)
        self.assertTrue(by_name[("mod", "tests")]["test"])
        self.assertTrue(by_name[("fn", "it_works")]["test"])
        self.assertFalse(by_name[("fn", "free_fn")]["test"])

    def test_outline_min_lines_filters_short_items(self) -> None:
        from omp_dev.navigate import outline_rust_source

        names = {i["name"] for i in outline_rust_source(self.SRC, min_lines=5)}
        self.assertIn("Widget", names)
        self.assertNotIn("free_fn", names)

    def _fixture(self, tmp: Path) -> None:
        (tmp / "Cargo.toml").write_text('[workspace]\nmembers = ["alpha", "chrono-x"]\n')
        (tmp / "alpha" / "src").mkdir(parents=True)
        (tmp / "alpha" / "src" / "lib.rs").write_text(
            "pub fn clamp_vec_checked(x: f64) -> f64 { x }\npub fn use_it() { clamp_vec_checked(1.0); }\n"
        )
        (tmp / "omp-core" / "src").mkdir(parents=True)
        (tmp / "omp-core" / "src" / "math.rs").write_text("pub fn clamp_vec(v: f64) -> f64 { v }\npub fn unrelated() {}\n")

    def test_symbol_index_definitions_refs_and_helpers(self) -> None:
        from omp_dev.navigate import build_symbol_index

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._fixture(tmp)
            data = build_symbol_index("clamp_vec_checked", root=tmp)
            self.assertEqual(data["definition_count"], 1)
            self.assertEqual(data["definitions"][0]["file"], "alpha/src/lib.rs")
            self.assertEqual(data["ref_files"], 1)
            helper_names = {h["name"] for h in data["helpers"]}
            self.assertIn("clamp_vec", helper_names)
            self.assertNotIn("unrelated", helper_names)

    def test_closest_kinds_prefers_shared_tokens(self) -> None:
        from omp_dev.navigate import closest_kinds

        got = closest_kinds("heat_node", ["th_heat_pipe", "el_piezo", "heat_source", "ref_valve"], 2)
        self.assertEqual(set(got), {"th_heat_pipe", "heat_source"})

    def test_kind_defs_and_card_from_fixture(self) -> None:
        from omp_dev.navigate import build_kind_card, collect_kind_defs

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "omp-core" / "src").mkdir(parents=True)
            (tmp / "omp-core" / "src" / "x.rs").write_text(
                'pub fn def() -> CompDef {\n    CompDef {\n        kind: "x_widget",\n'
                '        interfaces: vec![interface("p", Domain::Electric, false, Side::Left)],\n'
                '        params: vec![num("gain", "Gain", "G", "", 1.0)],\n    }\n}\n'
            )
            self.assertIn("x_widget", collect_kind_defs(tmp))
            card = build_kind_card("x_widget", root=tmp)
            assert card is not None
            self.assertEqual(card["definition"], "omp-core/src/x.rs:3")
            self.assertEqual(card["interfaces"], ["p:Electric"])
            self.assertEqual(card["attributes"], ["gain"])
            self.assertIsNone(build_kind_card("nope", root=tmp))

    def test_parse_numstat_and_area_summary(self) -> None:
        from omp_dev.navigate import area_for_file, parse_numstat, summarize_changes

        ns = parse_numstat("3\t1\tomp-core/src/thermal/net.rs\n-\t-\tassets/x.png\n")
        self.assertEqual(ns["omp-core/src/thermal/net.rs"], (3, 1))
        self.assertEqual(ns["assets/x.png"], (0, 0))
        amap = {"rules": [{"prefix": "omp-core/src/thermal/", "tests": ["thermal"], "doc_group": "thermal"}]}
        self.assertEqual(area_for_file("omp-core/src/thermal/net.rs", amap), "thermal")
        self.assertEqual(area_for_file("scripts/dev.py", amap), "scripts/")
        out = summarize_changes(ns, {"scripts/new.py": 10}, amap, {"thermal"})
        self.assertEqual(out["files"], 3)
        self.assertEqual(out["added"], 13)
        self.assertEqual(out["test_modules"], ["thermal"])


class TestGeneratedFacts(unittest.TestCase):
    def test_demo_count_counts_entries_not_files(self) -> None:
        from omp_dev.facts import count_registered_demos

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "thermal").mkdir()
            (d / "thermal" / "mod.rs").write_text(
                'crate::demo_group! {\n    a: "0D", "T", "A", "";\n    @x::b: "0D", "T", "B", "";\n}\n'
            )
            (d / "thermal" / "extra_file.rs").write_text("// not counted\n")
            (d / "expected").mkdir()
            (d / "expected" / "mod.rs").write_text('z: "x"\n')
            self.assertEqual(count_registered_demos(d), 2)

    def test_scan_stale_numbers_and_block_skip(self) -> None:
        from omp_dev.facts import FACTS_BEGIN_MARKER, FACTS_END_MARKER, scan_stale_module_lists, scan_stale_numbers

        facts = {
            "crates": 18, "crate_list": ["a"], "test_modules": 36, "demos": 745, "mcp_tools": 157,
            "test_module_list": [f"m{i}" for i in range(36)], "submodules": 3,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            names = ", ".join(f"`m{i}`" for i in range(35))
            (root / "README.md").write_text(
                f"Has **151 MCP tools** and 738 built-in\nexamples, 13 Rust crates, 35 test modules.\n"
                f"{FACTS_BEGIN_MARKER}\n12 Rust crates\n{FACTS_END_MARKER}\nOK 157 MCP tools.\n{names}\n"
            )
            stale = scan_stale_numbers(root, facts, ("README.md",))
            got = {(s["key"], s["old"], s["new"], s["line"]) for s in stale}
            self.assertIn(("mcp_tools", 151, 157, 1), got)
            self.assertIn(("demos", 738, 745, 1), got)
            self.assertIn(("crates", 13, 18, 2), got)
            self.assertIn(("test_modules", 35, 36, 2), got)
            self.assertEqual(len(stale), 4)  # block content and the correct 157 are ignored
            lists = scan_stale_module_lists(root, facts, ("README.md",))
            self.assertEqual(lists[0]["missing"], ["m35"])

    def test_workspace_members_and_crate_table(self) -> None:
        from omp_dev.facts import check_crate_table
        from omp_dev.navigate import workspace_members

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text('[workspace]\nmembers = ["a", "b"]  # c\ndefault-members = ["a"]\n')
            self.assertEqual(workspace_members(root), ["a", "b"])
            miss = check_crate_table(root, {"crate_list": ["a", "b"]}, "| `a/` | x | y |\n")
            self.assertEqual(miss, ["b"])

    def test_repo_facts_match_architecture_doc(self) -> None:
        from omp_dev.facts import FACTS_BEGIN_MARKER, collect_facts, render_facts_block

        facts = collect_facts()
        self.assertGreaterEqual(facts["crates"], 18)
        arch = (dev.REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn(FACTS_BEGIN_MARKER, arch)
        self.assertIn(render_facts_block(facts), arch)


class TestAuditLibSubdirs(unittest.TestCase):
    def _write(self, root: Path, build_list: str, plat_list: str, pkg_list: str | None) -> None:
        (root / "omp").mkdir(parents=True)
        (root / "omp-core" / "src").mkdir(parents=True)
        (root / "scripts").mkdir()
        (root / "omp" / "build.rs").write_text(f"const LIB_SUBDIRS: [&str; 2] = [{build_list}];\n")
        (root / "omp-core" / "src" / "platform.rs").write_text(f"pub const LIB_SUBDIRS: &[&str] = &[{plat_list}];\n")
        if pkg_list is not None:
            (root / "scripts" / "package.sh").write_text(f"  lib/     shared libraries, one folder per library ({pkg_list}), and gpu/\n")

    def test_agreement_and_mismatch(self) -> None:
        from omp_dev.audit import audit_lib_subdirs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write(root, '"omp", "chrono"', '"omp", "chrono"', "omp, chrono")
            self.assertEqual(audit_lib_subdirs(root), ([], []))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write(root, '"omp", "chrono"', '"omp", "chrono", "mkl"', "omp, chrono")
            errs, _ = audit_lib_subdirs(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("platform.rs", errs[0])

    def test_unparsable_package_sh_is_report_only(self) -> None:
        from omp_dev.audit import audit_lib_subdirs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write(root, '"omp"', '"omp"', None)
            (root / "scripts" / "package.sh").write_text("echo nothing\n")
            errs, warns = audit_lib_subdirs(root)
            self.assertEqual(errs, [])
            self.assertEqual(len(warns), 1)

    def test_repo_lib_subdirs_agree(self) -> None:
        from omp_dev.audit import audit_lib_subdirs

        errs, _ = audit_lib_subdirs()
        self.assertEqual(errs, [])


class TestBuildStatusHelpers(unittest.TestCase):
    def test_summarize_build_log(self) -> None:
        from omp_dev.build import summarize_build_log

        log = [
            "warning: unused variable `x`",
            "error[E0425]: cannot find value `y`",
            "error: could not compile `omp` (lib) due to 1 previous error",
        ]
        s = summarize_build_log(log)
        self.assertEqual(s["error_count"], 2)
        self.assertEqual(s["warning_count"], 1)
        self.assertTrue(s["status"].startswith("error: could not compile"))

    def test_binary_inventory_flags_newer_source(self) -> None:
        from omp_dev.build import release_binary_inventory

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "omp" / "src").mkdir(parents=True)
            (root / "target" / "release").mkdir(parents=True)
            binp = root / "target" / "release" / "omp-cli"
            binp.write_text("x")
            binp.chmod(0o755)
            src = root / "omp" / "src" / "main.rs"
            src.write_text("fn main(){}")
            os.utime(binp, (1000, 1000))
            os.utime(src, (2000, 2000))
            inv = {i["name"]: i for i in release_binary_inventory(root, "release", root / "target", now=3000)}
            self.assertEqual(inv["omp-cli"]["status"], "stale")
            self.assertEqual(inv["omp-cli"]["newest_source"], "omp/src/main.rs")
            self.assertEqual(inv["omp-gpu"]["status"], "missing")
            os.utime(binp, (5000, 5000))
            inv = {i["name"]: i for i in release_binary_inventory(root, "release", root / "target", now=6000)}
            self.assertEqual(inv["omp-cli"]["status"], "ok")

    def test_find_bridge_dir_prefers_shared_tree(self) -> None:
        from omp_dev import build as dev_build

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            (troot / "release" / "bridge").mkdir(parents=True)
            (troot / "release" / "bridge" / "CMakeCache.txt").write_text("")
            old = dev_build.target_root
            dev_build.target_root = lambda: troot  # type: ignore[assignment]
            try:
                os.environ.pop("OMP_BRIDGE_DIR", None)
                self.assertEqual(dev_build.find_bridge_dir("release"), troot / "release" / "bridge")
            finally:
                dev_build.target_root = old  # type: ignore[assignment]


class TestOrphansAndRatchets(unittest.TestCase):
    def test_orphan_binary_reported_and_symlink_ignored(self) -> None:
        from omp_dev.build import release_binary_inventory

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = root / "target" / "release"
            rel.mkdir(parents=True)
            (root / "omp" / "src").mkdir(parents=True)
            cli = rel / "omp-cli"
            cli.write_text("x")
            cli.chmod(0o755)
            mcp = rel / "omp-mcp"
            mcp.write_text("old")
            mcp.chmod(0o755)
            (rel / "omp-worker").symlink_to(cli)
            inv = {i["name"]: i for i in release_binary_inventory(root, "release", root / "target")}
            self.assertEqual(inv["omp-mcp"]["status"], "orphan")
            self.assertIn("omp-cli mcp", inv["omp-mcp"]["detail"])
            self.assertNotIn("omp-worker", inv)
            self.assertNotIn("omp-server", inv)

    def _ratchet_repo(self, root: Path, size: int) -> None:
        (root / "scripts").mkdir()
        (root / "omp-core" / "src").mkdir(parents=True)
        (root / "omp" / "src").mkdir(parents=True)
        (root / "scripts" / "size_baseline.json").write_text(json.dumps({"threshold": 10, "files": {"omp-core/src/big.rs": 12}}))
        (root / "scripts" / "unsafe_baseline.json").write_text(json.dumps({"allowlist": {}, "files": {}}))
        (root / "scripts" / "layer_baseline.json").write_text(json.dumps({"layers": [{"name": "a", "modules": ["lib", "big"]}], "upward_refs": {}}))
        (root / "omp-core" / "src" / "lib.rs").write_text("")
        (root / "omp-core" / "src" / "big.rs").write_text("fn f() {}\n" * size)

    def test_ratchets_report_growth_and_marker_filter(self) -> None:
        from omp_dev.audit import audit_ratchets, format_ratchet_report

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._ratchet_repo(root, 20)
            regs = audit_ratchets(root)
            sizes = [r for r in regs if r["kind"] == "size"]
            self.assertEqual((sizes[0]["file"], sizes[0]["base"], sizes[0]["now"]), ("omp-core/src/big.rs", 12, 20))
            marker = root / "marker"
            marker.write_text("")
            big = root / "omp-core" / "src" / "big.rs"
            os.utime(big, (1000, 1000))
            os.utime(marker, (2000, 2000))
            self.assertEqual([r for r in audit_ratchets(root, marker=marker) if r["kind"] == "size"], [])
            os.utime(big, (3000, 3000))
            self.assertEqual(len([r for r in audit_ratchets(root, marker=marker) if r["kind"] == "size"]), 1)
            self.assertEqual(len([r for r in audit_ratchets(root, marker=root / "absent") if r["kind"] == "size"]), 1)
            lines = format_ratchet_report(regs, brief=True)
            self.assertLessEqual(len(lines), 12)
            self.assertIn("--write-size-baseline", lines[-1])

    def test_ratchets_clean_is_silent(self) -> None:
        from omp_dev.audit import audit_ratchets, format_ratchet_report

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._ratchet_repo(root, 11)
            regs = audit_ratchets(root)
            self.assertEqual(regs, [])
            self.assertEqual(format_ratchet_report(regs, brief=True), [])

    def test_brief_caps_lines(self) -> None:
        from omp_dev.audit import format_ratchet_report

        regs = [{"msg": f"size f{i} 1 -> 2 (+1)"} for i in range(40)]
        self.assertEqual(len(format_ratchet_report(regs, brief=True)), 12)
        self.assertEqual(len(format_ratchet_report(regs, brief=False)), 41)


class TestCapabilitiesConsumers(unittest.TestCase):
    def test_render_caps_adapter_reads_the_nested_summary(self) -> None:
        from omp_dev.telemetry import render_caps_adapter

        entry = {
            "index": 0,
            "selected": True,
            "caps": {"adapter": {"name": "Apple M4 Max", "backend": "Metal", "device_type": "IntegratedGpu"}},
        }
        self.assertEqual(render_caps_adapter(entry), ("Apple M4 Max", "Metal", "IntegratedGpu"))
        self.assertEqual(render_caps_adapter({"name": "flat", "backend": "Vulkan"}), ("flat", "Vulkan", ""))
        self.assertIsNone(render_caps_adapter({"index": 1, "caps": {}}))
        self.assertIsNone(render_caps_adapter("not a dict"))

    def test_parse_sparse_backend_json_and_text(self) -> None:
        from omp_dev.build import parse_sparse_backend

        as_json = json.dumps({"groups": {"sparse_real": {"compiled": "mkl", "active": "faer"}}})
        self.assertEqual(parse_sparse_backend(as_json), ("mkl", "faer"))
        text = "Intel oneMKL: not in this build\nSparse / dense linear algebra (omp-sparse-accel): compiled faer, active faer\n"
        self.assertEqual(parse_sparse_backend(text), ("faer", "faer"))
        self.assertIsNone(parse_sparse_backend("OpenMultiPhysics 0.7.1\n"))
        self.assertIsNone(parse_sparse_backend("{not json"))


if __name__ == "__main__":
    unittest.main()
