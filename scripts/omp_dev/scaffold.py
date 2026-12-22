"""Scaffolders for validation tests, example demos, and DomainDescriptor components."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .common import (
    DEMOS_DIR,
    IDENT_RE,
    REPO_ROOT,
    TESTS_DIR,
    _available_demo_domains,
    available_test_modules,
    fail,
    header,
    info,
    ok,
    warn,
)

_DEMO_TOPIC_TO_DOMAIN: list[tuple[str, str]] = [
    ("wbm", "wbm"),
    ("acoustic", "acoustics"),
    ("sound", "acoustics"),
    ("cfd", "cfd"),
    ("fluid", "cfd"),
    ("chem", "chem"),
    ("combust", "chem"),
    ("electro", "circuit"),
    ("circuit", "circuit"),
    ("power", "circuit"),
    ("drive", "circuit"),
    ("pcb", "pcb"),
    ("contact", "contact"),
    ("control", "control"),
    ("plc", "control"),
    ("fea", "fea"),
    ("modal", "fea"),
    ("beam", "fea"),
    ("shell", "fea"),
    ("buckl", "fea"),
    ("gas", "gas"),
    ("hydraul", "hydraulics"),
    ("life", "life"),
    ("fatigue", "life"),
    ("magnet", "magnetics"),
    ("manufactur", "manufacturing"),
    ("additive", "manufacturing"),
    ("topopt", "topopt"),
    ("topology", "topopt"),
    ("opt", "opt"),
    ("rom", "opt"),
    ("refrig", "refrig"),
    ("robot", "robotics"),
    ("heat", "thermal"),
    ("thermal", "thermal"),
    ("vehicle", "vehicle"),
    ("vertical", "verticals"),
    ("mechan", "mechanics"),
]

DOMAIN_LOCATIONS: dict[str, dict[str, str]] = {
    "thermal": {"solver": "omp-core/src/thermal/ (mod.rs, net.rs, ...)", "test_mod": "thermal", "cat": "Cat::Thermal", "prefix": "th_"},
    "circuit": {"solver": "omp-core/src/circuit/ (mod.rs, engine.rs, link.rs)", "test_mod": "circuit", "cat": "Cat::Electric", "prefix": "el_"},
    "magnetics": {"solver": "omp-core/src/mag/", "test_mod": "magnetics", "cat": "Cat::Magnetic", "prefix": "mag_"},
    "gas": {"solver": "omp-core/src/gas/ (net.rs, link.rs)", "test_mod": "gas", "cat": "Cat::Gas", "prefix": "gas_"},
    "hydraulics": {"solver": "omp-core/src/hyd/ (net.rs, link.rs)", "test_mod": "hydraulics", "cat": "Cat::Hydraulics", "prefix": "hyd_"},
    "refrig": {"solver": "omp-core/src/refrig/", "test_mod": "refrig", "cat": "Cat::Refrigeration", "prefix": "ref_"},
    "cfd": {"solver": "omp-core/src/cfd/ + lbm/src/", "test_mod": "cfd", "cat": "Cat::Cfd", "prefix": "cfd_"},
    "mechanics": {"solver": "omp-core/src/assemble/ + omp/bridge/omp_chrono.cpp", "test_mod": "mechanics", "cat": "Cat::Rigid / Cat::Connection", "prefix": ""},
    "fea": {"solver": "omp-core/src/fe/ + omp-core/src/pde/solid/", "test_mod": "fea", "cat": "Cat::Flexible", "prefix": "fe_"},
    "acoustics": {"solver": "omp-core/src/wbm/ + omp-core/src/acoustics1d/", "test_mod": "acoustics", "cat": "Cat::Analysis", "prefix": "wbm_"},
    "control": {"solver": "omp-core/src/control/ (mod.rs, blocks.rs)", "test_mod": "control", "cat": "Cat::Analysis", "prefix": "ctl_"},
    "valvetrain": {"solver": "omp-core/src/valvetrain/ (mod.rs, defs.rs, engine.rs, link.rs)", "test_mod": "valvetrain", "cat": "Cat::Valvetrain", "prefix": "vt_"},
}


def _infer_demo_domain(topic: str, available: list[str]) -> str:
    low = topic.lower()
    for kw, dom in _DEMO_TOPIC_TO_DOMAIN:
        if kw in low and (not available or dom in available):
            return dom
    return "mechanics"


def _scaffold_test(args: argparse.Namespace) -> int:
    mod = args.module
    name = args.name
    valid_mods = available_test_modules()
    if mod not in valid_mods:
        fail(f"unknown test module {mod!r}. Available modules:\n  " + ", ".join(valid_mods))
        return 1
    if not IDENT_RE.match(name):
        fail(f"test name {name!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1

    target = TESTS_DIR / mod / f"{name}.rs"
    main_rs = TESTS_DIR / mod / "main.rs"
    if target.exists():
        fail(f"file already exists: {target.relative_to(REPO_ROOT)}")
        return 1

    desc = args.desc or f"Analytic verification of {name.replace('_', ' ')}."
    if args.demo:
        body = f"""    let r = run(&demo_id("{args.demo}"), 0);
    // Replace with the component name and output channel being verified:
    // let val = last(&r, "Component", "channel");
    let _ = r;
    let simulated: f64 = 0.0;
    let exact: f64 = 0.0;
    let tol: f64 = 1e-3; // justify tolerance from time-step / discretization error
    assert!(
        (simulated - exact).abs() <= tol,
        "{name}: got {{simulated}}, expected {{exact}} (tol {{tol}})"
    );"""
    else:
        body = f"""    let mut bld = B::new("{name}", "{desc}");
    // let c1 = bld.add("el_resistor", "R1", 100.0, 100.0, &[("r", n(1000.0))]);
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-2;
    let _ = p;

    let simulated: f64 = 0.0;
    let exact: f64 = 0.0;
    let tol: f64 = 1e-3; // justify tolerance from time-step / discretization error
    assert!(
        (simulated - exact).abs() <= tol,
        "{name}: got {{simulated}}, expected {{exact}} (tol {{tol}})"
    );"""

    content = f"""//! {desc}
//!
//! Reference: <Author (Year), Title / Textbook / Open Standard — add citation and governing equation>.

use crate::common::*;

#[test]
fn {name}() {{
{body}
}}
"""

    if args.dry_run:
        info(f"[dry-run] Would create {target.relative_to(REPO_ROOT)} and register `mod {name};` in {main_rs.relative_to(REPO_ROOT)}")
        print(content)
        return 0

    target.write_text(content, encoding="utf-8")

    lines = main_rs.read_text(encoding="utf-8").splitlines()
    mod_line = f"mod {name};"
    if mod_line not in lines:
        mod_indices = [
            i for i, l in enumerate(lines)
            if re.match(r"^mod\s+[a-z0-9_]+;\s*$", l) and l.strip() != "mod common;"
        ]
        inserted = False
        for idx in mod_indices:
            if lines[idx].strip() > mod_line:
                lines.insert(idx, mod_line)
                inserted = True
                break
        if not inserted:
            if mod_indices:
                lines.insert(mod_indices[-1] + 1, mod_line)
            else:
                lines.append(mod_line)
        main_rs.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok(f"Created {target.relative_to(REPO_ROOT)}")
    ok(f"Registered `{mod_line}` in {main_rs.relative_to(REPO_ROOT)}")
    print(f"\n  Run this test with:\n    cargo test --release -p omp --test {mod} -- {name}")
    return 0


def _scaffold_demo(args: argparse.Namespace) -> int:
    demo_id = args.id
    if not IDENT_RE.match(demo_id):
        fail(f"demo id {demo_id!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1

    available_domains = _available_demo_domains()
    topic = args.topic
    domain = getattr(args, "domain", None) or _infer_demo_domain(topic, available_domains)
    if available_domains and domain not in available_domains:
        fail(f"unknown demo domain {domain!r}. Available domains:\n  " + ", ".join(available_domains))
        return 1

    domain_dir = DEMOS_DIR / domain
    target = domain_dir / f"{demo_id}.rs"
    if target.exists():
        fail(f"file already exists: {target.relative_to(REPO_ROOT)}")
        return 1

    title = args.title or demo_id.replace("_", " ").capitalize()
    dim = args.dim
    complexity = args.complexity

    content = f"""use crate::prelude::*;

/// {title}.
///
/// Analytic / physical check: <state exact formula or expected reference value and tolerance>.
/// Reference: <Author (Year), Title — open literature citation>.
pub fn build() -> Project {{
    let mut b = B::new(
        "{title}",
        "{title}. Analytic check: <expected value and governing equation>.",
    );

    // Lay out components left-to-right (sources -> plant -> loads/sinks) to avoid overlapping lines.
    // let src = b.add("...", "Source", 80.0, 120.0, &[...]);
    // let load = b.add("...", "Load", 300.0, 120.0, &[...]);
    // b.con(src, "out", load, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 1e-2;
    b.p
}}
"""

    cx_suffix = "" if complexity == "Intermediate" else f", {complexity}"
    reg_line = f'    {demo_id}: "{dim}", "{topic}", "{title}", ""{cx_suffix};'
    mod_rs = domain_dir / "mod.rs"
    mod_rel = f"omp-demos/src/{domain}/mod.rs"

    if args.dry_run:
        info(f"[dry-run] Would create omp-demos/src/{domain}/{demo_id}.rs")
        print(f"  Registration line for {mod_rel}:\n  {reg_line}")
        return 0

    domain_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    ok(f"Created {target.relative_to(REPO_ROOT)}")

    if args.register:
        text = mod_rs.read_text(encoding="utf-8")
        m_start = re.search(r"crate::demo_group!\s*\{", text)
        m_close = re.search(r"\n\}", text[m_start.end() :]) if m_start else None
        if m_start and m_close:
            insert_at = m_start.end() + m_close.start()
            updated = text[:insert_at] + f"\n{reg_line}" + text[insert_at:]
            mod_rs.write_text(updated, encoding="utf-8")
            ok(f"Registered `{demo_id}` in {mod_rel}")
        else:
            warn(f"Could not find `crate::demo_group! {{ ... }}` block in {mod_rel}; add this line manually:")
            print(f"  {reg_line}")
    else:
        print(f"\n  Add this line inside `crate::demo_group! {{ ... }}` in {mod_rel} (or re-run with --register):\n  {reg_line}")

    print(f"\n  Verify after building:\n    target/release/omp-cli check {demo_id}\n    target/release/omp-cli run {demo_id}")
    return 0


def render_domain_descriptor_skeleton(domain: str, kind: str) -> str:
    """Return a DomainDescriptor v2 skeleton with all optional hooks defaulting to None."""
    meta = DOMAIN_LOCATIONS.get(domain, {"prefix": f"{domain}_"})
    prefix = meta["prefix"] if meta.get("prefix") else kind
    return f"""    DomainDescriptor {{
        id: "{domain}",
        kind_prefixes: &["{prefix}"],
        defs: crate::{domain}::defs,
        validate: None,       // Some(crate::{domain}::validate)
        specific_help: None,  // Some(crate::{domain}::specific_help)
        channel_notes: None,  // Some(crate::{domain}::channel_notes)
        migrate: None,        // Some(crate::{domain}::migrate)
        assemble: None,       // Some(crate::{domain}::assemble)
        standalone_run: None, // Some(crate::{domain}::standalone_run)
        prompt_guide: None,   // Some(crate::{domain}::prompt_guide)
    }},"""


def _scaffold_component(args: argparse.Namespace) -> int:
    kind = args.kind
    domain = args.domain
    if not IDENT_RE.match(kind):
        fail(f"component kind {kind!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1
    meta = DOMAIN_LOCATIONS.get(
        domain,
        {"solver": f"omp-core/src/{domain}/ (mod.rs, link.rs)", "test_mod": "core", "cat": "Cat::Analysis", "prefix": ""},
    )
    struct_name = "".join(part.capitalize() for part in kind.split("_")) + "Params"
    descriptor_skeleton = render_domain_descriptor_skeleton(domain, kind)

    header(f"New Component Checklist: `{kind}` (domain: {domain})")
    print(f"""  See omp-core/FIRST_COMPONENT.md for the full worked tutorial.

  1. Typed parameter schema (`define_params!`) & domain module:
       omp-core/src/{domain}/mod.rs  (or {meta["solver"]})
       - Define `pub const KIND: &str = "{kind}";` and `pub const CHANNELS: &[(&str, &str)] = &[...];`
       - Declare `crate::define_params! {{ pub struct {struct_name} {{ ... }} }}`
         (generates `param_defs()`, `try_read(&P)`, `read(&P)`, inline `.help(...)`, `.when(...)`)
       - Implement `defs() -> Vec<CompDef>` (`cat: {meta["cat"]}`), plus any needed
         `DomainDescriptor` v2 hooks (optional hooks default to `None`):
         `validate(&Project, &mut Vec<Issue>)`,
         `specific_help(&str, &str) -> Option<&'static str>`,
         `channel_notes(&str) -> Option<&'static str>`,
         `migrate(&mut Project, &mut Vec<String>)`,
         `assemble`, `standalone_run`, and `prompt_guide`.
       - Add pure-Rust kernel + unit tests in `mod.rs`.

  2. Runtime assembly & stepping:
       omp-core/src/{domain}/link.rs  (register in `omp-core/src/assemble/mod.rs`,
       `omp-core/src/assemble/pipeline.rs`, and step in `omp-core/src/cosim.rs`,
       or wire via `DomainDescriptor::assemble` / `standalone_run`;
       expose `reset_state(&mut self)` for fast resets).

  3. Register via `DomainDescriptor` (v2 skeleton; keep unused hooks `None`):
       omp-core/src/lib.rs (`pub mod {domain};`)
       omp-core/src/domain_registry.rs (add `DomainDescriptor` to `BUILTIN_DOMAINS`,
         or call `omp_core::domain_registry::register_domain(...)` from an external crate):

{descriptor_skeleton}

       Also add new top-level modules to `scripts/layer_baseline.json` (`domains` layer)
       before running `python3 scripts/dev.py audit`.

  4. Static MCP channel metadata & vector icon:
       omp/src/mcp/channels.rs (`fixed_channels("{kind}")` -> `omp_core::{domain}::CHANNELS`)
       omp-ui/src/icons/comp_mech.rs or comp_phys.rs (optional; preview with `scripts/icon_gallery.sh`).

  5. Example model & closed-form validation test:
       python3 scripts/dev.py new demo {kind}_example --domain {domain} --topic "{domain.capitalize()}" --register
       python3 scripts/dev.py new test {meta["test_mod"]} {kind}_analytic --demo {kind}_example

  6. Literature citation (clean-room MIT OR Apache-2.0):
       Cite author/year/journal in code comments and add the entry to BIBLIOGRAPHY.md.

  7. Verify:
       python3 scripts/dev.py index --touchpoints {kind}
       python3 scripts/dev.py audit
       python3 scripts/dev.py impact
       python3 scripts/dev.py check
""")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    if args.kind_type == "test":
        return _scaffold_test(args)
    if args.kind_type == "demo":
        return _scaffold_demo(args)
    if args.kind_type == "component":
        return _scaffold_component(args)
    return 1
