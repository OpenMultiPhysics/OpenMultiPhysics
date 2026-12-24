"""Zero-compile compact context maps for coding agents (`python3 scripts/dev.py index`)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .audit import parse_c_header_prototypes, parse_cpp_extern_c_defs, parse_rust_extern_c_fns
from .common import DEMOS_DIR, REPO_ROOT, TESTS_DIR, _available_demo_domains, available_test_modules, fail
from .impact import load_area_test_map
from .navigate import (
    build_changed_summary,
    build_kind_card,
    build_outline,
    build_symbol_index,
    closest_kinds,
    collect_kind_defs,
)

_DEF_PARAMS_RE = re.compile(r"define_params!\s*\{(.*?)\n\}", re.DOTALL)
_PARAM_STRUCT_RE = re.compile(r"\bpub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", re.DOTALL)
_KIND_CONST_RE = re.compile(r'\bpub\s+const\s+[A-Z0-9_]*KIND[A-Z0-9_]*\s*:\s*&str\s*=\s*"([^"]+)"')
_COMPDEF_KIND_RE = re.compile(r'\bkind\s*:\s*"([^"]+)"')
_CHANNELS_RE = re.compile(r"\bpub\s+const\s+([A-Z0-9_]*CHANNELS[A-Z0-9_]*)\s*:\s*&\[\(&str,\s*&str\)\]\s*=\s*&\[(.*?)\];", re.DOTALL)
_CHAN_PAIR_RE = re.compile(r'\(\s*"([^"]+)"\s*,\s*"([^"]*)"\s*\)')
_TOOL_ENTRY_RE = re.compile(r'(?:ToolEntry|OpEntry)::([a-z_]+)\(\s*"([a-z0-9_]+)"\s*,\s*([A-Za-z0-9_:]+)')
DOMAIN_DESCRIPTOR_HOOKS: tuple[str, ...] = (
    "validate",
    "specific_help",
    "channel_notes",
    "migrate",
    "assemble",
    "standalone_run",
    "prompt_guide",
)


def _line_count(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _iter_domain_descriptor_blocks(src: str) -> list[str]:
    blocks: list[str] = []
    pos = 0
    marker = "DomainDescriptor"
    while True:
        idx = src.find(marker, pos)
        if idx == -1:
            break
        # Ensure word boundary so identifiers like MyDomainDescriptor are ignored.
        before_ok = idx == 0 or not (src[idx - 1].isalnum() or src[idx - 1] == "_")
        brace = src.find("{", idx + len(marker))
        if not before_ok or brace == -1 or src[idx + len(marker) : brace].strip():
            pos = idx + len(marker)
            continue
        depth = 0
        in_str = False
        i = brace
        while i < len(src):
            ch = src[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
            else:
                if ch == "/" and i + 1 < len(src) and src[i + 1] == "/":
                    nl = src.find("\n", i + 2)
                    i = len(src) if nl == -1 else nl + 1
                    continue
                if ch == "/" and i + 1 < len(src) and src[i + 1] == "*":
                    end_c = src.find("*/", i + 2)
                    i = len(src) if end_c == -1 else end_c + 2
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        blocks.append(src[brace + 1 : i])
                        pos = i + 1
                        break
            i += 1
        else:
            break
    return blocks


def _strip_rust_line_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def _parse_domain_descriptor_details(root: Path) -> dict[str, dict[str, Any]]:
    reg_path = root / "omp-core" / "src" / "domain_registry.rs"
    if not reg_path.is_file():
        return {}
    raw = reg_path.read_text(encoding="utf-8", errors="replace")
    # Slice to the BUILTIN_DOMAINS block so unit-test fixtures are excluded.
    m_blk = re.search(r"static\s+BUILTIN_DOMAINS\s*:[^=]+=\s*&\[(.*?)\];", raw, re.DOTALL)
    src = m_blk.group(1) if m_blk else raw
    out: dict[str, dict[str, Any]] = {}
    for body in _iter_domain_descriptor_blocks(src):
        clean = _strip_rust_line_comments(body)
        m_id = re.search(r'\bid\s*:\s*"([^"]+)"', clean)
        if not m_id:
            continue
        dom_id = m_id.group(1)
        m_px = re.search(r"\bkind_prefixes\s*:\s*&\[([^\]]*)\]", clean, re.DOTALL)
        prefixes = re.findall(r'"([^"]+)"', m_px.group(1)) if m_px else []
        hooks: dict[str, bool] = {}
        for hook in DOMAIN_DESCRIPTOR_HOOKS:
            m_hk = re.search(rf"\b{hook}\s*:\s*(Some\s*\(|None\b)", clean)
            hooks[hook] = bool(m_hk and m_hk.group(1).startswith("Some"))
        out[dom_id] = {"prefixes": prefixes, "hooks": hooks}
    return out


def _parse_domain_descriptors(root: Path) -> dict[str, list[str]]:
    return {dom_id: info["prefixes"] for dom_id, info in _parse_domain_descriptor_details(root).items()}


def build_domain_index(domain: str, root: Path | None = None, max_items: int = 24) -> dict[str, Any]:
    r = root or REPO_ROOT
    core_src = r / "omp-core" / "src"
    dom_dir = core_src / domain
    single_rs = core_src / f"{domain}.rs"

    files: list[dict[str, Any]] = []
    rs_paths: list[Path] = []
    if dom_dir.is_dir():
        for p in sorted(dom_dir.rglob("*.rs")):
            rs_paths.append(p)
            files.append({"path": p.relative_to(r).as_posix(), "loc": _line_count(p)})
    elif single_rs.is_file():
        rs_paths.append(single_rs)
        files.append({"path": single_rs.relative_to(r).as_posix(), "loc": _line_count(single_rs)})

    desc_details = _parse_domain_descriptor_details(r)
    desc_entry = desc_details.get(domain)
    prefixes = desc_entry["prefixes"] if desc_entry else []
    hooks = desc_entry["hooks"] if desc_entry else {h: False for h in DOMAIN_DESCRIPTOR_HOOKS}

    kinds: set[str] = set()
    param_structs: list[dict[str, Any]] = []
    channels: dict[str, list[str]] = {}

    for p in rs_paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in _KIND_CONST_RE.finditer(text):
            kinds.add(m.group(1))
        for m in _COMPDEF_KIND_RE.finditer(text):
            kinds.add(m.group(1))
        for m in re.finditer(r'pub\s+const\s+[A-Z0-9_]+\s*:\s*&str\s*=\s*"([a-z][a-z0-9_]+)"\s*;', text):
            val = m.group(1)
            if any(val.startswith(px) for px in prefixes) or domain in val:
                kinds.add(val)
        for dm in _DEF_PARAMS_RE.finditer(text):
            for sm in _PARAM_STRUCT_RE.finditer(dm.group(1)):
                keys = re.findall(r"^\s*([a-z_][a-z0-9_]*)(?:\(\"([^\"]+)\"\))?\s*:", sm.group(2), re.MULTILINE)
                param_structs.append({
                    "struct": sm.group(1),
                    "file": p.relative_to(r).as_posix(),
                    "keys": [k[1] or k[0] for k in keys][:max_items],
                })
        for cm in _CHANNELS_RE.finditer(text):
            pairs = [f"{n}[{u}]" if u else n for n, u in _CHAN_PAIR_RE.findall(cm.group(2))]
            channels[cm.group(1)] = pairs[:max_items]

    # Assembly & cosim references
    asm_refs: list[str] = []
    needles = [f"crate::{domain}", f"self.{domain}", f"{domain}::"]
    for cand in [
        *(sorted((core_src / "assemble").glob("*.rs")) if (core_src / "assemble").is_dir() else []),
        core_src / "cosim.rs",
    ]:
        if not cand.is_file():
            continue
        lines = cand.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [i for i, ln in enumerate(lines, 1) if any(nd in ln for nd in needles)]
        if hits:
            rel = cand.relative_to(r).as_posix()
            asm_refs.append(f"{rel}:{','.join(str(h) for h in hits[:6])}")

    # Demos
    demos: list[str] = []
    demo_dir = r / "omp-demos" / "src" / domain
    if demo_dir.is_dir():
        mod_rs = demo_dir / "mod.rs"
        if mod_rs.is_file():
            mtxt = mod_rs.read_text(encoding="utf-8", errors="replace")
            demos = re.findall(r"^\s*(?:@\s*\w+\s*::\s*)?([a-z0-9_]+)\s*:\s*\"", mtxt, re.MULTILINE)
    if not demos and prefixes:
        for sub in sorted((r / "omp-demos" / "src").iterdir()) if (r / "omp-demos" / "src").is_dir() else []:
            mod_rs = sub / "mod.rs"
            if sub.is_dir() and sub.name != "expected" and mod_rs.is_file():
                for ln in mod_rs.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = re.match(r"^\s*(?:@\s*\w+\s*::\s*)?([a-z0-9_]+)\s*:\s*\"", ln)
                    if m and (domain in m.group(1) or any(px in m.group(1) for px in prefixes)):
                        demos.append(f"{sub.name}/{m.group(1)}")

    # Test modules via area_test_map + matching filenames
    area_map = load_area_test_map(r / "scripts" / "area_test_map.json")
    test_mods: set[str] = set()
    for rule in area_map.get("rules", []):
        px = rule.get("prefix", "")
        if px.startswith(f"omp-core/src/{domain}"):
            test_mods.update(rule.get("tests", []))
    if (r / "omp" / "tests" / domain / "main.rs").is_file():
        test_mods.add(domain)

    test_files: list[str] = []
    for mod in sorted(test_mods):
        mdir = r / "omp" / "tests" / mod
        if not mdir.is_dir():
            continue
        for f in sorted(mdir.glob("*.rs")):
            if f.name == "main.rs":
                continue
            if mod == domain or domain in f.stem or any(px.rstrip("_") in f.stem for px in prefixes if len(px.rstrip("_")) >= 3):
                test_files.append(f"omp/tests/{mod}/{f.name}")

    return {
        "domain": domain,
        "descriptor_prefixes": prefixes,
        "hooks": hooks,
        "files": files[:max_items],
        "kinds": sorted(kinds)[:max_items],
        "param_structs": param_structs[:8],
        "channels": channels,
        "assembly_cosim_refs": asm_refs[:12],
        "demos": demos[:max_items],
        "test_modules": sorted(test_mods),
        "test_files": test_files[:max_items],
    }


def build_touchpoints_index(kind: str, root: Path | None = None, max_items: int = 40) -> dict[str, Any]:
    r = root or REPO_ROOT
    needle = f'"{kind}"'
    roots = [
        r / "omp-core" / "src",
        r / "omp" / "src" / "mcp" / "channels.rs",
        r / "omp" / "src" / "app" / "icons",
        r / "omp-demos" / "src",
        r / "omp" / "tests",
    ]
    hits: dict[str, list[str]] = {}
    total = 0
    for base in roots:
        if not base.exists():
            continue
        paths = [base] if base.is_file() else sorted(base.rglob("*.rs"))
        group = base.relative_to(r).as_posix()
        for p in paths:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if needle not in text and kind not in text:
                continue
            lines = [
                str(i) for i, ln in enumerate(text.splitlines(), 1)
                if needle in ln
            ]
            if lines:
                rel = p.relative_to(r).as_posix()
                hits.setdefault(group, []).append(f"{rel}:{','.join(lines[:4])}")
                total += 1
                if total >= max_items:
                    return {"kind": kind, "truncated": True, "hits": hits}
    return {"kind": kind, "truncated": False, "hits": hits}


def build_ffi_index(root: Path | None = None, prefix: str = "", max_items: int = 40) -> dict[str, Any]:
    r = root or REPO_ROOT
    bridge_dir = r / "omp" / "bridge"
    header_fns: dict[str, tuple[int, str]] = {}
    if bridge_dir.is_dir():
        for h in sorted(bridge_dir.glob("*.h")):
            for name, nargs in parse_c_header_prototypes(h.read_text(encoding="utf-8", errors="replace")).items():
                header_fns[name] = (nargs, h.name)

    rs_chrono: dict[str, tuple[int, str]] = {}
    for rs in (r / "omp-core" / "src" / "chrono.rs", r / "omp-core" / "src" / "pde" / "accel.rs"):
        if rs.is_file():
            rel = rs.relative_to(r).as_posix()
            for name, nargs in parse_rust_extern_c_fns(rs.read_text(encoding="utf-8", errors="replace")).items():
                rs_chrono[name] = (nargs, rel)

    pairs: list[dict[str, Any]] = []
    for name in sorted(rs_chrono):
        if prefix and not name.startswith(prefix):
            continue
        rn, rfile = rs_chrono[name]
        hn, hfile = header_fns.get(name, (-1, ""))
        pairs.append({"fn": name, "args": rn, "rust": rfile, "header": hfile, "match": rn == hn})

    cantera_cpp = bridge_dir / "omp_cantera.cpp"
    ct_by_name: dict[str, dict[str, Any]] = {}
    if cantera_cpp.is_file():
        c_ct, _ = parse_cpp_extern_c_defs(cantera_cpp.read_text(encoding="utf-8", errors="replace"), prefix="omp_ct_")
        for rs in (r / "omp-core" / "src" / "gas" / "cantera.rs", r / "omp-core" / "src" / "chem" / "mod.rs"):
            if rs.is_file():
                rel = rs.relative_to(r).as_posix()
                for name, nargs in parse_rust_extern_c_fns(rs.read_text(encoding="utf-8", errors="replace")).items():
                    if prefix and not name.startswith(prefix):
                        continue
                    prev = ct_by_name.get(name)
                    if prev is None:
                        ct_by_name[name] = {
                            "fn": name,
                            "args": nargs,
                            "rust": rel,
                            "cpp": "omp_cantera.cpp",
                            "match": c_ct.get(name) == nargs,
                        }
                    else:
                        prev["rust"] = f"{prev['rust']},{rel}"
                        prev["match"] = prev["match"] and (c_ct.get(name) == nargs)
    ct_pairs = [ct_by_name[k] for k in sorted(ct_by_name)]

    return {
        "summary": {
            "chrono_pde_rust_fns": len(rs_chrono),
            "header_fns": len(header_fns),
            "cantera_fns": len(ct_pairs),
            "mismatched": sum(1 for p in pairs if not p["match"]) + sum(1 for p in ct_pairs if not p["match"]),
        },
        "chrono_pde": pairs[:max_items],
        "cantera": ct_pairs[:max_items],
    }


def build_mcp_index(root: Path | None = None) -> dict[str, Any]:
    r = root or REPO_ROOT
    # tool entries are registered in the MCP layer and, for operations shared with the command line, in omp-core
    sources = [(r / "omp" / "src" / "mcp", ""), (r / "omp-core" / "src" / "ops", "ops/")]
    modules: dict[str, list[dict[str, str]]] = {}
    cli_only: list[str] = []
    unlisted: list[str] = []
    total = 0
    for src_dir, prefix in sources:
        if not src_dir.is_dir():
            continue
        for rs in sorted(src_dir.glob("*.rs")):
            text = rs.read_text(encoding="utf-8", errors="replace")
            cut = text.find("#[cfg(test)]")
            if cut >= 0:
                text = text[:cut]
            hits = list(_TOOL_ENTRY_RE.finditer(text))
            found = []
            for i, m in enumerate(hits):
                # an entry runs to the next one; `.command_line_only()` in it marks an operation that is not a tool
                body = text[m.end() : hits[i + 1].start() if i + 1 < len(hits) else len(text)]
                if ".command_line_only()" in body:
                    cli_only.append(m.group(2))
                elif ".unlisted()" in body:
                    # callable by name, but not on the tool list
                    unlisted.append(m.group(2))
                else:
                    found.append({"name": m.group(2), "ctor": m.group(1), "effect": m.group(3)})
            if found:
                modules[prefix + rs.name] = found
                total += len(found)
    return {
        "total_tools": total,
        "module_count": len(modules),
        "modules": modules,
        "command_line_operations": sorted(cli_only),
        "unlisted_operations": sorted(unlisted),
    }


def build_overview_index(root: Path | None = None) -> dict[str, Any]:
    r = root or REPO_ROOT
    desc_details = _parse_domain_descriptor_details(r)
    mcp = build_mcp_index(r)
    ffi = build_ffi_index(r, max_items=0)
    mods = available_test_modules(r / "omp" / "tests")
    demo_domains = _available_demo_domains(r / "omp-demos" / "src")
    return {
        "domain_descriptors": sorted(desc_details.keys()),
        "domain_hooks": {dom_id: desc_details[dom_id]["hooks"] for dom_id in sorted(desc_details)},
        "test_modules_count": len(mods),
        "test_modules": mods,
        "demo_domains_count": len(demo_domains),
        "demo_domains": demo_domains,
        "mcp_tools_count": mcp["total_tools"],
        "ffi": ffi["summary"],
    }


def _format_hooks(hooks: dict[str, bool]) -> str:
    enabled = [h for h in DOMAIN_DESCRIPTOR_HOOKS if hooks.get(h)]
    return ",".join(enabled) if enabled else "none"


def _print_tsv(data: dict[str, Any]) -> None:
    if "domain" in data:
        print(f"domain\t{data['domain']}")
        print(f"prefixes\t{','.join(data['descriptor_prefixes'])}")
        print(f"hooks\t{_format_hooks(data.get('hooks', {}))}")
        for f in data["files"]:
            print(f"file\t{f['path']}\t{f['loc']}")
        for k in data["kinds"]:
            print(f"kind\t{k}")
        for ps in data["param_structs"]:
            print(f"params\t{ps['struct']}\t{','.join(ps['keys'])}")
        for cname, chs in data["channels"].items():
            print(f"channels\t{cname}\t{','.join(chs)}")
        for ref in data["assembly_cosim_refs"]:
            print(f"ref\t{ref}")
        for d in data["demos"]:
            print(f"demo\t{d}")
        print(f"test_modules\t{','.join(data['test_modules'])}")
        for tf in data["test_files"]:
            print(f"test_file\t{tf}")
        return
    if "items" in data and "file" in data:
        print(f"file\t{data['file']}\t{data['total_lines']}\t(ranges are heuristic)")
        for it in data["items"]:
            ind = "  " * it["depth"]
            flag = "\ttest" if it["test"] else ""
            print(f"{it['start']}-{it['end']}\t{it['lines']}\t{it['kind']}\t{ind}{it['name']}{flag}")
        return
    if "symbol" in data:
        print(f"symbol\t{data['symbol']}")
        for d in data["definitions"]:
            print(f"def\t{d['file']}:{d['line']}\t{d['kind']}")
        print(f"definitions\t{data['definition_count']}")
        print(f"ref_files\t{data['ref_files']}")
        print("helpers")
        for h in data["helpers"]:
            print(f"helper\t{h['file']}:{h['line']}\t{h['kind']}\t{h['name']}\t{h['match']}")
        return
    if "attributes" in data and "definition" in data:
        print(f"kind\t{data['kind']}")
        print(f"owning_domain\t{data['owning_domain'] or '?'}")
        print(f"definition\t{data['definition']}")
        print(f"interfaces\t{','.join(data['interfaces'])}")
        print(f"attributes\t{','.join(data['attributes'])}\t({data['attributes_source']})")
        for cname, chs in data["channels"].items():
            print(f"channels\t{cname}\t{','.join(chs)}")
        for grp, entries in data["touchpoints"].items():
            for e in entries:
                print(f"touchpoint\t{grp}\t{e}")
        for d in data["demos"]:
            print(f"demo\t{d}")
        for t in data["tests"]:
            print(f"test\t{t}")
        return
    if "areas" in data and "rebuilds" in data:
        print(f"changed\tbase={data['base']}\tfiles={data['files']}\t+{data['added']}\t-{data['removed']}")
        for a in data["areas"]:
            print(f"area\t{a['area']}\t{a['files']}\t+{a['added']}\t-{a['removed']}\t{','.join(a['tests'])}")
        print(f"test_modules\t{','.join(data['test_modules'])}")
        print(f"rebuilds\t{','.join(data['rebuilds'])}")
        if data["unmapped"]:
            print(f"unmapped\t{','.join(data['unmapped'][:12])}")
        return
    if "unknown_kind" in data:
        print(f"unknown kind\t{data['unknown_kind']}")
        for c in data["closest"]:
            print(f"closest\t{c}")
        return
    if "hits" in data:
        print(f"kind\t{data['kind']}")
        for grp, entries in data["hits"].items():
            for e in entries:
                print(f"{grp}\t{e}")
        return
    if "total_tools" in data:
        print(f"total_tools\t{data['total_tools']}")
        for mod, tools in data["modules"].items():
            for t in tools:
                print(f"{mod}\t{t['name']}\t{t['effect']}")
        return
    if "summary" in data and "chrono_pde" in data:
        s = data["summary"]
        print(f"summary\tchrono_pde={s['chrono_pde_rust_fns']}\theader={s['header_fns']}\tcantera={s['cantera_fns']}\tmismatched={s['mismatched']}")
        for p in data["chrono_pde"]:
            print(f"ffi\t{p['fn']}\t{p['args']}\t{p['header']}\t{p['rust']}\t{'ok' if p['match'] else 'MISMATCH'}")
        for p in data["cantera"]:
            print(f"cantera\t{p['fn']}\t{p['args']}\t{p['cpp']}\t{p['rust']}\t{'ok' if p['match'] else 'MISMATCH'}")
        return
    for k, v in data.items():
        if k == "domain_hooks" and isinstance(v, dict):
            for dom_id, hooks in v.items():
                print(f"domain_hooks\t{dom_id}\t{_format_hooks(hooks)}")
        else:
            print(f"{k}\t{v}")


def _report_unknown_kind(kind: str, as_json: bool) -> int:
    names = sorted(collect_kind_defs())
    data = {"unknown_kind": kind, "closest": closest_kinds(kind, names, 5)}
    if as_json:
        print(json.dumps(data, separators=(",", ":")))
    else:
        _print_tsv(data)
    return 1


def cmd_index(args: argparse.Namespace) -> int:
    max_items = int(getattr(args, "max_items", 24))
    if args.domain:
        data = build_domain_index(args.domain, max_items=max_items)
        if not data["files"] and not data["descriptor_prefixes"]:
            fail(f"domain {args.domain!r} not found under omp-core/src/ or domain_registry.rs")
            return 1
    elif args.touchpoints:
        data = build_touchpoints_index(args.touchpoints, max_items=max_items)
        if not data["hits"]:
            return _report_unknown_kind(args.touchpoints, args.json)
    elif getattr(args, "kind", None):
        data = build_kind_card(args.kind, max_items=max_items)
        if data is None:
            return _report_unknown_kind(args.kind, args.json)
    elif getattr(args, "outline", None):
        try:
            data = build_outline(args.outline, min_lines=int(getattr(args, "min_lines", 0) or 0))
        except OSError as exc:
            fail(f"cannot read {args.outline}: {exc}")
            return 1
    elif getattr(args, "symbol", None):
        data = build_symbol_index(args.symbol, max_items=max_items)
    elif getattr(args, "changed", False):
        data = build_changed_summary(getattr(args, "base", None))
    elif args.ffi:
        data = build_ffi_index(max_items=max_items)
    elif args.mcp:
        data = build_mcp_index()
    else:
        data = build_overview_index()

    if args.json:
        print(json.dumps(data, separators=(",", ":")))
    else:
        _print_tsv(data)
    return 0
