#!/usr/bin/env python3
"""Periodic perturbation study runner for OpenMultiPhysics.

Runs process-isolated, parallel, bounded perturbation studies across all built-in
demos (and optional custom model JSONs) using `target/release/omp-cli` to detect
solver crashes (SIGSEGV/SIGTRAP/SIGABRT/panics), runtime errors on validated models,
timeouts, non-finite outputs, physics-audit failures, and cross-solver / convergence
accuracy discrepancies outside standard parameter regimes.

Usage:
  python3 scripts/perturbation_study.py --mode all --out-dir /tmp/omp_perturb
  python3 scripts/perturbation_study.py --mode setup --filter bearing --workers 8
  python3 scripts/perturbation_study.py --mode params --max-base-time 5.0
  python3 scripts/perturbation_study.py --mode determinism --workers 3
  python3 scripts/perturbation_study.py --mode cfd --timeout 45
"""

import argparse
import collections
import concurrent.futures
import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

DEFAULT_CLI = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "release", "omp-cli"))
DEMOS_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "omp-demos", "src"))
DEMOS_LIB_RS = os.path.join(DEMOS_SRC_DIR, "lib.rs")

OUT_LINE_RE = re.compile(
    r"^\s*log: \[.*?\]\s{2}(.+?)\s*/\s*(.+?):\s*([-+0-9.eEnaNiIfF]+)\s*(.*?)\s*\[([-+0-9.eEnaNiIfF]+)\s*…\s*([-+0-9.eEnaNiIfF]+)\]\s*$"
)
MODE_LINE_RE = re.compile(
    r"mode\s+(\d+):\s*([-+0-9.eEnaNiIfF]+)\s*Hz,\s*damping ratio\s*([-+0-9.eEnaNiIfF]+)"
)
AUDIT_RE = re.compile(r"physics audit:\s*(PASS|WARN|FAIL)\s*(.*)$")
ERROR_RE = re.compile(r"(?:^|\s)(?:error:|FAILED|panicked at|thread '.*' panicked|ERROR: the run stopped)", re.IGNORECASE)
NONCONV_RE = re.compile(
    r"(?:did not converge|not converged|diverged|singular|constraint drift|blew up|step-halving failed|failed to converge)",
    re.IGNORECASE,
)
EFF_NAME_RE = re.compile(r"(?:\befficiency\b|eff_pct)", re.IGNORECASE)
EFF_EXCL_RE = re.compile(r"(?:inefficiency|radiation efficiency|volumetric efficiency|stroke efficiency)", re.IGNORECASE)

STIFF_KEYS = {"k", "stiffness", "young", "E", "G", "r", "R", "resistance", "k_th", "h", "htc", "ua", "UA", "g", "conductance", "bulk_modulus", "kv", "kp"}
INERTIA_KEYS = {"mass", "m", "inertia", "J", "density", "rho", "c", "C", "capacitance", "l", "L", "inductance", "cp", "c_th", "volume", "V"}
DAMP_KEYS = {"damping", "c_damp", "b", "friction", "mu", "rolling_friction", "spinning_friction", "visc", "viscosity", "beta", "rayleigh_beta", "rayleigh_alpha", "loss_factor"}
LOAD_KEYS = {"force", "torque", "load", "pressure", "dc", "amp", "v1", "v2", "i_dc", "current", "voltage", "q", "q_dot", "power", "heat", "speed", "omega", "rpm", "flow", "mdot"}
FREQ_KEYS = {"freq", "frequency", "f_sw", "fsw", "f0"}
POISSON_KEYS = {"nu", "poisson"}


def parse_float(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_run_output(stdout, stderr, returncode, elapsed):
    channels = {}
    modes = []
    audit_status = None
    audit_detail = ""
    nonconv_lines = []
    error_lines = []
    eff_violations = []
    has_nonfinite = False

    combined = stdout + "\n" + stderr
    for line in combined.splitlines():
        m = OUT_LINE_RE.match(line)
        if m:
            key = f"{m.group(1).strip()}/{m.group(2).strip()}"
            fin, lo, hi = parse_float(m.group(3)), parse_float(m.group(5)), parse_float(m.group(6))
            unit = m.group(4).strip()
            if not (math.isfinite(fin) and math.isfinite(lo) and math.isfinite(hi)):
                has_nonfinite = True
            channels[key] = {"final": fin, "min": lo, "max": hi, "unit": unit}
            if unit in ("-", "%", "") and EFF_NAME_RE.search(m.group(2)) and not EFF_EXCL_RE.search(m.group(2)):
                sc = 0.01 if unit == "%" else 1.0
                if math.isfinite(hi) and hi * sc > 1.001:
                    eff_violations.append(f"{key} max={hi} {unit}")
                elif math.isfinite(lo) and lo * sc < -0.05:
                    eff_violations.append(f"{key} min={lo} {unit}")
            continue
        mm = MODE_LINE_RE.search(line)
        if mm:
            f_hz, zeta = parse_float(mm.group(2)), parse_float(mm.group(3))
            if not (math.isfinite(f_hz) and math.isfinite(zeta)):
                has_nonfinite = True
            modes.append({"mode": int(mm.group(1)), "hz": f_hz, "zeta": zeta})
            continue
        ma = AUDIT_RE.search(line)
        if ma:
            audit_status = ma.group(1)
            audit_detail = ma.group(2).strip()
            continue
        if NONCONV_RE.search(line) and "Apple Accelerate" not in line and "warning: Run Setup" not in line:
            nonconv_lines.append(line.strip()[:200])
        if ERROR_RE.search(line):
            error_lines.append(line.strip()[:200])

    status = "ok"
    if returncode is None:
        status = "timeout"
    elif returncode < 0:
        status = f"crash_sig_{-returncode}"
    elif "panicked at" in combined or "internal error:" in combined:
        status = "panic"
    elif returncode != 0:
        status = f"exit_{returncode}"
    elif has_nonfinite:
        status = "nonfinite"
    elif eff_violations:
        status = "eff_gt_100"
    elif audit_status == "FAIL":
        status = "audit_fail"

    return {
        "status": status,
        "returncode": returncode,
        "elapsed": round(elapsed, 3),
        "audit": audit_status,
        "audit_detail": audit_detail,
        "channels": channels,
        "modes": modes,
        "nonconv": nonconv_lines[:8],
        "errors": error_lines[:8],
        "eff_violations": eff_violations[:8],
    }


def run_cli(cli, model_path, case_idx=0, timeout=20, check_first=True, threads_env=1):
    env = os.environ.copy()
    if threads_env is not None:
        env["OMP_NUM_THREADS"] = str(threads_env)
        env["RAYON_NUM_THREADS"] = str(threads_env)
    eff_timeout = None if (timeout is None or timeout <= 0) else timeout
    check_timeout = None if eff_timeout is None else max(15, min(eff_timeout, 60))
    if check_first:
        try:
            rc = subprocess.run([cli, "check", model_path], capture_output=True, text=True, timeout=check_timeout, env=env)
        except subprocess.TimeoutExpired:
            return {"status": "check_timeout", "elapsed": float(check_timeout or 0)}
        if rc.returncode != 0:
            if rc.returncode == 2 and "panicked at" not in rc.stderr:
                return {"status": "invalid", "check_out": (rc.stdout + rc.stderr).strip()[:300]}
            return {"status": f"check_crash_{rc.returncode}", "check_out": (rc.stdout + rc.stderr).strip()[:300]}

    t0 = time.time()
    try:
        r = subprocess.run([cli, "run", model_path, "--case", str(case_idx)], capture_output=True, text=True, timeout=eff_timeout, env=env)
        return parse_run_output(r.stdout, r.stderr, r.returncode, time.time() - t0)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return parse_run_output(out, err, None, time.time() - t0)


def load_demo_registry():
    entries = []
    if not os.path.isdir(DEMOS_SRC_DIR):
        return entries
    domains = []
    if os.path.isfile(DEMOS_LIB_RS):
        with open(DEMOS_LIB_RS, encoding="utf-8", errors="replace") as f:
            lib_text = f.read()
        mg = re.search(r"const\s+GROUPS\s*:[^=]+=\s*&\[(.*?)\];", lib_text, re.S)
        if mg:
            domains = re.findall(r"\b([A-Za-z0-9_]+)::ENTRIES\b", mg.group(1))
    if not domains:
        domains = sorted(
            d for d in os.listdir(DEMOS_SRC_DIR)
            if d != "expected" and os.path.isfile(os.path.join(DEMOS_SRC_DIR, d, "mod.rs"))
        )
    entry_re = re.compile(r"^\s*(?:@\s*\w+\s*::\s*)?(\w+)\s*:\s*\"([^\"]+)\",\s*\"([^\"]+)\",\s*\"([^\"]+)\"")
    for dom in domains:
        mod_rs = os.path.join(DEMOS_SRC_DIR, dom, "mod.rs")
        if not os.path.isfile(mod_rs):
            continue
        with open(mod_rs, encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = re.search(r"crate::demo_group!\s*\{(.*?)\n\}", text, re.S)
        if not m:
            continue
        for line in m.group(1).splitlines():
            s = line.strip()
            if not s or s.startswith("//"):
                continue
            m2 = entry_re.match(s)
            if m2:
                entries.append({
                    "idx": len(entries),
                    "id": m2.group(1),
                    "domain": dom,
                    "dim": m2.group(2),
                    "topic": m2.group(3),
                    "name": m2.group(4),
                })
    return entries


def export_demos(cli, out_dir, workers=10, filter_str=""):
    demos_dir = os.path.join(out_dir, "demos_json")
    os.makedirs(demos_dir, exist_ok=True)
    reg = load_demo_registry()
    if filter_str:
        fl = filter_str.lower()
        reg = [d for d in reg if fl in d["id"].lower() or fl in d["topic"].lower() or fl in d["name"].lower()]

    def exp_one(d):
        p = os.path.join(demos_dir, f"{d['idx']:04d}.omp.json")
        if not os.path.isfile(p):
            subprocess.run([cli, "export", "--format", "json", "--input", str(d["idx"]), "--output", p], capture_output=True, check=True)
        with open(p) as f:
            dj = json.load(f)
        kinds = sorted(set(c.get("kind", "") for c in dj.get("components", [])))
        return {**d, "path": p, "study_kind": dj.get("study", {}).get("kind", ""), "has_cfd": any(k.startswith("cfd_") for k in kinds), "kinds": kinds}

    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for item in ex.map(exp_one, reg):
            out.append(item)
    return out


def has_mechanics(kinds):
    prefixes = ("body", "floor", "ground", "shaft", "gear", "clutch", "brake", "freewheel", "spring", "damper", "joint", "hinge", "revolute", "prismatic", "spherical", "motor", "engine", "fe_", "beam", "cable", "rod", "veh_", "vt_", "cam", "hydro_", "particle", "dem_")
    return any(any(k.startswith(p) for p in prefixes) for k in kinds)


def has_contact(d):
    for c in d.get("components", []):
        if c.get("kind", "") in ("floor", "contact_pair", "dem_cloud", "heightfield", "conveyor"):
            return True
        if c.get("params", {}).get("contact", {}).get("Bool") is True:
            return True
    return False


def has_prefix(kinds, *prefixes):
    return any(any(k.startswith(p) for p in prefixes) for k in kinds)


def compare_results(base, cand, rel_tol=0.05, abs_tol=1e-3):
    diffs = []
    bm, cm = base.get("modes", []), cand.get("modes", [])
    if bm and cm:
        for i in range(min(len(bm), len(cm), 5)):
            f0, f1 = bm[i]["hz"], cm[i]["hz"]
            if not (math.isfinite(f0) and math.isfinite(f1)):
                diffs.append({"kind": "mode", "name": f"mode_{i+1}", "base": f0, "cand": f1, "rel": float("inf")})
            else:
                sc = max(abs(f0), abs(f1), abs_tol)
                if abs(f1 - f0) > abs_tol and abs(f1 - f0) / sc > rel_tol:
                    diffs.append({"kind": "mode", "name": f"mode_{i+1}", "base": f0, "cand": f1, "rel": round(abs(f1 - f0) / sc, 4)})
    bc, cc = base.get("channels", {}), cand.get("channels", {})
    worst = []
    for k, bv in bc.items():
        if k not in cc:
            continue
        cv = cc[k]
        rng = max(abs(bv["max"] - bv["min"]), abs(bv["final"]), abs(bv["max"]), abs(bv["min"]))
        if rng < 1e-7:
            if max(abs(cv["final"]), abs(cv["max"]), abs(cv["min"])) > 1e-2:
                worst.append({"kind": "chan_zero", "name": k, "base": bv["final"], "cand": cv["final"], "rel": 999.0})
            continue
        b_pk = max(abs(bv["min"]), abs(bv["max"]))
        c_pk = max(abs(cv["min"]), abs(cv["max"]))
        metric = max(abs(c_pk - b_pk) / max(b_pk, abs_tol), abs(cv["final"] - bv["final"]) / max(rng, abs_tol))
        if metric > rel_tol:
            worst.append({"kind": "chan", "name": k, "base_fin": bv["final"], "cand_fin": cv["final"], "base_peak": b_pk, "cand_peak": c_pk, "rel": round(metric, 4)})
    worst.sort(key=lambda x: x["rel"], reverse=True)
    diffs.extend(worst[:6])
    return diffs


def gen_setup_perts(d, info):
    st = d.get("study", {})
    sk = st.get("kind", "")
    kinds = info["kinds"]
    mech = has_mechanics(kinds)
    el = has_prefix(kinds, "el_")
    chem = has_prefix(kinds, "chem_")
    fe = has_prefix(kinds, "fe_")
    contact = has_contact(d)
    perts = []

    def add(tag, fn):
        p2 = copy.deepcopy(d)
        if fn(p2) is not False:
            perts.append((tag, p2))

    if sk == "Transient":
        dt, t_end = float(st.get("dt", 1e-3)), float(st.get("t_end", 1.0))
        if dt > 0 and t_end / dt <= 25000:
            add("dt_half", lambda p: p["study"].__setitem__("dt", dt * 0.5))
        if dt > 0 and dt * 2.0 <= t_end * 0.25:
            add("dt_2x", lambda p: p["study"].__setitem__("dt", dt * 2.0))
        cur_int = st.get("integrator", "EulerImplicitLinearized")
        if mech:
            for name, tag in [("Hht", "int_hht"), ("Newmark", "int_newmark"), ("EulerImplicit", "int_euler_newton")]:
                if cur_int != name:
                    add(tag, lambda p, n=name: p["study"].__setitem__("integrator", n))
            if st.get("solver") != "SparseLU":
                add("solver_sparse_lu", lambda p: (p["study"].__setitem__("solver", "SparseLU"), p["study"].__setitem__("solver_qr", False)) and None)
            if st.get("solver") != "PardisoMkl":
                add("solver_accelerate", lambda p: p["study"].__setitem__("solver", "PardisoMkl"))
            if contact or has_prefix(kinds, "clutch", "brake", "freewheel"):
                add("solver_admm", lambda p: p["study"].__setitem__("solver", "Admm"))
        add("step_auto_adaptive", lambda p: p["study"].setdefault("substeps", {}).update({"mode": "AutoAdaptive", "accuracy": "Standard", "power_bond_monitor": True}))
        def m_mr(p):
            ss = p["study"].setdefault("substeps", {})
            ss["mode"] = "CustomMultiRate"
            if mech: ss["mech_dt"] = dt * 0.5
            if has_prefix(kinds, "th_"): ss["thermal_dt"] = dt * 0.5
            if has_prefix(kinds, "hyd_"): ss["hyd_dt"] = dt * 0.5
            if has_prefix(kinds, "ref_"): ss["refrig_dt"] = dt * 0.5
        add("step_custom_multirate", m_mr)
        if el:
            for m, tag in [("Trapezoidal", "el_trap"), ("Bdf2", "el_bdf2"), ("BackwardEuler", "el_be")]:
                if st.get("circuit", {}).get("method", "TrBdf2") != m:
                    add(tag, lambda p, m=m: p["study"].setdefault("circuit", {}).__setitem__("method", m))
            add("el_adaptive", lambda p: p["study"].setdefault("circuit", {}).__setitem__("adaptive", not p["study"].get("circuit", {}).get("adaptive", False)))
            add("el_sparse_lu", lambda p: p["study"].setdefault("circuit", {}).__setitem__("sparse_threshold", 1))
            add("el_dense_lu", lambda p: p["study"].setdefault("circuit", {}).__setitem__("sparse_threshold", 100000))
    elif sk == "Static":
        if mech:
            add("solver_sparse_lu", lambda p: (p["study"].__setitem__("solver", "SparseLU"), p["study"].__setitem__("solver_qr", False)) and None)
            add("solver_accelerate", lambda p: p["study"].__setitem__("solver", "PardisoMkl"))
            add("static_nl_flip", lambda p: p["study"].__setitem__("static_nonlinear", not p["study"].get("static_nonlinear", True)))
        if el:
            add("el_sparse_lu", lambda p: p["study"].setdefault("circuit", {}).__setitem__("sparse_threshold", 1))
        if chem:
            add("chem_multicomp", lambda p: p["study"].setdefault("chem", {}).__setitem__("flame_transport", "Multicomponent"))
    elif sk == "Modal":
        add("solver_sparse_lu", lambda p: (p["study"].__setitem__("solver", "SparseLU"), p["study"].__setitem__("solver_qr", False)) and None)
        add("solver_accelerate", lambda p: p["study"].__setitem__("solver", "PardisoMkl"))
        if not st.get("damped_modal", False):
            add("modal_damped", lambda p: p["study"].__setitem__("damped_modal", True))
    elif sk == "Frequency":
        add("freq_log_flip", lambda p: p["study"].__setitem__("freq_log", not p["study"].get("freq_log", False)))
        add("freq_loss_zero", lambda p: p["study"].__setitem__("loss_factor", 0.0))
    return perts


def gen_param_perts(d, info):
    perts = []

    def add(tag, fn):
        p2 = copy.deepcopy(d)
        if fn(p2):
            perts.append((tag, p2))

    def scale_keys(p, keyset, factor):
        hit = False
        for c in p.get("components", []):
            for pk, pv in c.get("params", {}).items():
                if pk in keyset and isinstance(pv, dict) and "Num" in pv and isinstance(pv["Num"], (int, float)) and pv["Num"] > 0:
                    # Skip WBM speed of sound ("c") under inertia scaling
                    if pk == "c" and c.get("kind", "").startswith(("wbm_", "ac")):
                        continue
                    pv["Num"] *= factor
                    hit = True
        return hit

    add("stiff_x10", lambda p: scale_keys(p, STIFF_KEYS, 10.0))
    add("stiff_x0.1", lambda p: scale_keys(p, STIFF_KEYS, 0.1))
    add("inertia_x0.1", lambda p: scale_keys(p, INERTIA_KEYS, 0.1))
    add("inertia_x10", lambda p: scale_keys(p, INERTIA_KEYS, 10.0))

    def zero_damp(p):
        hit = False
        for c in p.get("components", []):
            for pk, pv in c.get("params", {}).items():
                if pk in DAMP_KEYS and isinstance(pv, dict) and "Num" in pv and pv["Num"] > 0:
                    pv["Num"] = 0.0
                    hit = True
        return hit
    add("damp_zero", zero_damp)

    def high_damp(p):
        hit = False
        for c in p.get("components", []):
            for pk, pv in c.get("params", {}).items():
                if pk in ("friction", "mu", "rolling_friction", "spinning_friction") and isinstance(pv, dict) and "Num" in pv:
                    pv["Num"] = min(max(pv["Num"] * 3.0, 0.8), 1.5)
                    hit = True
                elif pk in DAMP_KEYS and isinstance(pv, dict) and "Num" in pv and pv["Num"] > 0:
                    pv["Num"] *= 20.0
                    hit = True
        return hit
    add("damp_high", high_damp)

    def nu_high(p):
        hit = False
        for c in p.get("components", []):
            for pk, pv in c.get("params", {}).items():
                if pk in POISSON_KEYS and isinstance(pv, dict) and "Num" in pv and 0.0 <= pv["Num"] < 0.45:
                    pv["Num"] = 0.48
                    hit = True
        return hit
    add("nu_0.48", nu_high)

    def contrast_100x(p):
        targets = []
        for idx, c in enumerate(p.get("components", [])):
            for pk, pv in c.get("params", {}).items():
                if pk in ("k", "stiffness", "young", "E", "r", "R", "mass", "m", "inertia", "J") and isinstance(pv, dict) and "Num" in pv and pv["Num"] > 0:
                    targets.append((idx, pk))
                    break
        if len(targets) < 2:
            return False
        idx, pk = targets[0]
        p["components"][idx]["params"][pk]["Num"] *= 100.0
        return True
    add("contrast_100x", contrast_100x)
    add("load_x10", lambda p: scale_keys(p, LOAD_KEYS, 10.0))
    return perts


def gen_time_extend_perts(d, info, time_scale=5.0):
    st = d.get("study", {})
    if st.get("kind", "") != "Transient":
        return []
    t_end = float(st.get("t_end", 0.0))
    dt = float(st.get("dt", 0.0))
    if not (t_end > 0.0 and dt > 0.0):
        return []
    p2 = copy.deepcopy(d)
    new_t_end = t_end * time_scale
    p2["study"]["t_end"] = new_t_end
    # Disable early periodic steady-state stop so the full extended horizon runs.
    if p2["study"].get("auto_stop_periodic"):
        p2["study"]["auto_stop_periodic"] = False
    if p2["study"].get("periodic_stop"):
        p2["study"]["periodic_stop"] = False
    # Cap recorded frame count only for heavy 3D field/particle domains to avoid OOM
    # while leaving the physics time step `dt` completely unchanged.
    out_dt = float(p2["study"].get("out_dt", 0.0))
    heavy_3d = any(
        k.startswith(("cfd_", "sph_", "mpm_", "vbd_")) or k in ("fe_solid", "dem_cloud", "particle_cloud")
        for k in info.get("kinds", [])
    )
    if heavy_3d and (out_dt <= 0.0 or new_t_end / out_dt > 600.0):
        p2["study"]["out_dt"] = max(out_dt, dt, new_t_end / 500.0)
    tag = f"time_x{int(time_scale) if float(time_scale).is_integer() else time_scale}"
    return [(tag, p2)]


def main():
    ap = argparse.ArgumentParser(description="OpenMultiPhysics periodic perturbation study runner")
    ap.add_argument("--cli", default=DEFAULT_CLI, help="Path to omp-cli binary")
    ap.add_argument("--mode", choices=["baseline", "setup", "params", "determinism", "cfd", "time_extend", "all"], default="all")
    ap.add_argument("--out-dir", default=os.path.join(tempfile.gettempdir(), "omp_perturbation_study"))
    ap.add_argument("--filter", default="", help="Substring filter on demo id/topic/name")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-base-time", type=float, default=5.0, help="Max baseline wall time [s] for setup/params sweeps")
    ap.add_argument("--timeout", type=int, default=0, help="Per-run timeout [s] (0 = no timeout)")
    ap.add_argument("--time-scale", type=float, default=5.0, help="End-time multiplier for time_extend mode (default: 5.0)")
    ap.add_argument("--skip-cfd", action="store_true", help="Skip GPU CFD demos in time_extend mode")
    args = ap.parse_args()

    if not os.path.isfile(args.cli):
        sys.exit(f"error: omp-cli not found at {args.cli}")
    os.makedirs(args.out_dir, exist_ok=True)

    demos = export_demos(args.cli, args.out_dir, workers=args.workers, filter_str=args.filter)
    non_cfd = [d for d in demos if not d["has_cfd"]]
    cfd = [d for d in demos if d["has_cfd"]]
    print(f"Loaded {len(demos)} demos ({len(non_cfd)} non-CFD, {len(cfd)} CFD)", flush=True)

    base_path = os.path.join(args.out_dir, "baseline.json")
    modes = ["baseline", "setup", "params", "determinism", "time_extend"] if args.mode == "all" else [args.mode]

    if "baseline" in modes or (any(m in modes for m in ("setup", "params", "determinism")) and not os.path.isfile(base_path)):
        t0 = time.time()
        base = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_cli, args.cli, d["path"], 0, args.timeout, False, 1): d for d in non_cfd}
            for fut in concurrent.futures.as_completed(futs):
                d = futs[fut]
                base[str(d["idx"])] = {**d, "result": fut.result()}
        with open(base_path, "w") as f:
            json.dump(base, f)
        cnt = collections.Counter(v["result"]["status"] for v in base.values())
        print(f"Baseline ({len(base)} demos, {time.time()-t0:.1f}s): {dict(cnt)}", flush=True)
    elif os.path.isfile(base_path):
        with open(base_path) as f:
            base = json.load(f)
    else:
        base = {}

    summary_lines = [f"# OpenMultiPhysics Perturbation Study Summary\n", f"- Demos loaded: {len(demos)} ({len(non_cfd)} non-CFD, {len(cfd)} CFD)\n"]

    for m in ("setup", "params"):
        if m not in modes:
            continue
        elig = [v for _, v in sorted(base.items(), key=lambda kv: int(kv[0])) if v["result"]["status"] == "ok" and v["result"]["elapsed"] <= args.max_base_time]
        jobs = []
        for v in elig:
            with open(v["path"]) as f:
                dj = json.load(f)
            for tag, p2 in (gen_setup_perts(dj, v) if m == "setup" else gen_param_perts(dj, v)):
                jobs.append((v, tag, p2))
        tmp = os.path.join(args.out_dir, f"tmp_{m}")
        os.makedirs(tmp, exist_ok=True)
        t0 = time.time()

        def exec_j(item):
            v, tag, p2 = item
            mp = os.path.join(tmp, f"{v['idx']:04d}_{tag}.omp.json")
            with open(mp, "w") as f:
                json.dump(p2, f)
            r = run_cli(args.cli, mp, 0, args.timeout, True, 1)
            try:
                os.remove(mp)
            except OSError:
                pass
            if r["status"] == "invalid":
                return {"idx": v["idx"], "id": v["id"], "tag": tag, "status": "invalid"}
            diffs = compare_results(v["result"], r) if (m == "setup" and r["status"] == "ok") else []
            return {"idx": v["idx"], "id": v["id"], "tag": tag, "status": r["status"], "elapsed": r.get("elapsed"), "audit": r.get("audit"), "audit_detail": r.get("audit_detail", ""), "errors": r.get("errors", [])[:2], "eff_violations": r.get("eff_violations", [])[:4], "diffs": diffs[:4]}

        out = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(exec_j, jobs):
                out.append(r)
        with open(os.path.join(args.out_dir, f"{m}_results.json"), "w") as f:
            json.dump(out, f, indent=2)
        valid = [r for r in out if r["status"] != "invalid"]
        cnt = collections.Counter(r["status"] for r in valid)
        n_diff = sum(1 for r in valid if r["status"] == "ok" and r.get("diffs"))
        line = f"Campaign `{m}` ({len(valid)} valid / {len(out)} queued, {time.time()-t0:.1f}s): {dict(cnt)}, diffs={n_diff}"
        print(line, flush=True)
        summary_lines.append(f"- {line}\n")

    if "determinism" in modes:
        elig = [v for _, v in sorted(base.items(), key=lambda kv: int(kv[0])) if v["result"]["status"] == "ok" and v["result"]["elapsed"] <= 2.5]
        step = max(1, len(elig) // 50)
        picks = elig[::step][:50]
        tmp = os.path.join(args.out_dir, "tmp_det")
        os.makedirs(tmp, exist_ok=True)
        def run_d(v):
            with open(v["path"]) as f: dj = json.load(f)
            dj["study"]["threads"] = 4
            mp = os.path.join(tmp, f"det_{v['idx']:04d}.omp.json")
            with open(mp, "w") as f: json.dump(dj, f)
            r4 = run_cli(args.cli, mp, 0, args.timeout, False, 4)
            try: os.remove(mp)
            except OSError: pass
            diffs = compare_results(v["result"], r4, rel_tol=1e-3, abs_tol=1e-6) if r4["status"] == "ok" else []
            return {"idx": v["idx"], "id": v["id"], "status": r4["status"], "diffs": diffs}
        det = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, args.workers)) as ex:
            for r in ex.map(run_d, picks):
                det.append(r)
        with open(os.path.join(args.out_dir, "determinism_results.json"), "w") as f:
            json.dump(det, f, indent=2)
        bad = [r for r in det if r["status"] != "ok" or r["diffs"]]
        line = f"Thread determinism (threads=1 vs 4): {len(det)-len(bad)}/{len(det)} identical"
        print(line, flush=True)
        summary_lines.append(f"- {line}\n")

    if "time_extend" in modes:
        tmp = os.path.join(args.out_dir, "tmp_time_extend")
        os.makedirs(tmp, exist_ok=True)
        non_cfd_jobs = []
        cfd_jobs = []
        for d in demos:
            if d["has_cfd"] and args.skip_cfd:
                continue
            with open(d["path"]) as f:
                dj = json.load(f)
            for tag, p2 in gen_time_extend_perts(dj, d, time_scale=args.time_scale):
                if d["has_cfd"]:
                    cfd_jobs.append((d, tag, p2))
                else:
                    non_cfd_jobs.append((d, tag, p2))

        t0 = time.time()
        te_out = []
        jsonl_path = os.path.join(args.out_dir, "time_extend_progress.jsonl")
        total_jobs = len(non_cfd_jobs) + len(cfd_jobs)
        print(f"Time-extend ({args.time_scale}x): {len(non_cfd_jobs)} non-CFD + {len(cfd_jobs)} CFD = {total_jobs} transient demos (timeout={'none' if args.timeout <= 0 else f'{args.timeout}s'})", flush=True)

        def exec_te(item, threads_env):
            d, tag, p2 = item
            mp = os.path.join(tmp, f"{d['idx']:04d}_{tag}.omp.json")
            with open(mp, "w") as f:
                json.dump(p2, f)
            r = run_cli(args.cli, mp, 0, args.timeout, True, threads_env)
            try:
                os.remove(mp)
            except OSError:
                pass
            rec = {
                "idx": d["idx"],
                "id": d["id"],
                "topic": d["topic"],
                "has_cfd": d["has_cfd"],
                "tag": tag,
                "t_end": p2["study"]["t_end"],
                "dt": p2["study"]["dt"],
                "status": r["status"],
                "elapsed": r.get("elapsed"),
                "audit": r.get("audit"),
                "audit_detail": r.get("audit_detail", ""),
                "errors": r.get("errors", [])[:4],
                "nonconv": r.get("nonconv", [])[:4],
                "eff_violations": r.get("eff_violations", [])[:4],
            }
            if r["status"] == "invalid":
                rec["check_out"] = r.get("check_out", "")
            return rec

        done = 0
        with open(jsonl_path, "w") as jf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(exec_te, item, 1) for item in non_cfd_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    te_out.append(rec)
                    jf.write(json.dumps(rec) + "\n")
                    jf.flush()
                    done += 1
                    if rec["status"] != "ok" or rec.get("nonconv") or rec.get("audit") == "WARN" or rec.get("eff_violations"):
                        print(f"  [{done}/{total_jobs}] {rec['status'].upper()} {rec['id']} ({rec['topic']}, {rec['elapsed']}s) audit={rec['audit']} {rec['audit_detail']} eff={rec['eff_violations']} err={rec['errors'][:1]} nc={len(rec['nonconv'])}", flush=True)
                    elif done % 25 == 0 or done == len(non_cfd_jobs):
                        print(f"  [{done}/{total_jobs}] progress ({time.time()-t0:.1f}s elapsed)", flush=True)

            # Run GPU/CFD jobs sequentially with full threads so GPU contention does not occur.
            for item in cfd_jobs:
                rec = exec_te(item, None)
                te_out.append(rec)
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                done += 1
                print(f"  [{done}/{total_jobs}] CFD {rec['status'].upper()} {rec['id']} ({rec['topic']}, {rec['elapsed']}s) audit={rec['audit']} {rec['audit_detail']} err={rec['errors'][:1]}", flush=True)

        te_out.sort(key=lambda r: r["idx"])
        with open(os.path.join(args.out_dir, "time_extend_results.json"), "w") as f:
            json.dump(te_out, f, indent=2)
        valid = [r for r in te_out if r["status"] != "invalid"]
        cnt = collections.Counter(r["status"] for r in valid)
        n_warn = sum(1 for r in valid if r.get("audit") == "WARN")
        n_nc = sum(1 for r in valid if r.get("nonconv"))
        line = f"Campaign `time_extend` ({args.time_scale}x, {len(valid)} valid / {len(te_out)} queued, {time.time()-t0:.1f}s): {dict(cnt)}, audit_warn={n_warn}, nonconv={n_nc}"
        print(line, flush=True)
        summary_lines.append(f"- {line}\n")

    if "cfd" in modes:
        tmp = os.path.join(args.out_dir, "tmp_cfd")
        os.makedirs(tmp, exist_ok=True)
        cfd_out = []
        cfd_to = 0 if args.timeout <= 0 else max(args.timeout, 30)
        for d in cfd:
            rb = run_cli(args.cli, d["path"], 0, cfd_to, False, None)
            entry = {"idx": d["idx"], "id": d["id"], "base": rb["status"], "elapsed": rb["elapsed"], "perts": []}
            if rb["status"] == "ok" and rb["elapsed"] <= 15.0:
                with open(d["path"]) as f: dj = json.load(f)
                for tag, fn in [
                    ("auto_adaptive", lambda p: p["study"].setdefault("substeps", {}).__setitem__("mode", "AutoAdaptive") or True),
                    ("dt_2x", lambda p: p["study"].__setitem__("dt", p["study"]["dt"] * 2.0) or True),
                ]:
                    p2 = copy.deepcopy(dj)
                    fn(p2)
                    mp = os.path.join(tmp, f"cfd_{d['idx']:04d}_{tag}.omp.json")
                    with open(mp, "w") as f: json.dump(p2, f)
                    rp = run_cli(args.cli, mp, 0, cfd_to, True, None)
                    try: os.remove(mp)
                    except OSError: pass
                    entry["perts"].append({"tag": tag, "status": rp["status"], "audit": rp.get("audit")})
            cfd_out.append(entry)
        with open(os.path.join(args.out_dir, "cfd_results.json"), "w") as f:
            json.dump(cfd_out, f, indent=2)
        line = f"CFD sweep ({len(cfd_out)} demos) completed"
        print(line, flush=True)
        summary_lines.append(f"- {line}\n")

    report_md = os.path.join(args.out_dir, "SUMMARY.md")
    with open(report_md, "w") as f:
        f.writelines(summary_lines)
    print(f"Summary written to {report_md}", flush=True)


if __name__ == "__main__":
    main()
