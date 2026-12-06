#!/usr/bin/env python3
"""Convert a locally exported transistordatabase JSON file into OpenMultiPhysics's open
MIT-licensed DeviceJson schema (omp-device/v1).

This is an unbundled standalone developer CLI tool using only the Python standard library.
It does not import transistordatabase or include any GPL code; users supply their own
locally exported JSON file.

Usage:
    python3 scripts/import_tdb.py input_tdb.json -o device_omp.json
    python3 scripts/import_tdb.py input_tdb.json --kind mosfet --t-ref 25
"""

import argparse
import json
import math
import os
import sys
from typing import Any


def _as_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _first_float(mapping: dict[str, Any], keys: tuple[str, ...], default: float | None = None) -> float | None:
    for k in keys:
        if k in mapping:
            v = _as_float(mapping[k])
            if v is not None:
                return v
    return default


def _extract_xy_pairs(entry: dict[str, Any], x_keys: tuple[str, ...], y_keys: tuple[str, ...], graph_keys: tuple[str, ...]) -> list[list[float]]:
    """Extract [[x, y], ...] points from either separate vectors or a 2-row / N-row graph array."""
    for gk in graph_keys:
        g = entry.get(gk)
        if isinstance(g, list) and g:
            # Shape [[x0, x1, ...], [y0, y1, ...]]
            if len(g) == 2 and isinstance(g[0], list) and isinstance(g[1], list) and len(g[0]) == len(g[1]):
                if len(g[0]) != 2 or any(isinstance(v, (int, float)) for v in g[0]):
                    pts = []
                    for x, y in zip(g[0], g[1]):
                        fx, fy = _as_float(x), _as_float(y)
                        if fx is not None and fy is not None:
                            pts.append([fx, fy])
                    if pts:
                        return pts
            # Shape [[x0, y0], [x1, y1], ...]
            if all(isinstance(row, list) and len(row) >= 2 for row in g):
                pts = []
                for row in g:
                    fx, fy = _as_float(row[0]), _as_float(row[1])
                    if fx is not None and fy is not None:
                        pts.append([fx, fy])
                if pts:
                    return pts

    xs = None
    ys = None
    for xk in x_keys:
        if isinstance(entry.get(xk), list):
            xs = entry[xk]
            break
    for yk in y_keys:
        if isinstance(entry.get(yk), list):
            ys = entry[yk]
            break
    if xs is not None and ys is not None:
        pts = []
        for x, y in zip(xs, ys):
            fx, fy = _as_float(x), _as_float(y)
            if fx is not None and fy is not None:
                pts.append([fx, fy])
        return pts
    return []


def _normalize_conduction_entries(raw: Any, t_ref: float) -> tuple[list[list[float]] | None, dict[str, Any] | None]:
    """Return (cold_points_i_v, hot_curve_dict) from a list or dict of conduction curves."""
    if not raw:
        return None, None
    entries = raw if isinstance(raw, list) else [raw] if isinstance(raw, dict) else []
    curves: list[tuple[float, list[list[float]]]] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        tj = _first_float(e, ("t_j", "tj", "T_j"), t_ref) or t_ref
        # First try graph_v_i / v_channel, i_channel -> swap to [i, v]
        pts_vi = _extract_xy_pairs(
            e,
            ("v_channel", "v_ds", "v_ce", "v_f", "v"),
            ("i_channel", "i_d", "i_c", "i_f", "i"),
            ("graph_v_i", "graph_v_ids", "graph_v_ice"),
        )
        if pts_vi:
            pts_iv = [[i_val, v_val] for v_val, i_val in pts_vi if i_val > 0.0 and v_val >= 0.0]
        else:
            pts_iv = _extract_xy_pairs(
                e,
                ("i_channel", "i_d", "i_c", "i_f", "i"),
                ("v_channel", "v_ds", "v_ce", "v_f", "v"),
                ("graph_i_v",),
            )
            pts_iv = [[i_val, v_val] for i_val, v_val in pts_iv if i_val > 0.0 and v_val >= 0.0]
        if pts_iv:
            curves.append((tj, pts_iv))

    if not curves:
        return None, None
    curves.sort(key=lambda c: abs(c[0] - t_ref))
    cold_tj, cold_pts = curves[0]
    hot_candidates = [c for c in curves if c[0] >= cold_tj + 10.0]
    hot_dict = None
    if hot_candidates:
        hot_tj, hot_pts = max(hot_candidates, key=lambda c: c[0])
        hot_dict = {"t_j": hot_tj, "points": hot_pts}
    return cold_pts, hot_dict


def _extract_switching_points(raw: Any, t_ref: float, v_default: float) -> list[dict[str, float]]:
    if not raw:
        return []
    entries = raw if isinstance(raw, list) else [raw] if isinstance(raw, dict) else []
    out: list[dict[str, float]] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        tj = _first_float(e, ("t_j", "tj", "T_j"), t_ref) or t_ref
        v_sup = _first_float(e, ("v_supply", "v_dc", "v_ref", "v"), v_default) or v_default
        pts = _extract_xy_pairs(
            e,
            ("i_x", "i_channel", "i_sw", "i"),
            ("e_y", "e_on", "e_off", "e_rr", "e"),
            ("graph_i_e", "graph_i_eon", "graph_i_eoff", "graph_i_err"),
        )
        for i_val, e_val in pts:
            if i_val > 0.0 and e_val >= 0.0:
                out.append({"i": i_val, "v": v_sup, "e": e_val, "tj": tj})
        if not pts:
            i_s = _first_float(e, ("i", "i_ref", "i_x"))
            e_s = _first_float(e, ("e", "e_on", "e_off", "e_rr", "e_y"))
            if i_s is not None and e_s is not None and i_s > 0.0 and e_s >= 0.0:
                out.append({"i": i_s, "v": v_sup, "e": e_s, "tj": tj})
    return out


def _extract_thermal(block: dict[str, Any]) -> dict[str, Any] | None:
    th = block.get("thermal")
    if not isinstance(th, dict):
        return None
    foster = th.get("foster") if isinstance(th.get("foster"), dict) else th
    r_vec = foster.get("r_th_vector") or foster.get("r_vector") or foster.get("r")
    c_vec = foster.get("c_th_vector") or foster.get("c_vector") or foster.get("c")
    tau_vec = foster.get("tau_th_vector") or foster.get("tau_vector") or foster.get("tau")
    out: dict[str, Any] = {}
    if isinstance(r_vec, list) and r_vec:
        r_clean = [_as_float(v, 0.0) or 0.0 for v in r_vec]
        if isinstance(tau_vec, list) and len(tau_vec) == len(r_clean):
            out["foster_r"] = r_clean
            out["foster_tau"] = [_as_float(v, 1e-3) or 1e-3 for v in tau_vec]
            return out
        if isinstance(c_vec, list) and len(c_vec) == len(r_clean):
            out["foster_r"] = r_clean
            out["foster_c"] = [_as_float(v, 1e-3) or 1e-3 for v in c_vec]
            return out
    r_jc = _first_float(th, ("r_th_jc", "r_jc"))
    if r_jc is None and isinstance(foster, dict):
        r_jc = _first_float(foster, ("r_th_jc", "r_jc"))
    if r_jc is not None:
        out["r_jc"] = r_jc
        return out
    return None


def _infer_kind(tdb: dict[str, Any], override: str | None) -> str:
    if override:
        return override.lower()
    raw_type = str(tdb.get("type") or tdb.get("device_type") or "").strip().lower()
    if "igbt" in raw_type:
        return "igbt"
    if "diode" in raw_type:
        return "diode"
    if "mosfet" in raw_type or "sic" in raw_type or "gan" in raw_type or "fet" in raw_type:
        return "mosfet"
    if isinstance(tdb.get("switch"), dict):
        return "mosfet"
    if isinstance(tdb.get("diode"), dict):
        return "diode"
    raise ValueError(f"cannot infer device kind from 'type={raw_type!r}'; pass --kind mosfet|igbt|diode")


def convert_tdb(
    tdb: dict[str, Any],
    *,
    kind_override: str | None = None,
    name_override: str | None = None,
    t_ref: float = 25.0,
    v_th_override: float | None = None,
) -> dict[str, Any]:
    kind = _infer_kind(tdb, kind_override)
    name = name_override or str(tdb.get("name") or "Imported TDB Device")
    v_max = _first_float(tdb, ("v_abs_max", "v_max", "v_dss", "v_ces", "v_rrm"))
    i_nom = _first_float(tdb, ("i_cont", "i_nom", "i_abs_max", "i_c", "i_d", "i_f"))
    v_default = 0.5 * v_max if v_max and v_max > 0.0 else 400.0

    doc: dict[str, Any] = {
        "schema": "omp-device/v1",
        "name": name,
        "kind": kind,
        "t_ref": t_ref,
    }
    if v_max is not None:
        doc["v_max"] = v_max
    if i_nom is not None:
        doc["i_nom"] = i_nom

    sw_block = tdb.get("switch") if isinstance(tdb.get("switch"), dict) else {}
    di_block = tdb.get("diode") if isinstance(tdb.get("diode"), dict) else {}

    if kind == "diode":
        src = di_block or tdb
        cold, hot = _normalize_conduction_entries(src.get("channel") or src.get("conduction"), t_ref)
        if cold:
            doc["conduction_points"] = cold
        if hot:
            doc["conduction_points_hot"] = hot
        e_rr_pts = _extract_switching_points(src.get("e_rr"), t_ref, v_default)
        if e_rr_pts:
            doc["losses"] = {"e_rr_points": e_rr_pts}
        th = _extract_thermal(src) or _extract_thermal(tdb)
        if th:
            doc["thermal"] = th
        return doc

    # MOSFET or IGBT
    v_th = v_th_override if v_th_override is not None else _first_float(sw_block, ("v_th", "v_gs_th")) or _first_float(tdb, ("v_th", "v_gs_th"))
    if v_th is not None:
        doc["v_th"] = v_th

    cold, hot = _normalize_conduction_entries(sw_block.get("channel") or sw_block.get("conduction"), t_ref)
    if cold:
        doc["conduction_points"] = cold
    if hot:
        doc["conduction_points_hot"] = hot

    if di_block:
        d_cold, d_hot = _normalize_conduction_entries(di_block.get("channel") or di_block.get("conduction"), t_ref)
        d_doc: dict[str, Any] = {"t_ref": t_ref}
        if d_cold:
            d_doc["conduction_points"] = d_cold
        if d_hot:
            d_doc["conduction_points_hot"] = d_hot
        if d_cold or d_hot:
            doc["diode"] = d_doc

    e_on_pts = _extract_switching_points(sw_block.get("e_on"), t_ref, v_default)
    e_off_pts = _extract_switching_points(sw_block.get("e_off"), t_ref, v_default)
    e_rr_pts = _extract_switching_points(di_block.get("e_rr"), t_ref, v_default)
    losses: dict[str, Any] = {"t_ref": t_ref}
    if i_nom is not None:
        losses["i_ref"] = i_nom
    if v_max is not None:
        losses["v_ref"] = 0.5 * v_max
    if e_on_pts:
        losses["e_on_points"] = e_on_pts
    if e_off_pts:
        losses["e_off_points"] = e_off_pts
    if e_rr_pts:
        losses["e_rr_points"] = e_rr_pts
    if e_on_pts or e_off_pts or e_rr_pts:
        doc["losses"] = losses

    th = _extract_thermal(sw_block) or _extract_thermal(tdb)
    if th:
        doc["thermal"] = th

    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a locally exported transistordatabase JSON file to OpenMultiPhysics omp-device/v1 JSON."
    )
    parser.add_argument("input", help="Path to locally exported transistordatabase JSON file")
    parser.add_argument("-o", "--output", help="Output path for OMP DeviceJson (default: stdout)")
    parser.add_argument("--kind", choices=["mosfet", "igbt", "diode"], help="Override inferred device kind")
    parser.add_argument("--name", help="Override device name")
    parser.add_argument("--t-ref", type=float, default=25.0, help="Reference junction temperature in degC (default: 25)")
    parser.add_argument("--v-th", type=float, help="Override gate threshold voltage [V]")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation (default: 2)")
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        if len(raw) != 1:
            print(f"error: expected a single transistor JSON object in {args.input} (got list of {len(raw)})", file=sys.stderr)
            return 1
        raw = raw[0]
    if not isinstance(raw, dict):
        print(f"error: expected a JSON object in {args.input}", file=sys.stderr)
        return 1

    out = convert_tdb(
        raw,
        kind_override=args.kind,
        name_override=args.name,
        t_ref=args.t_ref,
        v_th_override=args.v_th,
    )
    rendered = json.dumps(out, indent=args.indent) + "\n"

    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
