//! MCP tools for Fast-Loop PCB Layout & 2.5D/3D Chiplet Packaging physics evaluation:
//! `import_pcb`, `review_pcb`, `evaluate_pcb`, `pcb_kpis`, `explain_kpi`, `optimize_pcb`,
//! and `export_pcb_changes`.
//!
//! Boards imported via `import_pcb` (KiCad 7–9 `.kicad_pcb`, open XML IPC-2581, or built-in
//! synthetic reference boards) are stored in an in-memory session with an incremental
//! [`crate::pcb::PcbCache`] so repeated L0/L1 evaluations reuse unchanged geometry hashes.

use super::tools::{Access, Ctx, Effect, ToolEntry, arg, b_arg, f_arg, s_arg, u_arg};
use crate::pcb::board::BoardModel;
use crate::pcb::intent::{BoardType, DesignIntent};
use crate::pcb::ipc2581::read_ipc2581_file;
use crate::pcb::kicad::{PartChange, export_kicad_changes, parse_kicad_pcb, read_kicad_pcb_file};
use crate::pcb::optimize::{
    TraceFabSpec, build_pdn_problem_from_board, optimize_decaps, optimize_key_part_placement, trace_fab_yield_mc,
};
use crate::pcb::review::build_review_report;
use crate::pcb::{EvalOptions, EvalReport, Fidelity, PcbCache, evaluate_pcb, explain_kpi};
use serde_json::{Value as Json, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct PcbSession {
    board: Option<BoardModel>,
    source_path: Option<PathBuf>,
    source_kicad_text: Option<String>,
    intent: DesignIntent,
    cache: PcbCache,
    last_eval: Option<EvalReport>,
}

/// The PCB board of the session behind `acc` (each model session has its own).
fn pcb_state(acc: &dyn Access) -> Arc<Mutex<PcbSession>> {
    omp_core::ops::extensions_of(acc).get::<Mutex<PcbSession>>()
}

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::direct_access(
            "import_pcb",
            Files,
            "Import a PCB layout from a KiCad 7-9 (.kicad_pcb) or open XML IPC-2581 (.xml/.cvg) file, inline KiCad text, or built-in synthetic benchmark ('sample_mixed_signal'). Optionally loads a DesignIntent JSON file or initializes a board-type checklist (general | mixed_signal | power | rf | high_speed). Returns stackup, net/footprint/track/via/zone counts, and geometry hash.",
            crate::mcp_tool_args! {
                path: string => "path to a .kicad_pcb or IPC-2581 .xml/.cvg file (or alias 'sample_mixed_signal' / 'builtin:sample_mixed_signal')",
                kicad_text: string => "inline KiCad 7-9 .kicad_pcb s-expression text (alternative to path)",
                preset: string => "built-in synthetic board preset: 'sample_mixed_signal'",
                board_type: string => "general | mixed_signal | power | rf | high_speed (default mixed_signal)",
                intent_path: string => "optional path to a DesignIntent JSON file",
                intent_json: string => "optional inline DesignIntent JSON string",
            },
            tool_import_pcb,
        ),
        ToolEntry::direct_access(
            "review_pcb",
            ReadOnly,
            "Run a severity-ranked physics review of the loaded PCB layout at fidelity L0 (closed-form rules, <10 ms), L1 (+ 2D cross-section quasi-TEM, plane IR drop, 2.5D thermal), L2 (+ PDN cavity + decap AC impedance), or L3 (+ Ott/Paul relative EMI screening). Lists violations ranked Critical->Info with KPI values, thresholds, coordinates, physics explanations, suggested fixes, unchecked design-intent items, and timing.",
            crate::mcp_tool_args! {
                fidelity: string => "L0 | L1 | L2 | L3 (default L1)",
                nets: array(string) => "optional list of net names to filter",
                rails: array(string) => "optional list of power rail names to filter",
                wall_budget_s: number => "optional wall-time budget [s] (default 30)",
            },
            tool_review_pcb,
        ),
        ToolEntry::direct_access(
            "evaluate_pcb",
            ReadOnly,
            "Evaluate physics KPIs of the loaded PCB layout using the incremental geometry-hash cache. Supports fidelity L0, L1, L2, or L3 and optional net/rail filtering. Returns a structured summary with cache hit/miss counts and solver/wall time.",
            crate::mcp_tool_args! {
                fidelity: string => "L0 | L1 | L2 | L3 (default L1)",
                nets: array(string) => "optional subset of net names",
                rails: array(string) => "optional subset of power rail names",
                clear_cache: boolean => "clear incremental geometry-hash cache before evaluating (default false)",
            },
            tool_evaluate_pcb,
        ),
        ToolEntry::direct_access(
            "pcb_kpis",
            ReadOnly,
            "Return compact JSON of the most recent PCB physics KPIs (fits comfortably within tool output limits). Runs L0 automatically if no evaluation has been run yet.",
            crate::mcp_tool_args! {
                fidelity: string => "optional fidelity to evaluate if no cached report exists: L0 | L1 | L2 | L3 (default L0)",
            },
            tool_pcb_kpis,
        ),
        ToolEntry::edit_args(
            "explain_kpi",
            ReadOnly,
            "Explain the governing physics equations, open literature reference, and layout design levers behind a PCB KPI identifier (e.g. 'return_path_split', 'trace_impedance_err', 'pdn_dc_ir_drop', 'pdn_ac_peak_z', 'board_t_max', 'cte_warpage', 'emi_screening').",
            crate::mcp_tool_args! {
                req kpi_id: string => "PCB KPI or rule identifier",
            },
            tool_explain_kpi,
        ),
        ToolEntry::direct_access(
            "optimize_pcb",
            Runs,
            "Optimize continuous/discrete PCB layout choices without altering routing connectivity: mode 'decap' (exact AC-adjoint continuous relaxation + discrete open-catalog MLCC selection to meet Z_target), 'trace_yield' (Monte Carlo fabrication tolerance UQ & impedance C_pk), or 'placement' (staged key-part Pareto front over dT_max, hot-loop L, analog-digital coupling, HPWL, and pin-escape).",
            crate::mcp_tool_args! {
                mode: string => "decap | trace_yield | placement (default decap)",
                max_evals: integer => "evaluation budget (default 40)",
                wall_budget_s: number => "wall-time budget [s] (default 15)",
                z_target_ohm: number => "decap mode: PDN target impedance Z_target [Ohm]",
                target_z_ohm: number => "trace_yield mode: target trace impedance [Ohm] (default 50)",
                tol_pct: number => "trace_yield mode: impedance tolerance [%] (default 10)",
                seed: integer => "deterministic RNG seed (default 42)",
                apply: boolean => "apply best decap values or top Pareto placement to the in-memory board (default false)",
            },
            tool_optimize_pcb,
        ),
        ToolEntry::direct_access(
            "export_pcb_changes",
            Files,
            "Export targeted PCB part moves, rotations, and component value changes (never full re-routing) as a reviewable unified diff and optional updated .kicad_pcb file.",
            crate::mcp_tool_args! {
                req changes: array(object) => "list of part changes: [{refdes, new_pos_mm?: [x, y], new_rot_deg?: deg, new_value?: str, reason?: str}]",
                out_path: string => "optional file path to write the updated .kicad_pcb text (omit for dry-run diff only)",
            },
            tool_export_pcb_changes,
        ),
        ToolEntry::edit_ctx(
            "pcb_to_thermal_model",
            Edits,
            "Bridge the loaded PCB layout (and latest Joule/thermal evaluation in PcbSession) into lumped thermal network components (th_mass, th_heat_source, th_conduction, th_convection) added to the open model.",
            crate::mcp_tool_args! {
                ambient_c: number => "ambient air temperature [°C] (default 25.0)",
                h_conv: number => "effective board convection coefficient [W/(m²·K)] (default 12.0)",
                min_power_w: number => "only create individual thermal nodes for footprints with power_w >= min_power_w [W] (default 0.05)",
                include_joule_loss: boolean => "include latest L1 PDN DC Joule loss [W] as board heating source (default true)",
                power_w_by_refdes: object => "optional map of component refdes to power dissipation [W], e.g. {\"Q1\": 2.5, \"U1\": 1.2} (overrides footprint power_w when present)",
            },
            tool_pcb_to_thermal_model,
        ),
    ]
}

/// Standalone dispatch usable from direct integration tests: every call works on one process-wide session, so
/// `import_pcb` then `evaluate_pcb` see the same board.
pub fn call_standalone(name: &str, a: &Json) -> Option<Result<String, String>> {
    static STANDALONE: std::sync::OnceLock<super::tools::Local> = std::sync::OnceLock::new();
    let acc = STANDALONE.get_or_init(super::tools::Local::new);
    Some(match name {
        "import_pcb" => tool_import_pcb(acc, a),
        "review_pcb" => tool_review_pcb(acc, a),
        "evaluate_pcb" => tool_evaluate_pcb(acc, a),
        "pcb_kpis" => tool_pcb_kpis(acc, a),
        "explain_kpi" => tool_explain_kpi(a),
        "optimize_pcb" => tool_optimize_pcb(acc, a),
        "export_pcb_changes" => tool_export_pcb_changes(acc, a),
        _ => return None,
    })
}

fn tool_import_pcb(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let mut source_path: Option<PathBuf> = None;
    let mut source_kicad_text: Option<String> = None;

    let board = if let Some(path_str) = s_arg(a, "path") {
        let p = Path::new(path_str);
        let key = path_str.trim().to_ascii_lowercase();
        let is_builtin_alias = key == "builtin:sample_mixed_signal"
            || (key == "sample_mixed_signal" && !p.is_file());
        if is_builtin_alias {
            BoardModel::sample_4layer_mixed_signal()
        } else {
            source_path = Some(p.to_path_buf());
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let missing_hint = if !p.exists() {
                " (for the built-in synthetic board, pass preset: \"sample_mixed_signal\")"
            } else {
                ""
            };
            if ext == "xml" || ext == "cvg" {
                read_ipc2581_file(p).map_err(|e| format!("{e}{missing_hint}"))?
            } else {
                let text = std::fs::read_to_string(p)
                    .map_err(|e| format!("failed to read '{}': {e}{missing_hint}", p.display()))?;
                source_kicad_text = Some(text);
                read_kicad_pcb_file(p)?
            }
        }
    } else if let Some(kt) = s_arg(a, "kicad_text") {
        source_kicad_text = Some(kt.to_string());
        parse_kicad_pcb(kt)?
    } else if let Some(preset) = s_arg(a, "preset") {
        match preset.trim().to_ascii_lowercase().as_str() {
            "sample_mixed_signal" | "mixed_signal" | "default" => BoardModel::sample_4layer_mixed_signal(),
            other => return Err(format!("unknown PCB preset '{other}' (expected 'sample_mixed_signal')")),
        }
    } else {
        return Err("provide 'path', 'kicad_text', or 'preset'".into());
    };

    let board_type = s_arg(a, "board_type").map(BoardType::parse).unwrap_or(BoardType::MixedSignal);
    let intent = if let Some(ip) = s_arg(a, "intent_path") {
        let txt = std::fs::read_to_string(ip).map_err(|e| format!("failed to read DesignIntent '{ip}': {e}"))?;
        DesignIntent::from_json(&txt)?
    } else if let Some(ij) = s_arg(a, "intent_json") {
        DesignIntent::from_json(ij)?
    } else {
        DesignIntent::from_board_defaults(&board, board_type)
    };

    let summary = json!({
        "board_name": board.name,
        "format": board.source_format,
        "version": board.source_version,
        "board_hash": board.board_hash(),
        "size_mm": [board.bbox_mm().width(), board.bbox_mm().height()],
        "thickness_mm": board.stackup.total_thickness_mm(),
        "copper_layers": board.stackup.copper_layers().len(),
        "nets": board.nets.len(),
        "footprints": board.footprints.len(),
        "tracks": board.tracks.len(),
        "arcs": board.arcs.len(),
        "vias": board.vias.len(),
        "zones": board.zones.len(),
        "unchecked_intent_count": intent.unchecked_items().len()
    });

    let st = pcb_state(acc);
    let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
    g.board = Some(board);
    g.source_path = source_path;
    g.source_kicad_text = source_kicad_text;
    g.intent = intent;
    g.cache.clear();
    g.last_eval = None;

    serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())
}

fn parse_eval_opts(a: &Json, default_fidelity: Fidelity) -> Result<EvalOptions, String> {
    let fidelity = match s_arg(a, "fidelity") {
        Some(f) => Fidelity::parse(f)?,
        None => default_fidelity,
    };
    let str_vec = |k: &str| -> Vec<String> {
        arg(a, k)
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    };
    let wall_budget_s = f_arg(a, "wall_budget_s")?.unwrap_or(30.0);
    Ok(EvalOptions { fidelity, nets: str_vec("nets"), rails: str_vec("rails"), wall_budget_s })
}

fn tool_review_pcb(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let opts = parse_eval_opts(a, Fidelity::L1)?;
    let st = pcb_state(acc);
    let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
    let board = g.board.clone().ok_or_else(|| "no PCB loaded; call import_pcb first".to_string())?;
    let intent = g.intent.clone();
    let eval = evaluate_pcb(&board, &intent, &opts, &mut g.cache)?;
    let rev = build_review_report(&eval, &intent);
    g.last_eval = Some(eval);
    Ok(rev.to_markdown())
}

fn tool_evaluate_pcb(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let opts = parse_eval_opts(a, Fidelity::L1)?;
    let clear = b_arg(a, "clear_cache")?.unwrap_or(false);
    let st = pcb_state(acc);
    let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
    if clear {
        g.cache.clear();
    }
    let board = g.board.clone().ok_or_else(|| "no PCB loaded; call import_pcb first".to_string())?;
    let intent = g.intent.clone();
    let eval = evaluate_pcb(&board, &intent, &opts, &mut g.cache)?;
    let compact = compact_kpi_json(&eval);
    g.last_eval = Some(eval);
    serde_json::to_string_pretty(&compact).map_err(|e| e.to_string())
}

fn tool_pcb_kpis(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let st = pcb_state(acc);
    let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
    let compact = if let Some(eval) = g.last_eval.as_ref() {
        compact_kpi_json(eval)
    } else {
        let board = g.board.clone().ok_or_else(|| "no PCB loaded; call import_pcb first".to_string())?;
        let intent = g.intent.clone();
        let opts = parse_eval_opts(a, Fidelity::L0)?;
        let eval = evaluate_pcb(&board, &intent, &opts, &mut g.cache)?;
        let compact = compact_kpi_json(&eval);
        g.last_eval = Some(eval);
        compact
    };
    serde_json::to_string_pretty(&compact).map_err(|e| e.to_string())
}

fn tool_explain_kpi(a: &Json) -> Result<String, String> {
    let id = s_arg(a, "kpi_id").ok_or("'kpi_id' is required")?;
    Ok(explain_kpi(id))
}

fn tool_optimize_pcb(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let mode = s_arg(a, "mode").unwrap_or("decap").to_ascii_lowercase();
    let max_evals = u_arg(a, "max_evals")?.unwrap_or(40).clamp(5, 500);
    let wall_budget_s = f_arg(a, "wall_budget_s")?.unwrap_or(15.0).max(0.5);
    let seed = u_arg(a, "seed")?.unwrap_or(42) as u64;
    let apply = b_arg(a, "apply")?.unwrap_or(false);

    let st = pcb_state(acc);
    let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
    let board = g.board.clone().ok_or_else(|| "no PCB loaded; call import_pcb first".to_string())?;

    match mode.as_str() {
        "decap" => {
            let z_target = f_arg(a, "z_target_ohm")?.unwrap_or(0.15);
            let prob = build_pdn_problem_from_board(&board, z_target);
            let freqs: Vec<f64> = (0..25).map(|i| 1.0e5 * 10.0_f64.powf(3.0 * (i as f64) / 24.0)).collect();
            let res = optimize_decaps(&prob, &freqs, max_evals.min(30), wall_budget_s)?;
            if apply && let Some(b_mut) = g.board.as_mut() {
                let mut applied_any = false;
                for (d, lbl) in res.selected_decaps.iter().zip(&res.selected_part_labels) {
                    if lbl.ends_with("_base") {
                        continue;
                    }
                    if let Some(fp) = b_mut.footprints.iter_mut().find(|f| f.refdes == d.name) {
                        fp.value = lbl.clone();
                        applied_any = true;
                    }
                }
                if !applied_any
                    && let Some(fp) = b_mut.footprints.iter_mut().find(|f| f.refdes.starts_with('C'))
                    && let Some(lbl) = res.selected_part_labels.last()
                    && !lbl.ends_with("_base")
                {
                    fp.value = lbl.clone();
                }
                g.last_eval = None;
            }
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
        }
        "trace_yield" => {
            let (_, h_mm, er, _) =
                board.stackup.adjacent_reference_plane("F.Cu").unwrap_or(("In1.Cu".into(), 0.2, 4.2, 0.02));
            let w_mm = board.tracks.first().map(|t| t.width_mm).unwrap_or(0.35);
            let spec = TraceFabSpec {
                width_mm: w_mm,
                gap_mm: None,
                height_mm: h_mm,
                thickness_mm: 0.035,
                eps_r: er,
                target_z_ohm: f_arg(a, "target_z_ohm")?.unwrap_or(50.0),
                tol_pct: f_arg(a, "tol_pct")?.unwrap_or(10.0),
                sigma_w_mm: 0.010,
                sigma_h_mm: 0.05 * h_mm,
                sigma_t_mm: 0.002,
                sigma_er: 0.15,
            };
            let res = trace_fab_yield_mc(&spec, max_evals.max(200), seed);
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
        }
        "placement" => {
            let res = optimize_key_part_placement(&board, max_evals, seed, wall_budget_s);
            if apply
                && let Some(best) = res.pareto_front.first()
                && let Some(b_mut) = g.board.as_mut()
            {
                for (refdes, pos) in &best.positions_mm {
                    if let Some(fp) = b_mut.footprints.iter_mut().find(|f| &f.refdes == refdes) {
                        let dx = pos[0] - fp.pos_mm[0];
                        let dy = pos[1] - fp.pos_mm[1];
                        fp.pos_mm = *pos;
                        for pad in &mut fp.pads {
                            pad.pos_mm[0] += dx;
                            pad.pos_mm[1] += dy;
                        }
                    }
                }
                g.last_eval = None;
            }
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown optimize_pcb mode '{other}' (expected decap | trace_yield | placement)")),
    }
}

fn tool_export_pcb_changes(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let raw_changes = arg(a, "changes").ok_or("'changes' array is required")?;
    let changes: Vec<PartChange> =
        serde_json::from_value(raw_changes.clone()).map_err(|e| format!("invalid 'changes' list: {e}"))?;
    let out_path = s_arg(a, "out_path");

    let st = pcb_state(acc);
    let g = st.lock().unwrap_or_else(|e| e.into_inner());
    let src = g
        .source_kicad_text
        .as_deref()
        .ok_or_else(|| "no KiCad .kicad_pcb source loaded; import a .kicad_pcb file or kicad_text first".to_string())?;
    let res = export_kicad_changes(src, &changes);
    if let Some(op) = out_path {
        std::fs::write(op, &res.updated_text).map_err(|e| format!("failed to write '{op}': {e}"))?;
    }
    let out = json!({
        "applied_refdes": res.applied_refdes,
        "missing_refdes": res.missing_refdes,
        "written_path": out_path,
        "unified_diff": res.unified_diff,
        "note": "Only footprint moves, rotations, and component value changes were emitted; existing routing was preserved."
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn compact_kpi_json(eval: &EvalReport) -> Json {
    json!({
        "board_name": eval.board_name,
        "board_hash": &eval.board_hash[..12.min(eval.board_hash.len())],
        "fidelity": format!("{:?}", eval.fidelity),
        "timing_ms": {
            "wall": (eval.wall_time_ms * 100.0).round() / 100.0,
            "solver": (eval.solver_time_ms * 100.0).round() / 100.0,
            "cache_hits": eval.cache_hits,
            "cache_misses": eval.cache_misses
        },
        "l0": {
            "signal_layers_without_ref_plane": eval.l0.signal_layers_without_ref_plane.len(),
            "plane_split_crossings": eval.l0.plane_split_crossings,
            "missing_stitching_vias": eval.l0.missing_stitching_vias,
            "max_impedance_error_pct": eval.l0.max_impedance_error_pct,
            "max_trace_dt_k": eval.l0.max_trace_dt_k,
            "worst_crosstalk_db": eval.l0.worst_crosstalk_db,
            "hot_loop_inductance_nh": eval.l0.hot_loop_inductance_nh,
            "worst_decap_mount_nh": eval.l0.worst_decap_mount_nh,
            "failed_checks": eval.l0.checks.iter().filter(|c| !c.passed).count()
        },
        "l1_xsec": eval.l1_xsec.as_ref().map(|x| json!({
            "z0_ohm": x.z0_ohm,
            "eps_eff": x.eps_eff,
            "c_pf_per_m": x.c_mat[0] * 1e12,
            "l_nh_per_m": x.l_mat[0] * 1e9
        })),
        "l1_pdn_dc": eval.l1_pdn_dc.as_ref().map(|p| json!({
            "worst_ir_drop_mv": p.worst_ir_drop_mv,
            "max_j_a_mm2": p.max_current_density_a_mm2,
            "total_joule_w": p.total_joule_w,
            "hotspot_mm": p.hotspot_mm
        })),
        "l1_thermal": eval.l1_thermal.as_ref().map(|t| json!({
            "t_max_c": t.t_max_c,
            "t_mean_top_c": t.t_mean_top_c,
            "hotspot_mm": t.hotspot_mm,
            "p_in_w": t.total_power_in_w,
            "p_out_w": t.total_power_out_w
        })),
        "l2_pdn_ac": eval.l2_pdn_ac.as_ref().map(|a| json!({
            "peak_z_ohm": a.peak_z_ohm,
            "peak_freq_mhz": a.peak_freq_hz * 1e-6,
            "z_target_ohm": a.z_target_ohm,
            "meets_target": a.meets_target
        })),
        "l3_emi": eval.l3_emi.as_ref().map(|e| json!({
            "freq_mhz": e.freq_hz * 1e-6,
            "e_dm_dbuv_m": e.e_dm_dbuv_m,
            "e_cm_dbuv_m": e.e_cm_dbuv_m,
            "e_total_dbuv_m": e.e_total_dbuv_m,
            "relative_only": true
        })),
        "validity_warnings": eval.validity_warnings
    })
}

fn tool_pcb_to_thermal_model(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let amb_c = f_arg(a, "ambient_c")?.unwrap_or(25.0);
    let amb_k = amb_c + 273.15;
    let h_conv = f_arg(a, "h_conv")?.unwrap_or(12.0).max(0.1);
    let min_power_w = f_arg(a, "min_power_w")?.unwrap_or(0.05).max(0.0);
    let include_joule = b_arg(a, "include_joule_loss")?.unwrap_or(true);
    let mut power_overrides: HashMap<String, f64> = HashMap::new();
    let mut power_override_keys: Vec<String> = Vec::new();
    if let Some(raw) = arg(a, "power_w_by_refdes") {
        let obj = raw
            .as_object()
            .ok_or_else(|| "'power_w_by_refdes' must be a JSON object mapping refdes to power [W]".to_string())?;
        for (k, v) in obj {
            let pw = v
                .as_f64()
                .ok_or_else(|| format!("'power_w_by_refdes.{k}' must be a number [W]"))?;
            if !pw.is_finite() || pw < 0.0 {
                return Err(format!("'power_w_by_refdes.{k}' must be finite and >= 0 W (got {pw})"));
            }
            let key = k.trim().to_ascii_uppercase();
            if !key.is_empty() {
                power_overrides.insert(key, pw);
                power_override_keys.push(k.clone());
            }
        }
    }

    let (board, joule_w) = {
        let st = omp_core::ops::Extensions::get::<Mutex<PcbSession>>(&c.extensions());
        let s = st.lock().map_err(|_| "PCB session lock poisoned".to_string())?;
        let b = s.board.clone().ok_or("no PCB loaded; call import_pcb first")?;
        let jw = s.last_eval.as_ref().and_then(|e| e.l1_pdn_dc.as_ref()).map(|p| p.total_joule_w).unwrap_or(0.0);
        (b, jw)
    };

    let bb = board.bbox_mm();
    let area_m2 = (bb.width() * bb.height() * 1e-6).max(1e-6);
    let t_board_m = (board.stackup.total_thickness_mm() * 1e-3).max(1e-4);
    let mut k_weighted = 0.0;
    let mut t_sum = 0.0;
    for l in &board.stackup.layers {
        let th = l.thickness_mm.max(0.0);
        k_weighted += l.k_th_w_mk * th;
        t_sum += th;
    }
    let k_eff_z = if t_sum > 0.0 {
        let inv_sum: f64 = board
            .stackup
            .layers
            .iter()
            .filter(|l| l.thickness_mm > 0.0 && l.k_th_w_mk > 0.0)
            .map(|l| l.thickness_mm / l.k_th_w_mk)
            .sum();
        if inv_sum > 0.0 { t_sum / inv_sum } else { 0.35 }
    } else {
        0.35
    };
    let _k_eff_xy = if t_sum > 0.0 { k_weighted / t_sum } else { 20.0 };

    // Approximate board lumped thermal capacitance (FR4 ~ 1850 kg/m³ * 1100 J/(kg·K))
    let c_board = (area_m2 * t_board_m * 1850.0 * 1100.0).max(0.5);
    let p = &mut *c.project;
    let board_id = p.add("th_mass", [0.0, 0.0]);
    let board_name = p.unique_component_name(Some(board_id), &format!("PCB_{}", board.name.replace(' ', "_")));
    if let Some(comp) = p.comp_mut(board_id) {
        comp.name = board_name;
        comp.params.insert("mode".into(), crate::model::Value::Choice("Heat capacity".into()));
        comp.params.insert("c".into(), crate::model::Value::Num(c_board));
        comp.params.insert("T0".into(), crate::model::Value::Num(amb_k));
    }

    let conv_id = p.add("th_convection", [180.0, 0.0]);
    let conv_name = p.unique_component_name(Some(conv_id), "PCB_Convection");
    if let Some(comp) = p.comp_mut(conv_id) {
        comp.name = conv_name;
        comp.params.insert("h".into(), crate::model::Value::Num(h_conv));
        comp.params.insert("area".into(), crate::model::Value::Num(2.0 * area_m2));
        comp.params.insert("Tf".into(), crate::model::Value::Func(crate::model::FnSpec::Const { v: amb_k }));
    }
    p.connect((conv_id, "surface"), (board_id, "node"));

    let mut created_parts = 0usize;
    let mut total_part_w = 0.0;
    let mut overrides_applied = 0usize;
    let mut matched_override_keys: HashSet<String> = HashSet::new();
    let mut y = -160.0_f32;
    for fp in &board.footprints {
        let fp_key = fp.refdes.trim().to_ascii_uppercase();
        let power_w = if let Some(&ov) = power_overrides.get(&fp_key) {
            overrides_applied += 1;
            matched_override_keys.insert(fp_key);
            ov
        } else {
            fp.power_w
        };
        if power_w < min_power_w {
            continue;
        }
        let fp_area = (fp.size_mm[0].max(1.0) * fp.size_mm[1].max(1.0) * 1e-6).max(1e-7);
        let r_th = (t_board_m / (k_eff_z.max(0.05) * fp_area)).clamp(0.05, 500.0);
        let c_part = (fp_area * 1e-3 * 2500.0 * 700.0).max(0.05);

        let m_id = p.add("th_mass", [-220.0, y]);
        let q_id = p.add("th_heat_source", [-390.0, y]);
        let r_id = p.add("th_conduction", [-110.0, y]);
        let m_name = p.unique_component_name(Some(m_id), &format!("PCB_{}", fp.refdes));
        if let Some(comp) = p.comp_mut(m_id) {
            comp.name = m_name;
            comp.params.insert("mode".into(), crate::model::Value::Choice("Heat capacity".into()));
            comp.params.insert("c".into(), crate::model::Value::Num(c_part));
            comp.params.insert("T0".into(), crate::model::Value::Num(amb_k));
        }
        let q_name = p.unique_component_name(Some(q_id), &format!("Q_{}", fp.refdes));
        if let Some(comp) = p.comp_mut(q_id) {
            comp.name = q_name;
            comp.params.insert("P".into(), crate::model::Value::Func(crate::model::FnSpec::Const { v: power_w }));
        }
        let r_name = p.unique_component_name(Some(r_id), &format!("Rth_{}", fp.refdes));
        if let Some(comp) = p.comp_mut(r_id) {
            comp.name = r_name;
            comp.params.insert("mode".into(), crate::model::Value::Choice("Thermal resistance".into()));
            comp.params.insert("r".into(), crate::model::Value::Num(r_th));
        }
        p.connect((q_id, "node"), (m_id, "node"));
        p.connect((m_id, "node"), (r_id, "a"));
        p.connect((r_id, "b"), (board_id, "node"));
        y -= 110.0;
        created_parts += 1;
        total_part_w += power_w;
    }

    let unmatched_power_refdes: Vec<String> = power_override_keys
        .into_iter()
        .filter(|k| !matched_override_keys.contains(&k.trim().to_ascii_uppercase()))
        .collect();

    let joule_added = if include_joule && joule_w > 0.0 {
        let j_id = p.add("th_heat_source", [0.0, 140.0]);
        let j_name = p.unique_component_name(Some(j_id), "PCB_JouleLoss");
        if let Some(comp) = p.comp_mut(j_id) {
            comp.name = j_name;
            comp.params.insert("P".into(), crate::model::Value::Func(crate::model::FnSpec::Const { v: joule_w }));
        }
        p.connect((j_id, "node"), (board_id, "node"));
        joule_w
    } else {
        0.0
    };
    c.touched = true;

    let out = json!({
        "board_name": board.name,
        "board_area_m2": area_m2,
        "board_thickness_mm": board.stackup.total_thickness_mm(),
        "k_eff_z_w_mk": k_eff_z,
        "board_capacitance_j_k": c_board,
        "h_conv_w_m2k": h_conv,
        "ambient_c": amb_c,
        "footprint_nodes_created": created_parts,
        "footprint_power_w": total_part_w,
        "power_overrides_applied": overrides_applied,
        "unmatched_power_refdes": unmatched_power_refdes,
        "pdn_joule_loss_w": joule_added,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}
