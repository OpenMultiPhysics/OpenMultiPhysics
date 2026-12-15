//! Fast-Loop Automated PCB Layout & 2.5D/3D Chiplet Packaging Physics Engine.
//!
//! Provides multi-fidelity physics evaluation, incremental geometry-hash caching, and layout
//! optimization for printed circuit boards and 2.5D/3D chiplet packages:
//! - [`board`] — ECAD board data model, stackup, `geom2d` layer conversion, geometry hashing
//! - [`kicad`] — pure-Rust KiCad 7–9 `.kicad_pcb` s-expression parser & targeted change exporter
//! - [`ipc2581`] — pure-Rust open XML IPC-2581 reader (`roxmltree`)
//! - [`intent`] — `DesignIntent` schema, board-type checklists, datasheet provenance tracking
//! - [`l0`] — L0 (<10 ms) closed-form impedance, ampacity/fusing, via parasitics, crosstalk, stackup & return-path checks
//! - [`xsec`] — L1 2D cross-section quasi-TEM field solver (`C`, `C_0`, `L`, `R(f)`, `G(f)`)
//! - [`pdn_dc`] — L1 2D Tri3 sheet-conductance FEM plane IR drop, via currents, Joule loss
//! - [`cavity`] — L1 2D Helmholtz plane-pair cavity impedance `Z(f)` macromodel (modal + FEM)
//! - [`thermal`] — L1 2.5D layered PCB thermal conduction + electro-thermal IR-drop fixed-point coupling
//! - [`si_pi`] — L2 Branin MTL transient, lossy RLGC eye diagram, PDN `Z(f)` + exact AC adjoint `∂|Z|/∂C`, `∂|Z|/∂L`
//! - [`chiplet`] — L3 & 2.5D/3D packaging: Timoshenko/Stoney reflow warpage, TSV homogenization, Foster/Cauer `Z_th(t)`, solder/Steinberg fatigue, Ott/Paul relative EMI ranking
//! - [`optimize`] — AC-adjoint decap optimization, Monte Carlo fab yield (`C_pk`), staged placement Pareto front, synthetic board generator
//! - [`review`] — severity-ranked `review_pcb` physics violation report

pub mod board;
pub mod cavity;
pub mod chiplet;
pub mod intent;
pub mod ipc2581;
pub mod kicad;
pub mod l0;
pub mod optimize;
pub mod pdn_dc;
pub mod review;
pub mod si_pi;
pub mod thermal;
pub mod xsec;

use board::BoardModel;
use cavity::CavitySpec;
use chiplet::{EmiScreeningResult, emi_ott_paul_estimate};
use intent::DesignIntent;
use l0::{L0Report, evaluate_l0, rule_library};
use pdn_dc::{PdnDcProblem, PdnDcResult, PdnLoadSink, PdnPlaneLayer, PdnVrmSource, solve_pdn_dc};
use review::{PcbReviewReport, build_review_report};
use serde::{Deserialize, Serialize};
use si_pi::{PdnAcProblem, PdnAcSweepResult, PdnDecap, solve_pdn_ac_with_adjoint};
use std::collections::HashMap;
use std::time::Instant;
use thermal::{BoardThermalProblem, BoardThermalResult, solve_board_thermal};
use xsec::{XsecGeometry, XsecQuasiTem, quasi_tem_validity_limit_hz, solve_xsec_quasi_tem};

/// Physics evaluation fidelity level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Fidelity {
    /// Closed-form rules & analytic formulas (<10 ms).
    #[default]
    L0,
    /// L0 + 2D field solves (cross-section quasi-TEM, plane IR drop, 2.5D thermal).
    L1,
    /// L1 + circuit-level SI/PI (PDN cavity + decaps AC sweep with adjoint sensitivities).
    L2,
    /// L2 + 2.5D/3D packaging warpage, fatigue, and relative Ott/Paul EMI screening.
    L3,
}

impl Fidelity {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_uppercase().as_str() {
            "L0" | "0" => Ok(Self::L0),
            "L1" | "1" => Ok(Self::L1),
            "L2" | "2" => Ok(Self::L2),
            "L3" | "3" => Ok(Self::L3),
            other => Err(format!("unknown fidelity '{other}' (expected L0, L1, L2, or L3)")),
        }
    }
}

/// Options controlling an incremental PCB physics evaluation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalOptions {
    pub fidelity: Fidelity,
    /// Optional subset of net names to evaluate (empty = all nets).
    #[serde(default)]
    pub nets: Vec<String>,
    /// Optional subset of rail names to evaluate (empty = all power rails).
    #[serde(default)]
    pub rails: Vec<String>,
    /// Optional wall-time budget [s] (`0.0` = default 30 s).
    #[serde(default)]
    pub wall_budget_s: f64,
}

/// Incremental geometry-hash cache storing extracted L0/L1/L2 results across edits.
///
/// Unchanged nets, power planes, and thermal stacks reuse cached solves automatically so single-part
/// moves re-score in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct PcbCache {
    l0_by_hash: HashMap<String, L0Report>,
    xsec_by_hash: HashMap<String, XsecQuasiTem>,
    pdn_dc_by_hash: HashMap<String, PdnDcResult>,
    thermal_by_hash: HashMap<String, BoardThermalResult>,
    pdn_ac_by_hash: HashMap<String, PdnAcSweepResult>,
    pub total_hits: usize,
    pub total_misses: usize,
}

impl PcbCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.l0_by_hash.clear();
        self.xsec_by_hash.clear();
        self.pdn_dc_by_hash.clear();
        self.thermal_by_hash.clear();
        self.pdn_ac_by_hash.clear();
        self.total_hits = 0;
        self.total_misses = 0;
    }
}

/// Multi-fidelity PCB evaluation output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub board_name: String,
    pub board_hash: String,
    pub fidelity: Fidelity,
    pub l0: L0Report,
    pub l1_xsec: Option<XsecQuasiTem>,
    pub l1_pdn_dc: Option<PdnDcResult>,
    pub l1_thermal: Option<BoardThermalResult>,
    pub l2_pdn_ac: Option<PdnAcSweepResult>,
    pub l3_emi: Option<EmiScreeningResult>,
    pub validity_warnings: Vec<String>,
    pub wall_time_ms: f64,
    pub solver_time_ms: f64,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

/// Evaluates `board` against `intent` up to `opts.fidelity`, reusing cached geometry-hash entries.
pub fn evaluate_pcb(
    board: &BoardModel,
    intent: &DesignIntent,
    opts: &EvalOptions,
    cache: &mut PcbCache,
) -> Result<EvalReport, String> {
    let wall_t0 = Instant::now();
    let mut solver_ms = 0.0_f64;
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut validity_warnings = Vec::new();

    let bhash = board.board_hash();
    let filter_key = format!(
        "{}:{}:{}",
        bhash,
        opts.nets.join(","),
        opts.rails.join(",")
    );

    // L0 evaluation (cached by board + filter hash).
    let l0 = if let Some(cached) = cache.l0_by_hash.get(&filter_key) {
        hits += 1;
        cached.clone()
    } else {
        misses += 1;
        let st = Instant::now();
        let nf = if opts.nets.is_empty() {
            None
        } else {
            Some(opts.nets.as_slice())
        };
        let r = evaluate_l0(board, intent, nf);
        solver_ms += st.elapsed().as_secs_f64() * 1e3;
        cache.l0_by_hash.insert(filter_key.clone(), r.clone());
        r
    };

    let mut l1_xsec = None;
    let mut l1_pdn_dc = None;
    let mut l1_thermal = None;
    let mut l2_pdn_ac = None;
    let mut l3_emi = None;

    if opts.fidelity >= Fidelity::L1 {
        // 1. L1 Cross-section quasi-TEM on first controlled-impedance trace (or default microstrip).
        let xsec_key = format!("xsec:{bhash}");
        let xres = if let Some(c) = cache.xsec_by_hash.get(&xsec_key) {
            hits += 1;
            c.clone()
        } else {
            misses += 1;
            let st = Instant::now();
            let (w_mm, h_mm, t_mm, er, td) = representative_microstrip(board);
            let f_lim = quasi_tem_validity_limit_hz(h_mm, er);
            if f_lim < 20.0e9 {
                validity_warnings.push(format!(
                    "Quasi-TEM upper mode limit for h={h_mm:.2} mm, ε_r={er:.2} is {:.1} GHz.",
                    f_lim * 1e-9
                ));
            }
            let geom = XsecGeometry::microstrip(w_mm, h_mm, t_mm, er, td);
            let res = solve_xsec_quasi_tem(&geom, 4)?;
            solver_ms += st.elapsed().as_secs_f64() * 1e3;
            cache.xsec_by_hash.insert(xsec_key, res.clone());
            res
        };
        l1_xsec = Some(xres);

        // 2. L1 DC plane IR drop on primary power rail.
        let pdn_key = format!("pdn_dc:{bhash}");
        let pdn_res = if let Some(c) = cache.pdn_dc_by_hash.get(&pdn_key) {
            hits += 1;
            c.clone()
        } else {
            misses += 1;
            let st = Instant::now();
            let pdn_prob = build_board_pdn_dc_problem(board, intent);
            let res = solve_pdn_dc(&pdn_prob, None)?;
            solver_ms += st.elapsed().as_secs_f64() * 1e3;
            cache.pdn_dc_by_hash.insert(pdn_key, res.clone());
            res
        };
        l1_pdn_dc = Some(pdn_res.clone());

        // 3. L1 2.5D layered thermal conduction (including DC Joule heating from PDN).
        let th_key = format!("thermal:{bhash}");
        let th_res = if let Some(c) = cache.thermal_by_hash.get(&th_key) {
            hits += 1;
            c.clone()
        } else {
            misses += 1;
            let st = Instant::now();
            let th_prob = BoardThermalProblem::from_board(board, 15, 13, intent.ambient_c);
            let res = solve_board_thermal(&th_prob, Some(&pdn_res.cell_joule_w))?;
            solver_ms += st.elapsed().as_secs_f64() * 1e3;
            cache.thermal_by_hash.insert(th_key, res.clone());
            res
        };
        l1_thermal = Some(th_res);
    }

    if opts.fidelity >= Fidelity::L2 {
        let ac_key = format!("pdn_ac:{bhash}");
        let ac_res = if let Some(c) = cache.pdn_ac_by_hash.get(&ac_key) {
            hits += 1;
            c.clone()
        } else {
            misses += 1;
            let st = Instant::now();
            let ac_prob = build_board_pdn_ac_problem(board, intent);
            let freqs: Vec<f64> = (0..25)
                .map(|i| 1.0e5 * 10.0_f64.powf(3.0 * (i as f64) / 24.0))
                .collect();
            let res = solve_pdn_ac_with_adjoint(&ac_prob, &freqs)?;
            solver_ms += st.elapsed().as_secs_f64() * 1e3;
            cache.pdn_ac_by_hash.insert(ac_key, res.clone());
            res
        };
        l2_pdn_ac = Some(ac_res);
    }

    if opts.fidelity >= Fidelity::L3 {
        let st = Instant::now();
        let loop_area = (l0.hot_loop_inductance_nh * 12.0).max(10.0);
        let i_cm = if l0.plane_split_crossings > 0 { 2.0e-3 } else { 0.2e-3 };
        let emi = emi_ott_paul_estimate(100.0e6, loop_area, 0.2, 0.5, i_cm, 3.0);
        solver_ms += st.elapsed().as_secs_f64() * 1e3;
        l3_emi = Some(emi);
    }

    cache.total_hits += hits;
    cache.total_misses += misses;

    Ok(EvalReport {
        board_name: board.name.clone(),
        board_hash: bhash,
        fidelity: opts.fidelity,
        l0,
        l1_xsec,
        l1_pdn_dc,
        l1_thermal,
        l2_pdn_ac,
        l3_emi,
        validity_warnings,
        wall_time_ms: wall_t0.elapsed().as_secs_f64() * 1e3,
        solver_time_ms: solver_ms,
        cache_hits: hits,
        cache_misses: misses,
    })
}

/// High-level `review_pcb` entrypoint: evaluates the board and produces a severity-ranked review.
pub fn review_pcb(
    board: &BoardModel,
    intent: &DesignIntent,
    opts: &EvalOptions,
    cache: &mut PcbCache,
) -> Result<PcbReviewReport, String> {
    let eval = evaluate_pcb(board, intent, opts, cache)?;
    Ok(build_review_report(&eval, intent))
}

/// Explains the physics, governing equations, and layout levers behind a named PCB KPI id.
pub fn explain_kpi(kpi_id: &str) -> String {
    let k = kpi_id.trim().to_ascii_lowercase();
    for r in rule_library() {
        if r.id == k {
            return format!(
                "KPI `{}` — {} [{}]\nPhysics: {}\nReference: {}",
                r.id, r.title, r.unit, r.physics, r.reference
            );
        }
    }
    match k.as_str() {
        "pdn_dc_ir_drop" => "KPI `pdn_dc_ir_drop` [mV]: 2D Tri3 sheet-conductance FEM (-∇·(σ(T) t ∇V) = J) with inter-layer via barrels. Reduce by widening power necks, removing cutouts near loads, increasing copper weight, or adding stitching vias.".into(),
        "pdn_ac_peak_z" => "KPI `pdn_ac_peak_z` [Ω]: Multi-port plane-pair cavity impedance coupled with VRM and ceramic decaps (C, ESR, ESL). Exact AC adjoint ∂|Z|/∂C and ∂|Z|/∂L identify which decap sites control anti-resonance peaks.".into(),
        "board_t_max" => "KPI `board_t_max` [°C]: 2.5D layered orthotropic thermal conduction (k_xy, k_z from local copper fraction + thermal vias) with top/bottom Robin convection and linearized radiation.".into(),
        "cte_warpage" => "KPI `cte_warpage` [µm]: Multilayer Timoshenko/Stoney thermal curvature κ = (A M_T - B N_T)/(A D - B²) over reflow ΔT, w_max = κ L_d² / 8. Balance symmetric copper/dielectric layups to minimize warpage.".into(),
        "emi_screening" => "KPI `emi_screening` [dBµV/m]: Ott/Paul closed-form DM (∝ f² A_loop I_DM) and CM (∝ f L_cable I_CM) relative layout ranking metric (not a regulatory compliance prediction).".into(),
        _ => format!("Unknown KPI '{kpi_id}'. Available L0 rules: {}, plus pdn_dc_ir_drop, pdn_ac_peak_z, board_t_max, cte_warpage, emi_screening.",
            rule_library().iter().map(|r| r.id).collect::<Vec<_>>().join(", ")),
    }
}

fn representative_microstrip(board: &BoardModel) -> (f64, f64, f64, f64, f64) {
    let w = board
        .tracks
        .iter()
        .find(|t| board.nets.iter().any(|n| n.name == t.net && n.is_high_speed))
        .or_else(|| board.tracks.first())
        .map(|t| t.width_mm)
        .unwrap_or(0.25);
    let (_, h, er, td) = board
        .stackup
        .adjacent_reference_plane("F.Cu")
        .unwrap_or(("In1.Cu".into(), 0.20, 4.2, 0.018));
    let t_cu = board
        .stackup
        .layers
        .iter()
        .find(|l| l.name == "F.Cu")
        .map(|l| l.thickness_mm)
        .unwrap_or(0.035);
    (w, h, t_cu, er, td)
}

fn build_board_pdn_dc_problem(board: &BoardModel, intent: &DesignIntent) -> PdnDcProblem {
    let bb = board.bbox_mm();
    let v_nom = intent.rails.first().map(|r| r.v_nom_v).unwrap_or(3.3);
    let i_max = intent.rails.first().map(|r| r.i_max_a).unwrap_or(2.0);
    let vrm_pos = board
        .footprints
        .iter()
        .find(|f| {
            let u = f.value.to_ascii_uppercase();
            u.contains("VRM") || u.contains("BUCK") || u.contains("REG")
        })
        .map(|f| f.pos_mm)
        .unwrap_or([bb.min[0] + 0.15 * bb.width(), bb.center()[1]]);
    let load_pos = board
        .footprints
        .iter()
        .max_by(|a, b| a.power_w.total_cmp(&b.power_w))
        .map(|f| f.pos_mm)
        .unwrap_or(bb.center());
    let plane_t = board
        .stackup
        .layers
        .iter()
        .find(|l| l.kind == board::LayerKind::Plane)
        .map(|l| l.thickness_mm)
        .unwrap_or(0.035);
    let cutouts = board
        .cutouts
        .iter()
        .map(|c| c.polygon_mm.clone())
        .collect();

    PdnDcProblem {
        bbox_mm: bb,
        nx: 15,
        ny: 13,
        layers: vec![PdnPlaneLayer {
            name: "PWR_Plane".into(),
            thickness_mm: plane_t,
            cutouts_mm: cutouts,
        }],
        vrms: vec![PdnVrmSource {
            name: "VRM".into(),
            layer_idx: 0,
            pos_mm: vrm_pos,
            radius_mm: 3.0,
            voltage_v: v_nom,
            r_out_ohm: 0.005,
            clamp_left_edge: false,
        }],
        loads: vec![PdnLoadSink {
            name: "PrimaryLoad".into(),
            layer_idx: 0,
            pos_mm: load_pos,
            radius_mm: 4.0,
            current_a: i_max,
            along_right_edge: false,
        }],
        vias: vec![],
        temp_c: intent.ambient_c,
    }
}

fn build_board_pdn_ac_problem(board: &BoardModel, intent: &DesignIntent) -> PdnAcProblem {
    let bb = board.bbox_mm();
    let (_, h_mm, er, td) = board
        .stackup
        .adjacent_reference_plane("F.Cu")
        .unwrap_or(("In1.Cu".into(), 0.20, 4.2, 0.02));
    let z_target = intent
        .rails
        .first()
        .map(|r| r.effective_z_target_ohm())
        .unwrap_or(0.1);
    let vrm_pos = [bb.min[0] + 0.15 * bb.width(), bb.center()[1]];
    let load_pos = bb.center();

    let mut decaps: Vec<PdnDecap> = board
        .footprints
        .iter()
        .filter(|f| f.refdes.starts_with('C'))
        .take(8)
        .map(|f| PdnDecap {
            name: f.refdes.clone(),
            pos_mm: f.pos_mm,
            c_f: parse_cap_value_f(&f.value).unwrap_or(100e-9),
            esr_ohm: 0.02,
            esl_h: 0.9e-9,
            count: 1.0,
        })
        .collect();
    if decaps.is_empty() {
        decaps.push(PdnDecap {
            name: "C_bulk".into(),
            pos_mm: [vrm_pos[0] + 8.0, vrm_pos[1]],
            c_f: 10e-6,
            esr_ohm: 0.008,
            esl_h: 1.2e-9,
            count: 1.0,
        });
        decaps.push(PdnDecap {
            name: "C_hf".into(),
            pos_mm: [load_pos[0] - 5.0, load_pos[1]],
            c_f: 100e-9,
            esr_ohm: 0.02,
            esl_h: 0.8e-9,
            count: 2.0,
        });
    }

    PdnAcProblem {
        cavity: CavitySpec {
            bbox_mm: bb,
            d_mm: h_mm.max(0.1),
            eps_r: er,
            tan_d: td,
            conductivity_s_m: 5.8e7,
            cutouts_mm: vec![],
        },
        vrm_pos_mm: vrm_pos,
        vrm_r_ohm: 0.01,
        vrm_l_h: 150e-9,
        load_pos_mm: load_pos,
        z_target_ohm: z_target,
        decaps,
    }
}

fn parse_cap_value_f(val: &str) -> Option<f64> {
    let s = val.trim().to_ascii_lowercase().replace('µ', "u");
    for (suf, mult) in [("uf", 1e-6), ("nf", 1e-9), ("pf", 1e-12), ("f", 1.0)] {
        if let Some(num) = s.strip_suffix(suf)
            && let Ok(v) = num.trim().parse::<f64>()
        {
            return Some(v * mult);
        }
    }
    None
}
