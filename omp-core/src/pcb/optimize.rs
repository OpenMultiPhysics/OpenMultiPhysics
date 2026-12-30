//! PCB Physics Optimization, Fabrication Yield UQ, Staged Placement, and Synthetic Board Generator (`optimize`).
//!
//! 1. **Decoupling Capacitor Optimization (`optimize_decaps`)**:
//!    - Stage 1 (continuous relaxation): projected gradient descent using exact AC adjoint
//!      sensitivities `∂|Z|/∂C_k` from [`super::si_pi::solve_pdn_ac_with_adjoint`] to minimize the
//!      smooth log-sum-exp excess above `Z_target` plus a small capacitance penalty.
//!    - Stage 2 (discrete selection): snaps continuous capacitances to an open generic E6 MLCC
//!      catalog (0402/0603/0805 generic ESR/ESL) and greedily prunes redundant capacitors while
//!      maintaining `max_f |Z(f)| <= Z_target`.
//! 2. **Stackup / Trace Fabrication-Tolerance Monte Carlo Yield (`trace_fab_yield_mc`)**:
//!    - Deterministic `ChaCha8Rng` Monte Carlo over `(ε_r, h, w, t)` tolerances → mean, std,
//!      pass yield [%], and process capability `C_pk = min((USL - μ)/(3σ), (μ - LSL)/(3σ))`.
//! 3. **Staged Floorplan & Key-Part Placement Pareto Scoring (`optimize_key_part_placement`)**:
//!    - Multi-objective scoring: `(ΔT_max [K], hot_loop_L [nH], analog_digital_coupling, HPWL [mm],
//!      pin_escape_crossings)` with non-dominated Pareto front extraction and staged gate status.
//! 4. **Physics-Labelled Synthetic Board Generator (`generate_synthetic_dataset`)**:
//!    - Generates parameterized boards (microstrip coupons, buck stages, mixed-signal blocks)
//!      labelled with L0/L1 physics KPIs for surrogate training without proprietary boards.

use super::board::{
    BBox2, BoardModel, Footprint, LayerKind, Net, NetClass, Pad, PadShape, Point2, Stackup, StackupLayer, Track, Via,
    ViaKind, Zone,
};
use super::cavity::CavitySpec;
use super::intent::{BoardType, DesignIntent};
use super::l0::{
    diff_microstrip_kirschning_jansen, evaluate_l0, microstrip_hammerstad_jansen, rectangular_loop_inductance_nh,
};
use super::si_pi::{PdnAcProblem, PdnDecap, solve_pdn_ac_with_adjoint};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

// ---------------------------------------------------------------------------
// 1. Decap Optimization (AC-Adjoint Continuous Relaxation + Discrete Selection)
// ---------------------------------------------------------------------------

/// Generic open-catalog MLCC decoupling capacitor entry (neutral engineering specs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenericMlccPart {
    pub label: String,
    pub package: String,
    pub c_f: f64,
    pub esr_ohm: f64,
    pub esl_h: f64,
    pub unit_cost: f64,
}

/// Open generic MLCC catalog (0402 / 0603 / 0805 standard decade values).
pub fn generic_mlcc_catalog() -> Vec<GenericMlccPart> {
    vec![
        GenericMlccPart {
            label: "10nF_0402".into(),
            package: "0402".into(),
            c_f: 10e-9,
            esr_ohm: 0.045,
            esl_h: 0.45e-9,
            unit_cost: 0.01,
        },
        GenericMlccPart {
            label: "47nF_0402".into(),
            package: "0402".into(),
            c_f: 47e-9,
            esr_ohm: 0.030,
            esl_h: 0.48e-9,
            unit_cost: 0.012,
        },
        GenericMlccPart {
            label: "100nF_0402".into(),
            package: "0402".into(),
            c_f: 100e-9,
            esr_ohm: 0.022,
            esl_h: 0.50e-9,
            unit_cost: 0.015,
        },
        GenericMlccPart {
            label: "470nF_0402".into(),
            package: "0402".into(),
            c_f: 470e-9,
            esr_ohm: 0.015,
            esl_h: 0.55e-9,
            unit_cost: 0.025,
        },
        GenericMlccPart {
            label: "1uF_0603".into(),
            package: "0603".into(),
            c_f: 1.0e-6,
            esr_ohm: 0.012,
            esl_h: 0.70e-9,
            unit_cost: 0.03,
        },
        GenericMlccPart {
            label: "4.7uF_0603".into(),
            package: "0603".into(),
            c_f: 4.7e-6,
            esr_ohm: 0.009,
            esl_h: 0.80e-9,
            unit_cost: 0.05,
        },
        GenericMlccPart {
            label: "10uF_0805".into(),
            package: "0805".into(),
            c_f: 10.0e-6,
            esr_ohm: 0.007,
            esl_h: 0.95e-9,
            unit_cost: 0.08,
        },
        GenericMlccPart {
            label: "22uF_0805".into(),
            package: "0805".into(),
            c_f: 22.0e-6,
            esr_ohm: 0.006,
            esl_h: 1.10e-9,
            unit_cost: 0.12,
        },
    ]
}

/// Output of decoupling capacitor selection and placement optimization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecapOptResult {
    pub initial_peak_z_ohm: f64,
    pub optimized_peak_z_ohm: f64,
    pub z_target_ohm: f64,
    pub meets_target: bool,
    pub total_part_count: usize,
    pub total_cost: f64,
    pub selected_decaps: Vec<PdnDecap>,
    pub selected_part_labels: Vec<String>,
    pub evaluations: usize,
    pub wall_time_ms: f64,
}

/// Optimizes decap values and active site counts using exact AC adjoint gradients followed by
/// discrete open-catalog MLCC selection, coordinate anti-resonance damping search, and redundancy
/// pruning. Enforces strict monotonicity: never returns a configuration whose peak `|Z(f)|`
/// exceeds the unmodified baseline `initial_peak_z_ohm`.
pub fn optimize_decaps(
    base: &PdnAcProblem,
    freqs_hz: &[f64],
    max_iters: usize,
    wall_budget_s: f64,
) -> Result<DecapOptResult, String> {
    let t0 = Instant::now();
    let initial = solve_pdn_ac_with_adjoint(base, freqs_hz)?;
    let catalog = generic_mlcc_catalog();
    let budget_s = wall_budget_s.max(0.5);
    let k = base.decaps.len();

    let baseline_labels: Vec<String> = base.decaps.iter().map(|d| format_cap_label(d.c_f)).collect();
    if k == 0 {
        let total_part_count = 0usize;
        return Ok(DecapOptResult {
            initial_peak_z_ohm: initial.peak_z_ohm,
            optimized_peak_z_ohm: initial.peak_z_ohm,
            z_target_ohm: base.z_target_ohm,
            meets_target: initial.meets_target,
            total_part_count,
            total_cost: 0.0,
            selected_decaps: vec![],
            selected_part_labels: vec![],
            evaluations: 1,
            wall_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }

    let mut prob = base.clone();
    let mut evals = 1usize;

    // Stage 1: Continuous log-space projected gradient descent on `log10(C_k)` using exact AC adjoint.
    let mut best_cont_prob = prob.clone();
    let mut best_cont_peak = initial.peak_z_ohm;
    let lr = 0.25;

    for _ in 0..max_iters.clamp(1, 40) {
        if t0.elapsed().as_secs_f64() > budget_s {
            break;
        }
        let sweep = solve_pdn_ac_with_adjoint(&prob, freqs_hz)?;
        evals += 1;
        if sweep.peak_z_ohm < best_cont_peak {
            best_cont_peak = sweep.peak_z_ohm;
            best_cont_prob = prob.clone();
        }
        if sweep.meets_target {
            break;
        }
        // Accumulate smooth p-norm / softmax-weighted gradient over worst frequency peaks.
        let mut grad_log_c = vec![0.0_f64; k];
        let z_max = sweep.peak_z_ohm.max(1e-9);
        let mut w_sum = 0.0_f64;
        for pt in &sweep.points {
            let w = (12.0 * (pt.z_mag_ohm / z_max - 1.0)).exp();
            w_sum += w;
            for i in 0..k {
                // d|Z|/d(ln C_i) = C_i * d|Z|/dC_i.
                grad_log_c[i] += w * prob.decaps[i].c_f * pt.dz_dc[i];
            }
        }
        let norm = grad_log_c.iter().map(|g| g * g).sum::<f64>().sqrt().max(1e-18);
        for i in 0..k {
            let step = -(lr * grad_log_c[i] / (w_sum.max(1e-12) * norm / w_sum.max(1e-12))).clamp(-0.6, 0.6);
            let new_c = (prob.decaps[i].c_f * step.exp()).clamp(10e-9, 22e-6);
            prob.decaps[i].c_f = new_c;
        }
    }

    // Track best-so-far configuration guaranteed to satisfy `peak_z_ohm <= initial.peak_z_ohm`.
    let mut best_discrete_prob = base.clone();
    let mut best_discrete_labels = baseline_labels;
    let mut best_discrete_sweep = initial.clone();

    let count_parts = |p: &PdnAcProblem| -> usize { p.decaps.iter().map(|d| d.count.round() as usize).sum() };
    let maybe_update_best = |cand_prob: &PdnAcProblem,
                             cand_labels: &[String],
                             cand_sweep: &super::si_pi::PdnAcSweepResult,
                             best_prob: &mut PdnAcProblem,
                             best_labels: &mut Vec<String>,
                             best_sweep: &mut super::si_pi::PdnAcSweepResult| {
        if cand_sweep.peak_z_ohm > initial.peak_z_ohm {
            return;
        }
        let better_peak = cand_sweep.peak_z_ohm < best_sweep.peak_z_ohm - 1e-12;
        let same_peak_fewer_parts = cand_sweep.meets_target
            && best_sweep.meets_target
            && (cand_sweep.peak_z_ohm - best_sweep.peak_z_ohm).abs() <= 1e-12
            && count_parts(cand_prob) < count_parts(best_prob);
        if better_peak || same_peak_fewer_parts {
            *best_prob = cand_prob.clone();
            *best_labels = cand_labels.to_vec();
            *best_sweep = cand_sweep.clone();
        }
    };

    // Stage 2: Discrete snapping to open generic MLCC catalog.
    let mut discrete_prob = best_cont_prob.clone();
    let mut labels = Vec::with_capacity(k);
    for (i, d) in discrete_prob.decaps.iter_mut().enumerate() {
        let best_part = catalog
            .iter()
            .min_by(|a, b| {
                let da = (a.c_f.ln() - d.c_f.ln()).abs();
                let db = (b.c_f.ln() - d.c_f.ln()).abs();
                da.total_cmp(&db)
            })
            .unwrap();
        d.c_f = best_part.c_f;
        d.esr_ohm = best_part.esr_ohm;
        // Preserve board mounting inductance above package ESL.
        d.esl_h = base.decaps[i].esl_h.max(best_part.esl_h + 0.35e-9);
        d.count = d.count.round().max(1.0);
        labels.push(best_part.label.clone());
    }

    let mut cur_sweep = solve_pdn_ac_with_adjoint(&discrete_prob, freqs_hz)?;
    evals += 1;
    maybe_update_best(
        &discrete_prob,
        &labels,
        &cur_sweep,
        &mut best_discrete_prob,
        &mut best_discrete_labels,
        &mut best_discrete_sweep,
    );

    // Stage 2b: Anti-resonance damping / coordinate catalog search when snapping fails to meet target.
    // (If snapping already met target with higher peak Z than baseline, `best_discrete_*` stays at baseline.)
    if !cur_sweep.meets_target {
        for _pass in 0..2 {
            if cur_sweep.meets_target || t0.elapsed().as_secs_f64() > budget_s {
                break;
            }
            let mut improved = false;
            for i in 0..k {
                if t0.elapsed().as_secs_f64() > budget_s {
                    break;
                }
                let mut best_site_d = discrete_prob.decaps[i].clone();
                let mut best_site_lbl = labels[i].clone();
                let mut best_site_sweep = cur_sweep.clone();
                for part in &catalog {
                    discrete_prob.decaps[i].c_f = part.c_f;
                    discrete_prob.decaps[i].esr_ohm = part.esr_ohm;
                    discrete_prob.decaps[i].esl_h = base.decaps[i].esl_h.max(part.esl_h + 0.35e-9);
                    let trial = solve_pdn_ac_with_adjoint(&discrete_prob, freqs_hz)?;
                    evals += 1;
                    maybe_update_best(
                        &discrete_prob,
                        &labels_with(&labels, i, &part.label),
                        &trial,
                        &mut best_discrete_prob,
                        &mut best_discrete_labels,
                        &mut best_discrete_sweep,
                    );
                    if trial.peak_z_ohm < best_site_sweep.peak_z_ohm - 1e-12 {
                        best_site_d = discrete_prob.decaps[i].clone();
                        best_site_lbl = part.label.clone();
                        best_site_sweep = trial;
                        improved = true;
                    }
                }
                discrete_prob.decaps[i] = best_site_d;
                labels[i] = best_site_lbl;
                cur_sweep = best_site_sweep;
            }
            if !improved {
                break;
            }
        }
    }

    // If still above target, boost counts at sites that actually reduce peak Z (reject moves that
    // excite parallel anti-resonance).
    for _ in 0..8 {
        if cur_sweep.meets_target || t0.elapsed().as_secs_f64() > budget_s {
            break;
        }
        let mut order: Vec<usize> = (0..k).collect();
        if let Some(peak_pt) = cur_sweep.points.iter().max_by(|a, b| a.z_mag_ohm.total_cmp(&b.z_mag_ohm)) {
            order.sort_by(|&a, &b| {
                let sa = peak_pt.dz_dc[a] * discrete_prob.decaps[a].c_f;
                let sb = peak_pt.dz_dc[b] * discrete_prob.decaps[b].c_f;
                sa.total_cmp(&sb)
            });
        }
        let mut best_inc: Option<(usize, super::si_pi::PdnAcSweepResult)> = None;
        for site in order {
            if t0.elapsed().as_secs_f64() > budget_s {
                break;
            }
            discrete_prob.decaps[site].count += 1.0;
            let trial = solve_pdn_ac_with_adjoint(&discrete_prob, freqs_hz)?;
            evals += 1;
            maybe_update_best(
                &discrete_prob,
                &labels,
                &trial,
                &mut best_discrete_prob,
                &mut best_discrete_labels,
                &mut best_discrete_sweep,
            );
            let improved = match &best_inc {
                Some((_, bs)) => trial.peak_z_ohm < bs.peak_z_ohm - 1e-12,
                None => trial.peak_z_ohm < cur_sweep.peak_z_ohm - 1e-12,
            };
            if improved {
                best_inc = Some((site, trial));
                discrete_prob.decaps[site].count -= 1.0;
                break;
            }
            discrete_prob.decaps[site].count -= 1.0;
        }
        if let Some((site, trial)) = best_inc {
            discrete_prob.decaps[site].count += 1.0;
            cur_sweep = trial;
        } else {
            break;
        }
    }

    // Greedy prune redundant decaps from the best configuration while preserving both
    // `meets_target` and `peak_z_ohm <= initial.peak_z_ohm`.
    if best_discrete_sweep.meets_target {
        for i in 0..k {
            while best_discrete_prob.decaps[i].count > 1.0 {
                best_discrete_prob.decaps[i].count -= 1.0;
                let trial = solve_pdn_ac_with_adjoint(&best_discrete_prob, freqs_hz)?;
                evals += 1;
                if trial.meets_target && trial.peak_z_ohm <= initial.peak_z_ohm {
                    best_discrete_sweep = trial;
                } else {
                    best_discrete_prob.decaps[i].count += 1.0;
                    break;
                }
            }
        }
    }

    let total_part_count = count_parts(&best_discrete_prob);
    let total_cost: f64 = best_discrete_prob
        .decaps
        .iter()
        .zip(&best_discrete_labels)
        .map(|(d, lbl)| {
            let uc = catalog.iter().find(|p| &p.label == lbl).map(|p| p.unit_cost).unwrap_or(0.02);
            uc * d.count.round()
        })
        .sum();

    Ok(DecapOptResult {
        initial_peak_z_ohm: initial.peak_z_ohm,
        optimized_peak_z_ohm: best_discrete_sweep.peak_z_ohm,
        z_target_ohm: base.z_target_ohm,
        meets_target: best_discrete_sweep.meets_target,
        total_part_count,
        total_cost,
        selected_decaps: best_discrete_prob.decaps,
        selected_part_labels: best_discrete_labels,
        evaluations: evals,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn labels_with(labels: &[String], idx: usize, replacement: &str) -> Vec<String> {
    let mut out = labels.to_vec();
    if idx < out.len() {
        out[idx] = replacement.to_string();
    }
    out
}

fn format_cap_label(c_f: f64) -> String {
    let (val, unit) = if c_f >= 1e-6 {
        (c_f * 1e6, "uF_base")
    } else if c_f >= 1e-9 {
        (c_f * 1e9, "nF_base")
    } else {
        (c_f * 1e12, "pF_base")
    };
    let s = format!("{val:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    format!("{s}{unit}")
}

fn is_ground_net_name(board: &BoardModel, name: &str) -> bool {
    if let Some(n) = board.nets.iter().find(|n| n.name == name) {
        return n.is_ground;
    }
    let u = name.to_ascii_uppercase();
    u == "GND" || u.contains("GND") || u.contains("VSS") || u.contains("AGND") || u.contains("DGND")
}

fn is_power_net_name(board: &BoardModel, name: &str) -> bool {
    if is_ground_net_name(board, name) {
        return false;
    }
    if let Some(n) = board.nets.iter().find(|n| n.name == name) {
        return n.is_power;
    }
    let u = name.to_ascii_uppercase();
    u.starts_with("VCC")
        || u.starts_with("VDD")
        || u.starts_with("+3V")
        || u.starts_with("+5V")
        || u.starts_with("+12V")
        || u.starts_with("VBUS")
        || u.contains("PWR")
        || u.contains("3V3")
        || u.contains("5V")
        || u.contains("1V8")
}

/// Parses a capacitance value in farads from component value strings such as `"100nF"`, `"10uF"`,
/// `"4.7uF"`, `"100pF"`, `"100nF_0402"`, or `"Capacitor_SMD_C_0603_1608Metric_100nF"`.
pub fn parse_capacitance_f(raw: &str) -> Option<f64> {
    let parse_tok = |tok: &str| -> Option<f64> {
        let t = tok.trim();
        let num_end = t.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        if num_end == 0 {
            return None;
        }
        let val = t[..num_end].parse::<f64>().ok()?;
        let unit = t[num_end..].trim().to_ascii_lowercase();
        let scale = match unit.as_str() {
            "pf" | "p" => 1e-12,
            "nf" | "n" => 1e-9,
            "uf" | "u" | "µf" | "µ" | "μf" | "μ" => 1e-6,
            "mf" => 1e-3,
            "f" => 1.0,
            _ => return None,
        };
        let c_f = val * scale;
        if c_f.is_finite() && (1e-12..=1e-1).contains(&c_f) { Some(c_f) } else { None }
    };
    raw.split(['_', ' ', '-', '/']).rev().find_map(parse_tok)
}

/// Builds a [`CavitySpec`] from the loaded board outline and stackup plane pair (preferring an
/// adjacent GND/PWR [`LayerKind::Plane`] pair and falling back to `F.Cu`'s adjacent reference plane).
pub fn pdn_cavity_from_board(board: &BoardModel) -> CavitySpec {
    let bb = board.bbox_mm();
    let layers = &board.stackup.layers;
    let plane_indices: Vec<usize> =
        layers.iter().enumerate().filter(|(_, l)| l.kind == LayerKind::Plane).map(|(i, _)| i).collect();

    let mut chosen: Option<(f64, f64, f64, f64)> = None;
    for pair in plane_indices.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let mut h_sum = 0.0;
        let mut er_h = 0.0;
        let mut td_h = 0.0;
        for l in &layers[(i + 1)..j] {
            if !l.is_copper() && l.thickness_mm > 0.0 {
                h_sum += l.thickness_mm;
                er_h += l.eps_r * l.thickness_mm;
                td_h += l.tan_d * l.thickness_mm;
            }
        }
        if h_sum <= 0.0 {
            continue;
        }
        let n_i = layers[i].plane_net.as_deref().unwrap_or("");
        let n_j = layers[j].plane_net.as_deref().unwrap_or("");
        let is_gnd_pwr = (is_ground_net_name(board, n_i) && is_power_net_name(board, n_j))
            || (is_power_net_name(board, n_i) && is_ground_net_name(board, n_j));
        let sigma = layers[i].conductivity_s_m.max(1e6);
        let cand = (h_sum, er_h / h_sum, td_h / h_sum, sigma);
        if is_gnd_pwr {
            chosen = Some(cand);
            break;
        } else if chosen.is_none() {
            chosen = Some(cand);
        }
    }

    let (h_mm, eps_r, tan_d, conductivity_s_m) = chosen.unwrap_or_else(|| {
        let (_, h, er, td) = board.stackup.adjacent_reference_plane("F.Cu").unwrap_or(("In1.Cu".into(), 0.2, 4.2, 0.02));
        (h, er, td, 5.8e7)
    });

    CavitySpec { bbox_mm: bb, d_mm: h_mm.max(0.05), eps_r, tan_d, conductivity_s_m, cutouts_mm: vec![] }
}

/// Builds a [`PdnAcProblem`] from the real board outline, stackup plane pair, load/VRM footprints,
/// and decoupling capacitor footprints (`C*` spanning power + GND on the dominant rail).
/// Falls back to three board-scaled sites only when the board has zero power+GND decap footprints.
pub fn build_pdn_problem_from_board(board: &BoardModel, z_target_ohm: f64) -> PdnAcProblem {
    let bb = board.bbox_mm();
    let w = bb.width().max(1.0);
    let h = bb.height().max(1.0);
    let clamp_in_bb = |p: [f64; 2]| -> [f64; 2] { [p[0].clamp(bb.min[0], bb.max[0]), p[1].clamp(bb.min[1], bb.max[1])] };

    let load_fp = board
        .footprints
        .iter()
        .filter(|f| f.refdes.starts_with('U'))
        .max_by(|a, b| a.power_w.total_cmp(&b.power_w))
        .or_else(|| board.footprints.iter().max_by(|a, b| a.power_w.total_cmp(&b.power_w)));
    let load_pos_mm = load_fp.map(|f| clamp_in_bb(f.pos_mm)).unwrap_or_else(|| bb.center());

    let vrm_fp = board.footprints.iter().find(|f| {
        let u_val = f.value.to_ascii_uppercase();
        let u_pkg = f.package.to_ascii_uppercase();
        u_val.contains("BUCK")
            || u_val.contains("VRM")
            || u_val.contains("LDO")
            || u_val.contains("PMIC")
            || u_val.contains("REG")
            || u_val.contains("MOSFET")
            || u_pkg.contains("BUCK")
            || u_pkg.contains("VRM")
    });
    let mut vrm_pos_mm = vrm_fp.map(|f| clamp_in_bb(f.pos_mm)).unwrap_or([bb.min[0] + 0.15 * w, bb.center()[1]]);
    if (vrm_pos_mm[0] - load_pos_mm[0]).hypot(vrm_pos_mm[1] - load_pos_mm[1]) < 1.0 {
        vrm_pos_mm = clamp_in_bb([bb.min[0] + 0.15 * w, bb.center()[1]]);
    }

    // Group decoupling capacitor footprints (`C*` spanning power + GND) by power rail.
    let mut decaps_by_rail: BTreeMap<String, Vec<&Footprint>> = BTreeMap::new();
    for fp in &board.footprints {
        let is_cap = fp.refdes.starts_with('C')
            && fp.refdes.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit() || *b == b'_');
        if !is_cap {
            continue;
        }
        let has_gnd = fp.pads.iter().any(|p| is_ground_net_name(board, &p.net));
        let pwr_net = fp.pads.iter().find(|p| is_power_net_name(board, &p.net)).map(|p| p.net.clone());
        if has_gnd && let Some(rail) = pwr_net {
            decaps_by_rail.entry(rail).or_default().push(fp);
        }
    }

    let load_pwr_nets: HashSet<String> = load_fp
        .into_iter()
        .flat_map(|f| f.pads.iter())
        .filter(|p| is_power_net_name(board, &p.net))
        .map(|p| p.net.clone())
        .collect();

    let catalog = generic_mlcc_catalog();
    let selected_fps = decaps_by_rail
        .into_iter()
        .max_by(|(ra, fa), (rb, fb)| {
            fa.len()
                .cmp(&fb.len())
                .then_with(|| load_pwr_nets.contains(ra).cmp(&load_pwr_nets.contains(rb)))
                .then_with(|| rb.cmp(ra))
        })
        .map(|(_, fps)| fps)
        .unwrap_or_default();

    let decaps: Vec<PdnDecap> = if !selected_fps.is_empty() {
        selected_fps
            .into_iter()
            .map(|fp| {
                let c_f = parse_capacitance_f(&fp.value).unwrap_or(100e-9);
                let matched = catalog
                    .iter()
                    .min_by(|a, b| (a.c_f.ln() - c_f.ln()).abs().total_cmp(&(b.c_f.ln() - c_f.ln()).abs()))
                    .unwrap();
                let pkg_str = format!("{} {}", fp.package, fp.value);
                let pkg_esl_h = if pkg_str.contains("0402") {
                    0.50e-9
                } else if pkg_str.contains("0603") {
                    0.75e-9
                } else if pkg_str.contains("0805") {
                    1.00e-9
                } else if pkg_str.contains("1206") {
                    1.25e-9
                } else {
                    matched.esl_h
                };
                PdnDecap {
                    name: fp.refdes.clone(),
                    pos_mm: clamp_in_bb(fp.pos_mm),
                    c_f,
                    esr_ohm: matched.esr_ohm,
                    esl_h: pkg_esl_h + 0.35e-9,
                    count: 1.0,
                }
            })
            .collect()
    } else {
        // Fallback only when the board has zero decap footprints connected to power and ground.
        vec![
            PdnDecap {
                name: "C_bulk".into(),
                pos_mm: clamp_in_bb([bb.min[0] + 0.25 * w, bb.center()[1]]),
                c_f: 4.7e-6,
                esr_ohm: 0.01,
                esl_h: 1.2e-9,
                count: 1.0,
            },
            PdnDecap {
                name: "C_mid".into(),
                pos_mm: clamp_in_bb([bb.center()[0] - 0.12 * w, bb.center()[1]]),
                c_f: 470e-9,
                esr_ohm: 0.015,
                esl_h: 0.9e-9,
                count: 1.0,
            },
            PdnDecap {
                name: "C_hf".into(),
                pos_mm: clamp_in_bb([bb.center()[0] - 0.05 * w, bb.center()[1] + 0.05 * h]),
                c_f: 47e-9,
                esr_ohm: 0.03,
                esl_h: 0.7e-9,
                count: 1.0,
            },
        ]
    };

    PdnAcProblem {
        cavity: pdn_cavity_from_board(board),
        vrm_pos_mm,
        vrm_r_ohm: 0.01,
        vrm_l_h: 120e-9,
        load_pos_mm,
        z_target_ohm,
        decaps,
    }
}

// ---------------------------------------------------------------------------
// 2. Stackup / Trace Fabrication-Tolerance Monte Carlo Yield & C_pk
// ---------------------------------------------------------------------------

/// Nominal geometry and 3σ fabrication tolerances for impedance yield UQ.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceFabSpec {
    pub width_mm: f64,
    /// Optional edge-to-edge gap for differential pair (`None` = single-ended microstrip).
    pub gap_mm: Option<f64>,
    pub height_mm: f64,
    pub thickness_mm: f64,
    pub eps_r: f64,
    pub target_z_ohm: f64,
    pub tol_pct: f64,
    /// 1σ standard deviation of trace etch width [mm] (typical 0.008–0.015 mm).
    pub sigma_w_mm: f64,
    /// 1σ standard deviation of dielectric thickness [mm] (typical 5 % of h).
    pub sigma_h_mm: f64,
    /// 1σ standard deviation of copper thickness [mm].
    pub sigma_t_mm: f64,
    /// 1σ standard deviation of relative permittivity `ε_r` (typical 0.1–0.2).
    pub sigma_er: f64,
}

/// Monte Carlo impedance fabrication yield and process capability `C_pk`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceYieldResult {
    pub n_samples: usize,
    pub nominal_z_ohm: f64,
    pub mean_z_ohm: f64,
    pub std_z_ohm: f64,
    pub lsl_ohm: f64,
    pub usl_ohm: f64,
    /// Percentage of fabricated boards within `[LSL, USL]` [0..100 %].
    pub yield_pct: f64,
    /// Process capability index `C_pk = min((USL - μ)/(3σ), (μ - LSL)/(3σ))`.
    pub c_pk: f64,
}

/// Runs deterministic Monte Carlo UQ over PCB fabrication tolerances to compute impedance yield
/// and `C_pk`.
pub fn trace_fab_yield_mc(spec: &TraceFabSpec, n_samples: usize, seed: u64) -> TraceYieldResult {
    let n = n_samples.clamp(50, 50_000);
    let eval_z = |w: f64, g: Option<f64>, h: f64, t: f64, er: f64| -> f64 {
        if let Some(gap) = g {
            diff_microstrip_kirschning_jansen(w.max(0.03), gap.max(0.03), h.max(0.02), t.max(0.005), er.max(1.5), 1.0e9)
                .z_diff_ohm
        } else {
            microstrip_hammerstad_jansen(w.max(0.03), h.max(0.02), t.max(0.005), er.max(1.5), 1.0e9).z0_ohm
        }
    };

    let nominal = eval_z(spec.width_mm, spec.gap_mm, spec.height_mm, spec.thickness_mm, spec.eps_r);
    let lsl = spec.target_z_ohm * (1.0 - 0.01 * spec.tol_pct);
    let usl = spec.target_z_ohm * (1.0 + 0.01 * spec.tol_pct);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut vals = Vec::with_capacity(n);
    let mut pass = 0usize;

    for _ in 0..n {
        let dw: f64 = rng.sample::<f64, _>(StandardNormal) * spec.sigma_w_mm;
        let dh: f64 = rng.sample::<f64, _>(StandardNormal) * spec.sigma_h_mm;
        let dt: f64 = rng.sample::<f64, _>(StandardNormal) * spec.sigma_t_mm;
        let der: f64 = rng.sample::<f64, _>(StandardNormal) * spec.sigma_er;
        // Over-etch shrinks trace width by `dw` and widens gap by `-dw` symmetrically.
        let g_s = spec.gap_mm.map(|g| g - dw);
        let z = eval_z(spec.width_mm + dw, g_s, spec.height_mm + dh, spec.thickness_mm + dt, spec.eps_r + der);
        if z >= lsl && z <= usl {
            pass += 1;
        }
        vals.push(z);
    }

    let mean = vals.iter().sum::<f64>() / (n as f64);
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n - 1).max(1) as f64);
    let std = var.max(1e-18).sqrt();
    let c_pk = ((usl - mean) / (3.0 * std)).min((mean - lsl) / (3.0 * std));

    TraceYieldResult {
        n_samples: n,
        nominal_z_ohm: nominal,
        mean_z_ohm: mean,
        std_z_ohm: std,
        lsl_ohm: lsl,
        usl_ohm: usl,
        yield_pct: 100.0 * (pass as f64) / (n as f64),
        c_pk,
    }
}

// ---------------------------------------------------------------------------
// 3. Staged Floorplan & Key-Part Placement Pareto Optimization
// ---------------------------------------------------------------------------

/// Workflow stage in staged physics-guided PCB placement & layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutStage {
    Floorplan,
    KeyPartPlacement,
    CriticalZones,
    PriorityNets,
    FullBoard,
}

/// Multi-objective physics score vector for a candidate key-part placement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementCandidate {
    pub positions_mm: Vec<(String, Point2)>,
    /// Estimated peak thermal crowding temperature rise `ΔT_max` [K].
    pub delta_t_max_k: f64,
    /// Switching power hot-loop inductance [nH].
    pub hot_loop_nh: f64,
    /// Analog-to-digital proximity coupling index (lower is better; `1 / d_sep_mm`).
    pub analog_digital_coupling: f64,
    /// Half-perimeter wirelength (HPWL) [mm] across connected nets.
    pub hpwl_mm: f64,
    /// Estimated bus pin-escape crossing penalty (count).
    pub pin_escape_crossings: usize,
    pub dominates_baseline: bool,
}

/// Multi-objective Pareto front from key-part placement exploration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementOptResult {
    pub stage: LayoutStage,
    pub baseline: PlacementCandidate,
    pub pareto_front: Vec<PlacementCandidate>,
    pub stage_gate_met: bool,
    pub evaluations: usize,
    pub wall_time_ms: f64,
}

/// Scores a board placement on `(ΔT_max, hot_loop_L, analog_digital_coupling, HPWL, pin_escape)`.
pub fn score_board_placement(board: &BoardModel) -> PlacementCandidate {
    let positions_mm: Vec<(String, Point2)> =
        board.footprints.iter().map(|fp| (fp.refdes.clone(), fp.pos_mm)).collect();

    // 1. Thermal crowding estimate: self-heating + pairwise exponential thermal coupling on FR-4.
    let mut dt_max = 0.0_f64;
    for (i, a) in board.footprints.iter().enumerate() {
        let mut dt_i = a.power_w * 12.0;
        for (j, b) in board.footprints.iter().enumerate() {
            if i == j || b.power_w <= 1e-4 {
                continue;
            }
            let d = (a.pos_mm[0] - b.pos_mm[0]).hypot(a.pos_mm[1] - b.pos_mm[1]).max(2.0);
            dt_i += b.power_w * 8.0 * (-d / 18.0).exp();
        }
        dt_max = dt_max.max(dt_i);
    }

    // 2. Switching hot-loop inductance (VRM/buck to nearest decap).
    let plane_h = board.stackup.adjacent_reference_plane("F.Cu").map(|(_, h, _, _)| h).unwrap_or(0.2);
    let mut hot_loop_nh = 5.0;
    if let Some(vrm) = board.footprints.iter().find(|f| {
        let u = f.value.to_ascii_uppercase();
        u.contains("BUCK") || u.contains("VRM") || u.contains("MOSFET")
    }) {
        let d_cap = board
            .footprints
            .iter()
            .filter(|f| f.refdes.starts_with('C'))
            .map(|f| (f.pos_mm[0] - vrm.pos_mm[0]).hypot(f.pos_mm[1] - vrm.pos_mm[1]))
            .fold(f64::INFINITY, f64::min);
        let span = if d_cap.is_finite() { d_cap.clamp(2.0, 50.0) } else { 10.0 };
        hot_loop_nh = rectangular_loop_inductance_nh(span, 0.5 * span, 1.0, 0.035, Some(plane_h));
    }

    // 3. Analog-to-digital separation coupling (1 / min distance between ADC/analog and FPGA/VRM).
    let mut min_ad_mm = f64::INFINITY;
    for a in &board.footprints {
        let ua = a.value.to_ascii_uppercase();
        if ua.contains("ADC") || ua.contains("DAC") || ua.contains("AMP") {
            for b in &board.footprints {
                let ub = b.value.to_ascii_uppercase();
                if ub.contains("FPGA") || ub.contains("MCU") || ub.contains("BUCK") || ub.contains("VRM") {
                    let d = (a.pos_mm[0] - b.pos_mm[0]).hypot(a.pos_mm[1] - b.pos_mm[1]).max(1.0);
                    min_ad_mm = min_ad_mm.min(d);
                }
            }
        }
    }
    let analog_digital_coupling = if min_ad_mm.is_finite() { 10.0 / min_ad_mm } else { 0.1 };

    // 4. Half-perimeter wirelength (HPWL) over all non-ground nets spanning >= 2 footprints.
    let mut hpwl_mm = 0.0_f64;
    for net in &board.nets {
        if net.is_ground {
            continue;
        }
        let mut pts = Vec::new();
        for fp in &board.footprints {
            if fp.pads.iter().any(|p| p.net == net.name) {
                pts.push(fp.pos_mm);
            }
        }
        if pts.len() >= 2
            && let Some(bb) = BBox2::from_points(&pts)
        {
            hpwl_mm += bb.width() + bb.height();
        }
    }

    // 5. Pin-escape bus crossing proxy (footprint pairs whose power/signal order inverts along X).
    let mut pin_escape_crossings = 0usize;
    for i in 0..board.footprints.len() {
        for j in (i + 1)..board.footprints.len() {
            let a = &board.footprints[i];
            let b = &board.footprints[j];
            let d = (a.pos_mm[0] - b.pos_mm[0]).hypot(a.pos_mm[1] - b.pos_mm[1]);
            let min_clear = 0.5 * (a.size_mm[0] + b.size_mm[0]).max(a.size_mm[1] + b.size_mm[1]);
            if d < min_clear {
                pin_escape_crossings += 1;
            }
        }
    }

    PlacementCandidate {
        positions_mm,
        delta_t_max_k: dt_max,
        hot_loop_nh,
        analog_digital_coupling,
        hpwl_mm,
        pin_escape_crossings,
        dominates_baseline: false,
    }
}

/// Explores key-part placements inside the board outline and returns the non-dominated Pareto front.
pub fn optimize_key_part_placement(
    board: &BoardModel,
    n_candidates: usize,
    seed: u64,
    wall_budget_s: f64,
) -> PlacementOptResult {
    let t0 = Instant::now();
    let baseline = score_board_placement(board);
    let bb = board.bbox_mm();
    let margin = 8.0_f64.min(0.15 * bb.width().min(bb.height()));
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut all = vec![baseline.clone()];
    let n_eval = n_candidates.clamp(10, 500);

    for _ in 0..n_eval {
        if t0.elapsed().as_secs_f64() > wall_budget_s.max(0.5) {
            break;
        }
        let mut trial = board.clone();
        for fp in &mut trial.footprints {
            let dx = (rng.random::<f64>() - 0.5) * 0.35 * bb.width();
            let dy = (rng.random::<f64>() - 0.5) * 0.35 * bb.height();
            let nx = (fp.pos_mm[0] + dx).clamp(bb.min[0] + margin, bb.max[0] - margin);
            let ny = (fp.pos_mm[1] + dy).clamp(bb.min[1] + margin, bb.max[1] - margin);
            let shift = [nx - fp.pos_mm[0], ny - fp.pos_mm[1]];
            fp.pos_mm = [nx, ny];
            for pad in &mut fp.pads {
                pad.pos_mm[0] += shift[0];
                pad.pos_mm[1] += shift[1];
            }
        }
        let mut cand = score_board_placement(&trial);
        cand.dominates_baseline = dominates(&cand, &baseline);
        all.push(cand);
    }

    let mut pareto_front = Vec::new();
    for (i, ci) in all.iter().enumerate() {
        let is_dominated = all.iter().enumerate().any(|(j, cj)| i != j && dominates(cj, ci));
        if !is_dominated {
            pareto_front.push(ci.clone());
        }
    }
    pareto_front.sort_by(|a, b| a.delta_t_max_k.total_cmp(&b.delta_t_max_k));
    let stage_gate_met = pareto_front.iter().any(|c| c.pin_escape_crossings == 0 && c.hot_loop_nh <= 15.0);

    PlacementOptResult {
        stage: LayoutStage::KeyPartPlacement,
        baseline,
        pareto_front,
        stage_gate_met,
        evaluations: all.len(),
        wall_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

fn dominates(a: &PlacementCandidate, b: &PlacementCandidate) -> bool {
    let le = a.delta_t_max_k <= b.delta_t_max_k
        && a.hot_loop_nh <= b.hot_loop_nh
        && a.analog_digital_coupling <= b.analog_digital_coupling
        && a.hpwl_mm <= b.hpwl_mm
        && a.pin_escape_crossings <= b.pin_escape_crossings;
    let lt = a.delta_t_max_k < b.delta_t_max_k
        || a.hot_loop_nh < b.hot_loop_nh
        || a.analog_digital_coupling < b.analog_digital_coupling
        || a.hpwl_mm < b.hpwl_mm
        || a.pin_escape_crossings < b.pin_escape_crossings;
    le && lt
}

// ---------------------------------------------------------------------------
// 4. Physics-Labelled Synthetic Board Generator (Surrogate / ML Training Data)
// ---------------------------------------------------------------------------

/// One physics-labelled synthetic board record (no proprietary ECAD data required).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SyntheticBoardSample {
    pub id: String,
    pub trace_width_mm: f64,
    pub trace_gap_mm: f64,
    pub dielectric_h_mm: f64,
    pub eps_r: f64,
    pub z0_ohm: f64,
    pub z_diff_ohm: f64,
    pub max_trace_dt_k: f64,
    pub worst_crosstalk_db: f64,
    pub hot_loop_nh: f64,
}

/// Generates `n_boards` parameterized synthetic 4-layer boards labelled with closed-form L0 KPIs.
pub fn generate_synthetic_dataset(n_boards: usize, seed: u64) -> Vec<SyntheticBoardSample> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n_boards);
    for idx in 0..n_boards {
        let w = 0.12 + rng.random::<f64>() * 0.38;
        let g = 0.12 + rng.random::<f64>() * 0.40;
        let h = 0.10 + rng.random::<f64>() * 0.25;
        let er = 3.5 + rng.random::<f64>() * 1.1;

        let board = BoardModel {
            name: format!("synth_board_{idx:04}"),
            source_format: "synthetic".into(),
            source_version: "1.0".into(),
            stackup: Stackup {
                layers: vec![
                    StackupLayer::copper("F.Cu", LayerKind::Signal, 1.0, None),
                    StackupLayer::dielectric("Prepreg1", h, er, 0.018),
                    StackupLayer::copper("In1.Cu", LayerKind::Plane, 1.0, Some("GND")),
                    StackupLayer::dielectric("Core", 1.0, er, 0.020),
                    StackupLayer::copper("In2.Cu", LayerKind::Plane, 1.0, Some("VDD")),
                    StackupLayer::dielectric("Prepreg2", h, er, 0.018),
                    StackupLayer::copper("B.Cu", LayerKind::Signal, 1.0, None),
                ],
            },
            outline_mm: vec![[0.0, 0.0], [80.0, 0.0], [80.0, 60.0], [0.0, 60.0]],
            cutouts: vec![],
            nets: vec![
                Net {
                    id: 1,
                    name: "GND".into(),
                    class: "Power".into(),
                    is_power: false,
                    is_ground: true,
                    is_analog: false,
                    is_high_speed: false,
                    diff_pair_partner: None,
                },
                Net {
                    id: 2,
                    name: "SIG_P".into(),
                    class: "Diff".into(),
                    is_power: false,
                    is_ground: false,
                    is_analog: false,
                    is_high_speed: true,
                    diff_pair_partner: Some("SIG_N".into()),
                },
                Net {
                    id: 3,
                    name: "SIG_N".into(),
                    class: "Diff".into(),
                    is_power: false,
                    is_ground: false,
                    is_analog: false,
                    is_high_speed: true,
                    diff_pair_partner: Some("SIG_P".into()),
                },
                Net {
                    id: 4,
                    name: "CLK".into(),
                    class: "HS".into(),
                    is_power: false,
                    is_ground: false,
                    is_analog: false,
                    is_high_speed: true,
                    diff_pair_partner: None,
                },
            ],
            net_classes: vec![NetClass {
                name: "Diff".into(),
                trace_width_mm: w,
                clearance_mm: g,
                via_dia_mm: 0.5,
                via_drill_mm: 0.25,
                diff_pair_width_mm: Some(w),
                diff_pair_gap_mm: Some(g),
                nets: vec!["SIG_P".into(), "SIG_N".into()],
            }],
            footprints: vec![
                Footprint {
                    refdes: "U1".into(),
                    value: "BUCK_VRM".into(),
                    package: "QFN".into(),
                    pos_mm: [15.0, 30.0],
                    rot_deg: 0.0,
                    layer: "F.Cu".into(),
                    size_mm: [6.0, 6.0],
                    power_w: 1.5,
                    pads: vec![Pad {
                        number: "1".into(),
                        pos_mm: [15.0, 30.0],
                        size_mm: [1.0, 1.0],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "GND".into(),
                    }],
                },
                Footprint {
                    refdes: "C1".into(),
                    value: "100nF".into(),
                    package: "0402".into(),
                    pos_mm: [20.0 + rng.random::<f64>() * 10.0, 30.0],
                    rot_deg: 0.0,
                    layer: "F.Cu".into(),
                    size_mm: [1.0, 0.5],
                    power_w: 0.0,
                    pads: vec![],
                },
            ],
            tracks: vec![
                Track {
                    start_mm: [20.0, 20.0],
                    end_mm: [60.0, 20.0],
                    width_mm: w,
                    layer: "F.Cu".into(),
                    net: "SIG_P".into(),
                },
                Track {
                    start_mm: [20.0, 20.0 + w + g],
                    end_mm: [60.0, 20.0 + w + g],
                    width_mm: w,
                    layer: "F.Cu".into(),
                    net: "SIG_N".into(),
                },
                Track {
                    start_mm: [20.0, 20.0 + 2.0 * (w + g) + g],
                    end_mm: [60.0, 20.0 + 2.0 * (w + g) + g],
                    width_mm: w,
                    layer: "F.Cu".into(),
                    net: "CLK".into(),
                },
            ],
            arcs: vec![],
            vias: vec![Via {
                pos_mm: [20.0, 30.0],
                size_mm: 0.6,
                drill_mm: 0.3,
                plating_mm: 0.025,
                antipad_mm: 1.0,
                start_layer: "F.Cu".into(),
                end_layer: "B.Cu".into(),
                kind: ViaKind::Through,
                net: "GND".into(),
            }],
            zones: vec![Zone {
                name: "GND_In1".into(),
                net: "GND".into(),
                layer: "In1.Cu".into(),
                outline_mm: vec![[1.0, 1.0], [79.0, 1.0], [79.0, 59.0], [1.0, 59.0]],
                filled_polygons_mm: vec![vec![[1.0, 1.0], [79.0, 1.0], [79.0, 59.0], [1.0, 59.0]]],
                cutouts_mm: vec![],
            }],
        };
        let intent = DesignIntent::from_board_defaults(&board, BoardType::HighSpeedDigital);
        let l0 = evaluate_l0(&board, &intent, None);
        let single = microstrip_hammerstad_jansen(w, h, 0.035, er, 1.0e9);
        let dp = diff_microstrip_kirschning_jansen(w, g, h, 0.035, er, 1.0e9);

        out.push(SyntheticBoardSample {
            id: format!("synth_board_{idx:04}"),
            trace_width_mm: w,
            trace_gap_mm: g,
            dielectric_h_mm: h,
            eps_r: er,
            z0_ohm: single.z0_ohm,
            z_diff_ohm: dp.z_diff_ohm,
            max_trace_dt_k: l0.max_trace_dt_k,
            worst_crosstalk_db: l0.worst_crosstalk_db,
            hot_loop_nh: l0.hot_loop_inductance_nh,
        });
    }
    out
}
