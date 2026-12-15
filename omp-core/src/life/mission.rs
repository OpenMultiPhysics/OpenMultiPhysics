//! Multi-case mission profile combiner and lookup-table duty-histogram lifecycle engine
//! (`ctl_life_mission` + [`finalize_mission_profiles`]).
//!
//! Combines steady-state damage rates from any `ctl_life_*` monitor across multiple Case Setup
//! operating regimes, plus inter-case macro thermal transitions, or evaluates a binned duty
//! histogram directly from a `ctl_lut1d`, `ctl_lut2d`, or project [`crate::materials::TableAsset`].
//!
//! # Governing Equations (SI temperature in K, stress in Pa, time in h and yr)
//! * **Multi-case weighted annual damage** (fractional weights $\sum w_i = 1$ or annual hours $H_i$):
//!   $$D_{\text{yr,steady}} = \begin{cases}
//!     \sum_{i=1}^{N} w_i\, D_{\text{yr},i} & \text{(fractional weights)} \\
//!     \sum_{i=1}^{N} H_i\, \dot{D}_i & \text{(annual hours per regime)}
//!   \end{cases}$$
//! * **Inter-case macro thermal transitions**: extracting representative steady-state temperatures
//!   $T_i$ of each regime from `t_meas` along the ordered mission sequence $(i_1, i_2, \dots, i_m)$
//!   and applying periodic Downing–Socie rainflow closure ([`crate::life::rainflow::rainflow_periodic`])
//!   yields closed macro thermal swings $(\Delta T_k, T_{\text{mean},k}, n_k)$ occurring at annual
//!   trip rate $N_{\text{macro,yr}}$:
//!   $$D_{\text{transitions}} = N_{\text{macro,yr}} \sum_k \frac{n_k}{N_f(\Delta T_k, T_{\text{mean},k})}$$
//! * **Total annual mission damage and reliability projection**:
//!   $$D_{\text{yr}} = D_{\text{yr,steady}} + D_{\text{transitions}}, \qquad
//!   L_{\text{yr}} = \frac{1}{D_{\text{yr}}}, \qquad
//!   L_{\text{h}} = L_{\text{yr}} \, H_{\text{yr,eff}}$$
//!   with two-parameter Weibull $B_{10}$ and $B_1$ scaling via [`crate::life::project`].

use crate::assemble::P;
use crate::life::monitor::{find_channel, to_kelvin, Report};
use crate::life::project::{emit_projection, project_from_life_h, ProjectionSpec};
use crate::life::rainflow;
use crate::life::sn::{MeanStress, SnCurve};
use crate::life::thermal::{arrhenius_life, Bayerer, Lesit, NorrisLandzberg, SolderRef};
use crate::model::{fmt_num, Component, Project, Value};
use crate::run::CaseResult;

/// Operating modes of `ctl_life_mission`.
pub const MISSION_MODES: &[&str] = &[
    "Multi-case weighted",
    "LUT duty histogram",
];

/// Interpretation of weights in `"Multi-case weighted"` mode.
pub const MISSION_WEIGHT_MODES: &[&str] = &[
    "Fractional weights (normalized to sum = 1)",
    "Annual hours per case (h/yr)",
];

/// Damage law used for inter-case macro thermal transitions in `"Multi-case weighted"` mode.
pub const MACRO_LAWS: &[&str] = &[
    "Bayerer SiC MOSFET (Al wire)",
    "Bayerer Si IGBT (CIPS 08)",
    "LESIT (power cycling)",
    "Norris-Landzberg SAC305 (solder)",
    "Coffin-Manson (custom)",
];

/// Damage law used in `"LUT duty histogram"` mode.
pub const LUT_HISTOGRAM_LAWS: &[&str] = &[
    "Thermal cycling: ΔT [K] → cycles/yr (Coffin-Manson / Bayerer)",
    "Arrhenius aging: T [°C] → hours/yr",
    "Stress S-N histogram: σ_a [Pa] → cycles/yr",
];

/// Extracted lookup-table data from a `ctl_lut1d`, `ctl_lut2d`, or project `TableAsset`.
#[derive(Clone, Debug)]
pub enum MissionTable {
    /// 1D table `(xs, ys)` of equal length.
    Lut1D { xs: Vec<f64>, ys: Vec<f64>, source: String },
    /// 2D regular grid `(xs, ys, z_row_major)` where `z.len() == xs.len() * ys.len()`.
    Lut2D { xs: Vec<f64>, ys: Vec<f64>, z: Vec<f64>, source: String },
}

/// Parse a comma-, semicolon-, or whitespace-separated list of finite `f64` numbers.
pub fn parse_num_list(s: &str) -> Vec<f64> {
    s.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

/// Parse a row-major 2D matrix string where rows are separated by `;` and columns by `,` or spaces.
pub fn parse_matrix_flat(s: &str) -> Vec<Vec<f64>> {
    s.split(';')
        .map(|row| {
            row.split(|c: char| c == ',' || c.is_whitespace())
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .collect::<Vec<f64>>()
        })
        .filter(|r| !r.is_empty())
        .collect()
}

fn comp_text_param(c: &Component, key: &str) -> String {
    match c.params.get(key) {
        Some(Value::Text(s)) | Some(Value::Choice(s)) => s.clone(),
        _ => String::new(),
    }
}

/// Resolve a [`MissionTable`] from a named `ctl_lut1d` / `ctl_lut2d` component on the model map
/// or a named [`crate::materials::TableAsset`] in `project.tables`.
pub fn resolve_mission_table(project: &Project, lut_comp: &str, table_name: &str) -> Option<MissionTable> {
    // 1. Check named ctl_lut1d / ctl_lut2d component on the map
    let lc = lut_comp.trim();
    if !lc.is_empty() {
        if let Some(c) = project.components.iter().find(|x| x.name.trim().eq_ignore_ascii_case(lc)) {
            if c.kind == "ctl_lut1d" || c.kind == "ctl_lut2d" {
                let tname = comp_text_param(c, "table");
                if !tname.trim().is_empty() {
                    if let Some(t) = resolve_project_table(project, &tname) {
                        return Some(t);
                    }
                }
                if c.kind == "ctl_lut1d" {
                    let xs = parse_num_list(&comp_text_param(c, "inline_x"));
                    let ys = parse_num_list(&comp_text_param(c, "inline_y"));
                    if !xs.is_empty() && xs.len() == ys.len() {
                        return Some(MissionTable::Lut1D {
                            xs,
                            ys,
                            source: format!("ctl_lut1d '{}'", c.name),
                        });
                    }
                } else {
                    let xs = parse_num_list(&comp_text_param(c, "inline_x"));
                    let ys = parse_num_list(&comp_text_param(c, "inline_y"));
                    let rows = parse_matrix_flat(&comp_text_param(c, "inline_z"));
                    let z: Vec<f64> = rows.into_iter().flatten().collect();
                    if !xs.is_empty() && !ys.is_empty() && z.len() == xs.len() * ys.len() {
                        return Some(MissionTable::Lut2D {
                            xs,
                            ys,
                            z,
                            source: format!("ctl_lut2d '{}'", c.name),
                        });
                    }
                }
            }
        }
        // Fallback: allow lut_comp to name a project TableAsset directly
        if let Some(t) = resolve_project_table(project, lc) {
            return Some(t);
        }
    }
    // 2. Check explicit project.tables reference
    let tn = table_name.trim();
    if !tn.is_empty() {
        return resolve_project_table(project, tn);
    }
    None
}

fn resolve_project_table(project: &Project, name: &str) -> Option<MissionTable> {
    let k = name.trim();
    let ta = project.tables.iter().find(|t| t.name.trim().eq_ignore_ascii_case(k))?;
    if ta.axes.len() == 1 && ta.axes[0].coords.len() == ta.values.len() && !ta.values.is_empty() {
        Some(MissionTable::Lut1D {
            xs: ta.axes[0].coords.clone(),
            ys: ta.values.clone(),
            source: format!("TableAsset '{}'", ta.name),
        })
    } else if ta.axes.len() == 2
        && ta.axes[0].coords.len() * ta.axes[1].coords.len() == ta.values.len()
        && !ta.values.is_empty()
    {
        Some(MissionTable::Lut2D {
            xs: ta.axes[0].coords.clone(),
            ys: ta.axes[1].coords.clone(),
            z: ta.values.clone(),
            source: format!("TableAsset '{}'", ta.name),
        })
    } else {
        None
    }
}

/// Evaluate 1D linear interpolation with boundary clamping on `(xs, ys)`.
fn interp_1d(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return 0.0;
    }
    if xs.len() == 1 || x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    for i in 0..last {
        if x >= xs[i] && x <= xs[i + 1] {
            let dx = xs[i + 1] - xs[i];
            if dx.abs() < 1e-30 {
                return ys[i];
            }
            let f = (x - xs[i]) / dx;
            return ys[i] + f * (ys[i + 1] - ys[i]);
        }
    }
    ys[last]
}

/// Evaluate 2D bilinear interpolation with boundary clamping.
fn interp_2d(xs: &[f64], ys: &[f64], z: &[f64], x: f64, y: f64) -> f64 {
    let (nx, ny) = (xs.len(), ys.len());
    if nx == 0 || ny == 0 || z.len() != nx * ny {
        return 0.0;
    }
    let locate = |a: &[f64], v: f64| -> (usize, usize, f64) {
        if a.len() == 1 || v <= a[0] {
            return (0, 0, 0.0);
        }
        let last = a.len() - 1;
        if v >= a[last] {
            return (last, last, 0.0);
        }
        for i in 0..last {
            if v >= a[i] && v <= a[i + 1] {
                let d = a[i + 1] - a[i];
                return (i, i + 1, if d.abs() > 1e-30 { (v - a[i]) / d } else { 0.0 });
            }
        }
        (last, last, 0.0)
    };
    let (i0, i1, tx) = locate(xs, x);
    let (j0, j1, ty) = locate(ys, y);
    let z00 = z[i0 * ny + j0];
    let z01 = z[i0 * ny + j1];
    let z10 = z[i1 * ny + j0];
    let z11 = z[i1 * ny + j1];
    let a = z00 + ty * (z01 - z00);
    let b = z10 + ty * (z11 - z10);
    a + tx * (b - a)
}

/// Extract case weights for `n_cases` cases from either a resolved [`MissionTable`] or `case_weights` string.
/// Returns `(raw_weights_per_case, source_description)`.
pub fn resolve_case_weights(
    project: &Project,
    results: &[CaseResult],
    table: Option<&MissionTable>,
    case_weights_str: &str,
    case_x_param: &str,
    case_y_param: &str,
) -> (Vec<f64>, String) {
    let n = results.len();
    if n == 0 {
        return (vec![], "empty".into());
    }
    if let Some(t) = table {
        match t {
            MissionTable::Lut1D { xs, ys, source } => {
                // If table length matches n directly, use y values in case order; otherwise sample by 1-based case index (1..=n).
                if ys.len() == n && xs.iter().enumerate().all(|(i, &x)| (x - (i as f64 + 1.0)).abs() < 1e-6 || (x - i as f64).abs() < 1e-6) {
                    return (ys.iter().map(|v| v.max(0.0)).collect(), source.clone());
                }
                let xp = case_x_param.trim();
                let w: Vec<f64> = results
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| {
                        let query = if !xp.is_empty() {
                            project
                                .cases
                                .params
                                .iter()
                                .find(|cp| cp.name.trim().eq_ignore_ascii_case(xp))
                                .and_then(|cp| cp.values.get(r.case).copied())
                                .unwrap_or(idx as f64 + 1.0)
                        } else {
                            idx as f64 + 1.0
                        };
                        interp_1d(xs, ys, query).max(0.0)
                    })
                    .collect();
                return (w, source.clone());
            }
            MissionTable::Lut2D { xs, ys, z, source } => {
                // Option A: grid cells map 1-to-1 to cases in row-major order
                if z.len() == n {
                    return (z.iter().map(|v| v.max(0.0)).collect(), source.clone());
                }
                // Option B: look up each case's (x, y) parameter coordinates in the 2D matrix
                let (xp, yp) = (case_x_param.trim(), case_y_param.trim());
                if !xp.is_empty() && !yp.is_empty() {
                    let find_val = |pname: &str, ci: usize| -> Option<f64> {
                        project
                            .cases
                            .params
                            .iter()
                            .find(|cp| cp.name.trim().eq_ignore_ascii_case(pname))
                            .and_then(|cp| cp.values.get(ci).copied())
                    };
                    let w: Vec<f64> = results
                        .iter()
                        .map(|r| {
                            let x = find_val(xp, r.case).unwrap_or(xs[0]);
                            let y = find_val(yp, r.case).unwrap_or(ys[0]);
                            interp_2d(xs, ys, z, x, y).max(0.0)
                        })
                        .collect();
                    return (w, source.clone());
                }
                // Option C: row sums when nx == n
                if xs.len() == n {
                    let ny = ys.len();
                    let w: Vec<f64> = (0..n)
                        .map(|i| z[i * ny..(i + 1) * ny].iter().map(|v| v.max(0.0)).sum())
                        .collect();
                    return (w, source.clone());
                }
            }
        }
    }
    let parsed = parse_num_list(case_weights_str);
    if !parsed.is_empty() {
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            w.push(parsed.get(i).copied().unwrap_or(0.0).max(0.0));
        }
        return (w, "case_weights".into());
    }
    (vec![1.0; n], "equal weights".into())
}

fn find_metric(res: &CaseResult, comp_name: &str, metric_name: &str) -> Option<f64> {
    let c = comp_name.trim();
    res.metrics
        .iter()
        .find(|(comp, name, _, _)| comp.trim().eq_ignore_ascii_case(c) && name == metric_name)
        .map(|(_, _, v, _)| *v)
}

fn macro_cycle_life(
    law: &str,
    dt_k: f64,
    t_mean_k: f64,
    t_on_s: f64,
    i_foot: f64,
    v_class: f64,
    d_wire: f64,
    cm_n_ref: f64,
    cm_dt_ref: f64,
    cm_exp: f64,
) -> f64 {
    if !(dt_k > 0.0) {
        return f64::INFINITY;
    }
    let t_min = (t_mean_k - 0.5 * dt_k).max(150.0);
    let t_max = t_mean_k + 0.5 * dt_k;
    if law == MACRO_LAWS[0] {
        let bay = Bayerer { t_on: t_on_s.clamp(0.1, 60.0), i_foot: i_foot.max(0.1), v_class: v_class.max(100.0), d_um: d_wire.max(10.0) };
        bay.cycles_scaled(dt_k, t_min, Bayerer::K_SIC_AL_WIRE)
    } else if law == MACRO_LAWS[1] {
        let bay = Bayerer { t_on: t_on_s.clamp(0.1, 60.0), i_foot: i_foot.max(0.1), v_class: v_class.max(100.0), d_um: d_wire.max(10.0) };
        bay.cycles_scaled(dt_k, t_min, Bayerer::K_SI_IGBT)
    } else if law == MACRO_LAWS[2] {
        Lesit::default().cycles(dt_k, t_mean_k)
    } else if law == MACRO_LAWS[3] {
        let sref = SolderRef { n_ref: 3000.0, dt_ref: 165.0, f_ref: 24.0, tmax_ref: 398.15 };
        sref.cycles(&NorrisLandzberg::SAC, dt_k, 2.0, t_max)
    } else {
        cm_n_ref.max(1.0) * (cm_dt_ref.max(1.0) / dt_k).powf(cm_exp)
    }
}

/// Evaluate `"LUT duty histogram"` mode directly from a 1D or 2D lookup table (works on single-case
/// or multi-case runs without requiring multiple simulated cases).
pub fn evaluate_lut_histogram(p: &P) -> Result<Report, String> {
    let lut_comp = p.text("lut_comp");
    let table_name = p.text("table_name");
    let table = resolve_mission_table(p.project, &lut_comp, &table_name).ok_or_else(|| {
        format!(
            "LUT duty histogram mode needs a valid ctl_lut1d / ctl_lut2d component ('{lut_comp}') or project TableAsset ('{table_name}')"
        )
    })?;

    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);
    let law = p.choice("lut_law");
    let cm_n_ref = p.num("cm_n_ref")?.max(1.0);
    let cm_dt_ref = p.num("cm_dt_ref")?.max(1.0);
    let cm_exp = p.num("cm_exp")?;
    let l_ref_h = p.num("aging_l_ref")?.max(1.0);
    let t_ref_k = p.num("aging_t_ref_c")? + 273.15;
    let ea_ev = p.num("aging_ea_ev")?;
    let v_exp = p.num("aging_v_exp")?;
    let sf = p.num("sn_sf")?.max(1.0);
    let b_exp = p.num("sn_b")?;
    let su = p.num("sn_su")?.max(1.0);

    let mut annual_damage = 0.0_f64;
    let mut total_bins = 0usize;
    let mut total_events = 0.0_f64;
    let mut total_hours = 0.0_f64;
    let source_desc: String;

    if law == LUT_HISTOGRAM_LAWS[0] {
        // Thermal cycling histogram: 1D (dT_K -> cycles/yr) or 2D (dT_K, T_min_C -> cycles/yr)
        match &table {
            MissionTable::Lut1D { xs, ys, source } => {
                source_desc = source.clone();
                for (&dt, &cyc_yr) in xs.iter().zip(ys.iter()) {
                    if dt > 0.0 && cyc_yr > 0.0 {
                        let nf = cm_n_ref * (cm_dt_ref / dt).powf(cm_exp);
                        if nf.is_finite() && nf > 0.0 {
                            annual_damage += cyc_yr / nf;
                        }
                        total_events += cyc_yr;
                        total_bins += 1;
                    }
                }
            }
            MissionTable::Lut2D { xs, ys, z, source } => {
                source_desc = source.clone();
                let ny = ys.len();
                let bay = Bayerer {
                    t_on: p.num("macro_ton")?.clamp(0.1, 60.0),
                    i_foot: p.num("macro_i_foot")?.max(0.1),
                    v_class: p.num("macro_v_class")?.max(100.0),
                    d_um: p.num("macro_d_wire")?.max(10.0),
                };
                for (i, &dt) in xs.iter().enumerate() {
                    for (j, &tmin_c) in ys.iter().enumerate() {
                        let cyc_yr = z[i * ny + j];
                        if dt > 0.0 && cyc_yr > 0.0 {
                            let nf = bay.cycles(dt, (tmin_c + 273.15).max(150.0));
                            if nf.is_finite() && nf > 0.0 {
                                annual_damage += cyc_yr / nf;
                            }
                            total_events += cyc_yr;
                            total_bins += 1;
                        }
                    }
                }
            }
        }
    } else if law == LUT_HISTOGRAM_LAWS[1] {
        // Arrhenius aging histogram: 1D (T_C -> h/yr) or 2D (T_C, V/V_rated -> h/yr)
        match &table {
            MissionTable::Lut1D { xs, ys, source } => {
                source_desc = source.clone();
                for (&t_c, &hrs) in xs.iter().zip(ys.iter()) {
                    if hrs > 0.0 {
                        let lh = arrhenius_life(l_ref_h, t_ref_k, (t_c + 273.15).max(150.0), ea_ev);
                        if lh.is_finite() && lh > 0.0 {
                            annual_damage += hrs / lh;
                        }
                        total_hours += hrs;
                        total_bins += 1;
                    }
                }
            }
            MissionTable::Lut2D { xs, ys, z, source } => {
                source_desc = source.clone();
                let ny = ys.len();
                for (i, &t_c) in xs.iter().enumerate() {
                    for (j, &v_rat) in ys.iter().enumerate() {
                        let hrs = z[i * ny + j];
                        if hrs > 0.0 {
                            let vfac = if v_exp != 0.0 && v_rat > 0.0 { v_rat.max(0.25).powf(-v_exp) } else { 1.0 };
                            let lh = arrhenius_life(l_ref_h, t_ref_k, (t_c + 273.15).max(150.0), ea_ev) * vfac;
                            if lh.is_finite() && lh > 0.0 {
                                annual_damage += hrs / lh;
                            }
                            total_hours += hrs;
                            total_bins += 1;
                        }
                    }
                }
            }
        }
    } else {
        // Stress S-N histogram: 1D (sigma_a_Pa -> cycles/yr) or 2D (sigma_a_Pa, sigma_m_Pa -> cycles/yr)
        let mut curve = SnCurve::basquin(sf, b_exp.min(-1e-4));
        curve.su = su;
        curve.mean = MeanStress::Goodman;
        match &table {
            MissionTable::Lut1D { xs, ys, source } => {
                source_desc = source.clone();
                for (&sa, &cyc_yr) in xs.iter().zip(ys.iter()) {
                    if sa > 0.0 && cyc_yr > 0.0 {
                        let nf = curve.life(sa, 0.0);
                        if nf.is_finite() && nf > 0.0 {
                            annual_damage += cyc_yr / nf;
                        }
                        total_events += cyc_yr;
                        total_bins += 1;
                    }
                }
            }
            MissionTable::Lut2D { xs, ys, z, source } => {
                source_desc = source.clone();
                let ny = ys.len();
                for (i, &sa) in xs.iter().enumerate() {
                    for (j, &sm) in ys.iter().enumerate() {
                        let cyc_yr = z[i * ny + j];
                        if sa > 0.0 && cyc_yr > 0.0 {
                            let nf = curve.life(sa, sm);
                            if nf.is_finite() && nf > 0.0 {
                                annual_damage += cyc_yr / nf;
                            }
                            total_events += cyc_yr;
                            total_bins += 1;
                        }
                    }
                }
            }
        }
    }

    let op_h_yr = if total_hours > 0.0 { total_hours } else { spec.op_hours_per_year };
    let mut eff_spec = spec;
    eff_spec.op_hours_per_year = op_h_yr;
    let life_yr = if annual_damage > 0.0 { 1.0 / annual_damage } else { f64::INFINITY };
    let life_h = if life_yr.is_finite() { life_yr * op_h_yr } else { f64::INFINITY };

    let mut r = Report::default();
    let proj = project_from_life_h(
        annual_damage,
        op_h_yr * 3600.0,
        life_h * eff_spec.duty_factor,
        life_yr,
        if total_events > 0.0 { Some(total_events) } else { None },
        &eff_spec,
    );
    emit_projection(&mut r, &proj, op_h_yr * 3600.0, true);
    r.m("histogram bins evaluated", total_bins as f64, "-");
    if total_events > 0.0 {
        r.m("annual cycles", total_events, "cycles/yr");
    }
    if total_hours > 0.0 {
        r.m("annual duty hours", total_hours, "h/yr");
    }
    r.note = format!("LUT duty histogram from {source_desc} ({law}): {total_bins} active bins");
    Ok(r)
}

/// Evaluate one `ctl_life_mission` component across a slice of finished `CaseResult`s.
pub fn evaluate_mission_multi(project: &Project, comp: &Component, results: &[CaseResult]) -> Result<Report, String> {
    let p = P { comp, project, case: 0 };
    let mode = p.choice("mode");
    if mode == MISSION_MODES[1] {
        return evaluate_lut_histogram(&p);
    }
    if results.is_empty() {
        return Err("no case results available for multi-case mission combiner".into());
    }

    let target = p.text("target_monitor");
    if target.trim().is_empty() {
        return Err("multi-case mission combiner requires 'target_monitor' (name of a ctl_life_* component)".into());
    }

    let spec = ProjectionSpec::from_p(&p, 3.0, 0.50);
    let table = resolve_mission_table(project, &p.text("lut_comp"), &p.text("table_name"));
    let (raw_w, w_source) = resolve_case_weights(
        project,
        results,
        table.as_ref(),
        &p.text("case_weights"),
        &p.text("case_x_param"),
        &p.text("case_y_param"),
    );

    let weight_mode = p.choice("weight_mode");
    let use_hours = weight_mode == MISSION_WEIGHT_MODES[1];
    let sum_w: f64 = raw_w.iter().copied().sum();
    if !(sum_w > 0.0) {
        return Err(format!("mission weights from {w_source} sum to zero"));
    }

    // Collect steady-state damage contribution from each case
    let mut d_yr_steady = 0.0_f64;
    let mut per_case_d = Vec::with_capacity(results.len());
    let mut valid_cases = 0usize;
    for (idx, res) in results.iter().enumerate() {
        let w = raw_w[idx];
        let d_rate = find_metric(res, &target, "damage rate");
        let d_ann = find_metric(res, &target, "annual damage");
        let contrib = if use_hours {
            let rate = d_rate.or_else(|| d_ann.map(|a| a / spec.op_hours_per_year)).unwrap_or(0.0);
            if d_rate.is_some() || d_ann.is_some() { valid_cases += 1; }
            w * rate
        } else {
            let frac = w / sum_w;
            let ann = d_ann.or_else(|| d_rate.map(|r| r * spec.op_hours_per_year)).unwrap_or(0.0);
            if d_ann.is_some() || d_rate.is_some() { valid_cases += 1; }
            frac * ann
        };
        per_case_d.push(contrib);
        d_yr_steady += contrib;
    }
    if valid_cases == 0 {
        return Err(format!(
            "target monitor '{target}' produced no 'annual damage' or 'damage rate' metrics in any case"
        ));
    }

    // Inter-case macro thermal swings along ordered regime sequence
    let mut d_transitions = 0.0_f64;
    let mut max_macro_dt = 0.0_f64;
    let mut macro_cycles_counted = 0.0_f64;
    let t_q = p.text("t_meas");
    let macro_rate_yr = p.num("macro_cycles_per_year")?.max(0.0);
    if !t_q.trim().is_empty() && macro_rate_yr > 0.0 && results.len() >= 2 {
        let t_unit = p.choice("t_unit");
        let mut case_temps = Vec::with_capacity(results.len());
        for res in results {
            if let Ok((_, meta, vals)) = find_channel(res, &t_q) {
                let tk = to_kelvin(vals, &meta.unit, &t_unit);
                // Representative steady-state temperature = mean of final half of the run
                let half = tk.len() / 2;
                let slice = &tk[half..];
                let mean_t = if !slice.is_empty() {
                    slice.iter().sum::<f64>() / slice.len() as f64
                } else {
                    298.15
                };
                case_temps.push(mean_t);
            } else {
                case_temps.push(f64::NAN);
            }
        }
        if case_temps.iter().all(|v| v.is_finite()) {
            let seq_raw = parse_num_list(&p.text("regime_sequence"));
            let seq_idx: Vec<usize> = if seq_raw.len() >= 2 {
                seq_raw
                    .iter()
                    .map(|&v| (v.round().max(1.0) as usize).saturating_sub(1).min(results.len() - 1))
                    .collect()
            } else {
                // Default closed loop visiting every regime in ascending order and returning to regime 1
                let mut v: Vec<usize> = (0..results.len()).collect();
                v.push(0);
                v
            };
            let seq_temps: Vec<f64> = seq_idx.iter().map(|&i| case_temps[i]).collect();
            let macro_gate = p.num("macro_gate")?.max(0.0);
            let macro_rf = rainflow::rainflow_periodic(&seq_temps, macro_gate);
            let macro_law = p.choice("macro_law");
            let t_on = p.num("macro_ton")?;
            let i_foot = p.num("macro_i_foot")?;
            let v_class = p.num("macro_v_class")?;
            let d_wire = p.num("macro_d_wire")?;
            let cm_n_ref = p.num("cm_n_ref")?;
            let cm_dt_ref = p.num("cm_dt_ref")?;
            let cm_exp = p.num("cm_exp")?;
            for c in &macro_rf {
                if c.range > macro_gate {
                    max_macro_dt = max_macro_dt.max(c.range);
                    macro_cycles_counted += c.count;
                    let nf = macro_cycle_life(
                        &macro_law,
                        c.range,
                        c.mean,
                        t_on,
                        i_foot,
                        v_class,
                        d_wire,
                        cm_n_ref,
                        cm_dt_ref,
                        cm_exp,
                    );
                    if nf.is_finite() && nf > 0.0 {
                        d_transitions += macro_rate_yr * c.count / nf;
                    }
                }
            }
        }
    }

    let d_yr_total = d_yr_steady + d_transitions;
    let op_h_yr = if use_hours { sum_w } else { spec.op_hours_per_year };
    let mut eff_spec = spec;
    eff_spec.op_hours_per_year = op_h_yr;
    let life_yr = if d_yr_total > 0.0 { 1.0 / d_yr_total } else { f64::INFINITY };
    let life_h = if life_yr.is_finite() { life_yr * op_h_yr } else { f64::INFINITY };

    let mut r = Report::default();
    let proj = project_from_life_h(
        d_yr_total,
        op_h_yr * 3600.0,
        life_h * eff_spec.duty_factor,
        life_yr,
        None,
        &eff_spec,
    );
    emit_projection(&mut r, &proj, op_h_yr * 3600.0, true);
    r.m("steady-state annual damage", d_yr_steady, "1/yr");
    r.m("inter-case transition damage", d_transitions, "1/yr");
    if max_macro_dt > 0.0 {
        r.m("macro temperature swing", max_macro_dt, "K");
        r.m("macro cycles per trip", macro_cycles_counted, "-");
    }
    r.m("cases combined", results.len() as f64, "-");
    for (idx, &dc) in per_case_d.iter().enumerate() {
        let share = if d_yr_total > 0.0 { dc / d_yr_total } else { 0.0 };
        r.m(&format!("case {} damage share", idx + 1), share, "-");
    }
    let trans_pct = if d_yr_total > 0.0 { 100.0 * d_transitions / d_yr_total } else { 0.0 };
    r.note = format!(
        "multi-case mission combining '{target}' across {} cases via {w_source}; transition share = {trans_pct:.1}%",
        results.len()
    );
    Ok(r)
}

/// Single-case fallback entry point called from [`crate::life::monitor::evaluate`].
/// In `"LUT duty histogram"` mode, evaluates immediately; in `"Multi-case weighted"` mode with
/// a single active case, evaluates on `[res]`, otherwise emits a clean note awaiting
/// [`finalize_mission_profiles`].
pub fn evaluate_mission_single(p: &P, res: &CaseResult) -> Result<Report, String> {
    if p.choice("mode") == MISSION_MODES[1] {
        return evaluate_lut_histogram(p);
    }
    let active_cases = p.project.cases.cases.iter().filter(|c| c.active).count().max(1);
    if active_cases <= 1 {
        return evaluate_mission_multi(p.project, p.comp, std::slice::from_ref(res));
    }
    let mut r = Report::default();
    r.note = format!(
        "awaiting multi-case mission aggregation across {active_cases} active cases (run all cases / finalize_mission_profiles)"
    );
    Ok(r)
}

/// Post-process all `ctl_life_mission` components across a completed set of multi-case `results`:
/// combines weighted per-case annual damage rates and inter-case macro thermal swings, attaches
/// the finalized mission metrics to every `CaseResult` in `results` (replacing any single-case
/// placeholders), and returns summary log lines.
pub fn finalize_mission_profiles(project: &Project, results: &mut [CaseResult]) -> Vec<String> {
    let mut log = vec![];
    if results.is_empty() {
        return log;
    }
    let missions: Vec<&Component> = project
        .components
        .iter()
        .filter(|c| c.kind == "ctl_life_mission")
        .collect();
    if missions.is_empty() {
        return log;
    }
    for c in missions {
        // Only evaluate on non-errored case results
        let ok_results: Vec<CaseResult> = results.iter().filter(|r| r.error.is_none()).cloned().collect();
        match evaluate_mission_multi(project, c, &ok_results) {
            Ok(rep) => {
                for r in results.iter_mut() {
                    r.metrics.retain(|(comp, _, _, _)| comp != &c.name);
                    for (n, v, u) in &rep.metrics {
                        r.metrics.push((c.name.clone(), n.clone(), *v, u.clone()));
                    }
                }
                let show = |n: &str| rep.get(n).map(|v| format!("{n} {}", fmt_num(v)));
                let parts: Vec<String> = [
                    "annual damage",
                    "estimated operating life",
                    "B10 life (yr)",
                    "inter-case transition damage",
                ]
                .iter()
                .filter_map(|n| show(n))
                .collect();
                let line = format!(
                    "life mission {}: {}{}",
                    c.name,
                    parts.join(", "),
                    if rep.note.is_empty() { String::new() } else { format!(" ({})", rep.note) }
                );
                if let Some(first) = results.first_mut() {
                    first.log.push(line.clone());
                }
                log.push(line);
            }
            Err(e) => {
                let line = format!("warning: life mission {}: {e}", c.name);
                if let Some(first) = results.first_mut() {
                    first.log.push(line.clone());
                }
                log.push(line);
            }
        }
    }
    log
}
