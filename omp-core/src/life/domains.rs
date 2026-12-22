//! Cross-domain lifecycle and degradation engines:
//! - [`evaluate_creep`] (`ctl_life_creep`): high-temperature creep rupture (Larson–Miller,
//!   Norton–Bailey + Monkman–Grant, Robinson life-fraction, and bilinear creep–fatigue interaction).
//! - [`evaluate_crack`] (`ctl_life_crack`): linear-elastic fracture mechanics (LEFM) fatigue crack
//!   growth (Paris–Erdogan, Walker $R$-ratio, Forman near-$K_{Ic}$) with geometry factor $Y(a/W)$.
//! - [`evaluate_gear`] (`ctl_life_gear`): gear tooth-root bending and Hertzian flank pitting
//!   durability wrapping [`crate::gears::iso6336::gear_fatigue_life_from_duty`].
//! - [`evaluate_wear`] (`ctl_life_wear`): Archard sliding wear and Knapp / Franc–Michel hydraulic
//!   cavitation erosion.

use std::f64::consts::PI;

use super::{LifeCrackParams, LifeGearParams, LifeWearParams};
use crate::gears::involute::InvoluteGearPair;
use crate::gears::iso6336::{
    RatingOptions, ev_helical_input_stage_preset, fzg_type_c_preset, gear_fatigue_life_from_duty, rate_gear_pair,
};
use crate::life::monitor::{Report, find_channel, series, to_kelvin};
use crate::life::presets::resolve_creep_preset;
use crate::life::project::{
    ProjectionSpec, emit_projection, project_from_life_h, project_startup_steady, project_window, select_window,
};
use crate::life::rainflow;
use crate::life::sn::SnCurve;
use crate::params::P;
use crate::run::CaseResult;

// ============================================================================
// 1. High-Temperature Creep Rupture & Creep-Fatigue Interaction (ctl_life_creep)
// ============================================================================

/// Creep rupture model choices for `ctl_life_creep`.
pub const CREEP_MODELS: &[&str] =
    &["Larson-Miller (Robinson life-fraction)", "Norton-Bailey + Monkman-Grant (strain & rupture)"];

/// Creep alloy presets for `ctl_life_creep` (Larson–Miller & Norton–Bailey open-literature fits).
pub const CREEP_ALLOYS: &[&str] =
    &["316 Stainless Steel", "P91 Cr-Mo Ferritic Steel", "Inconel-class Ni Superalloy", "Custom"];

/// Larson–Miller creep rupture time $t_r(\sigma, T)$ [h] (Larson & Miller 1952, *Trans. ASME* 74, 765):
/// $$\text{LMP}(\sigma) = a_0 - a_1 \log_{10}(\sigma / \text{MPa}), \qquad
/// t_r = 10^{\text{LMP}(\sigma)/T - C_{\text{LM}}}\;[\text{h}]$$
pub fn larson_miller_rupture_h(sigma_pa: f64, t_k: f64, c_lm: f64, a0: f64, a1: f64) -> f64 {
    let s_mpa = (sigma_pa.abs() * 1e-6).max(0.1);
    if !(t_k > 100.0) || !(sigma_pa.abs() > 0.0) {
        return f64::INFINITY;
    }
    let lmp = a0 - a1 * s_mpa.log10();
    let exp10 = (lmp / t_k - c_lm).clamp(-20.0, 25.0);
    10.0_f64.powf(exp10)
}

/// Norton–Bailey secondary creep strain rate $\dot{\varepsilon}_c(\sigma, T)$ [1/h]
/// (Norton 1929): $\dot{\varepsilon}_c = A_c (\sigma / \text{MPa})^{n_c} \exp(-Q_c / (R T))$.
pub fn norton_creep_rate_per_h(sigma_pa: f64, t_k: f64, a_c: f64, n_c: f64, q_j_mol: f64) -> f64 {
    let s_mpa = sigma_pa.abs() * 1e-6;
    if !(s_mpa > 0.0) || !(t_k > 100.0) || !(a_c > 0.0) {
        return 0.0;
    }
    a_c * s_mpa.powf(n_c) * (-q_j_mol / (8.314462618 * t_k)).clamp(-500.0, 100.0).exp()
}

/// Monkman–Grant (1956) rupture time [h]: $t_r = C_{\text{MG}} / \dot{\varepsilon}_c^{m_{\text{MG}}}$.
pub fn monkman_grant_rupture_h(eps_dot_per_h: f64, c_mg: f64, m_mg: f64) -> f64 {
    if !(eps_dot_per_h > 0.0) || !(c_mg > 0.0) {
        return f64::INFINITY;
    }
    c_mg / eps_dot_per_h.powf(m_mg.max(0.1))
}

/// Bilinear creep–fatigue interaction effective damage (ASME Section III / Taira–Campbell envelope)
/// with envelope knee `(df0, dc0)` ($d_{f0} + d_{c0} \le 1$; `(0.5, 0.5)` is linear Miner $D_f + D_c$).
/// Failure occurs at `effective_damage >= 1.0`.
pub fn bilinear_creep_fatigue_damage(d_f: f64, d_c: f64, df0: f64, dc0: f64) -> f64 {
    let df = d_f.max(0.0);
    let dc = d_c.max(0.0);
    let kf = df0.clamp(0.05, 0.95);
    let kc = dc0.clamp(0.05, 0.95);
    if kf + kc >= 1.0 {
        return df + dc;
    }
    let seg_creep = dc + ((1.0 - kc) / kf) * df;
    let seg_fat = df + ((1.0 - kf) / kc) * dc;
    seg_creep.min(seg_fat)
}

fn creep_alloy_constants(alloy: &str, p: &P) -> Result<(f64, f64, f64, f64, f64, f64, f64), String> {
    let up_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
    let up_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
    if !up_name.trim().is_empty() || !up_json.trim().is_empty() {
        if let Some(cp) = resolve_creep_preset(&up_name, &up_json) {
            return Ok((cp.c_lm, cp.lmp_a0, cp.lmp_a1, cp.norton_a, cp.norton_n, cp.norton_q, cp.c_mg));
        }
    }
    // Returns (c_lm, a0, a1, a_norton_per_h, n_norton, q_j_mol, c_mg).
    // Open-literature fits calibrated so Norton-Bailey + Monkman-Grant (eps_dot * t_r = C_MG)
    // and Larson-Miller rupture times are mutually consistent across the operating envelope:
    // - 316 SS (Garofalo / NIMS / Monkman & Grant 1956): at 650 °C (923.15 K), 100 MPa ->
    //   LMP = 21 500 -> t_r,LM = 1 949 h; eps_dot = 4.07e-5 /h -> t_r,MG = 1 965 h (C_MG = 0.08).
    // - P91 9Cr-1Mo ferritic steel (NIMS / Kimura): at 600 °C (873.15 K), 120 MPa ->
    //   LMP = 25 896 -> t_r,LM = 45 534 h; eps_dot = 1.32e-6 /h -> t_r,MG = 45 540 h (C_MG = 0.06).
    // - Inconel-class Ni superalloy: at 700 °C (973.15 K), 400 MPa ->
    //   LMP = 23 628 -> t_r,LM = 19 072 h; eps_dot = 2.63e-6 /h -> t_r,MG = 19 020 h (C_MG = 0.05)
    //   (and at 750 °C, 400 MPa -> t_r,LM = 1 241 h, t_r,MG = 2 162 h).
    if alloy == CREEP_ALLOYS[0] {
        Ok((20.0, 32700.0, 5600.0, 5.2e2, 5.5, 320e3, 0.08))
    } else if alloy == CREEP_ALLOYS[1] {
        Ok((25.0, 36500.0, 5100.0, 5.7e5, 6.2, 410e3, 0.06))
    } else if alloy == CREEP_ALLOYS[2] {
        Ok((20.0, 38200.0, 5600.0, 5.4, 5.0, 360e3, 0.05))
    } else {
        Ok((
            p.num("c_lm")?,
            p.num("lmp_a0")?,
            p.num("lmp_a1")?,
            p.num("norton_a")?,
            p.num("norton_n")?,
            p.num("norton_q")?,
            p.num("c_mg")?,
        ))
    }
}

/// Evaluate `ctl_life_creep` monitor on a finished simulation result.
pub fn evaluate_creep(p: &P, res: &CaseResult) -> Result<Report, String> {
    let t_skip = p.num("t_skip")?;
    let (_, _, sv) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, ys) = series(&res.time, sv, t_skip)?;
    let n_all = t_all.len();
    let (scale, offset) = (p.num("scale")?, p.num("offset")?);
    let sig_all: Vec<f64> = ys.iter().map(|v| v * scale + offset).collect();

    let t_q = p.text("t_meas");
    let t_unit = p.choice("t_unit");
    let tk_all: Vec<f64> = if !t_q.trim().is_empty() {
        let (_, mt, tv) = find_channel(res, &t_q)?;
        let (_, _, yt) = series(&res.time, tv, t_skip)?;
        to_kelvin(&yt, &mt.unit, &t_unit)
    } else {
        vec![p.num("t_const_c")? + 273.15; n_all]
    };

    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let sig = &sig_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("creep monitor needs a positive evaluation window".into());
    }

    let model = p.choice("model");
    let alloy = p.choice("alloy");
    let (c_lm, a0, a1, a_c, n_c, q_j, c_mg) = creep_alloy_constants(&alloy, p)?;
    let use_norton = model == CREEP_MODELS[1];

    // In Norton-Bailey mode, eps_dot comes from Norton's law and t_r = C_MG / eps_dot (Monkman-Grant).
    // In Larson-Miller mode, t_r comes from Larson-Miller (c_lm, a0, a1) and the consistent
    // Monkman-Grant secondary creep rate is eps_dot = C_MG / t_r (so eps_creep = C_MG * D_creep,
    // independent of Norton constants).
    let rate_and_tr = |sig: f64, tk: f64| -> (f64, f64) {
        if use_norton {
            let eps_dot = norton_creep_rate_per_h(sig, tk, a_c, n_c, q_j);
            let tr = monkman_grant_rupture_h(eps_dot, c_mg, 1.0);
            (eps_dot, tr)
        } else {
            let tr = larson_miller_rupture_h(sig, tk, c_lm, a0, a1);
            let eps_dot = if tr.is_finite() && tr > 0.0 && c_mg > 0.0 { c_mg / tr } else { 0.0 };
            (eps_dot, tr)
        }
    };
    // Robinson creep damage, creep strain and cumulative damage history of a `(t, sigma, T)` record
    let integrate_creep = |t: &[f64], sig: &[f64], tk: &[f64]| -> (f64, f64, Vec<f64>) {
        let (mut d_creep, mut eps_creep) = (0.0, 0.0);
        let mut hist = vec![0.0; t.len()];
        let (mut e0, mut tr0) = rate_and_tr(sig[0], tk[0]);
        for k in 1..t.len() {
            let (e1, tr1) = rate_and_tr(sig[k], tk[k]);
            let dt_h = (t[k] - t[k - 1]).max(0.0) / 3600.0;
            let r0 = if tr0.is_finite() && tr0 > 0.0 { 1.0 / tr0 } else { 0.0 };
            let r1 = if tr1.is_finite() && tr1 > 0.0 { 1.0 / tr1 } else { 0.0 };
            d_creep += 0.5 * (r0 + r1) * dt_h;
            eps_creep += 0.5 * (e0 + e1) * dt_h;
            hist[k] = d_creep;
            e0 = e1;
            tr0 = tr1;
        }
        (d_creep, eps_creep, hist)
    };
    let (d_creep, eps_creep, hist) = integrate_creep(t, sig, tk);

    // Optional bilinear creep-fatigue interaction
    let include_fat = p.boolean("include_fatigue");
    let curve_fat = if include_fat { Some(SnCurve::basquin(p.num("sf")?, p.num("b")?)) } else { None };
    let d_fat = match &curve_fat {
        Some(curve) => {
            let cyc = if win.periodic { rainflow::rainflow_periodic(sig, 0.0) } else { rainflow::rainflow(sig, 0.0) };
            curve.miner(&cyc)
        }
        None => 0.0,
    };
    let (df0, dc0) = (p.num("cf_df0")?, p.num("cf_dc0")?);
    let d_eff = if include_fat { bilinear_creep_fatigue_damage(d_fat, d_creep, df0, dc0) } else { d_creep };
    // One-time startup part [0, t_split] of a "Startup + steady state" window, in the same damage measure
    let d_eff_startup = win.startup_split.map(|split| {
        let (dc, _, _) = integrate_creep(&t_all[..=split], &sig_all[..=split], &tk_all[..=split]);
        match &curve_fat {
            Some(curve) => {
                let df = curve.miner(&rainflow::rainflow(&sig_all[..=split], 0.0));
                bilinear_creep_fatigue_damage(df, dc, df0, dc0)
            }
            None => dc,
        }
    });

    let mut r = Report {
        hist_name: "creep damage".into(),
        hist_unit: "-".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    let proj = project_window(d_eff_startup, d_eff, span_s, None, &spec);
    emit_projection(&mut r, &proj, span_s, true);
    r.m("creep damage (Robinson)", d_creep, "-");
    r.m("creep strain", eps_creep * 100.0, "%");
    if include_fat {
        r.m("fatigue damage", d_fat, "-");
        r.m("creep-fatigue interaction damage", d_eff, "-");
    }
    r.m("peak stress", sig.iter().map(|v| v.abs()).fold(0.0, f64::max), "Pa");
    r.m("peak temperature", tk.iter().copied().fold(f64::MIN, f64::max), "K");
    r.note = format!("{model} ({alloy})");
    Ok(r)
}

// ============================================================================
// 2. LEFM Fatigue Crack Growth (ctl_life_crack)
// ============================================================================

/// Crack-growth law choices for `ctl_life_crack`.
pub const CRACK_LAWS: &[&str] = &["Paris-Erdogan", "Walker (R-ratio)", "Forman (near K_Ic)"];

/// Crack geometry factor $Y(a/W)$ presets for `ctl_life_crack`.
pub const CRACK_GEOMS: &[&str] = &[
    "Edge crack (SENT)",
    "Center crack (CCT)",
    "Infinite plate (Y = 1.0)",
    "Surface semi-elliptical (Y = 1.12)",
    "Custom constant Y",
];

/// Input channel type for `ctl_life_crack`.
pub const CRACK_INPUTS: &[&str] = &["Far-field stress [Pa]", "Direct ΔK [MPa·√m]"];

/// LEFM geometry correction factor $Y(a/W)$ (Tada–Paris–Irwin / Feddersen).
pub fn geometry_factor_y(geom: &str, a_m: f64, width_m: f64, y_custom: f64) -> f64 {
    if geom == CRACK_GEOMS[2] {
        return 1.0;
    }
    if geom == CRACK_GEOMS[3] {
        return 1.12;
    }
    if geom == CRACK_GEOMS[4] {
        return y_custom.max(0.1);
    }
    let w = width_m.max(1e-6);
    if geom == CRACK_GEOMS[1] {
        // Center crack (CCT): Feddersen secant formula Y = sqrt(sec(pi * a / W)), half-crack a < W/2
        let xi = (2.0 * a_m / w).clamp(0.0, 0.94);
        (1.0 / (0.5 * PI * xi).cos().max(1e-4)).sqrt()
    } else {
        // Single-edge notch tension (SENT): Tada–Paris–Irwin polynomial
        let xi = (a_m / w).clamp(0.0, 0.70);
        1.12 - 0.231 * xi + 10.55 * xi.powi(2) - 21.72 * xi.powi(3) + 30.39 * xi.powi(4)
    }
}

/// Crack growth increment per cycle $da/dN$ [m/cycle] given $\Delta K$ [$\text{MPa}\sqrt{\text{m}}$],
/// stress ratio $R$, Paris `c_paris` [$\text{m/cycle}/(\text{MPa}\sqrt{\text{m}})^m$], exponent `m_exp`,
/// threshold `dk_th` [$\text{MPa}\sqrt{\text{m}}$], fracture toughness `k_ic` [$\text{MPa}\sqrt{\text{m}}$],
/// and Walker exponent `walker_gamma`.
pub fn crack_dadn(
    law: &str,
    dk_mpa_m: f64,
    r_ratio: f64,
    c_paris: f64,
    m_exp: f64,
    dk_th: f64,
    k_ic: f64,
    walker_gamma: f64,
) -> f64 {
    if !(dk_mpa_m > dk_th) || !(c_paris > 0.0) {
        return 0.0;
    }
    let r = r_ratio.clamp(0.0, 0.92);
    if law == CRACK_LAWS[1] {
        // Walker (1970): dK_eff = dK / (1 - R)^(1 - gamma)
        let dk_eff = dk_mpa_m / (1.0 - r).powf(1.0 - walker_gamma.clamp(0.0, 1.0));
        c_paris * dk_eff.powf(m_exp)
    } else if law == CRACK_LAWS[2] {
        // Forman (1967): da/dN = C * dK^m / ((1 - R) * K_Ic - dK)
        let denom = (1.0 - r) * k_ic.max(1.0) - dk_mpa_m;
        if denom <= 1e-6 {
            return f64::INFINITY;
        }
        c_paris * dk_mpa_m.powf(m_exp) / denom
    } else {
        // Paris-Erdogan (1963)
        c_paris * dk_mpa_m.powf(m_exp)
    }
}

/// Evaluate `ctl_life_crack` monitor on a finished simulation result.
pub fn evaluate_crack(p: &P, res: &CaseResult) -> Result<Report, String> {
    let cp = LifeCrackParams::try_read(p)?;
    let t_skip = cp.t_skip;
    let (_, _, vals) = find_channel(res, &cp.meas)?;
    let (off, t_all, y_all) = series(&res.time, vals, t_skip)?;
    let (scale, offset) = (cp.scale, cp.offset);
    let sig_all: Vec<f64> = y_all.iter().map(|v| v * scale + offset).collect();

    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let sig = &sig_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("crack growth monitor needs a positive evaluation window".into());
    }

    let law = cp.law;
    let geom = cp.geometry;
    let input_mode = cp.input_mode;
    let direct_dk = input_mode == CRACK_INPUTS[1];

    let a0 = cp.a0_m;
    let a_max = cp.a_max_m;
    let width = cp.width_m;
    let y_custom = cp.y_const;
    let c_paris = cp.c_paris;
    let m_exp = cp.m_exp;
    let dk_th = cp.dk_th.max(0.0);
    let k_ic = cp.k_ic;
    let w_gamma = cp.walker_gamma;
    let gate = cp.gate.max(0.0);

    if !(a0 > 0.0) || !(a_max > a0) {
        return Err("initial crack length a0 must be positive and smaller than a_max".into());
    }

    let cycles = if win.periodic { rainflow::rainflow_periodic(sig, gate) } else { rainflow::rainflow(sig, gate) };
    let total_c = rainflow::total_count(&cycles);

    // Helper: advance crack length over one pass of the rainflow cycles `cyc`
    let step_one_block = |cyc: &[rainflow::Cycle], a_cur: f64| -> (f64, bool, f64) {
        let mut a = a_cur;
        let mut fractured = false;
        let mut max_dk = 0.0_f64;
        for c in cyc {
            let (dk_mpa, k_max_mpa, r_ratio) = if direct_dk {
                let dk = c.range.max(0.0);
                let kmax = (c.mean + 0.5 * c.range).max(dk);
                let r = if kmax > 0.0 { ((kmax - dk) / kmax).clamp(0.0, 0.92) } else { 0.0 };
                (dk, kmax, r)
            } else {
                // Only tensile stress opening grows a Mode-I crack (clip compressive portion at 0)
                let s_max = (c.mean + 0.5 * c.range).max(0.0);
                let s_min = (c.mean - 0.5 * c.range).max(0.0);
                let ds_mpa = (s_max - s_min) * 1e-6;
                let y = geometry_factor_y(&geom, a, width, y_custom);
                let fac = y * (PI * a).sqrt();
                let dk = ds_mpa * fac;
                let kmax = (s_max * 1e-6) * fac;
                let r = if s_max > 0.0 { (s_min / s_max).clamp(0.0, 0.92) } else { 0.0 };
                (dk, kmax, r)
            };
            max_dk = max_dk.max(dk_mpa);
            if k_max_mpa >= k_ic || a >= a_max {
                fractured = true;
                break;
            }
            let dadn = crack_dadn(&law, dk_mpa, r_ratio, c_paris, m_exp, dk_th, k_ic, w_gamma);
            if !dadn.is_finite() {
                fractured = true;
                break;
            }
            a += c.count * dadn;
            if a >= a_max {
                fractured = true;
                break;
            }
        }
        (a, fractured, max_dk)
    };

    // One-time startup part [0, t_split] of a "Startup + steady state" window: it advances the crack once, the
    // cycles of the final period then repeat from the crack length it leaves (a fracture in it ends the life)
    let (a_start, fractured_in_startup) = match win.startup_split {
        Some(split) => {
            let cyc0 = rainflow::rainflow(&sig_all[..=split], gate);
            let (a_s, frac, _) = step_one_block(&cyc0, a0);
            (a_s, frac)
        }
        None => (a0, false),
    };

    // Single-run crack-length history
    let mut a_run = a_start;
    let mut hist = vec![a_start; n];
    let mut max_dk_run = 0.0_f64;
    let mut fractured_in_run = fractured_in_startup;
    let mut by_end: Vec<(usize, &rainflow::Cycle)> = cycles.iter().map(|c| (c.end.min(n - 1), c)).collect();
    by_end.sort_by_key(|x| x.0);
    let mut cursor = 0usize;
    for (end_idx, c) in by_end {
        while cursor < end_idx {
            hist[cursor] = a_run;
            cursor += 1;
        }
        if !fractured_in_run {
            let (dk_mpa, k_max_mpa, r_ratio) = if direct_dk {
                let dk = c.range.max(0.0);
                let kmax = (c.mean + 0.5 * c.range).max(dk);
                let r = if kmax > 0.0 { ((kmax - dk) / kmax).clamp(0.0, 0.92) } else { 0.0 };
                (dk, kmax, r)
            } else {
                let s_max = (c.mean + 0.5 * c.range).max(0.0);
                let s_min = (c.mean - 0.5 * c.range).max(0.0);
                let ds_mpa = (s_max - s_min) * 1e-6;
                let y = geometry_factor_y(&geom, a_run, width, y_custom);
                let fac = y * (PI * a_run).sqrt();
                (ds_mpa * fac, (s_max * 1e-6) * fac, if s_max > 0.0 { (s_min / s_max).clamp(0.0, 0.92) } else { 0.0 })
            };
            max_dk_run = max_dk_run.max(dk_mpa);
            if k_max_mpa >= k_ic || a_run >= a_max {
                fractured_in_run = true;
            } else {
                let dadn = crack_dadn(&law, dk_mpa, r_ratio, c_paris, m_exp, dk_th, k_ic, w_gamma);
                if !dadn.is_finite() {
                    fractured_in_run = true;
                } else {
                    a_run = (a_run + c.count * dadn).min(a_max);
                    if a_run >= a_max {
                        fractured_in_run = true;
                    }
                }
            }
        }
        hist[end_idx] = a_run;
    }
    while cursor < n {
        hist[cursor] = a_run;
        cursor += 1;
    }

    // Adaptive multi-block integration to fracture (a >= a_max or K_max >= K_Ic)
    let mut a_ext = a_start;
    let mut repeats_to_fail = 0.0_f64;
    let mut grew = false;
    let mut a_crit = a_max;
    for _ in 0..20000 {
        if fractured_in_startup {
            break;
        }
        let (a_next, frac, _) = step_one_block(&cycles, a_ext);
        let da = a_next - a_ext;
        if frac {
            a_crit = a_ext;
            grew = true;
            repeats_to_fail += if da > 0.0 { ((a_max - a_ext) / da).clamp(0.0, 1.0) } else { 0.0 };
            break;
        }
        if !(da > 0.0) {
            repeats_to_fail = f64::INFINITY;
            break;
        }
        grew = true;
        // Take adaptive step of ~1% remaining crack growth (using midpoint rate for accuracy)
        let target_da = (0.01 * (a_max - a0)).max(1e-9);
        let mult = (target_da / da).clamp(1.0, 1e9);
        if mult <= 1.5 {
            a_ext = a_next;
            repeats_to_fail += 1.0;
        } else {
            // Midpoint estimate
            let a_mid = (a_ext + 0.5 * mult * da).min(a_max);
            let (a_mid_next, mid_frac, _) = step_one_block(&cycles, a_mid);
            if mid_frac {
                // Shrink step so we resolve the exact critical crack length a_crit accurately
                let small_mult = (0.25 * mult).max(1.0);
                a_ext = (a_ext + small_mult * da).min(a_max);
                repeats_to_fail += small_mult;
            } else {
                let da_mid = (a_mid_next - a_mid).max(da);
                let step_mult = (target_da / da_mid).clamp(1.0, mult);
                a_ext = (a_ext + step_mult * da_mid).min(a_max);
                repeats_to_fail += step_mult;
            }
        }
        if repeats_to_fail > 1e14 {
            break;
        }
    }
    if !grew && !fractured_in_startup {
        repeats_to_fail = f64::INFINITY;
    }

    let life_h = if repeats_to_fail.is_finite() { repeats_to_fail * (span_s / 3600.0) } else { f64::INFINITY };
    let dmg = if repeats_to_fail.is_finite() && repeats_to_fail > 0.0 {
        1.0 / repeats_to_fail
    } else if fractured_in_run {
        1.0
    } else {
        0.0
    };
    let cycles_to_fracture = if repeats_to_fail.is_finite() { repeats_to_fail * total_c } else { f64::INFINITY };

    let mut r = Report {
        hist_name: "crack length".into(),
        hist_unit: "m".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    let cycles_span = if total_c > 0.0 { Some(total_c) } else { None };
    let proj = if fractured_in_startup {
        // the startup alone reaches fracture: no budget is left for the repeating period
        project_startup_steady(1.0, dmg, span_s, cycles_span, &spec)
    } else {
        project_from_life_h(dmg, span_s, life_h, repeats_to_fail, cycles_span, &spec)
    };
    emit_projection(&mut r, &proj, span_s, true);
    r.m("final crack length", a_run, "m");
    r.m("crack growth in run", (a_run - a0).max(0.0), "m");
    if win.startup_split.is_some() {
        r.m("crack growth in startup", (a_start - a0).max(0.0), "m");
    }
    r.m("critical crack length", a_crit, "m");
    r.m("max ΔK", max_dk_run, "MPa·√m");
    r.m("cycles counted", total_c, "-");
    if cycles_to_fracture.is_finite() {
        r.m("cycles to fracture", cycles_to_fracture, "cycles");
    }
    r.note = format!("{law} ({geom}): a0 = {:.2e} m -> {:.2e} m, max ΔK = {max_dk_run:.2} MPa·√m", a0, a_run);
    Ok(r)
}

// ============================================================================
// 3. Gear Tooth-Root Bending & Flank Pitting Monitor (ctl_life_gear)
// ============================================================================

/// Gear geometry presets for `ctl_life_gear`.
pub const GEAR_PRESETS: &[&str] = &["FZG Type-C Spur", "EV Helical Input Stage", "Custom"];

/// Evaluate `ctl_life_gear` monitor wrapping [`crate::gears::iso6336::gear_fatigue_life_from_duty`].
pub fn evaluate_gear(p: &P, res: &CaseResult) -> Result<Report, String> {
    let gp = LifeGearParams::try_read(p)?;
    let t_skip = gp.t_skip;
    let (_, _, tv) = find_channel(res, &gp.meas)?;
    let (off, t_all, yt) = series(&res.time, tv, t_skip)?;
    let n_all = t_all.len();
    let t_scale = gp.torque_scale;
    let torque_all: Vec<f64> = yt.iter().map(|v| v * t_scale).collect();

    let sp_q = gp.speed_meas;
    let rpm_all: Vec<f64> = if !sp_q.trim().is_empty() {
        let (_, _, sv) = find_channel(res, &sp_q)?;
        let (_, _, ys) = series(&res.time, sv, t_skip)?;
        let k = gp.speed_scale;
        ys.iter().map(|v| v * k).collect()
    } else {
        vec![gp.rpm; n_all]
    };

    let spec = ProjectionSpec::from_p(p, 2.5, 0.01); // ISO 6336 ratings correspond to ~1% failure probability (99% reliability)
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let torque = &torque_all[win.start..win.end];
    let rpm = &rpm_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) || n < 2 {
        return Err("gear monitor needs at least 2 samples and positive duration".into());
    }
    let dt_s = span_s / (n - 1) as f64;

    let preset = gp.preset;
    let pair = if preset == GEAR_PRESETS[0] {
        fzg_type_c_preset()
    } else if preset == GEAR_PRESETS[1] {
        ev_helical_input_stage_preset()
    } else {
        let z1 = gp.z1.max(6) as u32;
        let z2 = gp.z2.max(6) as u32;
        let mn_m = (gp.mn_mm * 1e-3).max(1e-4);
        let beta_deg = gp.helix_deg;
        let width_m = (gp.face_width_mm * 1e-3).max(1e-3);
        let mut g = if beta_deg.abs() > 1e-6 {
            InvoluteGearPair::helical(z1, z2, mn_m, beta_deg, width_m)
        } else {
            InvoluteGearPair::spur(z1, z2, mn_m, width_m)
        };
        g.mat1.sigma_fp_pa = gp.sigma_fp_mpa.max(50.0) * 1e6;
        g.mat1.sigma_hp_pa = gp.sigma_hp_mpa.max(100.0) * 1e6;
        g.mat2.sigma_fp_pa = g.mat1.sigma_fp_pa;
        g.mat2.sigma_hp_pa = g.mat1.sigma_hp_pa;
        g
    };

    let opts = RatingOptions {
        k_a: gp.k_a.max(1.0),
        accuracy_grade: gp.accuracy_grade.clamp(3, 12) as u8,
        ..RatingOptions::default()
    };

    let gf = gear_fatigue_life_from_duty(&pair, torque, rpm, dt_s, opts)?;
    let peak_t = torque.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let mean_rpm = rpm.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
    let peak_rating = rate_gear_pair(&pair, peak_t, mean_rpm.max(10.0), opts)?;

    // One-time startup part [0, t_split] of a "Startup + steady state" window: each failure mode spends its startup
    // damage once; the mode that runs out of budget first over the repeating final period governs
    let gf0 = match win.startup_split {
        Some(split) => {
            let dt0 = (t_all[split] - t_all[0]) / split as f64;
            Some(gear_fatigue_life_from_duty(&pair, &torque_all[..=split], &rpm_all[..=split], dt0, opts)?)
        }
        None => None,
    };
    let (db0, dc0) = gf0.as_ref().map_or((0.0, 0.0), |g| (g.damage_bending, g.damage_contact));
    let remaining_repeats = |d0: f64, d: f64| if d > 0.0 { (1.0 - d0).max(0.0) / d } else { f64::INFINITY };
    let bending_governs = remaining_repeats(db0, gf.damage_bending) <= remaining_repeats(dc0, gf.damage_contact);
    let (d0_gov, d_gov) = if bending_governs { (db0, gf.damage_bending) } else { (dc0, gf.damage_contact) };
    let gov_mode = if bending_governs { "tooth-root bending" } else { "flank pitting" };
    let repeats = remaining_repeats(d0_gov, d_gov);
    let hist: Vec<f64> = (0..n).map(|i| d_gov * i as f64 / (n - 1) as f64).collect();

    let mut r = Report {
        hist_name: "damage".into(),
        hist_unit: "-".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    let cycles_span = if gf.pinion_cycles > 0.0 { Some(gf.pinion_cycles) } else { None };
    let proj = if gf0.is_some() {
        project_startup_steady(d0_gov, d_gov, span_s, cycles_span, &spec)
    } else {
        project_from_life_h(d_gov, span_s, gf.governing_life_hours, repeats, cycles_span, &spec)
    };
    emit_projection(&mut r, &proj, span_s, true);
    r.m("root bending safety S_F", peak_rating.bending_pinion.safety_factor_sf, "-");
    r.m("contact safety S_H", peak_rating.safety_factor_sh1, "-");
    r.m("peak bending stress", gf.peak_sigma_f_pa, "Pa");
    r.m("peak contact stress", gf.peak_sigma_h_pa, "Pa");
    r.m("bending damage", gf.damage_bending, "-");
    r.m("contact damage", gf.damage_contact, "-");
    r.m("pinion cycles", gf.pinion_cycles, "-");
    r.note = format!(
        "{preset}: governing = {gov_mode}, S_F = {:.2}, S_H = {:.2}",
        peak_rating.bending_pinion.safety_factor_sf, peak_rating.safety_factor_sh1
    );
    Ok(r)
}

// ============================================================================
// 4. Sliding Wear (Archard) & Hydraulic Cavitation Erosion (ctl_life_wear)
// ============================================================================

/// Wear / erosion model choices for `ctl_life_wear`.
pub const WEAR_MODELS: &[&str] = &["Archard sliding wear", "Cavitation erosion (Knapp / Franc-Michel)"];

/// Water saturation vapor pressure $p_v(T)$ [Pa] via Antoine/Buck correlation for $T \in [273, 473]\text{ K}$.
pub fn water_vapor_pressure_pa(t_k: f64) -> f64 {
    let tc = (t_k - 273.15).clamp(0.01, 200.0);
    // Buck (1981) saturation vapor pressure [kPa] -> Pa
    611.21 * ((18.678 - tc / 234.5) * (tc / (257.14 + tc))).exp()
}

/// Evaluate `ctl_life_wear` monitor on a finished simulation result.
pub fn evaluate_wear(p: &P, res: &CaseResult) -> Result<Report, String> {
    let wp = LifeWearParams::try_read(p)?;
    let model = wp.model;
    let t_skip = wp.t_skip;
    let (_, _, mv) = find_channel(res, &wp.meas)?;
    let (off, t_all, y_main) = series(&res.time, mv, t_skip)?;
    let n_all = t_all.len();
    let (scale, offset) = (wp.scale, wp.offset);
    let main_all: Vec<f64> = y_main.iter().map(|v| v * scale + offset).collect();

    // Optional velocity channel (sliding speed for Archard; flow velocity for cavitation)
    let v_q = wp.vel_meas;
    let vel_all: Vec<f64> = if !v_q.trim().is_empty() {
        let (_, _, vv) = find_channel(res, &v_q)?;
        let (_, _, yv) = series(&res.time, vv, t_skip)?;
        let k = wp.vel_scale;
        yv.iter().map(|v| (v * k).abs()).collect()
    } else {
        vec![wp.v_const.abs(); n_all]
    };

    let spec = ProjectionSpec::from_p(p, 2.5, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let main_sig = &main_all[win.start..win.end];
    let vel = &vel_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("wear monitor needs a positive evaluation window".into());
    }

    let h_lim = wp.wear_limit_m;
    if !(h_lim > 0.0) {
        return Err("allowable wear / erosion depth limit must be positive".into());
    }

    if model == WEAR_MODELS[0] {
        // Archard (1953) sliding wear: V = (K / H) * int |F_n| * |v_s| dt, h = V / A
        let k_arch = wp.archard_k;
        let hardness = wp.hardness_pa;
        let area = wp.contact_area_m2;
        if !(hardness > 0.0) || !(area > 0.0) {
            return Err("Archard wear needs positive hardness H and contact area A".into());
        }
        let mut vol = 0.0;
        let mut dist = 0.0;
        let mut hist = vec![0.0; n];
        for i in 1..n {
            let dt = (t[i] - t[i - 1]).max(0.0);
            let pv0 = main_sig[i - 1].abs() * vel[i - 1];
            let pv1 = main_sig[i].abs() * vel[i];
            vol += (k_arch / hardness) * 0.5 * (pv0 + pv1) * dt;
            dist += 0.5 * (vel[i - 1] + vel[i]) * dt;
            hist[i] = vol / area;
        }
        let depth = vol / area;
        let dmg = depth / h_lim;
        // one-time startup part [0, t_split] of a "Startup + steady state" window, same damage measure
        let dmg0 = win.startup_split.map(|split| {
            let mut v0 = 0.0;
            for i in 1..=split {
                let dt = (t_all[i] - t_all[i - 1]).max(0.0);
                let pv0 = main_all[i - 1].abs() * vel_all[i - 1];
                let pv1 = main_all[i].abs() * vel_all[i];
                v0 += (k_arch / hardness) * 0.5 * (pv0 + pv1) * dt;
            }
            v0 / area / h_lim
        });
        let mut r = Report {
            hist_name: "wear depth".into(),
            hist_unit: "m".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        let proj = project_window(dmg0, dmg, span_s, None, &spec);
        emit_projection(&mut r, &proj, span_s, true);
        r.m("wear volume", vol, "m³");
        r.m("wear depth", depth, "m");
        r.m("wear rate", depth / (span_s / 3600.0), "m/h");
        r.m("sliding distance", dist, "m");
        r.m("mean PV", (vol * hardness / k_arch.max(1e-30)) / (area * span_s), "W/m²");
        r.note = format!("Archard wear: K = {k_arch:.2e}, H = {:.2e} Pa, h_lim = {h_lim:.2e} m", hardness);
        return Ok(r);
    }

    // Hydraulic cavitation erosion (Knapp v^6 / Franc-Michel)
    let t_q = wp.t_meas;
    let t_unit = wp.t_unit;
    let pv_all: Vec<f64> = if !t_q.trim().is_empty() {
        let (_, mt, tv) = find_channel(res, &t_q)?;
        let (_, _, yt) = series(&res.time, tv, t_skip)?;
        let tk = to_kelvin(&yt, &mt.unit, &t_unit);
        tk.iter().map(|&x| water_vapor_pressure_pa(x)).collect()
    } else {
        vec![wp.p_vapor_pa; n_all]
    };
    let pv = &pv_all[win.start..win.end];
    let h_dot_ref = wp.cav_rate_ref; // [m/s]
    let v_ref = wp.cav_v_ref.max(0.1);
    let n_cav = wp.cav_vel_exp;
    let dp_ref = wp.cav_dp_ref.max(1.0);

    let mut depth = 0.0;
    let mut cav_time_s = 0.0;
    let mut peak_under_p = 0.0_f64;
    let mut hist = vec![0.0; n];
    let rate_of = |pv: &[f64], main_sig: &[f64], vel: &[f64], i: usize| -> f64 {
        let under = (pv[i] - main_sig[i]).max(0.0);
        if under > 0.0 { h_dot_ref * (vel[i] / v_ref).powf(n_cav) * (under / dp_ref) } else { 0.0 }
    };
    let rate_at = |i: usize| rate_of(pv, main_sig, vel, i);
    let mut r_prev = rate_at(0);
    peak_under_p = peak_under_p.max((pv[0] - main_sig[0]).max(0.0));
    for i in 1..n {
        let dt = (t[i] - t[i - 1]).max(0.0);
        let u_cur = (pv[i] - main_sig[i]).max(0.0);
        peak_under_p = peak_under_p.max(u_cur);
        let r_cur = rate_at(i);
        if 0.5 * ((pv[i - 1] - main_sig[i - 1]).max(0.0) + u_cur) > 0.0 {
            cav_time_s += dt;
        }
        depth += 0.5 * (r_prev + r_cur) * dt;
        hist[i] = depth;
        r_prev = r_cur;
    }
    let dmg = depth / h_lim;
    // one-time startup part [0, t_split] of a "Startup + steady state" window, same damage measure
    let dmg0 = win.startup_split.map(|split| {
        let mut d0 = 0.0;
        for i in 1..=split {
            let dt = (t_all[i] - t_all[i - 1]).max(0.0);
            d0 += 0.5 * (rate_of(&pv_all, &main_all, &vel_all, i - 1) + rate_of(&pv_all, &main_all, &vel_all, i)) * dt;
        }
        d0 / h_lim
    });
    let mut r = Report {
        hist_name: "erosion depth".into(),
        hist_unit: "m".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    let proj = project_window(dmg0, dmg, span_s, None, &spec);
    emit_projection(&mut r, &proj, span_s, true);
    r.m("cavitation exposure fraction", cav_time_s / span_s, "-");
    r.m("cavitation time", cav_time_s, "s");
    r.m("erosion depth", depth, "m");
    r.m("erosion rate", depth / (span_s / 3600.0), "m/h");
    r.m("peak underpressure", peak_under_p, "Pa");
    r.note = format!(
        "Cavitation erosion (Knapp v^{n_cav:.1}): exposure = {:.1}%, depth = {depth:.3e} m",
        100.0 * cav_time_s / span_s
    );
    Ok(r)
}
