//! Die-level semiconductor wear-out and intrinsic reliability engine (`ctl_life_semiconductor`).
//!
//! Covers seven intrinsic semiconductor degradation mechanisms derived from open peer-reviewed
//! device-physics literature:
//!
//! # Governing Equations (SI temperature in K, electric field in MV/cm, $k_B = 8.61733\times 10^{-5}\text{ eV/K}$)
//! 1. **TDDB (E-model)** (McPherson & Mogul 1998, *J. Appl. Phys.* 84, 1513):
//!    $$t_{\text{BD}}(E, T) = L_{\text{ref}}\exp\!\left(-\gamma_E (E_{\text{ox}} - E_{\text{ref}})\right)
//!    \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]
//!    \left(\frac{A_{\text{ref}}}{A_{\text{gate}}}\right)^{1/\beta}$$
//!    where $E_{\text{ox}} = |V_{gs}| / t_{\text{ox}}$ [MV/cm] ($10\,|V_{gs}|/t_{\text{ox,nm}}$).
//! 2. **TDDB (1/E-model)** (Chen, Holland & Hu 1985, *IEEE JSSC*):
//!    $$t_{\text{BD}}(E, T) = L_{\text{ref}}\exp\!\left[G\left(\frac{1}{E_{\text{ox}}} - \frac{1}{E_{\text{ref}}}\right)\right]
//!    \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]
//!    \left(\frac{A_{\text{ref}}}{A_{\text{gate}}}\right)^{1/\beta}$$
//! 3. **TDDB (V-model)** (Wu et al. 2000, *IEEE TED*):
//!    $$t_{\text{BD}}(V, T) = L_{\text{ref}}\left(\frac{V_{\text{ref}}}{|V_{gs}|}\right)^{n_v}
//!    \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]
//!    \left(\frac{A_{\text{ref}}}{A_{\text{gate}}}\right)^{1/\beta}$$
//! 4. **Electromigration (Black 1969, *IEEE TED* 16(4), 338–347; Blech 1976)**:
//!    $$\text{MTTF}(J, T) = L_{\text{ref}}\left(\frac{J_{\text{ref}}}{|J|}\right)^{n}
//!    \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]$$
//!    with Blech-length immortality check $J_{\text{avg}}\,L_{\text{line}} < (JL)_{\text{crit}}$.
//! 5. **NBTI / PBTI** (Alam & Mahapatra 2005, *Microelectronics Reliability* 45, 71–81):
//!    Reaction–diffusion threshold voltage shift $\Delta V_{\text{th}}(t)$ with AC dynamic recovery
//!    factor $f_{\text{ac}}(D_{\text{ac}}, \alpha_{\text{rec}})$:
//!    $$\Delta V_{\text{th}}(t) = A_{\text{bti}}\exp\!\left(-\frac{E_a}{k_B T}\right)|V_{gs}|^{\gamma_v} f_{\text{ac}}\,t^{n_t}$$
//!    integrated via the equivalent-time method for time-varying bias and temperature, projected to
//!    $\Delta V_{\text{th}} = \Delta V_{\text{th,eol}}$.
//! 6. **Hot-Carrier Injection (HCI)** (Hu et al. 1985, *IEEE TED* 32(2), 375–385):
//!    $$L_{\text{HCI}}(V_{ds}, I_d, T) = L_{\text{ref}}\left(\frac{I_{\text{ref}}}{|I_d|}\right)^{m_I}
//!    \exp\!\left[B_h\left(\frac{1}{|V_{ds}|} - \frac{1}{V_{\text{ref}}}\right)\right]
//!    \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]$$
//! 7. **Cosmic-Ray FIT** (Zeller 1995; Kaminski & Kopta 2011; Ziegler 1996 barometric neutron flux):
//!    $$\text{FIT}(V, T, h) = \text{FIT}_{\text{nom}}
//!    \exp\!\left[C_2\left(\frac{1}{V_{\text{nom}} - C_1} - \frac{1}{V - C_1}\right)\right]
//!    \exp\!\left(-0.008\,(T - 298.15)\right)\,f_{\text{alt}}(h)\,\frac{A_{\text{die}}}{A_{\text{ref}}}$$
//!    for $V > C_1$ (0 otherwise), with barometric altitude neutron scaling
//!    $f_{\text{alt}}(h) = \exp((1033 - 1033(1 - 2.25577\times 10^{-5} h)^{5.25588}) / 148)$.

use crate::life::monitor::{Report, find_channel, series, to_kelvin};
use crate::life::project::{
    ProjectionSpec, emit_projection, project_from_life_h, project_startup_steady, project_window, select_window,
};
use crate::life::thermal::{KB_EV, arrhenius_life};
use crate::params::P;
use crate::run::CaseResult;

/// Semiconductor die-level wear-out model choices for `ctl_life_semiconductor`.
pub const SEMI_MODELS: &[&str] = &[
    "TDDB (E-model)",
    "TDDB (1/E-model)",
    "TDDB (V-model)",
    "Electromigration (Black)",
    "NBTI / PBTI",
    "Hot-Carrier (HCI)",
    "Cosmic-Ray FIT",
];

/// Gate-oxide electric field $E_{\text{ox}} = |V_{gs}| / t_{\text{ox}}$ [MV/cm] for `v_gs` [V] and
/// oxide thickness `t_ox_nm` [nm].
pub fn oxide_field_mv_cm(v_gs: f64, t_ox_nm: f64) -> f64 {
    if !(t_ox_nm > 0.0) {
        return 0.0;
    }
    10.0 * v_gs.abs() / t_ox_nm
}

/// Area Weibull scaling factor $(A_{\text{ref}} / A_{\text{gate}})^{1/\beta}$.
pub fn area_weibull_scale(a_ref: f64, a_gate: f64, beta: f64) -> f64 {
    if !(a_ref > 0.0) || !(a_gate > 0.0) || !(beta > 0.0) {
        return 1.0;
    }
    (a_ref / a_gate).powf(1.0 / beta)
}

/// TDDB E-model time to breakdown [h] (McPherson & Mogul 1998).
pub fn tddb_e_model_h(
    l_ref_h: f64,
    e_mv_cm: f64,
    e_ref_mv_cm: f64,
    gamma_e: f64,
    t_k: f64,
    t_ref_k: f64,
    ea_ev: f64,
    area_scale: f64,
) -> f64 {
    if !(e_mv_cm > 0.0) || !(t_k > 0.0) {
        return f64::INFINITY;
    }
    let e_term = (-gamma_e * (e_mv_cm - e_ref_mv_cm)).clamp(-500.0, 500.0).exp();
    arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev) * e_term * area_scale
}

/// TDDB 1/E-model time to breakdown [h] (Chen, Holland & Hu 1985).
pub fn tddb_inv_e_model_h(
    l_ref_h: f64,
    e_mv_cm: f64,
    e_ref_mv_cm: f64,
    g_mv_cm: f64,
    t_k: f64,
    t_ref_k: f64,
    ea_ev: f64,
    area_scale: f64,
) -> f64 {
    if !(e_mv_cm > 1e-6) || !(e_ref_mv_cm > 1e-6) || !(t_k > 0.0) {
        return f64::INFINITY;
    }
    let e_term = (g_mv_cm * (1.0 / e_mv_cm - 1.0 / e_ref_mv_cm)).clamp(-500.0, 500.0).exp();
    arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev) * e_term * area_scale
}

/// TDDB V-model power-law time to breakdown [h] (Wu et al. 2000).
pub fn tddb_v_model_h(
    l_ref_h: f64,
    v_gs: f64,
    v_ref: f64,
    n_v: f64,
    t_k: f64,
    t_ref_k: f64,
    ea_ev: f64,
    area_scale: f64,
) -> f64 {
    let v = v_gs.abs();
    if !(v > 1e-6) || !(v_ref > 1e-6) || !(t_k > 0.0) {
        return f64::INFINITY;
    }
    arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev) * (v_ref / v).powf(n_v) * area_scale
}

/// Black's electromigration MTTF [h] (Black 1969).
pub fn black_em_mttf_h(
    l_ref_h: f64,
    j_a_m2: f64,
    j_ref_a_m2: f64,
    n_exp: f64,
    t_k: f64,
    t_ref_k: f64,
    ea_ev: f64,
) -> f64 {
    let j = j_a_m2.abs();
    if !(j > 1e-6) || !(j_ref_a_m2 > 1e-6) || !(t_k > 0.0) {
        return f64::INFINITY;
    }
    arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev) * (j_ref_a_m2 / j).powf(n_exp)
}

/// Hot-carrier injection life [h] (Hu et al. 1985).
pub fn hci_life_h(
    l_ref_h: f64,
    v_ds: f64,
    v_ref: f64,
    b_h: f64,
    i_d: f64,
    i_ref: f64,
    m_i: f64,
    t_k: f64,
    t_ref_k: f64,
    ea_ev: f64,
) -> f64 {
    let v = v_ds.abs();
    let i = i_d.abs();
    if !(v > 1e-6) || !(v_ref > 1e-6) || !(i > 1e-9) || !(i_ref > 1e-9) || !(t_k > 0.0) {
        return f64::INFINITY;
    }
    let v_term = (b_h * (1.0 / v - 1.0 / v_ref)).clamp(-500.0, 500.0).exp();
    arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev) * (i_ref / i).powf(m_i) * v_term
}

/// Atmospheric cosmic-ray neutron flux altitude factor relative to sea level (Ziegler 1996).
/// `altitude_m` in meters (clamped to `[0, 15000]`).
pub fn cosmic_altitude_factor(altitude_m: f64) -> f64 {
    let h = altitude_m.clamp(0.0, 15000.0);
    // Standard atmosphere depth [g/cm^2] (troposphere fit accurate up to ~11 km, clamped above)
    let p_atm = if h <= 11000.0 {
        1033.0 * (1.0 - 2.25577e-5 * h).powf(5.25588)
    } else {
        231.0 * (-(h - 11000.0) / 6341.6).exp()
    };
    ((1033.0 - p_atm) / 148.0).exp()
}

/// Instantaneous terrestrial cosmic-ray failure rate [FIT = failures / 10^9 h]
/// (Zeller 1995; Kaminski & Kopta 2011; Ziegler 1996).
pub fn cosmic_ray_fit(
    v_dc: f64,
    v_rated: f64,
    t_k: f64,
    altitude_m: f64,
    fit_nom: f64,
    v_nom_frac: f64,
    v_onset_frac: f64,
    c2_frac: f64,
    area_ratio: f64,
) -> f64 {
    let v = v_dc.abs();
    let vr = v_rated.max(10.0);
    let c1 = v_onset_frac.clamp(0.1, 0.8) * vr;
    let v_nom = v_nom_frac.clamp(v_onset_frac + 0.05, 1.0) * vr;
    if v <= c1 || !(fit_nom > 0.0) {
        return 0.0;
    }
    let c2 = c2_frac.max(0.1) * vr;
    let v_arg = (c2 * (1.0 / (v_nom - c1) - 1.0 / (v - c1))).clamp(-500.0, 80.0);
    let t_fac = (-0.008 * (t_k - 298.15)).clamp(-10.0, 10.0).exp();
    fit_nom * v_arg.exp() * t_fac * cosmic_altitude_factor(altitude_m) * area_ratio.max(1e-6)
}

/// Integrate hazard rate $D = \int dt / L(t)$ over `(t_s, life_h_vec)` by trapezoid rule.
fn integrate_life_h(t: &[f64], life_h: &[f64]) -> (f64, Vec<f64>) {
    let n = t.len().min(life_h.len());
    let mut cum = vec![0.0; n];
    let mut d = 0.0;
    let rate = |lh: f64| if lh.is_finite() && lh > 0.0 { 1.0 / (lh * 3600.0) } else { 0.0 };
    for i in 1..n {
        let dt = (t[i] - t[i - 1]).max(0.0);
        d += 0.5 * (rate(life_h[i - 1]) + rate(life_h[i])) * dt;
        cum[i] = d;
    }
    (d, cum)
}

/// Damage $\int dt / L$ of the one-time startup part `[0, t_split]` of a "Startup + steady state" window
/// (`None` without startup); `life_h(k)` is the life [h] at sample `k` of the full record `t_all`.
fn startup_damage(split: Option<usize>, t_all: &[f64], life_h: impl Fn(usize) -> f64) -> Option<f64> {
    split.map(|s| {
        let life: Vec<f64> = (0..=s).map(&life_h).collect();
        integrate_life_h(&t_all[..=s], &life).0
    })
}

/// Evaluate `ctl_life_semiconductor` monitor on a finished simulation result.
pub fn evaluate_semiconductor(p: &P, res: &CaseResult) -> Result<Report, String> {
    let model = p.choice("model");
    let t_skip = p.num("t_skip")?;
    let t_unit = p.choice("t_unit");
    let (_, meta_t, vals_t) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, yt_all) = series(&res.time, vals_t, t_skip)?;
    let tk_all = to_kelvin(&yt_all, &meta_t.unit, &t_unit);
    let n_all = t_all.len();

    // Optional voltage channel (V_gs for TDDB/BTI, V_ds for HCI, V_dc for Cosmic-Ray)
    let v_q = p.text("v_meas");
    let v_all: Vec<f64> = if !v_q.trim().is_empty() {
        let (_, _, vv) = find_channel(res, &v_q)?;
        let (_, _, yv) = series(&res.time, vv, t_skip)?;
        let sc = p.num("v_scale")?;
        yv.iter().map(|v| v * sc).collect()
    } else {
        vec![p.num("v_const")?; n_all]
    };

    // Optional current channel (for Electromigration or HCI)
    let i_q = p.text("i_meas");
    let i_all: Vec<f64> = if !i_q.trim().is_empty() {
        let (_, _, iv) = find_channel(res, &i_q)?;
        let (_, _, yi) = series(&res.time, iv, t_skip)?;
        let sc = p.num("i_scale")?;
        yi.iter().map(|v| v * sc).collect()
    } else {
        vec![p.num("i_const")?; n_all]
    };

    let default_beta = if model == SEMI_MODELS[6] {
        1.0 // Cosmic-ray is constant-hazard exponential (beta = 1)
    } else if model == SEMI_MODELS[3] {
        2.0 // Electromigration lognormal/Weibull typical beta ~ 2
    } else {
        1.5 // Gate-oxide TDDB / BTI / HCI
    };
    let default_ref_q = if model == SEMI_MODELS[0] || model == SEMI_MODELS[1] || model == SEMI_MODELS[2] {
        0.63212 // TDDB characteristic life eta (63.2%)
    } else {
        0.50
    };
    let spec = ProjectionSpec::from_p(p, default_beta, default_ref_q);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let vv = &v_all[win.start..win.end];
    let ii = &i_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("semiconductor monitor needs a positive evaluation window".into());
    }

    let l_ref_h = p.num("l_ref")?;
    let t_ref_k = p.num("t_ref_c")? + 273.15;
    let ea_ev = p.num("ea_ev")?;

    let mut r =
        Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off + win.start, ..Default::default() };

    if model == SEMI_MODELS[0] || model == SEMI_MODELS[1] || model == SEMI_MODELS[2] {
        // TDDB: E-model, 1/E-model, or V-model
        let t_ox_nm = p.num("t_ox_nm")?;
        let v_ref = p.num("v_ref")?;
        let e_ref = oxide_field_mv_cm(v_ref, t_ox_nm);
        let gamma_e = p.num("gamma_e")?;
        let g_inv_e = p.num("g_inv_e")?;
        let n_v = p.num("v_exp")?;
        let a_gate = p.num("gate_area_mm2")?;
        let a_ref = p.num("ref_area_mm2")?;
        let area_sc = area_weibull_scale(a_ref, a_gate, spec.weibull_beta);

        let life_at = |v: f64, tkk: f64| -> f64 {
            let e_ox = oxide_field_mv_cm(v, t_ox_nm);
            if model == SEMI_MODELS[0] {
                tddb_e_model_h(l_ref_h, e_ox, e_ref, gamma_e, tkk, t_ref_k, ea_ev, area_sc)
            } else if model == SEMI_MODELS[1] {
                tddb_inv_e_model_h(l_ref_h, e_ox, e_ref, g_inv_e, tkk, t_ref_k, ea_ev, area_sc)
            } else {
                tddb_v_model_h(l_ref_h, v, v_ref, n_v, tkk, t_ref_k, ea_ev, area_sc)
            }
        };
        let e_peak = vv.iter().map(|&v| oxide_field_mv_cm(v, t_ox_nm)).fold(0.0_f64, f64::max);
        let life_vec: Vec<f64> = (0..n).map(|k| life_at(vv[k], tk[k])).collect();
        let (d, hist) = integrate_life_h(t, &life_vec);
        r.hist = hist;
        let d0 = startup_damage(win.startup_split, &t_all, |k| life_at(v_all[k], tk_all[k]));
        let proj = project_window(d0, d, span_s, None, &spec);
        emit_projection(&mut r, &proj, span_s, true);
        r.m("peak oxide field", e_peak, "MV/cm");
        r.m("peak junction temperature", tk.iter().copied().fold(f64::MIN, f64::max), "K");
        r.m("area Weibull factor", area_sc, "-");
        r.note = format!("{model}: t_ox = {t_ox_nm:.1} nm, E_peak = {e_peak:.2} MV/cm, Ea = {ea_ev:.2} eV");
        return Ok(r);
    }

    if model == SEMI_MODELS[3] {
        // Electromigration (Black) + Blech-length check
        let area_m2 = (p.num("line_area_um2")? * 1e-12).max(1e-24);
        let j_ref = p.num("j_ref")?;
        let n_em = p.num("em_exp")?;
        let line_len_m = p.num("line_len_um")? * 1e-6;
        let blech_crit = p.num("blech_crit")?; // [A/m], default 3e5 A/m (= 3000 A/cm)
        let life_at = |i: f64, tkk: f64| black_em_mttf_h(l_ref_h, i.abs() / area_m2, j_ref, n_em, tkk, t_ref_k, ea_ev);
        let mut life_vec = Vec::with_capacity(n);
        let mut j_sum = 0.0;
        let mut j_peak = 0.0_f64;
        for k in 0..n {
            let j = ii[k].abs() / area_m2;
            j_sum += j;
            j_peak = j_peak.max(j);
            life_vec.push(life_at(ii[k], tk[k]));
        }
        let j_avg = j_sum / n.max(1) as f64;
        let jl = j_avg * line_len_m;
        let immortal = jl < blech_crit;
        let (d, hist) = integrate_life_h(t, &life_vec);
        r.hist = hist;
        let d0 = startup_damage(win.startup_split, &t_all, |k| life_at(i_all[k], tk_all[k]));
        let proj = project_window(d0, d, span_s, None, &spec);
        emit_projection(&mut r, &proj, span_s, true);
        r.m("mean current density", j_avg, "A/m²");
        r.m("peak current density", j_peak, "A/m²");
        r.m("Blech product J*L", jl, "A/m");
        r.m("Blech immortal", if immortal { 1.0 } else { 0.0 }, "flag");
        r.note = format!(
            "Black EM: n = {n_em:.2}, Ea = {ea_ev:.2} eV, J*L = {:.3e} A/m ({})",
            jl,
            if immortal { "below Blech limit — immortal interconnect" } else { "above Blech limit — EM active" }
        );
        return Ok(r);
    }

    if model == SEMI_MODELS[4] {
        // NBTI / PBTI reaction-diffusion Delta V_th(t) with AC recovery & equivalent-time integration
        let a_bti = p.num("bti_a")?;
        let gamma_v = p.num("bti_gamma_v")?;
        let n_t = p.num("bti_n_t")?.clamp(0.05, 0.5);
        let dv_eol = p.num("bti_dv_eol")?.max(1e-4);
        let v_on_th = p.num("bti_v_on")?.max(0.0);
        let rec_alpha = p.num("bti_recovery")?.clamp(0.0, 0.85);

        // Active stress duty fraction of a record gives the AC recovery factor
        let duty_of = |t: &[f64], vv: &[f64]| -> f64 {
            let mut active_s = 0.0;
            for k in 1..t.len() {
                let dt = (t[k] - t[k - 1]).max(0.0);
                if 0.5 * (vv[k - 1].abs() + vv[k].abs()) > v_on_th {
                    active_s += dt;
                }
            }
            let span = (t[t.len() - 1] - t[0]).max(f64::MIN_POSITIVE);
            (active_s / span).clamp(0.0, 1.0)
        };
        let recovery = |d_ac: f64| if d_ac > 0.0 { 1.0 - rec_alpha * (1.0 - d_ac) } else { 0.0 };
        // Equivalent-time integration from the shift `dv_init`: dV(t) = K(V, T) * t_eq^{n_t}
        let advance = |dv_init: f64, t: &[f64], vv: &[f64], tk: &[f64], f_ac: f64| -> (f64, Vec<f64>) {
            let mut dv = dv_init;
            let mut hist = vec![dv_init; t.len()];
            for k in 1..t.len() {
                let dt_h = (t[k] - t[k - 1]).max(0.0) / 3600.0;
                let vm = 0.5 * (vv[k - 1].abs() + vv[k].abs());
                let tm = 0.5 * (tk[k - 1] + tk[k]);
                if vm > v_on_th && dt_h > 0.0 {
                    let k_rate = a_bti * (-ea_ev / (KB_EV * tm)).exp() * vm.powf(gamma_v) * f_ac;
                    if k_rate > 0.0 {
                        let t_eq = if dv > 0.0 { (dv / k_rate).powf(1.0 / n_t) } else { 0.0 } + dt_h;
                        dv = k_rate * t_eq.powf(n_t);
                    }
                }
                hist[k] = dv;
            }
            (dv, hist)
        };
        let d_ac = duty_of(t, vv);
        let f_ac = recovery(d_ac);
        // One-time startup part [0, t_split] of a "Startup + steady state" window advances the shift once
        let dv0 = win.startup_split.map(|split| {
            let (ts, vs, tks) = (&t_all[..=split], &v_all[..=split], &tk_all[..=split]);
            advance(0.0, ts, vs, tks, recovery(duty_of(ts, vs))).0
        });
        let (dv, hist) = advance(dv0.unwrap_or(0.0), t, vv, tk, f_ac);
        r.hist_name = "threshold shift".into();
        r.hist_unit = "V".into();
        r.hist = hist;
        // Power-law extrapolation: dV = K t_eq^{n_t} is linear in u = dV^{1/n_t}, so each repeat of the final period
        // adds u1 - u0 (u0 after the startup, u1 after the startup and one period): u0 + r (u1 - u0) = dV_eol^{1/n_t}.
        // Without startup u0 = 0 and r = (dV_eol / dV)^{1/n_t}.
        let u0 = dv0.map_or(0.0, |v| v.powf(1.0 / n_t));
        let du = dv.powf(1.0 / n_t) - u0;
        let repeats = if du > 0.0 { ((dv_eol.powf(1.0 / n_t) - u0) / du).max(0.0) } else { f64::INFINITY };
        let life_h = if repeats.is_finite() { repeats * (span_s / 3600.0) } else { f64::INFINITY };
        let dmg = if repeats.is_finite() && repeats > 0.0 { 1.0 / repeats } else { 0.0 };
        let proj = if repeats == 0.0 {
            // the startup alone reaches the end-of-life shift: no budget is left for the repeating period
            project_startup_steady(1.0, 1.0, span_s, None, &spec)
        } else {
            project_from_life_h(dmg, span_s, life_h, repeats, None, &spec)
        };
        emit_projection(&mut r, &proj, span_s, true);
        r.m("threshold voltage shift", dv, "V");
        r.m("EOL threshold shift", dv_eol, "V");
        r.m("AC stress duty", d_ac, "-");
        r.m("AC recovery factor", f_ac, "-");
        r.note = format!(
            "NBTI/PBTI R-D: n_t = {n_t:.2}, duty = {:.1}%, ΔV_th = {:.3e} V / {:.3} V EOL",
            100.0 * d_ac,
            dv,
            dv_eol
        );
        return Ok(r);
    }

    if model == SEMI_MODELS[5] {
        // Hot-Carrier Injection (HCI)
        let v_ref = p.num("v_ref")?;
        let b_h = p.num("hci_bh")?;
        let i_ref = p.num("i_ref")?;
        let m_i = p.num("hci_mi")?;
        let life_at = |v: f64, i: f64, tkk: f64| hci_life_h(l_ref_h, v, v_ref, b_h, i, i_ref, m_i, tkk, t_ref_k, ea_ev);
        let life_vec: Vec<f64> = (0..n).map(|k| life_at(vv[k], ii[k], tk[k])).collect();
        let (d, hist) = integrate_life_h(t, &life_vec);
        r.hist = hist;
        let d0 = startup_damage(win.startup_split, &t_all, |k| life_at(v_all[k], i_all[k], tk_all[k]));
        let proj = project_window(d0, d, span_s, None, &spec);
        emit_projection(&mut r, &proj, span_s, true);
        r.m("peak drain voltage", vv.iter().map(|v| v.abs()).fold(0.0, f64::max), "V");
        r.m("peak drain current", ii.iter().map(|v| v.abs()).fold(0.0, f64::max), "A");
        r.note = format!("HCI (Hu 1985): B_h = {b_h:.1} V, m_I = {m_i:.2}, Ea = {ea_ev:.2} eV");
        return Ok(r);
    }

    // Cosmic-Ray FIT (Zeller 1995 / Kaminski 2011 / Ziegler 1996)
    let v_rated = p.num("v_rated")?;
    let alt_m = p.num("altitude_m")?;
    let fit_nom = p.num("cr_fit_nom")?;
    let a_ratio = (p.num("gate_area_mm2")? / p.num("ref_area_mm2")?.max(1e-9)).max(1e-6);
    let mut fit_vec = Vec::with_capacity(n);
    let mut life_vec = Vec::with_capacity(n);
    for k in 0..n {
        let f_val = cosmic_ray_fit(vv[k], v_rated, tk[k], alt_m, fit_nom, 0.67, 0.40, 2.0, a_ratio);
        fit_vec.push(f_val);
        life_vec.push(if f_val > 0.0 { 1.0e9 / f_val } else { f64::INFINITY });
    }
    let (d, hist) = integrate_life_h(t, &life_vec);
    r.hist = hist;
    let d0 = startup_damage(win.startup_split, &t_all, |k| {
        let f_val = cosmic_ray_fit(v_all[k], v_rated, tk_all[k], alt_m, fit_nom, 0.67, 0.40, 2.0, a_ratio);
        if f_val > 0.0 { 1.0e9 / f_val } else { f64::INFINITY }
    });
    let span_h = span_s / 3600.0;
    let mean_fit = if span_h > 0.0 { (d / span_h) * 1.0e9 } else { 0.0 };
    let peak_fit = fit_vec.iter().copied().fold(0.0_f64, f64::max);
    let mttf_h = if mean_fit > 0.0 { 1.0e9 / mean_fit } else { f64::INFINITY };
    // Exponential distribution (beta = 1): ref_quantile = 1 - 1/e = 0.63212 corresponds to MTTF.
    let mut cr_spec = spec;
    cr_spec.weibull_beta = 1.0;
    cr_spec.ref_quantile = 1.0 - (-1.0_f64).exp();
    let proj = project_window(d0, d, span_s, None, &cr_spec);
    emit_projection(&mut r, &proj, span_s, true);
    r.m("mean cosmic-ray FIT", mean_fit, "FIT");
    r.m("peak cosmic-ray FIT", peak_fit, "FIT");
    r.m("MTTF", mttf_h, "h");
    r.m("altitude neutron factor", cosmic_altitude_factor(alt_m), "-");
    r.note = format!(
        "Cosmic-ray FIT: V_rated = {v_rated:.0} V, altitude = {alt_m:.0} m (×{:.2}), mean = {:.3} FIT",
        cosmic_altitude_factor(alt_m),
        mean_fit
    );
    Ok(r)
}
