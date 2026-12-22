//! DC-link and power-electronics capacitor lifetime engine (`ctl_life_capacitor`).
//!
//! Models thermal, ripple-current self-heating, voltage-stress, and humidity degradation of
//! aluminum electrolytic and metallized polypropylene (MKP) film capacitors (Wang & Blaabjerg
//! 2014, *IEEE Trans. Power Electronics* 29(8), 4278–4289; Peck 1986).
//!
//! # Governing Equations (SI temperature in K, current in A, resistance in $\Omega$, $R_{\text{th}}$ in K/W)
//! * Internal hotspot core temperature rise from ripple current $I_{\text{rip}}(t)$ in ESR:
//!   $$P_{\text{esr}}(t) = I_{\text{rip}}(t)^2\,\text{ESR}, \qquad
//!   \Delta T_{\text{core,ss}} = I_{\text{rms}}^2\,\text{ESR}\,R_{\text{th,ca}}, \qquad
//!   T_{\text{core}}(t) = T_a(t) + \Delta T_{\text{core}}(t)$$
//!   with optional first-order thermal lag $\tau_{\text{th}}\,\frac{d\Delta T}{dt} + \Delta T = P_{\text{esr}}(t)\,R_{\text{th,ca}}$
//!   initialized at steady-state $\Delta T_{\text{core,ss}}$ so short transient runs have zero
//!   artificial thermal-startup bias.
//! * **Al-Electrolytic** preset (electrolyte evaporation):
//!   $$L(T_{\text{core}}, V) = L_{\text{ref}}\,2^{(T_{\text{ref}} - T_{\text{core}})/\Delta T_{\text{half}}}
//!   \left(\frac{V_{\text{rated}}}{\max(V, V_{\min})}\right)^{n_v}$$
//!   (or Arrhenius with $E_a \approx 0.94\text{ eV}$; typical $n_v = 3.0\text{–}5.0$, $\Delta T_{\text{half}} = 10\text{ K}$).
//! * **MKP Film** preset (dielectric self-healing & moisture wear-out):
//!   $$L(T_{\text{core}}, V, \text{RH}) = L_{\text{ref}}
//!   \exp\!\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\text{core}}} - \frac{1}{T_{\text{ref}}}\right)\right]
//!   \left(\frac{V_{\text{rated}}}{\max(V, V_{\min})}\right)^{n_v}
//!   \left(\frac{\text{RH}_{\text{ref}}}{\text{RH}}\right)^{n_{\text{rh}}}$$
//!   (steep voltage exponent $n_v \approx 8.0$, $E_a \approx 0.85\text{ eV}$, Peck $n_{\text{rh}} \approx 2.66$).
//! * Cumulative Miner aging damage: $D = \int dt / L(T_{\text{core}}(t), V(t), \text{RH})$.

use crate::life::monitor::{Report, find_channel, series, to_kelvin};
use crate::life::presets::resolve_capacitor_preset;
use crate::life::project::{ProjectionSpec, emit_projection, project_window, select_window};
use crate::life::thermal::{arrhenius_life, ten_degree_life};
use crate::params::P;
use crate::run::CaseResult;

/// Capacitor technology presets for `ctl_life_capacitor`.
pub const CAP_PRESETS: &[&str] = &["Al-Electrolytic", "MKP Film", "Custom"];

/// Compute core hotspot temperature rise $\Delta T_{\text{core}}(t)$ [K] from ripple current
/// history `i_rip` [A], ESR [$\Omega$], core-to-ambient thermal resistance `r_th_ca` [K/W], and
/// thermal time constant `tau_th` [s] (`<= 0` uses steady window RMS heating).
/// Returns `(dt_core_series, i_rms_a, mean_esr_loss_w)`.
pub fn ripple_hotspot_rise(
    t: &[f64],
    i_rip: &[f64],
    esr_ohm: f64,
    r_th_ca: f64,
    tau_th_s: f64,
) -> (Vec<f64>, f64, f64) {
    let n = t.len().min(i_rip.len());
    if n == 0 {
        return (vec![], 0.0, 0.0);
    }
    let span = if n > 1 { (t[n - 1] - t[0]).max(0.0) } else { 0.0 };
    let i_sq_mean = if n > 1 && span > 0.0 {
        let mut acc = 0.0;
        for k in 1..n {
            let dt = (t[k] - t[k - 1]).max(0.0);
            acc += 0.5 * (i_rip[k - 1] * i_rip[k - 1] + i_rip[k] * i_rip[k]) * dt;
        }
        acc / span
    } else {
        i_rip.iter().map(|v| v * v).sum::<f64>() / n as f64
    };
    let i_rms = i_sq_mean.sqrt();
    let p_mean = i_sq_mean * esr_ohm.max(0.0);
    let dt_ss = p_mean * r_th_ca.max(0.0);
    if !(tau_th_s > 0.0) || n < 2 {
        return (vec![dt_ss; n], i_rms, p_mean);
    }
    // First-order causal thermal filter initialized at steady-state dt_ss
    let mut dt_vec = vec![dt_ss; n];
    let mut cur = dt_ss;
    for k in 1..n {
        let dt = (t[k] - t[k - 1]).max(0.0);
        let p_inst = 0.5 * (i_rip[k - 1] * i_rip[k - 1] + i_rip[k] * i_rip[k]) * esr_ohm.max(0.0);
        let target = p_inst * r_th_ca.max(0.0);
        let alpha = (-dt / tau_th_s).exp();
        cur = target + (cur - target) * alpha;
        dt_vec[k] = cur;
    }
    (dt_vec, i_rms, p_mean)
}

/// Instantaneous capacitor life [h] at core temperature `t_core_k` [K], bus voltage `v_op` [V],
/// and relative humidity `rh` [%].
pub fn capacitor_life_h(
    use_arrhenius: bool,
    l_ref_h: f64,
    t_ref_k: f64,
    t_core_k: f64,
    ea_ev: f64,
    doubling_k: f64,
    v_op: f64,
    v_rated: f64,
    v_exp: f64,
    rh: f64,
    rh_ref: f64,
    rh_exp: f64,
) -> f64 {
    let l_th = if use_arrhenius {
        arrhenius_life(l_ref_h, t_ref_k, t_core_k, ea_ev)
    } else {
        ten_degree_life(l_ref_h, t_ref_k, t_core_k, doubling_k.max(1.0))
    };
    let v_fac = if v_exp != 0.0 && v_rated > 0.0 {
        // Clamp minimum effective voltage ratio to 0.25 so zero-voltage idle segments stay realistic
        let ratio = (v_op.abs() / v_rated).max(0.25);
        ratio.powf(-v_exp)
    } else {
        1.0
    };
    let rh_fac = if rh_exp != 0.0 && rh > 0.0 && rh_ref > 0.0 { (rh_ref / rh).powf(rh_exp) } else { 1.0 };
    l_th * v_fac * rh_fac
}

/// Evaluate `ctl_life_capacitor` monitor on a finished simulation result.
pub fn evaluate_capacitor(p: &P, res: &CaseResult) -> Result<Report, String> {
    let preset = p.choice("preset");
    let t_skip = p.num("t_skip")?;
    let t_unit = p.choice("t_unit");
    let (_, meta_t, vals_t) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, yt_all) = series(&res.time, vals_t, t_skip)?;
    let ta_all = to_kelvin(&yt_all, &meta_t.unit, &t_unit);
    let n_all = t_all.len();

    // Optional bus voltage channel
    let v_q = p.text("v_meas");
    let v_all: Vec<f64> = if !v_q.trim().is_empty() {
        let (_, _, vv) = find_channel(res, &v_q)?;
        let (_, _, yv) = series(&res.time, vv, t_skip)?;
        let sc = p.num("v_scale")?;
        yv.iter().map(|v| (v * sc).abs()).collect()
    } else {
        vec![p.num("v_op")?.abs(); n_all]
    };

    // Optional ripple current channel
    let i_q = p.text("i_meas");
    let i_all: Vec<f64> = if !i_q.trim().is_empty() {
        let (_, _, iv) = find_channel(res, &i_q)?;
        let (_, _, yi) = series(&res.time, iv, t_skip)?;
        let sc = p.num("i_scale")?;
        yi.iter().map(|v| v * sc).collect()
    } else {
        vec![p.num("i_rms")?.abs(); n_all]
    };

    // Resolve technology preset defaults (overridden by optional user preset / inline preset_json)
    let is_film = preset == CAP_PRESETS[1];
    let is_custom = preset == CAP_PRESETS[2];
    let up_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
    let up_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
    let user_cap = if !up_name.trim().is_empty() || !up_json.trim().is_empty() {
        resolve_capacitor_preset(&up_name, &up_json)
    } else {
        None
    };

    let mut use_arrhenius = if is_custom { p.boolean("use_arrhenius") } else { is_film };
    let mut l_ref_h = p.num("l_ref")?;
    let mut t_ref_k = p.num("t_ref_c")? + 273.15;
    let mut ea_ev = if is_custom {
        p.num("ea_ev")?
    } else if is_film {
        0.85
    } else {
        0.94
    };
    let mut doubling_k = if is_custom { p.num("doubling")? } else { 10.0 };
    let mut v_rated = p.num("v_rated")?;
    let mut v_exp = if is_custom {
        p.num("v_exp")?
    } else {
        let u = p.num("v_exp")?;
        if u > 0.0 {
            u
        } else if is_film {
            8.0
        } else {
            3.0
        }
    };
    let rh = p.num("rh_pct")?;
    let rh_ref = p.num("rh_ref_pct")?;
    let mut rh_exp = if is_film || is_custom { p.num("rh_exp")? } else { 0.0 };
    let mut esr = p.num("esr")?.max(0.0);
    let mut r_th_ca = p.num("r_th_ca")?.max(0.0);
    let tau_th = p.num("tau_th")?.max(0.0);

    if let Some(ref cp) = user_cap {
        use_arrhenius = cp.use_arrhenius;
        if cp.l_ref_h > 0.0 {
            l_ref_h = cp.l_ref_h;
        }
        t_ref_k = cp.t_ref_c + 273.15;
        ea_ev = cp.ea_ev;
        if cp.doubling_k > 0.0 {
            doubling_k = cp.doubling_k;
        }
        if cp.v_rated > 0.0 {
            v_rated = cp.v_rated;
        }
        v_exp = cp.v_exp;
        if let Some(v) = cp.esr {
            esr = v.max(0.0);
        }
        if let Some(v) = cp.r_th_ca {
            r_th_ca = v.max(0.0);
        }
        if let Some(v) = cp.rh_exp {
            rh_exp = v;
        }
    }
    if !(l_ref_h > 0.0) {
        return Err("capacitor reference life L_ref must be positive".into());
    }
    if !(v_rated > 0.0) {
        return Err("capacitor rated voltage V_rated must be positive".into());
    }

    let default_beta = if is_film { 2.0 } else { 2.5 };
    let spec = ProjectionSpec::from_p(p, default_beta, 0.10);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let ta = &ta_all[win.start..win.end];
    let vv = &v_all[win.start..win.end];
    let ii = &i_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("capacitor monitor needs a positive evaluation window".into());
    }

    let (dt_core, i_rms, p_esr_w) = ripple_hotspot_rise(t, ii, esr, r_th_ca, tau_th);
    let t_core: Vec<f64> = (0..n).map(|k| ta[k] + dt_core[k]).collect();

    let mut cum = vec![0.0; n];
    let mut d = 0.0;
    let rate_of = |tc: &[f64], volt: &[f64], k: usize| -> f64 {
        let lh = capacitor_life_h(
            use_arrhenius,
            l_ref_h,
            t_ref_k,
            tc[k],
            ea_ev,
            doubling_k,
            volt[k],
            v_rated,
            v_exp,
            rh,
            rh_ref,
            rh_exp,
        );
        if lh.is_finite() && lh > 0.0 { 1.0 / (lh * 3600.0) } else { 0.0 }
    };
    let rate_at = |k: usize| rate_of(&t_core, vv, k);
    let mut r_prev = rate_at(0);
    for k in 1..n {
        let r_cur = rate_at(k);
        let dt = (t[k] - t[k - 1]).max(0.0);
        d += 0.5 * (r_prev + r_cur) * dt;
        cum[k] = d;
        r_prev = r_cur;
    }
    // One-time startup part [0, t_split] of a "Startup + steady state" window (own hotspot thermal transient)
    let d0 = win.startup_split.map(|split| {
        let (ts, is) = (&t_all[..=split], &i_all[..=split]);
        let (dt_core0, _, _) = ripple_hotspot_rise(ts, is, esr, r_th_ca, tau_th);
        let t_core0: Vec<f64> = (0..=split).map(|k| ta_all[k] + dt_core0[k]).collect();
        let mut d_s = 0.0;
        for k in 1..=split {
            let dt = (ts[k] - ts[k - 1]).max(0.0);
            d_s += 0.5 * (rate_of(&t_core0, &v_all, k - 1) + rate_of(&t_core0, &v_all, k)) * dt;
        }
        d_s
    });

    let mut r = Report {
        hist_name: "damage".into(),
        hist_unit: "-".into(),
        offset: off + win.start,
        hist: cum,
        ..Default::default()
    };

    let proj = project_window(d0, d, span_s, None, &spec);
    emit_projection(&mut r, &proj, span_s, true);

    let mean_dt_core = dt_core.iter().sum::<f64>() / n.max(1) as f64;
    let peak_t_core = t_core.iter().copied().fold(f64::MIN, f64::max);
    let mean_v_ratio = (vv.iter().sum::<f64>() / n.max(1) as f64) / v_rated;
    let mean_af = d * (l_ref_h * 3600.0) / span_s;

    r.m("RMS ripple current", i_rms, "A");
    r.m("ESR power loss", p_esr_w, "W");
    r.m("mean hotspot rise", mean_dt_core, "K");
    r.m("peak core temperature", peak_t_core, "K");
    r.m("mean voltage ratio", mean_v_ratio, "-");
    r.m("mean aging acceleration", mean_af, "-");

    r.note = format!(
        "{preset}: V/V_rated = {:.2}, n_v = {v_exp:.1}, ΔT_core = {mean_dt_core:.1} K, T_core,peak = {:.1} °C",
        mean_v_ratio,
        peak_t_core - 273.15
    );
    Ok(r)
}
