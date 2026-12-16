//! Multi-mechanism semiconductor power-module reliability engine (`ctl_life_power_module`).
//!
//! Simultaneously evaluates three physical wear-out mechanisms of an IGBT or SiC MOSFET power
//! module from coupled electro-thermal transient channels ($T_j$, optional $T_c$, optional device
//! current $I$, optional DC bus voltage $V_{\text{dc}}$) and combines them via a competing-risks
//! series Weibull system reliability model:
//!
//! # Mechanisms & Governing Equations
//! 1. **Bond-wire lift-off / heel crack** (Bayerer et al., CIPS 2008; Held et al., LESIT PEDS 1997):
//!    - Timed rainflow counting ([`crate::life::rainflow::rainflow_timed`] or
//!      [`crate::life::rainflow::rainflow_timed_periodic`]) extracts per-cycle swing $\Delta T_j$,
//!      minimum temperature $T_{j,\min}$, and heating pulse duration $t_{\text{on}}$ clamped to
//!      $[0.1, 60]\text{ s}$.
//!    - When a device current channel is wired, per-cycle RMS current divided by `n_wires` gives
//!      the live stitch current $I_{\text{foot}}$.
//!    - Technology presets: Si IGBT (Al wire, CIPS 08 baseline $K_{\text{tech}} = 1.0$), SiC MOSFET
//!      (Al wire, $K_{\text{tech}} = 0.35$ reflecting higher SiC elastic modulus), Cu wire / Ag sinter
//!      ($K_{\text{tech}} = 3.0$), LESIT, or Custom multiplier.
//! 2. **Die-attach & baseplate solder fatigue**:
//!    - Selectable between Norris–Landzberg (SnPb 1969 / SAC305 Pan et al. 2005), Engelmaier (1983)
//!      shear-strain range, and Darveaux (2000) inelastic strain-energy density $\Delta W$ crack
//!      initiation + propagation.
//! 3. **DBC / AMB ceramic substrate delamination** (Schulz-Harder 2003; Ciappa 2002):
//!    - Coffin–Manson thermal-cycling endurance in case/substrate temperature swing $\Delta T_c$:
//!      $$N_{f,\text{dbc}} = N_{\text{ref,dbc}} \left(\frac{\Delta T_{\text{ref,dbc}}}{\Delta T_c}\right)^{m_{\text{dbc}}}$$
//!      with presets for $\text{Al}_2\text{O}_3$ DBC ($1500$ cycles at $100\text{ K}$), $\text{AlN}$ DBC
//!      ($3000$ cycles at $100\text{ K}$), and $\text{Si}_3\text{N}_4$ AMB ($25000$ cycles at $100\text{ K}$),
//!      exponent $m_{\text{dbc}} = 3.5$.
//! 4. **Competing-risks series Weibull module reliability**:
//!    $$R_{\text{mod}}(t) = \prod_{k \in \{\text{bw}, \text{sld}, \text{dbc}\}}
//!    \exp\!\left[-\left(\frac{t}{\eta_k}\right)^{\beta_k}\right]$$
//!    solved via [`crate::life::project::series_weibull_quantile`] for module $B_{10}$, $B_1$, and
//!    reference operating life, identifying the governing (shortest-$B_{10}$) failure mechanism.

use crate::life::monitor::{Report, find_channel, series, to_kelvin};
use crate::life::presets::resolve_power_module_preset;
use crate::life::project::{
    ProjectionSpec, WindowMode, emit_projection, project_from_life_h, select_window, series_weibull_quantile,
    weibull_eta, weibull_quantile_ratio,
};
use crate::life::rainflow::{self, TimedCycle};
use crate::life::thermal::{Bayerer, BayererExponents, Darveaux, Engelmaier, Lesit, NorrisLandzberg, SolderRef};
use crate::params::P;
use crate::run::CaseResult;

/// Bond-wire / package-interconnect technology presets for `ctl_life_power_module`.
pub const PM_BONDWIRE_PRESETS: &[&str] = &[
    "Si IGBT (Al wire, CIPS 08)",
    "SiC MOSFET (Al wire)",
    "Cu wire / Ag sinter",
    "LESIT",
    "Custom",
    "Double-Sided Cooling (DSC, sintered Cu clip)",
    "Press-Pack (bondwire-free pressure contact)",
    "User preset (from library / JSON)",
];

/// Solder fatigue model presets for `ctl_life_power_module`.
pub const PM_SOLDER_MODELS: &[&str] = &[
    "SAC305 (Norris-Landzberg)",
    "SnPb (Norris-Landzberg)",
    "Engelmaier (shear strain)",
    "Darveaux (SAC305 ΔW)",
    "Darveaux (SnPb ΔW)",
];

/// DBC / AMB ceramic substrate presets for `ctl_life_power_module`.
pub const PM_DBC_PRESETS: &[&str] = &["Al2O3 (DBC)", "AlN (DBC)", "Si3N4 (AMB)", "Custom"];

/// DBC / AMB ceramic delamination thermal-cycling parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DbcDelamination {
    pub n_ref: f64,
    pub dt_ref: f64,
    pub exponent: f64,
}

impl DbcDelamination {
    pub const AL2O3: Self = Self { n_ref: 1500.0, dt_ref: 100.0, exponent: 3.5 };
    pub const ALN: Self = Self { n_ref: 3000.0, dt_ref: 100.0, exponent: 3.5 };
    pub const SI3N4: Self = Self { n_ref: 25000.0, dt_ref: 100.0, exponent: 3.5 };

    pub fn from_preset(preset: &str, custom_n_ref: f64, custom_dt_ref: f64, custom_exp: f64) -> Self {
        if preset == PM_DBC_PRESETS[0] {
            Self::AL2O3
        } else if preset == PM_DBC_PRESETS[1] {
            Self::ALN
        } else if preset == PM_DBC_PRESETS[2] {
            Self::SI3N4
        } else {
            Self { n_ref: custom_n_ref, dt_ref: custom_dt_ref, exponent: custom_exp }
        }
    }

    /// Cycles to delamination failure for substrate temperature swing `dt_c` [K].
    pub fn cycles(&self, dt_c: f64) -> f64 {
        if !(dt_c > 0.0) || !(self.n_ref > 0.0) || !(self.dt_ref > 0.0) {
            return f64::INFINITY;
        }
        self.n_ref * (self.dt_ref / dt_c).powf(self.exponent)
    }
}

/// RMS current inside `[start..=end]` (handling wrap-around when `start > end` from periodic closure).
pub fn cycle_rms_current(i_vec: &[f64], start: usize, end: usize) -> f64 {
    let n = i_vec.len();
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0;
    let mut cnt = 0usize;
    if start <= end {
        let hi = end.min(n - 1);
        for &v in &i_vec[start..=hi] {
            sum_sq += v * v;
            cnt += 1;
        }
    } else {
        for &v in &i_vec[start.min(n - 1)..n] {
            sum_sq += v * v;
            cnt += 1;
        }
        for &v in &i_vec[..=end.min(n - 1)] {
            sum_sq += v * v;
            cnt += 1;
        }
    }
    if cnt > 0 { (sum_sq / cnt as f64).sqrt() } else { 0.0 }
}

/// Evaluate `ctl_life_power_module` on a finished simulation result.
pub fn evaluate_power_module(p: &P, res: &CaseResult) -> Result<Report, String> {
    let t_skip = p.num("t_skip")?;
    let t_unit = p.choice("t_unit");
    let (_, meta_j, vals_j) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, yj_all) = series(&res.time, vals_j, t_skip)?;
    let tj_all = to_kelvin(&yj_all, &meta_j.unit, &t_unit);
    let n_all = t_all.len();

    // Optional case / baseplate temperature channel
    let tc_q = p.text("t_c_meas");
    let has_tc = !tc_q.trim().is_empty();
    let tc_all: Vec<f64> = if has_tc {
        let (_, meta_c, vals_c) = find_channel(res, &tc_q)?;
        let (_, _, yc) = series(&res.time, vals_c, t_skip)?;
        to_kelvin(&yc, &meta_c.unit, &t_unit)
    } else {
        // Estimate case temperature excursion as attenuated junction swing around minimum T_j.
        let frac = p.num("tc_swing_frac")?.clamp(0.0, 1.0);
        let t_min = tj_all.iter().copied().fold(f64::INFINITY, f64::min);
        tj_all.iter().map(|&tj| t_min + frac * (tj - t_min)).collect()
    };

    // Optional device current channel
    let i_q = p.text("i_meas");
    let i_all: Option<Vec<f64>> = if !i_q.trim().is_empty() {
        let (_, _, iv) = find_channel(res, &i_q)?;
        let (_, _, yi) = series(&res.time, iv, t_skip)?;
        Some(yi)
    } else {
        None
    };

    // Optional DC bus voltage channel
    let v_q = p.text("v_dc_meas");
    let v_dc_mean: f64 = if !v_q.trim().is_empty() {
        let (_, _, vv) = find_channel(res, &v_q)?;
        let (_, _, yv) = series(&res.time, vv, t_skip)?;
        yv.iter().map(|v| v.abs()).sum::<f64>() / yv.len().max(1) as f64
    } else {
        0.0
    };

    // Window selection (Full run, Last steady-state period, or Startup + steady state)
    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let tj = &tj_all[win.start..win.end];
    let tc = &tc_all[win.start..win.end];
    let i_win = i_all.as_ref().map(|v| &v[win.start..win.end]);
    let span_s = (t[t.len() - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("power module monitor needs a positive evaluation window".into());
    }
    let span_h = span_s / 3600.0;

    let gate = p.num("gate")?.max(0.0);
    let count_timed = |ts: &[f64], ys: &[f64], periodic: bool| -> Vec<TimedCycle> {
        let raw = if periodic {
            rainflow::rainflow_timed_periodic(ts, ys, gate)
        } else {
            rainflow::rainflow_timed(ts, ys, gate)
        };
        raw.into_iter().filter(|c| c.range > gate).collect()
    };

    let cyc_j = count_timed(t, tj, win.periodic);
    let cyc_c = count_timed(t, tc, win.periodic);
    let total_j = rainflow::total_timed_count(&cyc_j);
    let total_c = rainflow::total_timed_count(&cyc_c);

    // --- 1. Package interconnect / bond-wire mechanism (incl. DSC, Press-Pack & User Preset)
    let bw_preset = p.choice("bw_preset");
    let user_preset_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
    let preset_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
    let custom_pm = if bw_preset == PM_BONDWIRE_PRESETS[7]
        || (!user_preset_name.trim().is_empty() || !preset_json.trim().is_empty())
    {
        resolve_power_module_preset(&user_preset_name, &preset_json)
    } else {
        None
    };

    let is_dsc = bw_preset == PM_BONDWIRE_PRESETS[5];
    let is_press_pack = bw_preset == PM_BONDWIRE_PRESETS[6];
    let is_lesit = bw_preset == PM_BONDWIRE_PRESETS[3];

    let auto_ton = p.boolean("auto_ton");
    let t_on_fallback = p.num("t_on")?.max(0.01);
    let i_foot_fallback = p.num("i_foot")?.max(0.1);
    let n_wires = p.int("n_wires")?.max(1) as f64;
    let v_class = p.num("v_class")?.max(100.0);
    let d_wire = p.num("d_wire")?.max(10.0);

    let mut bay_exp = BayererExponents::CIPS_2008;
    let mut k_tech = if bw_preset == PM_BONDWIRE_PRESETS[0] {
        Bayerer::K_SI_IGBT
    } else if bw_preset == PM_BONDWIRE_PRESETS[1] {
        Bayerer::K_SIC_AL_WIRE
    } else if bw_preset == PM_BONDWIRE_PRESETS[2] {
        Bayerer::K_CU_AG_SINTER
    } else if is_dsc {
        Bayerer::K_DSC_SINTER
    } else if is_press_pack {
        Bayerer::K_PRESS_PACK
    } else {
        p.num("k_tech")?.max(1e-6)
    };
    let mut solder_exempt = is_press_pack;
    // Double-sided cooling balances top & bottom thermo-mechanical constraint, lowering DBC peel swing ~0.75x.
    let mut dbc_peel_factor = if is_dsc { 0.75 } else { 1.0 };

    if let Some(ref cp) = custom_pm {
        if cp.k_tech > 0.0 {
            k_tech = cp.k_tech;
        }
        if let Some(v) = cp.bayerer_k {
            bay_exp.k = v;
        }
        if let Some(v) = cp.beta1 {
            bay_exp.beta1 = v;
        }
        if let Some(v) = cp.beta2 {
            bay_exp.beta2 = v;
        }
        if let Some(v) = cp.beta3 {
            bay_exp.beta3 = v;
        }
        if let Some(v) = cp.beta4 {
            bay_exp.beta4 = v;
        }
        if let Some(v) = cp.beta5 {
            bay_exp.beta5 = v;
        }
        if let Some(v) = cp.beta6 {
            bay_exp.beta6 = v;
        }
        if cp.solder_exempt {
            solder_exempt = true;
        }
        if let Some(pf) = cp.dbc_peel_factor {
            if pf > 0.0 {
                dbc_peel_factor = pf;
            }
        }
    }
    let lesit = Lesit::default();

    let bw_cycle_dmg = |c: &TimedCycle, iv_opt: Option<&[f64]>| -> f64 {
        let nf = if is_lesit {
            lesit.cycles(c.range, c.mean)
        } else {
            let ton_raw = if auto_ton && c.t_on_s > 0.0 {
                c.t_on_s
            } else if auto_ton && c.t_off_s > 0.0 {
                c.t_off_s
            } else {
                t_on_fallback
            };
            let ton = ton_raw.clamp(0.1, 60.0);
            let i_foot = match iv_opt {
                Some(iv) => (cycle_rms_current(iv, c.start, c.end) / n_wires).max(0.1),
                None => i_foot_fallback,
            };
            let bay = Bayerer { t_on: ton, i_foot, v_class, d_um: d_wire };
            bay.cycles_with_exponents(c.range, c.min_val(), k_tech, &bay_exp)
        };
        if nf.is_finite() && nf > 0.0 { c.count / nf } else { 0.0 }
    };
    let d_bw: f64 = cyc_j.iter().map(|c| bw_cycle_dmg(c, i_win)).sum();

    // --- 2. Die-attach & baseplate solder mechanism (bypassed/exempt for bondwire-free Press-Pack)
    let sld_model = p.choice("solder_model");
    let f_set = p.num("cycles_per_day")?;
    let f_cyc_j = if f_set > 0.0 {
        f_set
    } else if total_j > 0.0 {
        (total_j / (span_s / 86400.0)).max(1e-6)
    } else {
        24.0
    };
    let sref = SolderRef {
        n_ref: custom_pm.as_ref().and_then(|c| c.solder_n_ref).unwrap_or(p.num("solder_n_ref")?).max(1.0),
        dt_ref: custom_pm.as_ref().and_then(|c| c.solder_dt_ref).unwrap_or(p.num("solder_dt_ref")?).max(1.0),
        f_ref: 24.0,
        tmax_ref: 398.15,
    };
    let dnp_m = custom_pm.as_ref().and_then(|c| c.solder_dnp_mm).unwrap_or(p.num("solder_dnp_mm")?) * 1e-3;
    let delta_cte = custom_pm.as_ref().and_then(|c| c.solder_d_cte_ppm).unwrap_or(p.num("solder_d_cte_ppm")?) * 1e-6;
    let thick_m = custom_pm.as_ref().and_then(|c| c.solder_thick_mm).unwrap_or(p.num("solder_thick_mm")?) * 1e-3;
    let crack_mm = custom_pm.as_ref().and_then(|c| c.solder_crack_mm).unwrap_or(p.num("solder_crack_mm")?);
    let eng = Engelmaier { dnp_m, delta_cte, thickness_m: thick_m, f_factor: 1.0, eps_f: 0.30 };
    let darv_sac = Darveaux::sac305(dnp_m, delta_cte, thick_m, crack_mm);
    let darv_snpb = Darveaux::snpb(dnp_m, delta_cte, thick_m, crack_mm);

    let sld_cycle_nf = |c: &TimedCycle| -> f64 {
        if solder_exempt {
            return f64::INFINITY;
        }
        if sld_model == PM_SOLDER_MODELS[0] {
            sref.cycles(&NorrisLandzberg::SAC, c.range, f_cyc_j, c.max_val())
        } else if sld_model == PM_SOLDER_MODELS[1] {
            sref.cycles(&NorrisLandzberg::SNPB, c.range, f_cyc_j, c.max_val())
        } else if sld_model == PM_SOLDER_MODELS[2] {
            eng.cycles(c.range, c.mean, f_cyc_j)
        } else if sld_model == PM_SOLDER_MODELS[3] {
            darv_sac.cycles(c.range, c.mean)
        } else {
            darv_snpb.cycles(c.range, c.mean)
        }
    };
    let sld_cycle_dmg = |c: &TimedCycle| -> f64 {
        let nf = sld_cycle_nf(c);
        if nf.is_finite() && nf > 0.0 { c.count / nf } else { 0.0 }
    };
    let d_sld: f64 = if solder_exempt { 0.0 } else { cyc_j.iter().map(&sld_cycle_dmg).sum() };

    // --- 3. DBC / AMB ceramic delamination from case/substrate temperature swing
    let dbc_preset = p.choice("dbc_preset");
    let mut dbc =
        DbcDelamination::from_preset(&dbc_preset, p.num("dbc_n_ref")?, p.num("dbc_dt_ref")?, p.num("dbc_exp")?);
    if let Some(ref cp) = custom_pm {
        if let Some(v) = cp.dbc_n_ref {
            dbc.n_ref = v;
        }
        if let Some(v) = cp.dbc_dt_ref {
            dbc.dt_ref = v;
        }
        if let Some(v) = cp.dbc_exp {
            dbc.exponent = v;
        }
    }
    let dbc_cycle_dmg = |c: &TimedCycle| -> f64 {
        let nf = dbc.cycles(c.range * dbc_peel_factor);
        if nf.is_finite() && nf > 0.0 { c.count / nf } else { 0.0 }
    };
    let d_dbc: f64 = cyc_c.iter().map(&dbc_cycle_dmg).sum();

    // --- 4. Startup + steady-state optional split
    let (d_bw_start, d_sld_start, d_dbc_start) = if let Some(split) = win.startup_split {
        let cj0 = count_timed(&t_all[..=split], &tj_all[..=split], false);
        let cc0 = count_timed(&t_all[..=split], &tc_all[..=split], false);
        let i_st = i_all.as_deref().map(|v| &v[..=split]);
        (
            cj0.iter().map(|c| bw_cycle_dmg(c, i_st)).sum::<f64>(),
            if solder_exempt { 0.0 } else { cj0.iter().map(&sld_cycle_dmg).sum::<f64>() },
            cc0.iter().map(&dbc_cycle_dmg).sum::<f64>(),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    // Mechanism Weibull shapes (allow user override via weibull_beta > 0 or custom preset)
    let user_beta = p.get_opt("weibull_beta").and_then(|_| p.num("weibull_beta").ok()).unwrap_or(0.0);
    let default_bw_beta = if let Some(b) = custom_pm.as_ref().and_then(|c| c.weibull_beta).filter(|&b| b > 0.0) {
        b
    } else if is_press_pack {
        4.0
    } else if is_dsc {
        3.5
    } else {
        3.0
    };
    let beta_bw = if user_beta > 0.0 { user_beta } else { default_bw_beta };
    let beta_sld = if user_beta > 0.0 { user_beta } else { 3.5 };
    let beta_dbc = if user_beta > 0.0 { user_beta } else { 4.0 };
    let ref_q = spec.ref_quantile;
    let duty = spec.duty_factor;

    let mech_life_h = |d_ss: f64, d_st: f64| -> f64 {
        let budget = (1.0 - d_st.max(0.0)).max(0.0);
        if budget <= 0.0 {
            0.0
        } else if d_ss > 0.0 {
            (budget * span_h / d_ss) / duty
        } else {
            f64::INFINITY
        }
    };

    let l_bw_h = mech_life_h(d_bw, d_bw_start);
    let l_sld_h = if solder_exempt { f64::INFINITY } else { mech_life_h(d_sld, d_sld_start) };
    let l_dbc_h = mech_life_h(d_dbc, d_dbc_start);

    let eta_bw = weibull_eta(l_bw_h, ref_q, beta_bw);
    let eta_sld = weibull_eta(l_sld_h, ref_q, beta_sld);
    let eta_dbc = weibull_eta(l_dbc_h, ref_q, beta_dbc);

    let b10_bw = if l_bw_h.is_finite() { l_bw_h * weibull_quantile_ratio(0.10, ref_q, beta_bw) } else { f64::INFINITY };
    let b10_sld =
        if l_sld_h.is_finite() { l_sld_h * weibull_quantile_ratio(0.10, ref_q, beta_sld) } else { f64::INFINITY };
    let b10_dbc =
        if l_dbc_h.is_finite() { l_dbc_h * weibull_quantile_ratio(0.10, ref_q, beta_dbc) } else { f64::INFINITY };

    // Competing-risks series Weibull module quantiles
    let mechs = [(eta_bw, beta_bw), (eta_sld, beta_sld), (eta_dbc, beta_dbc)];
    let mod_ref_h = series_weibull_quantile(&mechs, ref_q);
    let mod_b10_h = series_weibull_quantile(&mechs, 0.10);
    let mod_b1_h = series_weibull_quantile(&mechs, 0.01);

    // Governing mechanism = shortest B10 life
    let (gov_code, gov_name) = if b10_bw <= b10_sld && b10_bw <= b10_dbc {
        if is_press_pack {
            (4.0, "pressure-contact fretting / thermo-mechanical fatigue")
        } else if is_dsc {
            (1.0, "DSC sintered Cu-clip interconnect fatigue")
        } else {
            (1.0, "bondwire lift-off")
        }
    } else if b10_sld <= b10_dbc {
        (2.0, "solder fatigue")
    } else {
        (3.0, "DBC delamination")
    };

    let d_total_win = d_bw + d_sld + d_dbc;
    let d_total = d_total_win + d_bw_start + d_sld_start + d_dbc_start;
    let mod_repeats = if mod_ref_h.is_finite() && span_h > 0.0 { (mod_ref_h * duty) / span_h } else { f64::INFINITY };

    // Cumulative combined damage history aligned to the evaluated window
    let mut hist = vec![0.0; n_all];
    for c in &cyc_j {
        let idx = (win.start + c.end).min(n_all - 1);
        hist[idx] += bw_cycle_dmg(c, i_win) + sld_cycle_dmg(c);
    }
    for c in &cyc_c {
        let idx = (win.start + c.end).min(n_all - 1);
        hist[idx] += dbc_cycle_dmg(c);
    }
    for i in 1..n_all {
        hist[i] += hist[i - 1];
    }

    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off, hist, ..Default::default() };

    // Use module series Weibull life directly for unified projection metrics
    let mut proj = project_from_life_h(
        d_total,
        span_s,
        mod_ref_h * duty, // undo duty inside project_from_life_h which divides by duty
        mod_repeats,
        if total_j > 0.0 { Some(total_j) } else { None },
        &spec,
    );
    // Replace approximate single-beta B10/B1 with exact multi-beta competing-risks series Weibull quantiles
    proj.b10_h = mod_b10_h;
    proj.b10_yr = mod_b10_h / spec.op_hours_per_year;
    proj.b1_h = mod_b1_h;
    if spec.design_life_years > 0.0 && mod_b10_h.is_finite() {
        proj.b10_margin = Some(proj.b10_yr / spec.design_life_years);
    }

    emit_projection(&mut r, &proj, span_s, true);

    // Module-specific competing-risks breakdown
    r.m("module B10 life", mod_b10_h, "h");
    r.m("module B10 life (yr)", mod_b10_h / spec.op_hours_per_year, "yr");
    r.m("governing mechanism code", gov_code, "-");
    r.m("bondwire damage", d_bw + d_bw_start, "-");
    r.m("bondwire B10 life", b10_bw, "h");
    r.m("solder damage", d_sld + d_sld_start, "-");
    if !solder_exempt {
        r.m("solder B10 life", b10_sld, "h");
    } else {
        r.m("solder exempt", 1.0, "flag");
        r.m("bondwire exempt", 1.0, "flag");
    }
    r.m("dbc damage", d_dbc + d_dbc_start, "-");
    r.m("dbc B10 life", b10_dbc, "h");
    if (dbc_peel_factor - 1.0).abs() > 1e-6 {
        r.m("DBC peel stress factor", dbc_peel_factor, "-");
    }
    r.m("junction cycles counted", total_j, "-");
    r.m("case cycles counted", total_c, "-");
    let dtj_max = cyc_j.iter().map(|c| c.range).fold(0.0_f64, f64::max);
    let dtc_max = cyc_c.iter().map(|c| c.range).fold(0.0_f64, f64::max);
    r.m("max junction swing", dtj_max, "K");
    r.m("max case swing", dtc_max, "K");
    if v_dc_mean > 0.0 {
        r.m("mean DC bus voltage", v_dc_mean, "V");
    }
    let mean_ton =
        if total_j > 0.0 { cyc_j.iter().map(|c| c.count * c.t_on_s).sum::<f64>() / total_j } else { t_on_fallback };
    r.m("mean heating pulse t_on", mean_ton, "s");

    let win_tag = match spec.window_mode {
        WindowMode::FullRun => "full run",
        WindowMode::LastSteadyPeriod => "last steady-state period",
        WindowMode::StartupPlusSteady => "startup + steady state",
    };
    let tc_tag = if has_tc { "" } else { "; T_c estimated from T_j" };
    let pkg_tag = if is_press_pack {
        "; bondwire lift-off & solder fatigue eliminated by press-pack clamping (governed by pressure-contact fretting / thermo-mechanical fatigue)"
    } else if is_dsc {
        "; symmetric double-sided cooling (bondwire-free Ag-sintered Cu clip, 0.75× DBC peel stress)"
    } else if let Some(ref cp) = custom_pm {
        if !cp.name.is_empty() { "; custom user preset applied" } else { "; inline JSON preset applied" }
    } else {
        ""
    };
    let msg = format!(
        "governing mechanism: {gov_name} (code {:.0}); pkg={bw_preset}, solder={sld_model}, dbc={dbc_preset}, window={win_tag}{tc_tag}{pkg_tag}",
        gov_code
    );
    if r.note.is_empty() {
        r.note = msg;
    } else {
        r.note = format!("{msg}; {}", r.note);
    }
    Ok(r)
}
