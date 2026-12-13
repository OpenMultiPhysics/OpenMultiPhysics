//! `solid_cure`: cure kinetics of a thermoset resin (Kamal–Sourour autocatalytic model with diffusion
//! control) under a prescribed cure cycle or adiabatically, with the glass transition temperature, the
//! CHILE resin modulus and the chemical shrinkage strain that follow from the degree of cure.

use super::{Checks, Out, interp, pos};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, ParamDef, choice, num};
use crate::model::Project;
use crate::pde::solid::cure::{KamalSourour, R_GAS, chile_modulus, dibenedetto_tg, integrate, nth_order_isothermal, shrinkage_strain};

const MODES: &[&str] = &["Isothermal", "Ramp and hold", "Adiabatic"];
const RAMP: &[&str] = &["Ramp and hold"];
const ADIA: &[&str] = &["Adiabatic"];

pub(super) const NOTES: &str = "Degree of cure α(t) of a thermoset resin from the Kamal–Sourour model (Kamal & Sourour 1973)\n\n\
$$ \\frac{d\\alpha}{dt} = \\frac{(k_1 + k_2 \\alpha^m)(1 - \\alpha)^n}{1 + e^{C(\\alpha - \\alpha_{c0} - \\alpha_{cT} T)}}, \\quad k_i = A_i e^{-E_i / (R T)} $$\n\n\
(diffusion factor of Fournier et al. 1996; C = 0 switches it off), integrated with classical RK4 (fourth order) on the study time step.\n\n\
• Temperature: isothermal T0; a cure cycle (ramp from T0 at the given rate to the hold temperature); or adiabatic, where the reaction \
heat raises the temperature, c_p dT/dt = H_r dα/dt, so that T − T0 = (H_r / c_p)(α − α0) (energy balance, reported).\n\
• Glass transition: DiBenedetto, Tg = Tg0 + (Tg∞ − Tg0) λα / (1 − (1 − λ)α) (Pascault & Williams 1990).\n\
• Resin modulus: CHILE (cure hardening instantaneous linear elastic, Johnston 1997; Bogetti & Gillespie 1992): linear between the \
gel point α_gel and α_diff from E0 to E∞, with the curvature parameter γ.\n\
• Chemical shrinkage: isotropic linear strain ε_ch = (1 − V_sh α)^{1/3} − 1 for the total volumetric shrinkage V_sh.\n\
• Check: with A2 = 0 and C = 0 the isothermal n-th order solution α = 1 − [1 − (1 − n) k1 t]^{1/(1 − n)} is exact (reported as the \
deviation at the end).\n\
• Use the results as the time-dependent resin modulus and the eigenstrain of a residual-stress analysis.";

pub(super) fn def() -> CompDef {
    let (g_k, g_t, g_p) = ("Kinetics (Kamal-Sourour)", "Temperature", "Resin properties");
    let params: Vec<ParamDef> = vec![
        num("a1", "A1", g_k, "1/s", 1.0e5),
        num("e1", "E1", g_k, "J/mol", 70.0e3),
        num("a2", "A2", g_k, "1/s", 2.0e5),
        num("e2", "E2", g_k, "J/mol", 60.0e3),
        num("m", "Exponent m", g_k, "-", 0.5),
        num("n", "Exponent n", g_k, "-", 1.5),
        num("diff_c", "Diffusion coefficient C (0: off)", g_k, "-", 30.0),
        num("alpha_c0", "Critical cure α_c0", g_k, "-", -1.5),
        num("alpha_ct", "Critical cure slope α_cT", g_k, "1/K", 5.5e-3).help("Critical degree of cure α_c = α_c0 + α_cT T at which diffusion takes over."),
        num("alpha0", "Initial degree of cure", g_k, "-", 0.0),
        choice("mode", "Temperature history", g_t, MODES, "Ramp and hold"),
        num("t0", "Initial (isothermal) temperature T0", g_t, "K", 293.15),
        num("ramp", "Heating rate", g_t, "K/s", 2.0 / 60.0).when("mode", RAMP),
        num("t_hold", "Hold temperature", g_t, "K", 450.0).when("mode", RAMP),
        num("h_r", "Reaction heat H_r", g_t, "J/kg", 4.0e5).when("mode", ADIA),
        num("cp", "Specific heat c_p", g_t, "J/(kg·K)", 1500.0).when("mode", ADIA),
        num("tg0", "Tg of the uncured resin", g_p, "K", 258.0),
        num("tg_inf", "Tg of the fully cured resin", g_p, "K", 483.0),
        num("lambda_tg", "DiBenedetto λ", g_p, "-", 0.4),
        num("e_0", "Modulus before gelation E0", g_p, "Pa", 1.0e6),
        num("e_inf", "Modulus fully cured E∞", g_p, "Pa", 3.5e9),
        num("alpha_gel", "Gel point α_gel", g_p, "-", 0.5),
        num("alpha_diff", "End of the modulus build-up α_diff", g_p, "-", 0.95),
        num("gamma_chile", "CHILE curvature γ", g_p, "-", 0.0),
        num("v_sh", "Total volumetric shrinkage V_sh", g_p, "-", 0.06),
    ];
    CompDef {
        kind: super::CURE,
        name: "Cure kinetics (Kamal-Sourour, Tg, modulus, shrinkage)",
        dim: Dim::D0,
        cat: Cat::Flexible,
        also: &[],
        icon: "α",
        chrono: "native RK4 integration of the cure kinetics",
        description: "Degree of cure of a thermoset resin over a cure cycle (isothermal, ramp and hold, or adiabatic) from the Kamal–Sourour \
                      autocatalytic model with diffusion control, with the glass transition (DiBenedetto), the CHILE resin modulus and the \
                      chemical shrinkage strain. Transient study. Wire 'part' to the composite FE part and 'thermal' to autoclave/oven temperature BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

pub(super) fn run(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let st = &p.project.study;
    let t_end = st.t_end;
    let dt = st.dt;
    if !(t_end > 0.0 && dt > 0.0) {
        return Err(format!("{}: the study needs a positive end time and time step", p.comp.name));
    }
    let n_steps = ((t_end / dt).ceil() as usize).clamp(1, 10_000_000);
    let ks = KamalSourour {
        a1: p.num("a1")?.max(0.0),
        e1: p.num("e1")?,
        a2: p.num("a2")?.max(0.0),
        e2: p.num("e2")?,
        m: p.num("m")?,
        n: p.num("n")?,
        diff_c: p.num("diff_c")?.max(0.0),
        alpha_c0: p.num("alpha_c0")?,
        alpha_ct: p.num("alpha_ct")?,
    };
    let alpha0 = p.num("alpha0")?.clamp(0.0, 1.0);
    let mut t0 = pos(p, "t0")?;
    let mode = p.choice("mode");
    let (ramp, mut t_hold) = (p.num("ramp")?.abs(), p.num("t_hold")?);
    if let Some(tv) = super::map_temp(p) {
        if mode == MODES[0] {
            if !crate::validate::analysis_map::is_param_driven(p.comp, "t0")
                && !crate::validate::analysis_map::has_explicit_param(p.comp, "t0")
            {
                t0 = tv;
            }
        } else if !crate::validate::analysis_map::is_param_driven(p.comp, "t_hold")
            && !crate::validate::analysis_map::has_explicit_param(p.comp, "t_hold")
        {
            t_hold = tv;
        }
    }
    let temp = move |t: f64| -> f64 {
        if mode == RAMP[0] {
            let up = if t_hold >= t0 { (t0 + ramp * t).min(t_hold) } else { (t0 - ramp * t).max(t_hold) };
            if ramp > 0.0 { up } else { t0 }
        } else {
            t0
        }
    };
    let adiabatic = if p.choice("mode") == ADIA[0] { Some(pos(p, "h_r")? / pos(p, "cp")?) } else { None };
    let s = integrate(&ks, &temp, alpha0, t_end, n_steps, adiabatic);
    let (tg0, tgi, lam) = (pos(p, "tg0")?, pos(p, "tg_inf")?, p.num("lambda_tg")?);
    let (e0, ei, ag, ad, gm) = (p.num("e_0")?, p.num("e_inf")?, p.num("alpha_gel")?, p.num("alpha_diff")?, p.num("gamma_chile")?);
    let vsh = p.num("v_sh")?;
    let ts: Vec<f64> = s.iter().map(|q| q.t).collect();
    let al: Vec<f64> = s.iter().map(|q| q.alpha).collect();
    let tk: Vec<f64> = s.iter().map(|q| q.temp).collect();
    let rate: Vec<f64> = s.iter().map(|q| q.rate).collect();
    let tg: Vec<f64> = al.iter().map(|&a| dibenedetto_tg(a, tg0, tgi, lam)).collect();
    let em: Vec<f64> = al.iter().map(|&a| chile_modulus(a, e0, ei, ag, ad, gm)).collect();
    let sh: Vec<f64> = al.iter().map(|&a| shrinkage_strain(a, vsh)).collect();
    // output times of the study
    let odt = if st.out_dt > 0.0 { st.out_dt.max(dt) } else { dt };
    let n_out = ((t_end / odt).round() as usize).clamp(1, 100_000);
    let to: Vec<f64> = (0..=n_out).map(|i| (i as f64 * odt).min(t_end)).collect();
    let samp = |y: &[f64]| -> Vec<f64> { to.iter().map(|&t| interp(&ts, y, t)).collect() };
    out.series("degree of cure α", "-", &to, &samp(&al));
    out.series("cure rate dα/dt", "1/s", &to, &samp(&rate));
    out.series("temperature", "K", &to, &samp(&tk));
    out.series("glass transition Tg", "K", &to, &samp(&tg));
    out.series("resin modulus (CHILE)", "Pa", &to, &samp(&em));
    out.series("chemical shrinkage strain", "-", &to, &samp(&sh));
    let last = *s.last().unwrap();
    log(format!("{}: {} RK4 steps of {:.4e} s; α(t_end) = {:.5}, T = {:.2} K, Tg = {:.2} K", p.comp.name, n_steps, t_end / n_steps as f64, last.alpha, last.temp, tg.last().copied().unwrap_or(f64::NAN)));
    out.metric("final degree of cure", last.alpha, "-");
    out.metric("final Tg", *tg.last().unwrap(), "K");
    out.metric("final resin modulus", *em.last().unwrap(), "Pa");
    out.metric("final shrinkage strain", *sh.last().unwrap(), "-");
    let (imax, rmax) = rate.iter().enumerate().fold((0usize, 0.0f64), |a, (i, &r)| if r > a.1 { (i, r) } else { a });
    out.metric("peak cure rate", rmax, "1/s");
    out.metric("time of the peak cure rate", ts[imax], "s");
    if let Some(i) = al.iter().position(|&a| a >= ag) {
        out.metric("gel time (α = α_gel)", ts[i], "s");
    }
    if let Some(i) = (0..s.len()).find(|&i| tk[i] < tg[i]) {
        out.metric("vitrification time (Tg = T)", ts[i], "s");
    }
    if let Some(dtad) = adiabatic {
        let t_max = tk.iter().cloned().fold(f64::MIN, f64::max);
        out.metric("adiabatic temperature rise", t_max - t0, "K");
        out.metric("energy balance (T − T0) − (H_r/c_p)(α − α0)", (last.temp - t0) - dtad * (last.alpha - alpha0), "K");
    }
    if ks.a2 == 0.0 && ks.diff_c == 0.0 && adiabatic.is_none() && p.choice("mode") == MODES[0] && alpha0 == 0.0 {
        let k1 = ks.a1 * (-ks.e1 / (R_GAS * t0)).exp();
        let exact = nth_order_isothermal(k1, ks.n, t_end);
        out.metric("n-th order closed form α(t_end)", exact, "-");
        out.metric("deviation from the closed form", last.alpha - exact, "-");
    }
    out.curve("Tg versus degree of cure", "α", "-", "K", (0..=50).map(|i| i as f64 / 50.0).collect(), (0..=50).map(|i| dibenedetto_tg(i as f64 / 50.0, tg0, tgi, lam)).collect());
    out.curve("cure rate versus degree of cure", "α", "-", "1/s", samp(&al), samp(&rate));
    Ok(())
}

pub(super) fn validate(p: &P, project: &Project, v: &mut Checks) {
    v.positive(p, &["t0", "tg0", "tg_inf"]);
    for k in ["a1", "a2", "diff_c"] {
        if p.num(k).map(|x| x < 0.0).unwrap_or(true) {
            v.err(format!("'{k}' must not be negative"));
        }
    }
    v.range(p, "alpha0", 0.0, 1.0);
    v.range(p, "v_sh", 0.0, 0.5);
    if p.num("alpha_gel").unwrap_or(0.0) >= p.num("alpha_diff").unwrap_or(1.0) {
        v.err("α_gel must be below α_diff".into());
    }
    if p.choice("mode") == ADIA[0] {
        v.positive(p, &["h_r", "cp"]);
    }
    if p.choice("mode") == RAMP[0] && p.num("ramp").unwrap_or(0.0) <= 0.0 {
        v.err("the heating rate must be positive".into());
    }
    let st = &project.study;
    if !(st.t_end > 0.0 && st.dt > 0.0) {
        v.err("the study needs a positive end time and time step".into());
    } else if st.t_end / st.dt > 2.0e6 {
        v.warn("more than 2 million RK4 steps: increase the study time step".into());
    }
}
