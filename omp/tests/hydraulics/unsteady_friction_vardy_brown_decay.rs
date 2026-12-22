//! Turbulent unsteady friction (Vardy–Brown 2003), pipe upstream-only anchoring (Korteweg),
//! tabulated pump head curve with affinity scaling, and glycol / diesel liquid property checks.
//!
//! References:
//! * Vardy, A. E. & Brown, J. M. B. (2003), "Transient turbulent friction in smooth pipe flows",
//!   *J. Sound Vib.* 259(5):1011–1036:
//!     W(τ) = exp(−τ / C*) / (2 · √(π · τ)),  τ = ν·t/R²,
//!     C* = 12.86 / Re^κ,  κ = log₁₀(15.29 / Re^0.0567).
//!   The exact Laplace transform of W(τ) is Ŵ(p) = 1 / (2·√(p + 1/C*)), which adds the unsteady
//!   shear impedance 2·s / √(s·R²/ν + 1/C*) to the 1D water-hammer momentum equation. For a
//!   reservoir–valve line of length L and wave speed a (fundamental ω₁ = π·a/(2·L)), first-order
//!   perturbation of Γ(s)·L = i·π/2 gives the extra Vardy–Brown fundamental decay rate
//!     Δσ_VB = Re( i·ω₁ / √(i·ω₁·R²/ν + 1/C*) ).
//!   For L = 100 m, D = 0.1 m, water at 20 °C (ν ≈ 1.004e-6 m²/s), Re_ref = 10⁵, a ≈ 1220 m/s:
//!   ω₁ ≈ 19.16 rad/s, C* = 4.024e-4, Δσ_VB ≈ 0.0603 s⁻¹ (~2.0 % extra peak decay per period).
//! * Wylie, E. B. & Streeter, V. L. (1993), *Fluid Transients in Systems*, Prentice-Hall:
//!   Korteweg elastic wave speed a = √((B/ρ) / (1 + c₁·B·D/(E·e))), with c₁ = 1 − ν² (anchored
//!   against axial motion throughout) vs c₁ = 1 − ν/2 (anchored at the upstream end only).
//! * Melinder, Å. (2010), *Properties of Secondary Working Fluids for Indirect Systems*, IIR
//!   (aqueous ethylene and propylene glycol solutions at 30 % and 50 % mass fraction).
//! * ISO 4113 calibration fluid for diesel fuel injection equipment (ρ ≈ 826 kg/m³ at 20 °C,
//!   ν ≈ 2.55 mm²/s at 40 °C, B ≈ 1.5 GPa).

use crate::common::*;
use omp::hyd::fluid::{P_ATM, fluid};
use omp::hyd::wave::{fit_exponentials, vardy_brown_w};
use std::f64::consts::PI;

/// Independent evaluation of the Vardy & Brown (2003) turbulent unsteady-friction weighting function.
fn vb_weight_ref(tau: f64, re: f64) -> f64 {
    let kappa = (15.29 / re.powf(0.0567)).log10();
    let c_star = 12.86 / re.powf(kappa);
    (-tau / c_star).exp() / (2.0 * (PI * tau).sqrt())
}

/// Independent analytic extra fundamental decay rate Δσ_VB [1/s] from the Laplace transform of W(τ).
fn vb_extra_decay_rate(omega: f64, radius: f64, nu: f64, re: f64) -> f64 {
    let kappa = (15.29 / re.powf(0.0567)).log10();
    let c_star = 12.86 / re.powf(kappa);
    // z = 1/C* + i · (ω R² / ν); compute Re(i·ω / √z) = ω · Im(1/√z) · (-1) -> let √z = u + i v (u,v > 0):
    // i·ω / (u + i v) = i·ω·(u − i v)/(u² + v²) = (ω·v + i·ω·u)/(u² + v²).
    let zr = 1.0 / c_star;
    let zi = omega * radius * radius / nu;
    let r = zr.hypot(zi);
    let u = (0.5 * (r + zr)).sqrt();
    let v = (0.5 * (r - zr)).sqrt();
    omega * v / (u * u + v * v)
}

/// Decay rate [1/s] of the fundamental harmonic of `y` at angular frequency `w` over `[t0, t1]`.
fn fundamental_decay(t: &[f64], y: &[f64], w: f64, t0: f64, t1: f64) -> f64 {
    let dt = t[1] - t[0];
    let m = (2.0 * PI / w / dt).round() as usize;
    let i0 = t.iter().position(|&x| x >= t0).unwrap();
    let (mut xs, mut ls) = (vec![], vec![]);
    let mut k = i0;
    while k + m < t.len() && t[k + m] <= t1 {
        let seg = k..k + m;
        let mean = y[seg.clone()].iter().sum::<f64>() / m as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for j in seg {
            re += (y[j] - mean) * (w * t[j]).cos();
            im -= (y[j] - mean) * (w * t[j]).sin();
        }
        let amp = 2.0 / m as f64 * re.hypot(im);
        xs.push(t[k] + 0.5 * m as f64 * dt);
        ls.push(amp.ln());
        k += m;
    }
    assert!(xs.len() >= 3, "too few oscillation periods in [{t0}, {t1}]");
    let n = xs.len() as f64;
    let (mx, ml) = (xs.iter().sum::<f64>() / n, ls.iter().sum::<f64>() / n);
    let sxy: f64 = xs.iter().zip(&ls).map(|(x, l)| (x - mx) * (l - ml)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    -sxy / sxx
}

#[test]
fn vardy_brown_weighting_function_and_turbulent_peak_decay() {
    // 1. Direct kernel check against independent Vardy-Brown (2003) formula and 20-term exponential fit.
    for &re in &[1.0e4_f64, 1.0e5_f64, 1.0e6_f64] {
        let kappa = (15.29 / re.powf(0.0567)).log10();
        let c_star = 12.86 / re.powf(kappa);
        for &tau in &[1e-5, 1e-4, 5e-4, 2e-3] {
            let w_got = vardy_brown_w(tau, re);
            let w_ref = vb_weight_ref(tau, re);
            assert_rel_close(w_got, w_ref, 1e-12, &format!("vardy_brown_w Re={re:.0e} tau={tau:.1e}"));
        }
        let tau_min = 0.05 * c_star;
        let terms = fit_exponentials(&|tau| vardy_brown_w(tau, re), tau_min, 20);
        assert!(!terms.is_empty(), "exponential fit returned no terms for Re={re:.0e}");
        for &mult in &[0.5, 1.0, 2.0] {
            let tau = mult * c_star;
            let w_fit: f64 = terms.iter().map(|&(m, n)| m * (-n * tau).exp()).sum();
            let w_ref = vb_weight_ref(tau, re);
            assert!(
                rel(w_fit, w_ref) < 0.05,
                "exponential fit Re={re:.0e} tau={tau:.2e}: {w_fit:.5} vs {w_ref:.5}"
            );
        }
    }

    // 2. Paired turbulent water-hammer run: identical pipes (both Haaland + anchored upstream only),
    //    one quasi-steady (`Off`) and one `Vardy–Brown (turbulent)` at `re_ref = 1e5`, so the
    //    difference Δσ = σ_VB − σ_QS isolates the Vardy–Brown contribution cleanly.
    let mut b = B::new("vardy_brown_decay_pair", "");
    for (idx, (tag, mode)) in [("QS", "Off"), ("VB", "Vardy–Brown (turbulent)")].iter().enumerate() {
        let y = 140.0 * idx as f32;
        let res = b.add("hyd_ambient", &format!("Res_{tag}"), 0.0, y, &[("p", f(FnSpec::Const { v: 30.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
        let pipe = b.add(
            "hyd_pipe",
            &format!("Pipe_{tag}"),
            200.0,
            y,
            &[
                ("mode", ch("Wave (method of characteristics)")),
                ("len", n(100.0)),
                ("d", n(100.0)),
                ("rough", n(50.0)),
                ("E_wall", n(200.0)),
                ("t_wall", n(2.0)),
                ("poisson", n(0.3)),
                ("nseg", i(20)),
                ("corr", ch("Haaland")),
                ("unsteady", ch(mode)),
                ("re_ref", n(1.0e5)),
                ("anchoring", ch("Anchored at the upstream end only")),
            ],
        );
        let valve = b.add(
            "hyd_valve_2way",
            &format!("Valve_{tag}"),
            400.0,
            y,
            &[
                ("kvs", n(100.0)),
                ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.10, 1.0], [0.11, 0.0], [10.0, 0.0]] })),
            ],
        );
        let out = b.add("hyd_ambient", &format!("Out_{tag}"), 600.0, y, &[("p", f(FnSpec::Const { v: 29.8 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
        b.con(res, "node", pipe, "in");
        b.con(pipe, "out", valve, "in");
        b.con(valve, "out", out, "node");
    }
    b.p.study.kind = StudyKind::Transient;
    b.p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    b.p.study.t_end = 1.6;
    b.p.study.dt = 1e-3;
    b.p.study.out_dt = 1e-3;
    b.p.study.gravity = [0.0; 3];

    let r = run(&b.p, 0);
    let a_vb = last(&r, "Pipe_VB", "wave speed");
    let a_qs = last(&r, "Pipe_QS", "wave speed");
    assert_rel_close(a_vb, a_qs, 1e-9, "paired wave speeds must be identical");

    let w1 = PI * a_vb / (2.0 * 100.0);
    let p_qs = channel(&r, "Pipe_QS", "outlet pressure");
    let p_vb = channel(&r, "Pipe_VB", "outlet pressure");

    let sig_qs = fundamental_decay(&r.time, &p_qs, w1, 0.15, 1.55);
    let sig_vb = fundamental_decay(&r.time, &p_vb, w1, 0.15, 1.55);
    let dsig_sim = sig_vb - sig_qs;

    let water = fluid("Water").unwrap();
    let nu = water.mu(293.15) / water.rho(293.15, 30.0e5);
    let dsig_ref = vb_extra_decay_rate(w1, 0.05, nu, 1.0e5);

    measure("sigma_ratio_vb_qs", sig_vb / sig_qs, 1.0 + dsig_ref / sig_qs);
    measure("dsigma_vb", dsig_sim, dsig_ref);
    assert!(
        sig_vb > sig_qs * 1.4,
        "Vardy-Brown must damp turbulent transients markedly more than quasi-steady ({sig_vb:.4} vs {sig_qs:.4} 1/s)"
    );
    // Observed -3.0 % (the extra decay of the run is slightly below the first-order Laplace-domain value). The
    // reference is a first-order perturbation, and the run has the finite 10 ms valve closure, the steady/unsteady
    // cross-coupling of a square-wave transient and the 20-term exponential discretization of W(tau); 6 % is twice
    // the observed deviation.
    assert!(
        rel(dsig_sim, dsig_ref) < 0.06,
        "Vardy-Brown extra fundamental decay Δσ = {dsig_sim:.4} 1/s vs analytic Laplace-domain {dsig_ref:.4} 1/s (σ_VB={sig_vb:.4}, σ_QS={sig_qs:.4})"
    );
}

#[test]
fn pipe_upstream_only_anchoring_korteweg_wave_speed() {
    // Demo compares both-ends anchored (c1 = 1 - ν² = 0.91) vs upstream-only anchored (c1 = 1 - ν/2 = 0.85).
    let p = demo_id("hyd_water_hammer_turbulent_unsteady_friction");
    let r = run(&p, 0);

    let a_both = last(&r, "Pipe Baseline", "wave speed");
    let a_up = last(&r, "Pipe VardyBrown", "wave speed");

    let water = fluid("Water").unwrap();
    let (t_k, p_pa) = (293.15, 30.0e5);
    let b_mod = water.bulk(t_k, p_pa);
    let rho = water.rho(t_k, p_pa);
    let (d, e_wall, t_wall, nu) = (0.10, 200.0e9, 0.002, 0.3);

    let korteweg = |c1: f64| ((b_mod / rho) / (1.0 + c1 * b_mod * d / (e_wall * t_wall))).sqrt();
    let a_both_ref = korteweg(1.0 - nu * nu);
    let a_up_ref = korteweg(1.0 - 0.5 * nu);

    // MOC adjusts wave speed slightly to match an integer number of reaches (~82 reaches -> ≤ 0.7 %).
    assert_rel_close(a_both, a_both_ref, 0.01, "both-ends anchored Korteweg wave speed");
    assert_rel_close(a_up, a_up_ref, 0.01, "upstream-only anchored Korteweg wave speed");
    assert!(
        a_up > a_both + 5.0,
        "upstream-only anchoring (c1 = 1 - ν/2) must yield higher wave speed than both-ends (c1 = 1 - ν²): {a_up:.2} vs {a_both:.2} m/s"
    );
}

#[test]
fn pump_curve_table_and_affinity_laws() {
    let table_pts = vec![[0.0, 24.0], [20.0, 22.0], [40.0, 17.0], [60.0, 10.0], [80.0, 0.0]];
    let g = 9.80665;
    let d_ori = 0.010;
    let cd = 0.65;
    let cda = cd * PI * d_ori * d_ori / 4.0;

    let eval_table = |q_lpm: f64| -> f64 {
        if q_lpm <= table_pts[0][0] {
            return table_pts[0][1];
        }
        for w in table_pts.windows(2) {
            if q_lpm <= w[1][0] {
                let u = (q_lpm - w[0][0]) / (w[1][0] - w[0][0]);
                return w[0][1] + u * (w[1][1] - w[0][1]);
            }
        }
        table_pts.last().unwrap()[1]
    };

    for &(rpm, label) in &[(3000.0_f64, "rated"), (2000.0_f64, "affinity_2000")] {
        let s = rpm / 3000.0;
        // Independent intersection of scaled table H(Q) = s² · H_rated(Q / s) with orifice head Q² / (2 g (Cd A)²).
        let mut lo = 0.0_f64;
        let mut hi = 80.0 * s;
        for _ in 0..80 {
            let q_lpm = 0.5 * (lo + hi);
            let q_m3s = q_lpm / 60_000.0;
            let h_pump = s * s * eval_table(q_lpm / s);
            let h_sys = (q_m3s / cda).powi(2) / (2.0 * g);
            if h_pump > h_sys {
                lo = q_lpm;
            } else {
                hi = q_lpm;
            }
        }
        let q_ref = 0.5 * (lo + hi);
        let h_ref = s * s * eval_table(q_ref / s);

        let mut b = B::new("pump_table", "");
        let up = b.add("hyd_ambient", "Supply", 0.0, 0.0, &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
        let pump = b.add(
            "hyd_pump",
            "Pump",
            200.0,
            0.0,
            &[
                ("speed", f(FnSpec::Const { v: rpm })),
                ("n_rated", n(3000.0)),
                ("curve", ch("Table (flow, head)")),
                ("table", f(FnSpec::Table { pts: table_pts.clone() })),
            ],
        );
        let ori = b.add("hyd_orifice", "Orifice", 400.0, 0.0, &[("d", n(10.0)), ("cd", n(cd))]);
        let dn = b.add("hyd_ambient", "Return", 600.0, 0.0, &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
        b.con(up, "node", pump, "in");
        b.con(pump, "out", ori, "in");
        b.con(ori, "out", dn, "node");
        b.p.study.kind = StudyKind::Transient;
        b.p.study.substeps.mode = omp::model::SteppingMode::Fixed;
        b.p.study.t_end = 0.4;
        b.p.study.dt = 0.02;
        b.p.study.out_dt = 0.1;
        b.p.study.gravity = [0.0; 3];

        let r = run(&b.p, 0);
        let q_sim = last(&r, "Pump", "flow");
        let h_sim = last(&r, "Pump", "head");
        assert_rel_close(q_sim, q_ref, 0.005, &format!("{label}: tabulated pump flow"));
        assert_rel_close(h_sim, h_ref, 0.005, &format!("{label}: tabulated pump head"));
    }
}

#[test]
fn glycol_and_diesel_property_points_and_laminar_pipe_viscosity() {
    // 1. Melinder (2010) / ASHRAE Handbook Fundamentals reference points at 20 °C (293.15 K) and 1 atm
    //    for aqueous ethylene glycol (MEG) and propylene glycol (MPG) solutions (30 % and 50 % mass).
    //    Observed deviations of the model from these points (20 °C): ρ -0.57 % to -0.28 %, c_p within 1.04 %, k +1.0 %
    //    to +4.5 % (ethylene glycol 30 %), μ -11 % (ethylene glycol 50 %), -7.8 % (ethylene glycol 30 %), -4.4 % and
    //    -0.9 % for the propylene glycol solutions. Tolerances used: 1 % on ρ, 1.5 % on c_p, 5 % on k and 12 % on μ; the
    //    ethylene glycol viscosity is the least well reproduced point (see the report).
    let glycols = [
        // (name, rho [kg/m³], cp [J/(kg·K)], k [W/(m·K)], mu [mPa·s])
        ("Ethylene glycol 30 %", 1041.0, 3680.0, 0.445, 2.35),
        ("Ethylene glycol 50 %", 1071.0, 3300.0, 0.382, 4.15),
        ("Propylene glycol 30 %", 1027.0, 3860.0, 0.435, 3.10),
        ("Propylene glycol 50 %", 1043.0, 3550.0, 0.356, 6.45),
    ];
    for (gi, &(name, rho_ref, cp_ref, k_ref, mu_mpa_ref)) in glycols.iter().enumerate() {
        let fl = fluid(name).unwrap_or_else(|e| panic!("fluid {name}: {e}"));
        let pr20 = fl.props(293.15, P_ATM);
        let pr60 = fl.props(333.15, P_ATM);
        measure(&format!("glycol{gi}_rho"), pr20.rho, rho_ref);
        measure(&format!("glycol{gi}_cp"), pr20.cp, cp_ref);
        measure(&format!("glycol{gi}_k"), pr20.k, k_ref);
        measure(&format!("glycol{gi}_mu"), pr20.mu * 1e3, mu_mpa_ref);
        assert_rel_close(pr20.rho, rho_ref, 0.01, &format!("{name} rho(20°C)"));
        assert_rel_close(pr20.cp, cp_ref, 0.015, &format!("{name} cp(20°C)"));
        assert_rel_close(pr20.k, k_ref, 0.05, &format!("{name} k(20°C)"));
        assert_rel_close(pr20.mu * 1e3, mu_mpa_ref, 0.12, &format!("{name} mu(20°C)"));
        // Physical temperature trends: heating lowers density and viscosity and raises cp.
        assert!(pr60.rho < pr20.rho, "{name}: density must decrease with temperature");
        assert!(pr60.mu < 0.6 * pr20.mu, "{name}: viscosity must drop markedly from 20 to 60 °C");
        assert!(pr60.cp > pr20.cp, "{name}: specific heat of glycol-water rises with temperature");
    }

    // 2. ISO 4113 diesel calibration fluid: ρ(20 °C) = 826 kg/m³, ν(40 °C) = 2.55 mm²/s, B(20 °C) = 1.5 GPa.
    let diesel = fluid("Diesel fuel (ISO 4113 test oil)").unwrap();
    let d20 = diesel.props(293.15, P_ATM);
    let d40 = diesel.props(313.15, P_ATM);
    assert_rel_close(d20.rho, 826.0, 0.005, "ISO 4113 diesel rho(20°C)");
    assert_rel_close(d40.nu * 1e6, 2.55, 0.005, "ISO 4113 diesel nu(40°C) [mm²/s]");
    assert_rel_close(diesel.bulk(293.15, P_ATM), 1.5e9, 0.005, "ISO 4113 diesel bulk modulus(20°C)");

    // 3. End-to-end component verification: laminar Hagen–Poiseuille pressure drop Δp = 128·μ·L·Q / (π·D⁴)
    //    confirms that `hyd_ambient` fluid selection propagates the true viscosity of Ethylene glycol 50 %
    //    and Diesel fuel into `hyd_pipe`. The four glycol rows also compare Δp with the Hagen–Poiseuille value of the
    //    published viscosity of part 1 (12 %, the tolerance of that table).
    for &(kind, key, name, t_k, mu_pub_mpa) in &[
        ("hyd_ambient", "fluid", "Ethylene glycol 30 %", 293.15, Some(2.35)),
        ("hyd_ambient", "fluid", "Ethylene glycol 50 %", 293.15, Some(4.15)),
        ("hyd_ambient", "fluid", "Propylene glycol 30 %", 293.15, Some(3.10)),
        ("hyd_ambient", "fluid", "Propylene glycol 50 %", 293.15, Some(6.45)),
        ("hyd_ambient", "fluid", "Diesel fuel (ISO 4113 test oil)", 313.15, None),
    ] {
        let fl = fluid(name).unwrap();
        let mu = fl.mu(t_k);
        let (l, d): (f64, f64) = (5.0, 0.010);
        let q_lpm = 1.0;
        let q_m3s = q_lpm / 60_000.0;
        let dp_exact = 128.0 * mu * l * q_m3s / (PI * d.powi(4));

        let mut b = B::new("fluid_laminar_check", "");
        let src = b.add(
            kind,
            "In",
            0.0,
            0.0,
            &[(key, ch(name)), ("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: t_k }))],
        );
        let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(l)), ("d", n(d * 1e3)), ("corr", ch("Colebrook–White"))]);
        let dst = b.add(
            kind,
            "Out",
            400.0,
            0.0,
            &[(key, ch(name)), ("mode", ch("Pressure (reservoir)")), ("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: t_k }))],
        );
        b.con(src, "node", pipe, "in");
        b.con(pipe, "out", dst, "node");
        b.p.study.kind = StudyKind::Transient;
        b.p.study.substeps.mode = omp::model::SteppingMode::Fixed;
        b.p.study.t_end = 0.2;
        b.p.study.dt = 0.05;
        b.p.study.out_dt = 0.1;
        b.p.study.gravity = [0.0; 3];

        let r = run(&b.p, 0);
        let dp_sim = last(&r, "Pipe", "pressure drop");
        let re_sim = last(&r, "Pipe", "Reynolds number");
        assert!(re_sim < 2000.0, "{name}: expected laminar flow, got Re = {re_sim}");
        assert_rel_close(dp_sim, dp_exact, 0.005, &format!("{name}: Hagen-Poiseuille Δp"));
        if let Some(mu_pub) = mu_pub_mpa {
            let dp_pub = 128.0 * (mu_pub * 1e-3) * l * q_m3s / (PI * d.powi(4));
            measure(&format!("hyd_ambient_dp_{name}"), dp_sim, dp_pub);
            assert_rel_close(dp_sim, dp_pub, 0.12, &format!("{name}: Δp against the published viscosity"));
        }
    }
}
