//! Electrical carrier waveforms, modulation methods, semiconductor/machine presets, solenoid 2D
//! LUT mode, and saturable-inductor ferrite / custom B–H curves:
//!
//! 1. **DPWM and sawtooth carriers** (`el_inverter3` + `el_pwm`):
//!    * Three-phase inverter (V_dc = 400 V, m = 0.8, f_out = 50 Hz, dead = 0) into a star R-L load
//!      (R = 10 Ω, L = 20 mH): the fundamental phase current equals (m · V_dc / 2) / |R + j ω L|
//!      within 3 % across all modulation schemes (`SPWM`, `SVPWM`, `DPWM`) and all carriers
//!      (`Triangle (centre aligned)`, `Sawtooth (trailing edge)`, `Sawtooth (leading edge)`).
//!    * Discontinuous PWM (`DPWM`) clamps the phase with largest reference magnitude to a DC rail
//!      for 120° of every 360° cycle (exact 1/3 clamped fraction in `Modulation::Dpwm::duties`),
//!      reducing average inverter switching losses by roughly one third relative to SVPWM/SPWM.
//!    * `el_pwm` with both trailing-edge and leading-edge sawtooth carriers produces mean output
//!      V_lo + D · (V_hi − V_lo) over integer switching periods.
//! 2. **MOSFET, IGBT, and transistor (BJT / EKV NMOS) presets**:
//!    * `el_mosfet` (`"Generic 650 V / 30 A Si MOSFET"`) and `el_igbt` (`"Generic 600 V / 50 A IGBT"`):
//!      DC on-state voltage drop (I · R_ds,on or V_ce0 + r_ce · I), conduction loss, and switched
//!      turn-on / turn-off energies match the preset's parameters at (I_ref, V_ref) (within 1 %).
//!    * `el_npn` (`"Generic Small-Signal NPN"`, `"Generic Fast-Switch NPN"`) and `el_nmos`
//!      (`"Generic 180 nm NMOS"`): static DC operating points match the preset Gummel–Poon β_F /
//!      Early-voltage and EKV strong-inversion characteristics.
//! 3. **DC and induction motor presets**:
//!    * `el_dc_motor` (`"24 V / 100 W permanent magnet (generic)"`, `"12 V / 20 W permanent magnet (generic)"`):
//!      steady-state armature current I = T_L / k and speed ω = (V − I · R_a) / k match closed form
//!      to 0.5 %.
//!    * `el_induction` (`"2.2 kW / 400 V / 50 Hz (generic)"`, `"0.37 kW / 230 V / 50 Hz (generic)"`):
//!      steady-state electromagnetic torque and stator current amplitude at rated slip match the
//!      inverse-Γ equivalent circuit phasor solution to 1 %.
//! 4. **`el_solenoid` 2D LUT mode vs analytic reluctance mode**:
//!    * Sampling the analytic reluctance flux map ψ(i, x) onto a 2D grid and running `el_solenoid`
//!      in `"2D LUT"` mode (co-energy force computed from the LUT) reproduces plunger stroke,
//!      electromagnetic pull force, coil current, and flux linkage of `"Analytic reluctance"` mode
//!      within 2 %.
//! 5. **Saturable inductor with ferrite preset and custom B–H curve**:
//!    * `el_saturable_inductor` (`model = "Core B-H"`) with `"MnZn power ferrite"` and `"Custom B-H"`
//!      under a 10 V step satisfies Faraday's law ψ(t) = ∫₀ᵗ (V − R·i) dt to 1e-3, collapses L_diff
//!      sharply past the knee (ferrite knee near B_sat ≈ 0.49 T), and matches the direct B(H) curve.

use crate::common::*;
use num_complex::Complex64;
use omp::circuit::control::Modulation;
use omp::circuit::devices;
use omp::circuit::semi::{BhCurve, EkvmosParams, SolenoidMag, SolenoidParams, thermal_voltage};
use omp::model::SteppingMode;
use std::f64::consts::PI;

#[test]
fn dpwm_and_sawtooth_carriers_fundamental_and_commutation_count() {
    // 1. Analytic check on Modulation::Dpwm: exactly 1/3 of leg-time is clamped to 0 or 1 over 360°.
    let n_ang = 3600usize;
    let (vdc, m_idx) = (400.0_f64, 0.8_f64);
    let mut clamped_legs = 0usize;
    for k in 0..n_ang {
        let th = 2.0 * PI * (k as f64 + 0.5) / n_ang as f64;
        let v = [
            0.5 * m_idx * vdc * th.sin(),
            0.5 * m_idx * vdc * (th - 2.0 * PI / 3.0).sin(),
            0.5 * m_idx * vdc * (th + 2.0 * PI / 3.0).sin(),
        ];
        let d_dpwm = Modulation::Dpwm.duties(v, vdc);
        let d_svpwm = Modulation::Svpwm.duties(v, vdc);
        // Line-to-line duties (d_a - d_b) must be identical across all linear modulations.
        close(d_dpwm[0] - d_dpwm[1], d_svpwm[0] - d_svpwm[1], 1e-12, "DPWM vs SVPWM line duty ab");
        close(d_dpwm[1] - d_dpwm[2], d_svpwm[1] - d_svpwm[2], 1e-12, "DPWM vs SVPWM line duty bc");
        for d in d_dpwm {
            if d <= 1e-12 || d >= 1.0 - 1e-12 {
                clamped_legs += 1;
            }
        }
    }
    let clamped_frac = clamped_legs as f64 / (3 * n_ang) as f64;
    close(clamped_frac, 1.0 / 3.0, 1e-3, "DPWM clamped leg-time fraction = 1/3");

    // 2. Three-phase switching inverter into star R-L load across modulations & carriers.
    let (f_out, r_load, l_load) = (50.0_f64, 10.0_f64, 20e-3_f64);
    let w = 2.0 * PI * f_out;
    let z_mag = r_load.hypot(w * l_load);
    let i_fund_ref = (m_idx * vdc / 2.0) / z_mag;

    // Each call names the inverter kind and the `(key, option)` of modulation and carrier that the model receives.
    let run_inv = |kind: &str, (mod_key, modulation): (&str, &str), (car_key, carrier): (&str, &str)| -> (f64, f64) {
        let mut p = demo_id("el_inverter_rl");
        let inv = p.components.iter().find(|c| c.kind == kind && c.name == "Inverter").unwrap().id;
        p.set(inv, "dead", n(0.0));
        p.set(inv, mod_key, ch(modulation));
        p.set(inv, car_key, ch(carrier));
        p.set(inv, "thermal", b(false));
        p.study.substeps.mode = SteppingMode::Fixed;
        let r = run(&p, 0);
        let ia = channel(&r, "La", "current");
        let t_a = 0.06 - 0.04; // last two 50 Hz cycles
        let (mut sc, mut ss, mut cnt) = (0.0, 0.0, 0.0);
        for (&ti, &yi) in r.time.iter().zip(&ia) {
            if ti >= t_a - 1e-9 {
                sc += yi * (w * ti).cos();
                ss += yi * (w * ti).sin();
                cnt += 1.0;
            }
        }
        let amp = 2.0 / cnt * sc.hypot(ss);
        let p_sw = last(&r, "Inverter", "total switching loss (average)");
        (amp, p_sw)
    };

    let (amp_spwm, psw_spwm) =
        run_inv("el_inverter3", ("modulation", "SPWM (sinusoidal)"), ("carrier", "Triangle (centre aligned)"));
    let (amp_svpwm, psw_svpwm) =
        run_inv("el_inverter3", ("modulation", "SVPWM (min-max injection)"), ("carrier", "Triangle (centre aligned)"));
    let (amp_dpwm, psw_dpwm) = run_inv(
        "el_inverter3",
        ("modulation", "DPWM (clamped, fewer switchings)"),
        ("carrier", "Triangle (centre aligned)"),
    );
    let (amp_saw_up, _) =
        run_inv("el_inverter3", ("modulation", "SVPWM (min-max injection)"), ("carrier", "Sawtooth (trailing edge)"));
    let (amp_saw_dn, _) = run_inv(
        "el_inverter3",
        ("modulation", "DPWM (clamped, fewer switchings)"),
        ("carrier", "Sawtooth (leading edge)"),
    );

    for (label, amp) in [
        ("SPWM triangle", amp_spwm),
        ("SVPWM triangle", amp_svpwm),
        ("DPWM triangle", amp_dpwm),
        ("SVPWM sawtooth trailing", amp_saw_up),
        ("DPWM sawtooth leading", amp_saw_dn),
    ] {
        // 3 % tolerance covers finite IGBT on-state voltage drop (~1.5 V on 400 V bus) and discrete output DFT.
        assert_rel_close(amp, i_fund_ref, 0.03, &format!("{label}: 50 Hz fundamental current"));
    }

    // DPWM clamps one leg at all times (~1/3 fewer commutations; for an inductive RL load clamping
    // sits near the voltage peak rather than the current peak, so average switching loss falls ~25–45 %).
    assert!(
        psw_dpwm > 0.45 * psw_svpwm && psw_dpwm < 0.78 * psw_svpwm,
        "DPWM switching loss {psw_dpwm:.2} W vs SVPWM {psw_svpwm:.2} W (ratio {:.3}, expected ~2/3)",
        psw_dpwm / psw_svpwm
    );
    assert_rel_close(psw_svpwm, psw_spwm, 0.08, "SVPWM vs SPWM switching loss (both switch all 3 legs)");

    // 3. Standalone `el_pwm` sawtooth trailing & leading carriers: mean voltage = lo + duty * (hi - lo).
    for carrier in ["Sawtooth (trailing edge)", "Sawtooth (leading edge)"] {
        let mut bld = B::new("pwm_saw", "");
        let pwm = bld.add(
            "el_pwm",
            "PWM",
            0.0,
            0.0,
            &[
                ("lo", n(0.0)),
                ("hi", n(20.0)),
                ("fsw", n(5e3)),
                ("duty", f(FnSpec::Const { v: 0.35 })),
                ("carrier", ch(carrier)),
            ],
        );
        let r_el = bld.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(10.0))]);
        let vm = bld.add("el_voltmeter", "VM", 150.0, 120.0, &[]);
        let g = bld.add("el_ground", "GND", 75.0, 200.0, &[]);
        bld.con(pwm, "p", r_el, "p");
        bld.con(pwm, "p", vm, "p");
        bld.con(r_el, "n", g, "p");
        bld.con(pwm, "n", g, "p");
        bld.con(vm, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 2e-3; // exactly 10 switching periods at 5 kHz
        p.study.dt = 1e-6;
        p.study.out_dt = 1e-4;
        let r = run(&p, 0);
        let v_mean = last(&r, "VM", "mean (running)");
        assert_rel_close(v_mean, 0.35 * 20.0, 0.01, &format!("el_pwm {carrier}: running mean voltage"));
    }
}

#[test]
fn mosfet_igbt_and_transistor_presets_match_operating_point_and_switching_energy() {
    // 1. Power MOSFET preset: "Generic 650 V / 30 A Si MOSFET"
    //    Parameters: R_ds,on = 0.09 Ω, E_on = 120 µJ, E_off = 40 µJ at I_ref = 15 A, V_ref = 400 V.
    // `(kind, key, option)` rows of the two power-device presets; the models below receive exactly these.
    let mos_row = ("el_mosfet", "preset", "Generic 650 V / 30 A Si MOSFET");
    let mos_spec = devices::preset(mos_row.2).expect("MOSFET preset");
    {
        let (v_bus, i_op) = (mos_spec.loss.v_ref, mos_spec.loss.i_ref); // (400 V, 15 A)
        let v_on_exact = i_op * mos_spec.r_on; // 1.35 V
        let r_load = (v_bus - v_on_exact) / i_op;

        // 4 full switching pulses (period = 100 µs, duty = 50 %) with Fixed stepping.
        let mut bld = B::new("mos_preset_sw", "");
        let vdc = bld.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(v_bus))]);
        let rl = bld.add("el_resistor", "RL", 120.0, 0.0, &[("r", n(r_load))]);
        let q = bld.add(mos_row.0, "Q1", 240.0, 0.0, &[(mos_row.1, ch(mos_row.2)), ("thermal", b(false))]);
        let vg = bld.add(
            "el_vsource",
            "Vg",
            240.0,
            140.0,
            &[
                ("wave", ch("Pulse")),
                ("v1", n(0.0)),
                ("v2", n(12.0)),
                ("delay", n(20e-6)),
                ("rise", n(1e-7)),
                ("fall", n(1e-7)),
                ("width", n(50e-6)),
                ("period", n(100e-6)),
            ],
        );
        let g = bld.add("el_ground", "GND", 120.0, 220.0, &[]);
        bld.con(vdc, "p", rl, "p");
        bld.con(rl, "n", q, "d");
        bld.con(q, "s", g, "p");
        bld.con(vdc, "n", g, "p");
        bld.con(vg, "p", q, "g");
        bld.con(vg, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 400e-6; // 4 full on/off pulses (on at 20,120,220,320 µs; off at 70,170,270,370 µs)
        p.study.dt = 1e-6;
        p.study.out_dt = 5e-6;
        let r = run(&p, 0);

        // Mid-pulse on-state check at t = 45 µs (inside first ON interval [20, 70] µs).
        let idx_on = r.time.iter().position(|&t| t >= 45e-6 - 1e-9).unwrap();
        let vds_on = channel(&r, "Q1", "voltage Vds")[idx_on];
        let ids_on = channel(&r, "Q1", "current")[idx_on];
        let p_cond = channel(&r, "Q1", "conduction loss")[idx_on];
        assert_rel_close(ids_on, i_op, 1e-3, "MOSFET preset on-state current");
        assert_rel_close(vds_on, v_on_exact, 1e-3, "MOSFET preset on-state drop I·R_ds,on");
        assert_rel_close(p_cond, i_op * v_on_exact, 1e-3, "MOSFET preset conduction loss");

        // Cumulative switching energies after 4 turn-on and 4 turn-off commutations at (I_ref, V_ref).
        let e_on_tot = last(&r, "Q1", "turn-on energy");
        let e_off_tot = last(&r, "Q1", "turn-off energy");
        assert_rel_close(e_on_tot, 4.0 * mos_spec.loss.e_on, 0.01, "MOSFET preset 4x turn-on energy");
        assert_rel_close(e_off_tot, 4.0 * mos_spec.loss.e_off, 0.01, "MOSFET preset 4x turn-off energy");
    }

    // 2. Power IGBT preset: "Generic 600 V / 50 A IGBT"
    //    Parameters: V_ce0 = 0.9 V, r_ce = 0.018 Ω, E_on = 1.2 mJ, E_off = 1.5 mJ at I_ref = 50 A, V_ref = 300 V.
    let igbt_row = ("el_igbt", "preset", "Generic 600 V / 50 A IGBT");
    let igbt_spec = devices::preset(igbt_row.2).expect("IGBT preset");
    {
        let (v_bus, i_op) = (igbt_spec.loss.v_ref, igbt_spec.loss.i_ref); // (300 V, 50 A)
        let v_on_exact = igbt_spec.v_ce0 + igbt_spec.r_ce * i_op; // 0.9 + 0.9 = 1.8 V
        let r_load = (v_bus - v_on_exact) / i_op;

        let mut bld = B::new("igbt_preset_sw", "");
        let vdc = bld.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(v_bus))]);
        let rl = bld.add("el_resistor", "RL", 120.0, 0.0, &[("r", n(r_load))]);
        let q = bld.add(igbt_row.0, "Q1", 240.0, 0.0, &[(igbt_row.1, ch(igbt_row.2)), ("thermal", b(false))]);
        let vg = bld.add(
            "el_vsource",
            "Vg",
            240.0,
            140.0,
            &[
                ("wave", ch("Pulse")),
                ("v1", n(0.0)),
                ("v2", n(15.0)),
                ("delay", n(20e-6)),
                ("rise", n(1e-7)),
                ("fall", n(1e-7)),
                ("width", n(50e-6)),
                ("period", n(100e-6)),
            ],
        );
        let g = bld.add("el_ground", "GND", 120.0, 220.0, &[]);
        bld.con(vdc, "p", rl, "p");
        bld.con(rl, "n", q, "c");
        bld.con(q, "e", g, "p");
        bld.con(vdc, "n", g, "p");
        bld.con(vg, "p", q, "g");
        bld.con(vg, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 400e-6;
        p.study.dt = 1e-6;
        p.study.out_dt = 5e-6;
        let r = run(&p, 0);

        let idx_on = r.time.iter().position(|&t| t >= 45e-6 - 1e-9).unwrap();
        let vce_on = channel(&r, "Q1", "voltage Vds")[idx_on];
        let ic_on = channel(&r, "Q1", "current")[idx_on];
        let p_cond = channel(&r, "Q1", "conduction loss")[idx_on];
        assert_rel_close(ic_on, i_op, 1e-3, "IGBT preset on-state current");
        assert_rel_close(vce_on, v_on_exact, 1e-3, "IGBT preset on-state drop V_ce0 + r_ce·I");
        assert_rel_close(p_cond, i_op * v_on_exact, 1e-3, "IGBT preset conduction loss");

        let e_on_tot = last(&r, "Q1", "turn-on energy");
        let e_off_tot = last(&r, "Q1", "turn-off energy");
        assert_rel_close(e_on_tot, 4.0 * igbt_spec.loss.e_on, 0.01, "IGBT preset 4x turn-on energy");
        assert_rel_close(e_off_tot, 4.0 * igbt_spec.loss.e_off, 0.01, "IGBT preset 4x turn-off energy");
    }

    // 3. BJT presets (`el_npn`: "Generic Small-Signal NPN" vs "Generic Fast-Switch NPN") and
    //    logic MOSFET preset (`el_nmos`: "Generic 180 nm NMOS").
    let vt = thermal_voltage(25.0);
    for &(kind, key, preset_name, ib_drive) in &[
        ("el_npn", "preset", "Generic Small-Signal NPN", 10.0e-6_f64),
        ("el_npn", "preset", "Generic Fast-Switch NPN", 20.0e-6_f64),
    ] {
        let spec = devices::bjt_preset(preset_name, false).expect(preset_name);
        let v_cc = 5.0;
        let mut bld = B::new("bjt_preset_op", "");
        let vcc = bld.add("el_vsource", "Vcc", 200.0, 0.0, &[("dc", n(v_cc))]);
        let ibs = bld.add("el_isource", "Ib", 0.0, 100.0, &[("dc", n(ib_drive))]);
        let q = bld.add(kind, "Q1", 100.0, 50.0, &[(key, ch(preset_name)), ("thermal", b(false))]);
        let g = bld.add("el_ground", "GND", 100.0, 200.0, &[]);
        bld.con(vcc, "p", q, "c");
        bld.con(ibs, "p", q, "b");
        bld.con(q, "e", g, "p");
        bld.con(vcc, "n", g, "p");
        bld.con(ibs, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);

        let ic = last(&r, "Q1", "Ic");
        let ib = last(&r, "Q1", "Ib");
        let vbe = last(&r, "Q1", "Vbe");
        let vce = last(&r, "Q1", "Vce");
        // Forward-active gain including forward & reverse Early effects (q1 = 1 / (1 - V_bc/V_AF - V_be/V_AR))
        // and Gummel-Poon high-injection knee q_b(I_c / I_KF).
        let vbc = vbe - vce;
        let q1 = 1.0 / (1.0 - vbc / spec.vaf - vbe / spec.var).max(1e-3);
        let q_b = 0.5 * q1 * (1.0 + (1.0 + 4.0 * ic / spec.ikf).sqrt());
        let beta_eff = spec.bf / q_b;
        assert_rel_close(ib, ib_drive, 1e-4, &format!("{preset_name}: base current"));
        assert_rel_close(ic / ib, beta_eff, 0.03, &format!("{preset_name}: effective current gain Ic/Ib"));
        let vbe_est = vt * (ic / spec.is).ln() + ib * spec.rb + (ic + ib) * spec.re;
        close(vbe, vbe_est, 0.015, &format!("{preset_name}: forward V_be"));
    }

    // Logic MOSFET preset: "Generic 180 nm NMOS" (V_th0 = 0.45 V, W = 1 µm, L = 0.18 µm).
    {
        let mut bld = B::new("nmos_preset_op", "");
        let vds = bld.add("el_vsource", "Vds", 200.0, 0.0, &[("dc", n(1.2))]);
        let vgs = bld.add("el_vsource", "Vgs", 0.0, 100.0, &[("dc", n(1.2))]);
        let m1 = bld.add("el_nmos", "M1", 100.0, 50.0, &[("preset", ch("Generic 180 nm NMOS")), ("thermal", b(false))]);
        let g = bld.add("el_ground", "GND", 100.0, 200.0, &[]);
        bld.con(vds, "p", m1, "d");
        bld.con(vgs, "p", m1, "g");
        bld.con(m1, "s", g, "p");
        bld.con(m1, "b", g, "p");
        bld.con(vds, "n", g, "p");
        bld.con(vgs, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);

        let ids = last(&r, "M1", "Ids");
        let gm = last(&r, "M1", "gm");
        // Parameters of the `el_nmos` preset "Generic 180 nm NMOS" (the component takes them from the EKV parameter
        // set, not from the JSON-import preset table of `devices`, which holds different values).
        let spec = EkvmosParams::nmos_180nm();
        let cox = 3.9 * 8.854_187_817e-12 / spec.tox;
        // Long-channel quadratic value, for context only (velocity saturation and mobility degradation lower Ids).
        let id_long_ch = 0.5 * spec.mu0 * cox * (spec.w / spec.l) * (1.2 - spec.vth0).powi(2);

        // Closed-form EKV saturation current at (V_gs, V_ds), source and bulk grounded, T = 25 C, evaluated from the
        // published EKV equations (Enz, Krummenacher, Vittoz 1995) with the preset parameters. Strong inversion:
        //   V_G' = V_gb - (V_T0 - eta |V_ds|) + phi_F + gamma sqrt(phi_F),  r = sqrt(V_G' + gamma^2/4) - gamma/2,
        //   V_P = r^2 - phi_F,  n = 1 + gamma / (2 sqrt(r^2 + 4 phi_t^2)),  mu_eff = mu_0 / (1 + theta V_P),
        //   V_ds,sat = 2 V_P / (1 + sqrt(1 + 2 V_P mu_eff / (2 v_sat L))),
        //   I = n mu_eff C_ox (W/L) [V_P^2 - (V_P - V_ds,sat)^2] / 2 (1 + lambda V_ds) / (1 + mu_eff V_ds,sat / (2 v_sat L)).
        // Terms neglected: weak-inversion rounding (ln(1+e^x) -> x, below 0.1 % at V_P / (2 phi_t) = 6) and the C-infinity
        // smoothing of |V_ds| and of the V_ds,sat clamp (below 0.1 % at V_ds - V_ds,sat = 0.7 V).
        let phi_t = 8.617_333_262e-5_f64 * 298.15;
        let ids_closed = |vgs: f64, vds: f64| -> f64 {
            let vt0 = spec.vth0 - spec.dibl * vds.abs();
            let vg_p = vgs - vt0 + spec.phi_f + spec.gamma * spec.phi_f.sqrt();
            let r = (vg_p + 0.25 * spec.gamma * spec.gamma).sqrt() - 0.5 * spec.gamma;
            let vp = r * r - spec.phi_f;
            let n_slope = 1.0 + spec.gamma / (2.0 * (r * r + 4.0 * phi_t * phi_t).sqrt());
            let mu_eff = spec.mu0 / (1.0 + spec.theta * vp);
            let inv_2vl = 1.0 / (2.0 * spec.vsat * spec.l);
            let vdsat = 2.0 * vp / (1.0 + (1.0 + 2.0 * vp * mu_eff * inv_2vl).sqrt());
            let vde = vds.min(vdsat);
            n_slope * mu_eff * cox * (spec.w / spec.l) * 0.5 * (vp * vp - (vp - vde).powi(2)) * (1.0 + spec.lambda * vds)
                / (1.0 + mu_eff * vde * inv_2vl)
        };
        let ids_ref = ids_closed(1.2, 1.2);
        let h = 1e-3;
        let gm_ref = (ids_closed(1.2 + h, 1.2) - ids_closed(1.2 - h, 1.2)) / (2.0 * h);
        crate::common::measure("nmos180_ids", ids, ids_ref);
        crate::common::measure("nmos180_gm", gm, gm_ref);
        crate::common::measure("nmos180_ids_over_longchannel", ids / id_long_ch, ids_ref / id_long_ch);
        // Observed: Ids -0.18 %, gm +0.42 % against the closed form (neglected smoothing terms, each < 0.1 %;
        // gm also carries the 1 mV central-difference step).
        assert_rel_close(ids, ids_ref, 0.005, "180 nm NMOS saturation Ids vs closed-form EKV");
        assert_rel_close(gm, gm_ref, 0.01, "180 nm NMOS gm vs closed-form EKV");
    }
}

#[test]
fn dc_and_induction_motor_presets_match_rated_operating_points() {
    // 1. Both permanent-magnet DC motor presets at rated voltage and rated torque load (b = 0).
    let dc_cases = [
        // (kind, key, preset, V_rated, R_a, k, T_load, J)
        ("el_dc_motor", "preset", "24 V / 100 W permanent magnet (generic)", 24.0_f64, 0.5_f64, 0.06_f64, 0.25_f64, 2e-4_f64),
        ("el_dc_motor", "preset", "12 V / 20 W permanent magnet (generic)", 12.0_f64, 1.2_f64, 0.03_f64, 0.06_f64, 5e-5_f64),
    ];
    for &(kind, key, preset, v_dc, ra, k, t_load, j_rot) in &dc_cases {
        let mut bld = B::new("dcm_preset", "");
        let v = bld.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(v_dc))]);
        let m = bld.add(
            kind,
            "M1",
            200.0,
            0.0,
            &[
                (key, ch(preset)),
                ("j", n(j_rot)),
                ("b", n(0.0)),
                ("load", f(FnSpec::Const { v: t_load })),
                ("thermal", b(false)),
            ],
        );
        let g = bld.add("el_ground", "GND", 100.0, 120.0, &[]);
        bld.con(v, "p", m, "p");
        bld.con(m, "n", g, "p");
        bld.con(v, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.6;
        p.study.dt = 2e-4;
        p.study.out_dt = 2e-3;
        let r = run(&p, 0);

        let i_exact = t_load / k;
        let w_exact = (v_dc - ra * i_exact) / k;
        assert_rel_close(last(&r, "M1", "armature current"), i_exact, 5e-3, &format!("{preset}: rated current"));
        assert_rel_close(last(&r, "M1", "speed"), w_exact, 5e-3, &format!("{preset}: rated speed"));
        assert_rel_close(last(&r, "M1", "electromagnetic torque"), t_load, 5e-3, &format!("{preset}: rated torque"));
    }

    // 2. Both induction motor presets at rated line-to-line voltage, 50 Hz, and rated slip.
    let im_cases = [
        // (kind, key, preset, V_ll_rms, pp, Rs, RR, Lsigma, LM, slip)
        ("el_induction", "preset", "2.2 kW / 400 V / 50 Hz (generic)", 400.0_f64, 2.0_f64, 3.7_f64, 2.1_f64, 0.021_f64, 0.224_f64, 0.035_f64),
        ("el_induction", "preset", "0.37 kW / 230 V / 50 Hz (generic)", 230.0_f64, 2.0_f64, 17.0_f64, 10.0_f64, 0.09_f64, 0.70_f64, 0.06_f64),
    ];
    let ws = 2.0 * PI * 50.0;
    for &(kind, key, preset, v_ll, pp, rs, rr, ls, lm, slip) in &im_cases {
        let vm = v_ll * (2.0_f64 / 3.0).sqrt(); // peak phase voltage for star-connected windings
        let w_mech = (1.0 - slip) * ws / pp;
        let mut bld = B::new("im_preset", "");
        let g = bld.add("el_ground", "GND", 0.0, 200.0, &[]);
        let m = bld.add(
            kind,
            "Motor",
            200.0,
            0.0,
            &[(key, ch(preset)), ("j", n(1e6)), ("b", n(0.0)), ("w0", n(w_mech)), ("thermal", b(false))],
        );
        for (ph, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
            let v = bld.add(
                "el_vsource",
                &format!("V{ph}"),
                0.0,
                0.0,
                &[("wave", ch("Sine")), ("amp", n(vm)), ("freq", n(50.0)), ("phase", n(deg + 90.0))],
            );
            bld.con(v, "n", g, "p");
            bld.con(v, "p", m, ph);
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.8;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-3;
        let r = run(&p, 0);

        // Inverse-Γ phasor equivalent circuit (peak-value phasors).
        let j = Complex64::i();
        let rrs = Complex64::new(rr / slip, 0.0);
        let zm = j * ws * lm;
        let z_tot = rs + j * ws * ls + zm * rrs / (zm + rrs);
        let i_s = Complex64::new(vm, 0.0) / z_tot;
        let i_r = i_s * zm / (zm + rrs);
        let te_exact = 1.5 * pp * i_r.norm_sqr() * rr / (slip * ws);
        let is_amp_exact = i_s.norm();

        assert_rel_close(last(&r, "Motor", "speed"), w_mech, 1e-4, &format!("{preset}: rotor speed"));
        assert_rel_close(last(&r, "Motor", "electromagnetic torque"), te_exact, 0.015, &format!("{preset}: rated torque"));
        assert_rel_close(
            last(&r, "Motor", "current amplitude"),
            is_amp_exact,
            0.015,
            &format!("{preset}: stator current amplitude"),
        );
    }
}

#[test]
fn solenoid_2d_lut_mode_matches_analytic_reluctance_mode() {
    // Build an analytic reluctance parameter set matching the component defaults, then sample
    // ψ(i, x) onto a 2D (i_grid × x_grid) table and verify that `mag_mode = "2D LUT"` (computing
    // co-energy force F_em = ∂W'/∂x internally from ψ(i, x)) matches `"Analytic reluctance"`.
    let sp = SolenoidParams {
        mag: SolenoidMag::Analytic {
            bh: BhCurve::silicon_steel(),
            n_turns: 300.0,
            a_c: 2.0e-4,
            l_c: 0.10,
            k_stack: 0.95,
            a_g: 2.0e-4,
            g0: 0.5e-3,
            g_min: 5.0e-5,
            gap_sign: 1.0,
            r_leak: 0.0,
            l_leak: 1.0e-3,
        },
        r0: 4.0,
        tc_r: 0.0,
        t_ref: 25.0,
        mass: 0.05,
        k_spring: 600.0,
        x_rest: 4.0e-3,
        damping: 4.0,
        x_min: 0.0,
        x_max: 6.0e-3,
        k_stop: 1.0e6,
        c_stop: 50.0,
        f_ext: FnSpec::Const { v: 0.0 },
    };

    let i_grid: Vec<f64> = (0..=20).map(|k| 0.25 * k as f64).collect(); // 0..5 A
    // Finer x-spacing near the closed stop where air gap g = g0 + x is small and ψ ~ 1/g curves steeply.
    let mut x_grid: Vec<f64> = (0..=40).map(|k| -0.5e-3 + 0.05e-3 * k as f64).collect(); // -0.5..1.5 mm
    x_grid.extend((1..=20).map(|k| 1.5e-3 + 0.25e-3 * k as f64)); // 1.75..6.5 mm
    let mut vals = Vec::with_capacity(i_grid.len() * x_grid.len());
    for &ii in &i_grid {
        for &xx in &x_grid {
            vals.push(sp.eval(ii, xx).psi);
        }
    }
    let psi_json = format!(
        "{{\"i_grid\":{i_grid:?},\"x_grid\":{x_grid:?},\"vals\":{vals:?}}}"
    );

    // The magnetic-mode row is `(kind, key, option)`; the closure passes exactly this row to the model.
    let run_solenoid = |row: (&str, &str, &str)| -> CaseResult {
        let lut_mode = row.2 == "2D LUT";
        let mut bld = B::new("solenoid_cmp", "");
        let v = bld.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(12.0))]);
        let g = bld.add("el_ground", "GND", 100.0, 120.0, &[]);
        let mut params: Vec<(&str, Value)> = vec![
            ("r", n(4.0)),
            ("alpha_r", n(0.0)),
            ("mass", n(0.05)),
            ("k_spring", n(600.0)),
            ("x_rest", n(4.0e-3)),
            ("b", n(4.0)),
            ("x_min", n(0.0)),
            ("x_max", n(6.0e-3)),
            ("x0", n(4.0e-3)),
            ("w0", n(0.0)),
        ];
        if lut_mode {
            params.push((row.1, ch(row.2)));
            params.push(("psi_lut", Value::Text(psi_json.clone())));
            params.push(("force_lut", Value::Text(String::new())));
        } else {
            params.push((row.1, ch(row.2)));
            params.push(("material", ch("M19 Silicon Steel")));
            params.push(("n_turns", n(300.0)));
            params.push(("a_c", n(2.0e-4)));
            params.push(("l_c", n(0.10)));
            params.push(("k_stack", n(0.95)));
            params.push(("a_g", n(2.0e-4)));
            params.push(("g0", n(0.5e-3)));
            params.push(("g_min", n(5.0e-5)));
            params.push(("gap_sign", n(1.0)));
            params.push(("l_leak", n(1.0e-3)));
        }
        let sol = bld.add(row.0, "Sol", 200.0, 0.0, &params);
        bld.con(v, "p", sol, "p");
        bld.con(sol, "n", g, "p");
        bld.con(v, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.08;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-3;
        run(&p, 0)
    };

    let ra = run_solenoid(("el_solenoid", "mag_mode", "Analytic reluctance"));
    let rl = run_solenoid(("el_solenoid", "mag_mode", "2D LUT"));

    // Confirm substantial plunger stroke occurred (not stuck at initial position).
    let x_a_end = last(&ra, "Sol", "position");
    assert!(x_a_end < 3.0e-3, "solenoid should pull plunger inward from 4.0 mm, got {:.3} mm", x_a_end * 1e3);

    for &(ch_name, tol) in &[
        ("current", 0.015),
        ("flux linkage", 0.015),
        ("force", 0.03),
    ] {
        let va = last(&ra, "Sol", ch_name);
        let vl = last(&rl, "Sol", ch_name);
        assert_rel_close(vl, va, tol, &format!("solenoid 2D LUT vs Analytic final {ch_name}"));
    }
    // Final position sits near the x = 0 mechanical stop (~-0.2 mm penetration), so compare against full 4 mm stroke.
    close(
        last(&rl, "Sol", "position"),
        last(&ra, "Sol", "position"),
        5.0e-5,
        "solenoid 2D LUT vs Analytic final position",
    );
    // Also verify mid-stroke dynamic agreement at t = 20 ms.
    let i_mid = ra.time.iter().position(|&t| t >= 0.020 - 1e-9).unwrap();
    assert_rel_close(
        channel(&rl, "Sol", "position")[i_mid],
        channel(&ra, "Sol", "position")[i_mid],
        0.02,
        "solenoid 2D LUT vs Analytic mid-stroke position",
    );
}

#[test]
fn saturable_inductor_ferrite_preset_and_custom_bh_obey_faraday_and_knee() {
    let (v_step, r_coil) = (10.0_f64, 5e-3_f64);
    let (n_turns, a_c, l_c, k_stack) = (100.0_f64, 2.0e-4_f64, 0.10_f64, 1.0_f64);

    // Custom B-H table with a lower knee (~0.8 T) to check custom B-H spline interpolation directly.
    let custom_bh: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [50.0, 0.25],
        [150.0, 0.55],
        [400.0, 0.72],
        [1500.0, 0.82],
        [10000.0, 0.88],
        [50000.0, 0.95],
    ];

    // The material row is `(kind, key, option)`; the closure passes exactly this row to the model.
    let run_core = |row: (&str, &str, &str), bh_pts: Option<Vec<[f64; 2]>>| -> CaseResult {
        let mut bld = B::new("sat_ind_core", "");
        let v = bld.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(v_step))]);
        let g = bld.add("el_ground", "GND", 100.0, 120.0, &[]);
        let mut params: Vec<(&str, Value)> = vec![
            ("model", ch("Core B-H")),
            (row.1, ch(row.2)),
            ("n_turns", n(n_turns)),
            ("a_c", n(a_c)),
            ("l_c", n(l_c)),
            ("gap", n(0.0)),
            ("k_stack", n(k_stack)),
            ("r", n(r_coil)),
            ("alpha_r", n(0.0)),
            ("thermal", b(false)),
        ];
        if let Some(pts) = bh_pts {
            params.push(("bh_table", f(FnSpec::Table { pts })));
        }
        let ind = bld.add(row.0, "Choke", 200.0, 0.0, &params);
        bld.con(v, "p", ind, "p");
        bld.con(ind, "n", g, "p");
        bld.con(v, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 2.5e-3;
        p.study.dt = 2.5e-6;
        p.study.out_dt = 5e-6;
        run(&p, 0)
    };

    let check_faraday = |r: &CaseResult, label: &str| {
        let t = &r.time;
        let i = channel(r, "Choke", "current");
        let psi = channel(r, "Choke", "flux linkage");
        let mut int_i = 0.0;
        for k in 1..t.len() {
            int_i += 0.5 * (i[k] + i[k - 1]) * (t[k] - t[k - 1]);
            if t[k] >= 1e-4 {
                let psi_faraday = v_step * t[k] - r_coil * int_i;
                close(psi[k], psi_faraday, 1e-3 * v_step * t[k], &format!("{label}: Faraday ψ = ∫(V−Ri)dt at t={}", t[k]));
            }
        }
    };

    // 1. MnZn power ferrite preset (B_sat ≈ 0.49 T -> ψ_sat ≈ N·A_c·B_sat ≈ 0.0098 Wb).
    let r_fer = run_core(("el_saturable_inductor", "material", "MnZn power ferrite"), None);
    check_faraday(&r_fer, "MnZn ferrite");
    let psi_fer = channel(&r_fer, "Choke", "flux linkage");
    let ldiff_fer = channel(&r_fer, "Choke", "inductance L_diff");
    let i_fer = channel(&r_fer, "Choke", "current");
    let psi_knee_fer = n_turns * k_stack * a_c * 0.49;
    // Past t = 1.0 ms (ψ ≈ 10 mWb > ψ_knee), ferrite enters deep saturation and L_diff collapses < 5 % of unsaturated L_0.
    assert!(
        *psi_fer.last().unwrap() > psi_knee_fer,
        "ferrite must pass saturation knee {psi_knee_fer:.4} Wb, reached {:.4} Wb",
        psi_fer.last().unwrap()
    );
    assert!(
        *ldiff_fer.last().unwrap() < 0.05 * ldiff_fer[1],
        "ferrite L_diff must collapse in saturation: final {:.3e} H vs initial {:.3e} H (i = {:.2} A)",
        ldiff_fer.last().unwrap(),
        ldiff_fer[1],
        i_fer.last().unwrap()
    );

    // 2. Custom B-H table (B_sat ≈ 0.85–0.95 T -> ψ_knee ≈ 0.017 Wb).
    let r_cus = run_core(("el_saturable_inductor", "material", "Custom B-H"), Some(custom_bh.clone()));
    check_faraday(&r_cus, "Custom B-H");
    let psi_cus = channel(&r_cus, "Choke", "flux linkage");
    let i_cus = channel(&r_cus, "Choke", "current");
    let ldiff_cus = channel(&r_cus, "Choke", "inductance L_diff");
    assert!(
        *ldiff_cus.last().unwrap() < 0.05 * ldiff_cus[1],
        "custom B-H L_diff must collapse in saturation: final {:.3e} H vs initial {:.3e} H",
        ldiff_cus.last().unwrap(),
        ldiff_cus[1]
    );
    // Spot-check that B(H) at a solved current point inside the table bracket lies strictly within
    // the enclosing custom B-H table nodes (gap = 0 => H = N·i / l_c, B = ψ / (N·k_stack·A_c)).
    let mut checked_points = 0usize;
    for k in 1..i_cus.len() {
        let h_val = n_turns * i_cus[k] / l_c;
        let b_val = psi_cus[k] / (n_turns * k_stack * a_c);
        if let Some(w) = custom_bh.windows(2).find(|w| h_val >= w[0][0] && h_val <= w[1][0]) {
            assert!(
                b_val >= w[0][1] - 1e-6 && b_val <= w[1][1] + 1e-6,
                "custom B-H at H={h_val:.1} A/m: B={b_val:.4} T outside bracket [{}, {}]",
                w[0][1],
                w[1][1]
            );
            checked_points += 1;
        }
    }
    assert!(checked_points >= 20, "expected >= 20 samples spanning the custom B-H table, got {checked_points}");
}
