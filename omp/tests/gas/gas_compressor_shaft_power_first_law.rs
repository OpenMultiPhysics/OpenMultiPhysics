//! Turbo compressor driven through a Chrono shaft: shaft power = ṁ·Δh (first law), sign of the load torque, flow
//! coefficient and efficiency island, and the isentropic-efficiency definition against the delivered pressure ratio.
//!
//! Setup: air reservoir (1 atm, 300 K) -> compressor (default Moore–Greitzer characteristic: tip radius 50 mm, flow
//! area 4·10⁻³ m², η_max = 0.78 at φ_opt = 0.55, island width 0.4) -> 2 L plenum -> orifice (d = 70 mm, C_d = 0.7) ->
//! reservoir. The compressor 'shaft' is wired to a Chrono shaft that a speed motor holds at 60 000 rpm, so the motor
//! torque measures the load of the compressor. The operating point (φ ≈ 0.63, ṁ ≈ 0.93 kg/s, plenum 1.68 bar) lies on
//! the stable (negative-slope) side of the characteristic and the run settles within 0.5 s.
//!
//! References, evaluated with the NASA polynomials of the Gas Setup mechanism:
//! * First law of the plenum (adiabatic, at rest, so static = stagnation): at steady state the compressor power is the
//!   enthalpy it adds to the through flow, P = ṁ·(h(T_plenum) − h(T_in)). Tolerance 0.5 %.
//! * Power balance of the link: the speed motor delivers torque·ω = P (the sign of the compressor torque is a load,
//!   the motor torque is positive). Tolerance 0.2 %: the torque is exchanged once per 1 ms step at constant speed.
//! * Flow coefficient φ = ṁ/(ρ_in·A·ω·r_tip), and the parabolic efficiency island η = η_max·(1 − ((φ − φ_opt)/w)²)
//!   (floor 0.3), both from the component description. Tolerance 10⁻³.
//! * Isentropic-efficiency definition: η = (h(T_2s) − h_1)/(h_2 − h_1) with T_2s the frozen isentropic temperature at
//!   the delivered pressure, i.e. T_2/T_1 = 1 + (PR^((γ−1)/γ) − 1)/η for a constant γ.

use crate::common::*;

const P_AMB: f64 = 101325.0;
const T_AMB: f64 = 300.0;
const RPM: f64 = 60000.0;
const R_TIP: f64 = 0.05;
const AREA: f64 = 4.0e-3;
const ETA_MAX: f64 = 0.78;
const PHI_OPT: f64 = 0.55;
const PHI_W: f64 = 0.4;

fn model() -> Project {
    let w = RPM * std::f64::consts::PI / 30.0;
    let mut b = B::new("compressor on a speed-controlled shaft", "");
    let atm = b.add(
        "gas_ambient",
        "Atmosphere",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_AMB })), ("T", f(FnSpec::Const { v: T_AMB }))],
    );
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        200.0,
        0.0,
        &[
            ("r_tip", n(R_TIP)),
            ("area", n(AREA)),
            ("eta_max", n(ETA_MAX)),
            ("phi_opt", n(PHI_OPT)),
            ("phi_w", n(PHI_W)),
        ],
    );
    let pl = b.add("gas_volume", "Plenum", 400.0, 0.0, &[("v", n(2e-3)), ("p0", n(P_AMB)), ("T0", n(T_AMB))]);
    let ori = b.add("gas_orifice", "Throttle", 600.0, 0.0, &[("d", n(0.07)), ("cd", n(0.7))]);
    let out = b.add(
        "gas_ambient",
        "Exhaust",
        800.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_AMB })), ("T", f(FnSpec::Const { v: T_AMB }))],
    );
    let rotor = b.add("shaft", "Rotor", 200.0, 150.0, &[("inertia", n(1e-3)), ("speed0", n(w))]);
    let drive = b.add("motor_speed", "Drive", 200.0, 300.0, &[("speed", f(FnSpec::Const { v: w }))]);
    b.con(atm, "node", comp, "in");
    b.con(comp, "out", pl, "a");
    b.con(pl, "b", ori, "a");
    b.con(ori, "b", out, "node");
    b.con(comp, "shaft", rotor, "shaft");
    b.con(drive, "out", rotor, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

/// Steady operating point: the result and the air mixture.
fn steady() -> (CaseResult, omp::gas::thermo::Mix) {
    let r = run(&model(), 0);
    let p = channel(&r, "Plenum", "pressure");
    let k = p.len() - 1;
    // settled: the plenum pressure of the last 20 % of the run varies by less than 0.2 %
    let tail = &p[k - k / 5..];
    let (lo, hi) = tail.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!((hi - lo) / p[k] < 2e-3, "plenum pressure still moves: {lo} … {hi} Pa (surge?)");
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    (r, mix)
}

#[test]
fn compressor_power_is_the_enthalpy_rise_and_the_load_of_the_shaft() {
    let (r, mix) = steady();
    let w = RPM * std::f64::consts::PI / 30.0;
    let (md, pw) = (last(&r, "Compressor", "mass flow"), last(&r, "Compressor", "power"));
    let t2 = last(&r, "Plenum", "temperature");
    assert!(md > 0.1 && pw > 1e3, "no flow: ṁ = {md} kg/s, P = {pw} W");
    // first law of the plenum
    let dh = mix.h(t2) - mix.h(T_AMB);
    assert!(rel(pw, md * dh) < 5e-3, "compressor power {pw} W vs ṁ·Δh = {} W", md * dh);
    // the motor holds the speed against the compressor: positive torque, torque·ω = P
    let tq = last(&r, "Drive", "motor torque");
    assert!(tq > 0.0, "motor torque {tq} N·m (the compressor is a load)");
    assert!(rel(tq * w, pw) < 2e-3, "motor torque·ω = {} W vs compressor power {pw} W", tq * w);
    assert!(
        rel(last(&r, "Drive", "power"), pw) < 2e-3,
        "motor power {} W vs compressor power {pw} W",
        last(&r, "Drive", "power")
    );
    // delivered pressure ratio is the plenum pressure over the inlet total pressure
    let pr = last(&r, "Compressor", "pressure ratio");
    assert!(
        rel(pr, last(&r, "Plenum", "pressure") / P_AMB) < 1e-3,
        "pressure ratio {pr} vs {}",
        last(&r, "Plenum", "pressure") / P_AMB
    );
    // flow coefficient and efficiency island
    let rho_in = P_AMB / (mix.r * T_AMB);
    let phi_ref = md / (rho_in * AREA * w * R_TIP);
    let phi = last(&r, "Compressor", "flow coefficient");
    assert!(rel(phi, phi_ref) < 1e-3, "flow coefficient {phi} vs ṁ/(ρ·A·U) = {phi_ref}");
    let eta_ref = (ETA_MAX * (1.0 - ((phi_ref - PHI_OPT) / PHI_W).powi(2))).clamp(0.3, ETA_MAX);
    let eta = last(&r, "Compressor", "efficiency");
    assert!((eta - eta_ref).abs() < 1e-3, "efficiency {eta} vs island formula {eta_ref}");
}

#[test]
fn compressor_temperature_ratio_follows_reported_pressure_ratio_and_efficiency() {
    let (r, mix) = steady();
    let (pr, eta) = (last(&r, "Compressor", "pressure ratio"), last(&r, "Compressor", "efficiency"));
    let t2 = last(&r, "Plenum", "temperature");
    // η = Δh_s/Δh at the delivered pressure ratio: h(T_2) = h(T_1) + (h(T_2s) − h(T_1))/η
    let dh_s = mix.h(mix.t_isentropic(T_AMB, P_AMB, P_AMB * pr)) - mix.h(T_AMB);
    let t2_ref = mix.t_from_h(mix.h(T_AMB) + dh_s / eta, T_AMB * 1.2);
    assert!(
        rel(t2, t2_ref) < 5e-3,
        "plenum temperature {t2} K vs T_1 + Δh_s(PR = {pr})/η, η = {eta}: {t2_ref} K (T_2/T_1 = {} vs {})",
        t2 / T_AMB,
        t2_ref / T_AMB
    );
}

#[test]
fn compressor_flywheel_coastdown_power_matches_kinetic_energy_loss_without_dropouts() {
    // Free flywheel braking a compressor pumping against 1.2 bar back-pressure: the step-averaged
    // `power` channel must stay strictly positive (no RK2-instability dropouts) and integrate to
    // the kinetic energy lost by the flywheel ΔE = ½ J (ω₀² − ω_end²) within 0.5 %.
    let (jf, w0) = (1e-3, 5000.0);
    let coastdown = |dt: f64| {
        let mut b = B::new("compressor flywheel coast-down", "");
        b.add("gas_setup", "GasSetup", 0.0, 0.0, &[]);
        let inl = b.add(
            "gas_ambient",
            "Intake",
            0.0,
            0.0,
            &[("p", f(FnSpec::Const { v: P_AMB })), ("T", f(FnSpec::Const { v: T_AMB }))],
        );
        let comp = b.add("gas_compressor", "Compressor", 200.0, 0.0, &[]);
        let out = b.add(
            "gas_ambient",
            "Discharge",
            400.0,
            0.0,
            &[("p", f(FnSpec::Const { v: 1.2e5 })), ("T", f(FnSpec::Const { v: T_AMB }))],
        );
        let fw = b.add("shaft", "Flywheel", 200.0, 150.0, &[("inertia", n(jf)), ("speed0", n(w0))]);
        b.con(inl, "node", comp, "in");
        b.con(comp, "out", out, "node");
        b.con(comp, "shaft", fw, "shaft");
        let s = &mut b.p.study;
        s.kind = StudyKind::Transient;
        s.gravity = [0.0; 3];
        s.t_end = 0.2;
        s.dt = dt;
        s.out_dt = dt;
        b.p
    };
    let r = run(&coastdown(1e-3), 0);
    let w = channel(&r, "Flywheel", "speed");
    let md = channel(&r, "Compressor", "mass flow");
    let pw = channel(&r, "Compressor", "power");
    let e_fw = 0.5 * jf * (w0 * w0 - w[w.len() - 1] * w[w.len() - 1]);
    assert!(e_fw > 1000.0, "flywheel lost only {e_fw} J");
    // Step-mean mass flow and power stay strictly positive from the first step on (no RK2 dropouts)
    for k in 1..pw.len() {
        assert!(md[k] > 0.0, "sample {k} (t = {:.4} s): compressor mass flow reversed ({} kg/s)", r.time[k], md[k]);
        assert!(pw[k] > 1000.0, "sample {k} (t = {:.4} s): compressor power dropout ({} W)", r.time[k], pw[k]);
    }
    let e_pw: f64 = (1..pw.len()).map(|k| pw[k] * (r.time[k] - r.time[k - 1])).sum();
    assert!(rel(e_pw, e_fw) < 5e-3, "integrated compressor power {e_pw:.1} J vs flywheel energy lost {e_fw:.1} J");

    // Coarse 5 ms macro step: global Lipschitz step control must prevent overshoot across the
    // Moore–Greitzer stationary points (s = ±1) so mass flow stays positive and ΔE matches dt = 1 ms.
    let rc = run(&coastdown(5e-3), 0);
    let wc = channel(&rc, "Flywheel", "speed");
    let mdc = channel(&rc, "Compressor", "mass flow");
    let pwc = channel(&rc, "Compressor", "power");
    let e_fwc = 0.5 * jf * (w0 * w0 - wc[wc.len() - 1] * wc[wc.len() - 1]);
    for k in 1..pwc.len() {
        assert!(mdc[k] > 0.0, "coarse dt sample {k} (t = {:.4} s): mass flow reversed ({} kg/s)", rc.time[k], mdc[k]);
        assert!(pwc[k] > 1000.0, "coarse dt sample {k} (t = {:.4} s): power dropout ({} W)", rc.time[k], pwc[k]);
    }
    let e_pwc: f64 = (1..pwc.len()).map(|k| pwc[k] * (rc.time[k] - rc.time[k - 1])).sum();
    assert!(rel(e_pwc, e_fwc) < 5e-3, "coarse dt integrated power {e_pwc:.1} J vs flywheel energy lost {e_fwc:.1} J");
    assert!(rel(e_fwc, e_fw) < 5e-3, "coarse dt flywheel energy lost {e_fwc:.1} J drifted from 1 ms value {e_fw:.1} J");
}

#[test]
fn compressor_free_casing_power_closes_net_mechanical_energy_balance() {
    // Free flywheel (J_f = 1e-3 kg·m²) driving a compressor whose casing is mounted on a light free
    // rigid body (J_b = 5e-3 kg·m² about Z). Because the casing accelerates forward, total mechanical
    // energy lost is ΔKE_f − ΔKE_b (casing absorbs ~1.7 % of ΔKE_f). Using relative speed ω_f − ω_b
    // closes ∫P_comp dt = ΔKE_f − ΔKE_b = ∫(−ḣ_out − ḣ_in) dt to well under 0.3 %.
    let (jf, jb, w0) = (1e-3, 5e-3, 5000.0);
    let mut b = B::new("compressor on light free casing", "");
    b.add("gas_setup", "GasSetup", 0.0, 0.0, &[]);
    let inl = b.add(
        "gas_ambient",
        "Intake",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_AMB })), ("T", f(FnSpec::Const { v: T_AMB }))],
    );
    let comp = b.add("gas_compressor", "Compressor", 200.0, 0.0, &[("housing_axis", v3(0.0, 0.0, 1.0))]);
    let out = b.add(
        "gas_ambient",
        "Discharge",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.2e5 })), ("T", f(FnSpec::Const { v: T_AMB }))],
    );
    let fw = b.add("shaft", "Flywheel", 200.0, 150.0, &[("inertia", n(jf)), ("speed0", n(w0))]);
    let fr = b.add(
        "body",
        "Frame",
        200.0,
        -150.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(jb, jb, jb))],
    );
    b.set_geom(fr, box_asset("Frame", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    b.con(inl, "node", comp, "in");
    b.con(comp, "out", out, "node");
    b.con(comp, "shaft", fw, "shaft");
    b.con(comp, "housing", fr, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);
    let wf = channel(&r, "Flywheel", "speed");
    let wb = channel(&r, "Frame", "angular velocity z");
    let pw = channel(&r, "Compressor", "power");
    let h_in = channel(&r, "Intake", "enthalpy flow into network");
    let h_out = channel(&r, "Discharge", "enthalpy flow into network");
    let wf_end = *wf.last().unwrap();
    let wb_end = *wb.last().unwrap();
    // Angular momentum conservation
    let exchanged = jb * wb_end.abs();
    assert!(exchanged > 0.5, "casing momentum exchange too small: {exchanged}");
    let l_end = jf * (wf_end - w0) + jb * wb_end;
    assert!(l_end.abs() < 2e-3 * exchanged, "angular momentum drift {l_end} vs exchanged {exchanged}");
    // Net mechanical energy lost equals integrated compressor power and gas enthalpy gain
    let e_fw = 0.5 * jf * (w0 * w0 - wf_end * wf_end);
    let e_fr = 0.5 * jb * (wb_end * wb_end);
    let e_net = e_fw - e_fr;
    let e_pw: f64 = (1..pw.len()).map(|k| pw[k] * (r.time[k] - r.time[k - 1])).sum();
    let e_gas: f64 = (1..pw.len()).map(|k| (-h_out[k] - h_in[k]) * (r.time[k] - r.time[k - 1])).sum();
    assert!(e_fr > 20.0, "casing kinetic energy gain too small to discriminate ω_rel: {e_fr:.2} J");
    assert!(
        rel(e_pw, e_net) < 3e-3,
        "integrated compressor power {e_pw:.2} J vs net mechanical ΔKE {e_net:.2} J (flywheel {e_fw:.2} J − casing {e_fr:.2} J)"
    );
    assert!(rel(e_gas, e_pw) < 1e-3, "gas enthalpy rise {e_gas:.2} J vs integrated compressor power {e_pw:.2} J");
}
